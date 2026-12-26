"""OR-Tools campaign budget planner, publish-probability model, and disagreement log.

Pricing (used ONLY for rate-card cost & 1M+ cap — NEVER as a model feature):
    < 10,000        ->   5,000 INR
    10,000-49,999   ->  12,000 INR
    50,000-249,999  ->  40,000 INR
    250,000-999,999 -> 120,000 INR
    1,000,000+      -> 300,000 INR

Eligibility (one fixed rule):
    - fits the brief (brief_fit_similarity >= brief_fit_min_similarity)
    - >= 3 posts in previous 28 days (computed via src.split.history())
    - not blocked by avoid-list
    - valid follower count for pricing

Hard limits (enforced by OR-Tools CP-SAT):
    - total spend <= budget_inr (default 1,000,000 INR)
    - >= 4 distinct creators selected
    - <= 2 selected creators with 1M+ followers
    - <= 3 posts per creator
    - <= 35% of budget per creator

Value of the k-th post (k = 1, 2, 3):
    expected_views = max(0, usual * mean(exp(z_q)) - 1)
    base_value(k) = P(posts_next_28d >= k) * expected_views
    risk_penalty(k) = P(posts_next_28d >= k) * risk_lambda * downside_gap
    trend_boost(k) = trend_weight * max(0, trend_score) * base_value(k)
    auditor_penalty(k) = auditor_weight * auditor_risk * base_value(k)
    net_value(k) = base_value(k) - risk_penalty(k) + trend_boost(k) - auditor_penalty(k)

Risk profiles (configured in config.yaml): Cautious, Balanced, Bold.
Logs every disagreement (agent views, decision, allocation before/after, reason),
returns rejected candidates with reasons, and computes what would change the plan.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from src.split import history, validate_feature_columns

VALID_PROFILES: tuple[str, ...] = ("Cautious", "Balanced", "Bold")
PUBLISH_PROB_FEATURES: tuple[str, ...] = (
    "posts_prev_28d",
    "posts_prev_56d",
    "gap_mean_days",
    "gap_median_days",
    "days_since_last_post",
    "posts_per_30d",
    "hist_post_count",
)


@dataclass(frozen=True)
class ProfileWeights:
    name: str
    risk_lambda: float
    trend_weight: float
    auditor_weight: float


@dataclass(frozen=True)
class PlannerConfig:
    random_seed: int
    default_budget_inr: int
    brief_fit_min_similarity: float
    min_posts_prev_28d: int
    horizon_days: int
    max_posts_per_creator: int
    min_creators: int
    max_mega_creators_1m_plus: int
    max_budget_share_per_creator: float
    profiles: dict[str, ProfileWeights] = field(default_factory=dict)


def load_planner_config(config_path: str | Path = "config.yaml") -> PlannerConfig:
    """Load planner constraints, pricing profiles, budget, and seed from config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "random_seed" not in raw or raw["random_seed"] is None:
        raise ValueError("config.yaml must define random_seed (Rule 3).")

    budget = int((raw.get("budget") or {}).get("default_inr", 1_000_000))
    pc = raw.get("planner") or {}
    profiles_raw = pc.get("profiles") or {
        "Cautious": {"risk_lambda": 0.65, "trend_weight": 0.10, "auditor_weight": 0.60},
        "Balanced": {"risk_lambda": 0.35, "trend_weight": 0.25, "auditor_weight": 0.35},
        "Bold": {"risk_lambda": 0.10, "trend_weight": 0.50, "auditor_weight": 0.15},
    }
    profiles = {
        name: ProfileWeights(
            name=name,
            risk_lambda=float(vals["risk_lambda"]),
            trend_weight=float(vals["trend_weight"]),
            auditor_weight=float(vals["auditor_weight"]),
        )
        for name, vals in profiles_raw.items()
    }
    return PlannerConfig(
        random_seed=int(raw["random_seed"]),
        default_budget_inr=budget,
        brief_fit_min_similarity=float(pc.get("brief_fit_min_similarity", 0.25)),
        min_posts_prev_28d=int(pc.get("min_posts_prev_28d", 3)),
        horizon_days=int(pc.get("horizon_days", 28)),
        max_posts_per_creator=int(pc.get("max_posts_per_creator", 3)),
        min_creators=int(pc.get("min_creators", 4)),
        max_mega_creators_1m_plus=int(pc.get("max_mega_creators_1m_plus", 2)),
        max_budget_share_per_creator=float(pc.get("max_budget_share_per_creator", 0.35)),
        profiles=profiles,
    )


def price_per_post_inr(followers: float | int | None) -> tuple[int | None, str | None, bool]:
    """Return (price_inr, band_label, is_1m_plus) strictly for rate-card pricing."""
    if followers is None or (isinstance(followers, float) and math.isnan(followers)):
        return None, None, False
    f = float(followers)
    if f < 0:
        raise ValueError(f"followers must be non-negative, got {followers}")
    if f < 10_000:
        return 5_000, "<10k", False
    if f < 50_000:
        return 12_000, "10k-49,999", False
    if f < 250_000:
        return 40_000, "50k-249,999", False
    if f < 1_000_000:
        return 120_000, "250k-999,999", False
    return 300_000, "1M+", True


def expected_views_from_quantiles(usual_views: float, quantile_zs: Iterable[float]) -> float:
    """Expected views = usual * mean(exp(z)) - 1 (clamped at 0)."""
    zs = np.asarray(list(quantile_zs), dtype=float)
    if zs.size == 0 or not np.all(np.isfinite(zs)):
        raise ValueError("quantile_zs must be non-empty and finite.")
    if usual_views < 0:
        raise ValueError("usual_views must be non-negative.")
    return float(max(0.0, usual_views * float(np.mean(np.exp(zs))) - 1.0))


def _extract_publish_features(
    creator_id: str,
    prediction_date: date | str,
    posts_df: pd.DataFrame,
    *,
    min_lag_days: int = 7,
) -> dict[str, float]:
    """Extract leak-free posting-activity features via src.split.history() ONLY."""
    hist = history(creator_id, prediction_date, posts_df=posts_df, min_lag_days=min_lag_days)
    pred_ts = pd.to_datetime(prediction_date, errors="coerce", utc=True)
    feats = {
        "posts_prev_28d": 0.0,
        "posts_prev_56d": 0.0,
        "gap_mean_days": 30.0,
        "gap_median_days": 30.0,
        "days_since_last_post": 60.0,
        "posts_per_30d": 0.0,
        "hist_post_count": float(len(hist)),
    }
    if hist.empty or pd.isna(pred_ts):
        return feats

    pub_ts = pd.to_datetime(hist["publish_date"], errors="coerce", utc=True).dropna().sort_values()
    if pub_ts.empty:
        return feats

    # Strictly within [pred_ts - min_lag_days - 28d, pred_ts - min_lag_days]
    ref_ts = pred_ts - pd.Timedelta(days=min_lag_days)
    feats["posts_prev_28d"] = float(np.sum(pub_ts >= (ref_ts - pd.Timedelta(days=28))))
    feats["posts_prev_56d"] = float(np.sum(pub_ts >= (ref_ts - pd.Timedelta(days=56))))
    feats["days_since_last_post"] = float((pred_ts - pub_ts.iloc[-1]).total_seconds() / 86400.0)
    if len(pub_ts) >= 2:
        gaps = pub_ts.diff().dropna().dt.total_seconds().to_numpy(dtype=float) / 86400.0
        feats["gap_mean_days"] = float(np.mean(gaps))
        feats["gap_median_days"] = float(np.median(gaps))
        span_days = float((pub_ts.iloc[-1] - pub_ts.iloc[0]).total_seconds() / 86400.0)
        if span_days > 0:
            feats["posts_per_30d"] = float(len(pub_ts) / span_days * 30.0)
    return feats


def build_publish_probability_dataset(
    posts_df: pd.DataFrame,
    snapshot_dates: list[date],
    *,
    min_lag_days: int = 7,
    horizon_days: int = 28,
    max_k: int = 3,
    include_labels: bool = True,
) -> pd.DataFrame:
    """Build leak-free creator-date dataset for P(posts_next_28d >= k)."""
    validate_feature_columns(PUBLISH_PROB_FEATURES)
    creators = sorted(posts_df["channel_id"].dropna().astype(str).unique().tolist())
    pub_dates_series = pd.to_datetime(posts_df["publish_date"], errors="coerce", utc=True).dt.date

    rows: list[dict[str, Any]] = []
    for cid in creators:
        c_dates = pub_dates_series[posts_df["channel_id"].astype(str) == cid].dropna().to_numpy()
        for snap_d in snapshot_dates:
            feats = _extract_publish_features(cid, snap_d, posts_df, min_lag_days=min_lag_days)
            rec: dict[str, Any] = {"channel_id": cid, "snapshot_date": snap_d.isoformat(), **feats}
            if include_labels:
                fut_end = snap_d + timedelta(days=horizon_days)
                n_future = int(np.sum((c_dates >= snap_d) & (c_dates < fut_end)))
                rec["posts_next_28d"] = n_future
                for k in range(1, max_k + 1):
                    rec[f"y_ge_{k}"] = int(n_future >= k)
            rows.append(rec)
    return pd.DataFrame(rows)


class PublishProbabilityModel:
    """Predicts monotonic probabilities P(posts_next_28d >= k) for k=1,2,3 (no subscriber count)."""

    def __init__(self, *, max_k: int = 3, random_seed: int = 42) -> None:
        self.max_k = int(max_k)
        self.random_seed = int(random_seed)
        self._models: dict[int, LogisticRegression | float] = {}

    def fit(self, train_df: pd.DataFrame) -> "PublishProbabilityModel":
        validate_feature_columns(PUBLISH_PROB_FEATURES)
        X = train_df[list(PUBLISH_PROB_FEATURES)].to_numpy(dtype=float)
        self._models = {}
        for k in range(1, self.max_k + 1):
            y = train_df[f"y_ge_{k}"].to_numpy(dtype=int)
            if len(np.unique(y)) < 2:
                # Constant base-rate fallback if class is degenerate in small splits.
                self._models[k] = float(np.mean(y))
            else:
                clf = LogisticRegression(random_state=self.random_seed, max_iter=500)
                clf.fit(X, y)
                self._models[k] = clf
        return self

    def predict_proba_ge(self, df: pd.DataFrame) -> np.ndarray:
        """Return array of shape (n_rows, max_k) with monotonic P(>=1) >= P(>=2) >= P(>=3)."""
        if not self._models:
            raise RuntimeError("PublishProbabilityModel must be fitted before prediction.")
        X = df[list(PUBLISH_PROB_FEATURES)].to_numpy(dtype=float)
        cols = []
        for k in range(1, self.max_k + 1):
            model = self._models[k]
            if isinstance(model, float):
                cols.append(np.full(len(df), model, dtype=float))
            else:
                cols.append(model.predict_proba(X)[:, 1].astype(float))
        mat = np.clip(np.column_stack(cols), 0.0, 1.0)
        # Enforce monotonicity: P(>= k) <= P(>= k-1)
        for j in range(1, self.max_k):
            mat[:, j] = np.minimum(mat[:, j], mat[:, j - 1])
        return mat

    def evaluate(self, eval_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
        """Evaluate Brier score, log-loss, ROC-AUC (if both classes exist), and base rate."""
        probs = self.predict_proba_ge(eval_df)
        metrics: dict[str, dict[str, Any]] = {}
        for j, k in enumerate(range(1, self.max_k + 1)):
            y = eval_df[f"y_ge_{k}"].to_numpy(dtype=int)
            p = np.clip(probs[:, j], 1e-6, 1.0 - 1e-6)
            auc = float(roc_auc_score(y, p)) if len(np.unique(y)) >= 2 else None
            metrics[f"ge_{k}"] = {
                "n_rows": int(len(y)),
                "base_rate": float(np.mean(y)),
                "mean_pred_prob": float(np.mean(p)),
                "brier_score": float(brier_score_loss(y, p)),
                "log_loss": float(log_loss(y, p, labels=[0, 1])),
                "roc_auc": auc,
            }
        return metrics


def _compute_value_terms(
    candidate: dict[str, Any],
    profile: ProfileWeights,
    max_posts: int,
) -> list[dict[str, float]]:
    """Decompose value of each k-th post (k=1..max_posts) into visible separate terms."""
    usual = float(candidate["usual_views"])
    exp_views = expected_views_from_quantiles(usual, candidate["quantile_zs"])
    q_low = float(min(candidate["quantile_zs"]))
    low_views = float(max(0.0, usual * math.exp(q_low) - 1.0))
    downside_gap = float(max(0.0, exp_views - low_views))

    probs = list(candidate["publish_probs_ge"])
    trend_score = float(max(0.0, candidate.get("trend_score", 0.0)))
    trust_score = float(np.clip(candidate.get("trust_score", 100.0), 0.0, 100.0))
    auditor_risk = (100.0 - trust_score) / 100.0

    steps: list[dict[str, float]] = []
    for k in range(1, max_posts + 1):
        p_k = float(np.clip(probs[k - 1], 0.0, 1.0))
        base_val = p_k * exp_views
        risk_pen = p_k * profile.risk_lambda * downside_gap
        trend_boost = profile.trend_weight * trend_score * base_val
        auditor_pen = profile.auditor_weight * auditor_risk * base_val
        net_val = base_val - risk_pen + trend_boost - auditor_pen
        steps.append(
            {
                "k": float(k),
                "publish_prob": p_k,
                "expected_views": exp_views,
                "low_views": low_views,
                "downside_gap": downside_gap,
                "base_value": base_val,
                "risk_penalty": risk_pen,
                "trend_boost": trend_boost,
                "auditor_penalty": auditor_pen,
                "net_value": net_val,
            }
        )
    return steps


def _default_ortools_solve(
    eligible: list[dict[str, Any]],
    step_values: list[list[dict[str, float]]],
    *,
    budget_inr: int,
    cfg: PlannerConfig,
) -> tuple[str, dict[str, int]]:
    """Solve exact integer allocation using OR-Tools CP-SAT."""
    try:
        from ortools.sat.python import cp_model  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "ortools is not installed. Install with: python -m pip install ortools"
        ) from exc

    model = cp_model.CpModel()
    n = len(eligible)
    max_k = cfg.max_posts_per_creator
    max_spend_per_creator = int(math.floor(cfg.max_budget_share_per_creator * budget_inr))

    # Scale continuous objective cleanly to int64 for CP-SAT.
    scale = 100
    selected = [model.NewBoolVar(f"sel_{i}") for i in range(n)]
    take_k = [
        [model.NewBoolVar(f"take_{i}_{k}") for k in range(max_k)]
        for i in range(n)
    ]

    for i, cand in enumerate(eligible):
        price = int(cand["price_per_post_inr"])
        # Ordering constraints: take_k[i][0] == selected[i], take_k[i][k] <= take_k[i][k-1]
        model.Add(take_k[i][0] == selected[i])
        for k in range(1, max_k):
            model.Add(take_k[i][k] <= take_k[i][k - 1])
        # Individual 35% budget cap
        model.Add(sum(take_k[i]) * price <= max_spend_per_creator)

    # Total budget constraint
    model.Add(
        sum(sum(take_k[i]) * int(eligible[i]["price_per_post_inr"]) for i in range(n))
        <= int(budget_inr)
    )
    # Minimum 4 distinct creators
    model.Add(sum(selected) >= int(cfg.min_creators))
    # Max 2 creators with 1M+ followers
    model.Add(
        sum(selected[i] for i, cand in enumerate(eligible) if cand["is_1m_plus"])
        <= int(cfg.max_mega_creators_1m_plus)
    )

    obj_terms = []
    for i in range(n):
        for k in range(max_k):
            coeff = int(round(step_values[i][k]["net_value"] * scale))
            obj_terms.append(coeff * take_k[i][k])
    model.Maximize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.random_seed = int(cfg.random_seed)
    solver.parameters.num_search_workers = 1  # deterministic
    status = solver.Solve(model)

    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "infeasible", {}

    alloc = {
        str(eligible[i]["channel_id"]): int(sum(solver.Value(take_k[i][k]) for k in range(max_k)))
        for i in range(n)
    }
    return ("optimal" if status == cp_model.OPTIMAL else "feasible"), alloc


def screen_candidates(
    candidates: list[dict[str, Any]],
    cfg: PlannerConfig,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the single fixed eligibility rule and separate eligible vs ineligible candidates."""
    eligible: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for raw in candidates:
        cid = str(raw["channel_id"])
        reasons: list[str] = []

        price, band, is_1m = price_per_post_inr(raw.get("followers"))
        if price is None:
            reasons.append("Missing follower count for rate-card pricing.")

        brief_fit = raw.get("brief_fit_similarity")
        if brief_fit is None or float(brief_fit) < cfg.brief_fit_min_similarity:
            val_str = "missing" if brief_fit is None else f"{float(brief_fit):.2f}"
            reasons.append(
                f"Brief fit ({val_str}) below fixed threshold ({cfg.brief_fit_min_similarity:.2f})."
            )

        posts_28d = int(raw.get("posts_prev_28d", 0))
        if posts_28d < cfg.min_posts_prev_28d:
            reasons.append(
                f"Only {posts_28d} post(s) in previous 28 days (requires {cfg.min_posts_prev_28d}+)."
            )

        if bool(raw.get("avoid_blocked", False)):
            avoid_reasons = raw.get("avoid_reasons") or ["Matched avoid-list."]
            reasons.extend(str(r) for r in avoid_reasons)

        enriched = dict(raw)
        enriched["channel_id"] = cid
        enriched["price_per_post_inr"] = price
        enriched["follower_band"] = band
        enriched["is_1m_plus"] = is_1m

        if reasons:
            rejected.append(
                {
                    "channel_id": cid,
                    "stage": "ineligible",
                    "price_per_post_inr": price,
                    "follower_band": band,
                    "brief_fit_similarity": brief_fit,
                    "posts_prev_28d": posts_28d,
                    "trust_score": raw.get("trust_score"),
                    "reasons": reasons,
                }
            )
        else:
            eligible.append(enriched)
    return eligible, rejected


def _build_disagreement_log(
    eligible: list[dict[str, Any]],
    step_values_before: list[list[dict[str, float]]],
    step_values_after: list[list[dict[str, float]]],
    alloc_before: dict[str, int],
    alloc_after: dict[str, int],
) -> list[dict[str, Any]]:
    """Log every disagreement between unadjusted Intel+risk allocation and full Trend+Auditor plan."""
    log: list[dict[str, Any]] = []
    for i, cand in enumerate(eligible):
        cid = str(cand["channel_id"])
        price = int(cand["price_per_post_inr"])
        p_before = int(alloc_before.get(cid, 0))
        p_after = int(alloc_after.get(cid, 0))

        t1 = step_values_after[i][0]
        base_v = t1["base_value"]
        risk_p = t1["risk_penalty"]
        trend_b = t1["trend_boost"]
        audit_p = t1["auditor_penalty"]
        net_v = t1["net_value"]

        if p_before == p_after:
            # Also log strong tension even if allocation stayed unchanged
            if audit_p > 0.15 * max(base_v, 1.0) or trend_b > 0.15 * max(base_v, 1.0):
                log.append(
                    {
                        "channel_id": cid,
                        "decision": "retained_with_tension",
                        "agent_views": {
                            "intel_base_value": base_v,
                            "risk_penalty": risk_p,
                            "trend_boost": trend_b,
                            "auditor_penalty": audit_p,
                            "net_value": net_v,
                            "trust_score": cand.get("trust_score"),
                        },
                        "allocation_before": {"posts": p_before, "spend_inr": p_before * price},
                        "allocation_after": {"posts": p_after, "spend_inr": p_after * price},
                        "reason": (
                            f"Allocation unchanged ({p_after} post(s)) despite visible Trend boost "
                            f"(+{trend_b:.1f}) and Auditor penalty (-{audit_p:.1f})."
                        ),
                    }
                )
            continue

        if p_before == 0 and p_after > 0:
            decision = "added"
        elif p_before > 0 and p_after == 0:
            decision = "removed"
        elif p_after > p_before:
            decision = "increased_posts"
        else:
            decision = "decreased_posts"

        drivers: list[str] = []
        if trend_b > 0:
            drivers.append(f"Trend boost (+{trend_b:.1f})")
        if audit_p > 0:
            drivers.append(f"Auditor penalty (-{audit_p:.1f})")
        if not drivers:
            drivers.append("budget/portfolio reallocation")

        log.append(
            {
                "channel_id": cid,
                "decision": decision,
                "agent_views": {
                    "intel_base_value": base_v,
                    "risk_penalty": risk_p,
                    "trend_boost": trend_b,
                    "auditor_penalty": audit_p,
                    "net_value": net_v,
                    "trust_score": cand.get("trust_score"),
                },
                "allocation_before": {"posts": p_before, "spend_inr": p_before * price},
                "allocation_after": {"posts": p_after, "spend_inr": p_after * price},
                "reason": (
                    f"{decision.replace('_', ' ').title()} ({p_before} -> {p_after} post(s), "
                    f"Rs {p_before * price:,} -> Rs {p_after * price:,}) driven by {', '.join(drivers)}."
                ),
            }
        )
    return log


def optimize_plan(
    candidates: list[dict[str, Any]],
    cfg: PlannerConfig,
    *,
    budget_inr: int | None = None,
    profile_name: str = "Balanced",
    solver_fn: Callable[..., tuple[str, dict[str, int]]] | None = None,
) -> dict[str, Any]:
    """Build creator spending plan with visible terms, disagreement log, rejections, and sensitivities."""
    if profile_name not in cfg.profiles:
        raise ValueError(f"Unknown profile {profile_name!r}. Choose from {list(cfg.profiles)}.")

    budget = int(cfg.default_budget_inr if budget_inr is None else budget_inr)
    if budget <= 0:
        raise ValueError(f"budget_inr must be positive, got {budget}")

    profile = cfg.profiles[profile_name]
    no_overlay_profile = ProfileWeights(
        name=f"{profile_name}_no_trend_no_auditor",
        risk_lambda=profile.risk_lambda,
        trend_weight=0.0,
        auditor_weight=0.0,
    )

    eligible, rejected = screen_candidates(candidates, cfg)
    solve = solver_fn or _default_ortools_solve

    step_after = [_compute_value_terms(c, profile, cfg.max_posts_per_creator) for c in eligible]
    step_before = [_compute_value_terms(c, no_overlay_profile, cfg.max_posts_per_creator) for c in eligible]

    if len(eligible) < cfg.min_creators:
        return {
            "status": "infeasible",
            "reason": f"Only {len(eligible)} eligible creator(s), fewer than required minimum {cfg.min_creators}.",
            "profile": profile_name,
            "budget_inr": budget,
            "total_spend_inr": 0,
            "selected": [],
            "rejected": rejected,
            "disagreements": [],
            "what_would_change_plan": [],
        }

    status_before, alloc_before = solve(eligible, step_before, budget_inr=budget, cfg=cfg)
    status_after, alloc_after = solve(eligible, step_after, budget_inr=budget, cfg=cfg)

    if status_after not in ("optimal", "feasible"):
        return {
            "status": "infeasible",
            "reason": f"No feasible allocation satisfies budget Rs {budget:,} and hard constraints.",
            "profile": profile_name,
            "budget_inr": budget,
            "total_spend_inr": 0,
            "selected": [],
            "rejected": rejected,
            "disagreements": [],
            "what_would_change_plan": [],
        }

    selected: list[dict[str, Any]] = []
    total_spend = 0
    total_base = 0.0
    total_risk = 0.0
    total_trend = 0.0
    total_audit = 0.0
    total_net = 0.0
    total_low_views = 0.0
    total_exp_views = 0.0

    for i, cand in enumerate(eligible):
        cid = str(cand["channel_id"])
        k_posts = int(alloc_after.get(cid, 0))
        price = int(cand["price_per_post_inr"])
        if k_posts > 0:
            used_steps = step_after[i][:k_posts]
            c_spend = k_posts * price
            c_base = sum(s["base_value"] for s in used_steps)
            c_risk = sum(s["risk_penalty"] for s in used_steps)
            c_trend = sum(s["trend_boost"] for s in used_steps)
            c_audit = sum(s["auditor_penalty"] for s in used_steps)
            c_net = sum(s["net_value"] for s in used_steps)
            c_low = sum(s["publish_prob"] * s["low_views"] for s in used_steps)
            c_exp = sum(s["publish_prob"] * s["expected_views"] for s in used_steps)

            total_spend += c_spend
            total_base += c_base
            total_risk += c_risk
            total_trend += c_trend
            total_audit += c_audit
            total_net += c_net
            total_low_views += c_low
            total_exp_views += c_exp

            selected.append(
                {
                    "channel_id": cid,
                    "posts": k_posts,
                    "price_per_post_inr": price,
                    "spend_inr": c_spend,
                    "follower_band": cand["follower_band"],
                    "is_1m_plus": cand["is_1m_plus"],
                    "trust_score": cand.get("trust_score"),
                    "brief_fit_similarity": cand.get("brief_fit_similarity"),
                    "expected_views_weighted": c_exp,
                    "low_views_weighted": c_low,
                    "base_value": c_base,
                    "risk_penalty": c_risk,
                    "trend_boost": c_trend,
                    "auditor_penalty": c_audit,
                    "net_value": c_net,
                    "per_post_breakdown": used_steps,
                    "evidence": cand.get("evidence", []),
                }
            )
        else:
            s1 = step_after[i][0]
            rejected.append(
                {
                    "channel_id": cid,
                    "stage": "not_selected_by_optimizer",
                    "price_per_post_inr": price,
                    "follower_band": cand["follower_band"],
                    "brief_fit_similarity": cand.get("brief_fit_similarity"),
                    "posts_prev_28d": int(cand.get("posts_prev_28d", 0)),
                    "trust_score": cand.get("trust_score"),
                    "net_value_post_1": s1["net_value"],
                    "value_per_inr_post_1": s1["net_value"] / price if price > 0 else 0.0,
                    "reasons": [
                        f"Eligible, but not selected under Rs {budget:,} budget / portfolio caps "
                        f"(net value per INR: {s1['net_value'] / price:.4f})."
                    ],
                }
            )

    disagreements = (
        _build_disagreement_log(eligible, step_before, step_after, alloc_before, alloc_after)
        if status_before in ("optimal", "feasible")
        else []
    )

    sensitivities = _compute_plan_sensitivities(
        eligible,
        cfg,
        profile=profile,
        budget_inr=budget,
        base_alloc=alloc_after,
        solve=solve,
    )

    return {
        "status": status_after,
        "profile": profile_name,
        "profile_weights": profile.__dict__,
        "budget_inr": budget,
        "total_spend_inr": total_spend,
        "remaining_budget_inr": budget - total_spend,
        "n_selected_creators": len(selected),
        "n_selected_1m_plus": sum(1 for s in selected if s["is_1m_plus"]),
        "totals": {
            "expected_views_weighted": total_exp_views,
            "low_views_weighted": total_low_views,
            "base_value": total_base,
            "risk_penalty": total_risk,
            "trend_boost": total_trend,
            "auditor_penalty": total_audit,
            "net_value": total_net,
        },
        "selected": sorted(selected, key=lambda r: (-r["spend_inr"], r["channel_id"])),
        "rejected": rejected,
        "disagreements": disagreements,
        "what_would_change_plan": sensitivities,
    }


def _diff_allocations(base_alloc: dict[str, int], alt_alloc: dict[str, int]) -> list[str]:
    changes: list[str] = []
    all_ids = sorted(set(base_alloc) | set(alt_alloc))
    for cid in all_ids:
        a = int(base_alloc.get(cid, 0))
        b = int(alt_alloc.get(cid, 0))
        if a != b:
            changes.append(f"{cid}: {a}->{b} post(s)")
    return changes


def _compute_plan_sensitivities(
    eligible: list[dict[str, Any]],
    cfg: PlannerConfig,
    *,
    profile: ProfileWeights,
    budget_inr: int,
    base_alloc: dict[str, int],
    solve: Callable[..., tuple[str, dict[str, int]]],
) -> list[dict[str, Any]]:
    """Compute counterfactual scenarios explaining what would change the plan."""
    scenarios: list[dict[str, Any]] = []
    step_cur = [_compute_value_terms(c, profile, cfg.max_posts_per_creator) for c in eligible]

    # Budget -20% and +20%
    for label, mult in (("Budget -20%", 0.80), ("Budget +20%", 1.20)):
        alt_budget = int(round(budget_inr * mult))
        st, alt_alloc = solve(eligible, step_cur, budget_inr=alt_budget, cfg=cfg)
        scenarios.append(
            {
                "scenario": label,
                "status": st,
                "changes": _diff_allocations(base_alloc, alt_alloc) if st in ("optimal", "feasible") else ["infeasible"],
            }
        )

    # Alternative risk profiles
    for alt_name, alt_prof in cfg.profiles.items():
        if alt_name == profile.name:
            continue
        alt_steps = [_compute_value_terms(c, alt_prof, cfg.max_posts_per_creator) for c in eligible]
        st, alt_alloc = solve(eligible, alt_steps, budget_inr=budget_inr, cfg=cfg)
        scenarios.append(
            {
                "scenario": f"Switch profile to {alt_name}",
                "status": st,
                "changes": _diff_allocations(base_alloc, alt_alloc) if st in ("optimal", "feasible") else ["infeasible"],
            }
        )

    # Remove Trend boost / Auditor penalty individually
    for label, tw, aw in (
        ("Set Trend boost to 0", 0.0, profile.auditor_weight),
        ("Set Auditor penalty to 0", profile.trend_weight, 0.0),
    ):
        alt_prof = ProfileWeights(name=label, risk_lambda=profile.risk_lambda, trend_weight=tw, auditor_weight=aw)
        alt_steps = [_compute_value_terms(c, alt_prof, cfg.max_posts_per_creator) for c in eligible]
        st, alt_alloc = solve(eligible, alt_steps, budget_inr=budget_inr, cfg=cfg)
        scenarios.append(
            {
                "scenario": label,
                "status": st,
                "changes": _diff_allocations(base_alloc, alt_alloc) if st in ("optimal", "feasible") else ["infeasible"],
            }
        )

    # Drop the #1 selected creator
    selected_ids = [cid for cid, p in sorted(base_alloc.items(), key=lambda kv: (-kv[1], kv[0])) if p > 0]
    if selected_ids and len(eligible) > cfg.min_creators:
        top_id = selected_ids[0]
        keep_idx = [i for i, c in enumerate(eligible) if str(c["channel_id"]) != top_id]
        sub_elig = [eligible[i] for i in keep_idx]
        sub_steps = [step_cur[i] for i in keep_idx]
        st, alt_alloc = solve(sub_elig, sub_steps, budget_inr=budget_inr, cfg=cfg)
        scenarios.append(
            {
                "scenario": f"If top creator {top_id} is unavailable",
                "status": st,
                "changes": _diff_allocations(base_alloc, alt_alloc) if st in ("optimal", "feasible") else ["infeasible"],
            }
        )

    return scenarios
