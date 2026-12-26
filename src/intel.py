"""Quantile LightGBM modeling, conformal calibration, and error analysis for BackProof.

Models conditional quantiles [0.10, 0.25, 0.50, 0.75, 0.90] of:
    z = log((views + 1) / (usual + 1))

Modes:
    - "with_title": history()-only features + candidate post day_of_week,
      title_length, and multilingual sentence embedding of the title (PCA
      fitted strictly on training embeddings only).
    - "planner_no_title": omits future post title_length and future title
      embeddings (for pre-brief planning before a title exists).

Rules enforced:
    - All historical features go exclusively through src.split.history().
    - Subscriber count is strictly forbidden and validated before training.
    - Conformal calibration uses the earlier part of the tuning window and
      reports calibrated 80% coverage/width on the remaining tuning rows
      (target coverage: 75%-85%). Never touches final_test during tuning.
    - Unseen-creator evaluation helper supports comparing full history vs
      latest-3-post cold start when explicitly invoked.
    - Error analysis breaks down MAE, 80% coverage, width, and bias by
      price_band and Shorts vs long videos.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA

from src.baselines import (
    bootstrap_creator_improvement,
    compute_metrics,
    load_baselines_config,
    prepare_scored_dataset,
)
from src.split import (
    history,
    load_split_config,
    validate_feature_columns,
)

DEFAULT_QUANTILES: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)
VALID_MODES: tuple[str, ...] = ("with_title", "planner_no_title")


class TextEmbedder(Protocol):
    """Protocol for multilingual sentence embedders (real or injected mock)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        ...


class RegressorProtocol(Protocol):
    """Minimal scikit-learn/LightGBM regressor interface."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Any:
        ...

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        ...


@dataclass(frozen=True)
class IntelConfig:
    random_seed: int
    quantiles: tuple[float, ...]
    embedding_model: str
    pca_components: int
    history_recent_window: int
    conformal_alpha: float
    conformal_calibration_fraction: float
    conformal_target_coverage_low: float
    conformal_target_coverage_high: float
    cold_start_history_posts: int
    lgbm_params: dict[str, Any] = field(default_factory=dict)
    output_json: Path = Path("reports/intel_tuning.json")


def load_intel_config(config_path: str | Path = "config.yaml") -> IntelConfig:
    """Load intel model, PCA, conformal, and seed settings from config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "random_seed" not in raw or raw["random_seed"] is None:
        raise ValueError("config.yaml must define random_seed (Rule 3).")

    ic = raw.get("intel") or {}
    quantiles = tuple(float(q) for q in (ic.get("quantiles") or DEFAULT_QUANTILES))
    if not quantiles or any(not (0.0 < q < 1.0) for q in quantiles):
        raise ValueError(f"Invalid quantiles: {quantiles}")

    cal_frac = float(ic.get("conformal_calibration_fraction", 0.50))
    if not (0.1 <= cal_frac <= 0.9):
        raise ValueError(f"conformal_calibration_fraction must be in [0.1, 0.9], got {cal_frac}")

    return IntelConfig(
        random_seed=int(raw["random_seed"]),
        quantiles=tuple(sorted(quantiles)),
        embedding_model=str(
            ic.get(
                "embedding_model",
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            )
        ),
        pca_components=int(ic.get("pca_components", 16)),
        history_recent_window=int(ic.get("history_recent_window", 10)),
        conformal_alpha=float(ic.get("conformal_alpha", 0.20)),
        conformal_calibration_fraction=cal_frac,
        conformal_target_coverage_low=float(ic.get("conformal_target_coverage_low", 0.75)),
        conformal_target_coverage_high=float(ic.get("conformal_target_coverage_high", 0.85)),
        cold_start_history_posts=int(ic.get("cold_start_history_posts", 3)),
        lgbm_params=dict(ic.get("lgbm_params") or {}),
        output_json=Path(ic.get("output_json", "reports/intel_tuning.json")),
    )


def default_sentence_embedder(model_name: str) -> TextEmbedder:
    """Instantiate the real multilingual sentence-transformers model lazily."""
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "sentence-transformers is not installed. Install with: "
            "python -m pip install sentence-transformers"
        ) from exc

    model = SentenceTransformer(model_name)

    class _STWrapper:
        def encode(self, texts: list[str]) -> np.ndarray:
            arr = model.encode(texts, show_progress_bar=False, convert_to_numpy=True)
            return np.asarray(arr, dtype=float)

    return _STWrapper()


def default_lgbm_quantile_factory(
    quantile: float,
    seed: int,
    lgbm_params: dict[str, Any] | None = None,
) -> RegressorProtocol:
    """Instantiate a LightGBM quantile regressor lazily."""
    try:
        from lightgbm import LGBMRegressor  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "lightgbm is not installed. Install with: python -m pip install lightgbm"
        ) from exc

    params = dict(lgbm_params or {})
    params.update(
        {
            "objective": "quantile",
            "alpha": float(quantile),
            "random_state": int(seed),
            "deterministic": True,
        }
    )
    return LGBMRegressor(**params)


def _linear_slope(values: np.ndarray) -> float:
    n = values.size
    if n < 2 or not np.all(np.isfinite(values)):
        return float("nan")
    x = np.arange(n, dtype=float)
    x_mean = float(x.mean())
    y_mean = float(values.mean())
    denom = float(np.sum((x - x_mean) ** 2))
    if denom == 0.0:
        return 0.0
    return float(np.sum((x - x_mean) * (values - y_mean)) / denom)


def _extract_row_history_features(
    creator: str,
    prediction_date: Any,
    posts_df: pd.DataFrame,
    *,
    min_lag_days: int = 7,
    recent_window: int = 10,
    max_history_posts: int | None = None,
) -> dict[str, float]:
    """Compute historical features strictly from src.split.history()."""
    hist = history(creator, prediction_date, posts_df=posts_df, min_lag_days=min_lag_days)
    if max_history_posts is not None and len(hist) > max_history_posts:
        hist = hist.tail(max_history_posts).reset_index(drop=True)

    pred_ts = pd.to_datetime(prediction_date, errors="coerce", utc=True)
    day_of_week = float(pred_ts.day_of_week) if pd.notna(pred_ts) else float("nan")
    is_weekend = float(1.0 if pd.notna(pred_ts) and pred_ts.day_of_week >= 5 else 0.0) if pd.notna(pred_ts) else float("nan")

    feats: dict[str, float] = {
        "day_of_week": day_of_week,
        "is_weekend": is_weekend,
        "hist_post_count": float(len(hist)),
        "hist_z_last": float("nan"),
        "hist_z_mean_recent3": float("nan"),
        "hist_z_trend_slope": float("nan"),
        "hist_z_std": float("nan"),
        "hist_z_iqr": float("nan"),
        "days_since_last_post": float("nan"),
        "gap_mean_days": float("nan"),
        "gap_median_days": float("nan"),
        "gap_std_days": float("nan"),
        "posts_per_30d": float("nan"),
        "hist_mean_title_len": float("nan"),
        "hist_short_share": float("nan"),
    }

    if hist.empty:
        return feats

    # Recent z trend & spread computed purely from eligible prior posts in hist.
    if "views" in hist.columns:
        v = pd.to_numeric(hist["views"], errors="coerce").dropna().to_numpy(dtype=float)
        v = v[v >= 0]
        if v.size > 0:
            recent_v = v[-recent_window:]
            hist_usual = float(np.median(recent_v))
            z_seq = np.log((recent_v + 1.0) / (hist_usual + 1.0))
            feats["hist_z_last"] = float(z_seq[-1])
            feats["hist_z_mean_recent3"] = float(np.mean(z_seq[-3:]))
            feats["hist_z_trend_slope"] = _linear_slope(z_seq)
            if z_seq.size >= 2:
                feats["hist_z_std"] = float(np.std(z_seq, ddof=1))
                q75, q25 = np.quantile(z_seq, [0.75, 0.25])
                feats["hist_z_iqr"] = float(q75 - q25)
            else:
                feats["hist_z_std"] = 0.0
                feats["hist_z_iqr"] = 0.0

    # Posting gaps and frequency.
    pub_ts = pd.to_datetime(hist["publish_date"], errors="coerce", utc=True).dropna().sort_values()
    if not pub_ts.empty:
        if pd.notna(pred_ts):
            feats["days_since_last_post"] = float((pred_ts - pub_ts.iloc[-1]).total_seconds() / 86400.0)
        if len(pub_ts) >= 2:
            gaps = pub_ts.diff().dropna().dt.total_seconds().to_numpy(dtype=float) / 86400.0
            feats["gap_mean_days"] = float(np.mean(gaps))
            feats["gap_median_days"] = float(np.median(gaps))
            feats["gap_std_days"] = float(np.std(gaps, ddof=1)) if gaps.size >= 2 else 0.0
            span_days = float((pub_ts.iloc[-1] - pub_ts.iloc[0]).total_seconds() / 86400.0)
            if span_days > 0:
                feats["posts_per_30d"] = float(len(pub_ts) / span_days * 30.0)

    # Past-only metadata summaries (safe even in planner_no_title mode).
    if "title" in hist.columns:
        lens = hist["title"].fillna("").astype(str).str.len()
        feats["hist_mean_title_len"] = float(lens.mean())
    if "is_short_estimated" in hist.columns:
        shorts = hist["is_short_estimated"].dropna()
        if not shorts.empty:
            feats["hist_short_share"] = float(shorts.astype(bool).mean())

    return feats


def build_feature_table(
    target_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    *,
    mode: str = "with_title",
    min_lag_days: int = 7,
    recent_window: int = 10,
    max_history_posts: int | None = None,
) -> pd.DataFrame:
    """Build leak-free tabular features for target_df using history() on posts_df."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")

    records: list[dict[str, float]] = []
    for row in target_df.itertuples(index=False):
        feats = _extract_row_history_features(
            getattr(row, "channel_id"),
            getattr(row, "publish_date"),
            posts_df,
            min_lag_days=min_lag_days,
            recent_window=recent_window,
            max_history_posts=max_history_posts,
        )
        if mode == "with_title":
            raw_title = getattr(row, "title", "") if "title" in target_df.columns else ""
            title_str = "" if pd.isna(raw_title) else str(raw_title)
            feats["title_length"] = float(len(title_str))
        records.append(feats)

    feat_df = pd.DataFrame(records, index=target_df.index)
    validate_feature_columns(feat_df.columns)
    return feat_df


class TitlePCAEmbedder:
    """Multilingual sentence embedder + PCA fitted strictly on training titles."""

    def __init__(
        self,
        embedder: TextEmbedder,
        *,
        n_components: int = 16,
        random_seed: int = 42,
    ) -> None:
        self._embedder = embedder
        self.n_components = int(n_components)
        self.random_seed = int(random_seed)
        self._pca: PCA | None = None
        self.fitted_components_: int = 0

    def _encode_titles(self, titles: pd.Series) -> np.ndarray:
        clean = ["" if pd.isna(t) else str(t) for t in titles]
        emb = np.asarray(self._embedder.encode(clean), dtype=float)
        if emb.ndim != 2 or emb.shape[0] != len(clean):
            raise ValueError(f"Embedder returned unexpected shape {emb.shape} for {len(clean)} texts.")
        return emb

    def fit_transform(self, train_titles: pd.Series, index: pd.Index) -> pd.DataFrame:
        emb = self._encode_titles(train_titles)
        k = min(self.n_components, emb.shape[0], emb.shape[1])
        if k < 1:
            raise ValueError("Cannot fit PCA with fewer than 1 component/sample.")
        self._pca = PCA(n_components=k, random_state=self.random_seed)
        reduced = self._pca.fit_transform(emb)
        self.fitted_components_ = k
        cols = [f"title_pca_{i}" for i in range(k)]
        return pd.DataFrame(reduced, index=index, columns=cols)

    def transform(self, titles: pd.Series, index: pd.Index) -> pd.DataFrame:
        if self._pca is None:
            raise RuntimeError("TitlePCAEmbedder must be fitted on training data before transform().")
        emb = self._encode_titles(titles)
        reduced = self._pca.transform(emb)
        cols = [f"title_pca_{i}" for i in range(self.fitted_components_)]
        return pd.DataFrame(reduced, index=index, columns=cols)


def enforce_monotonic_quantiles(preds: np.ndarray) -> np.ndarray:
    """Sort predicted quantile columns row-wise so q10 <= q25 <= q50 <= q75 <= q90."""
    arr = np.asarray(preds, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D quantile prediction array, got shape {arr.shape}")
    return np.sort(arr, axis=1)


def split_tuning_chronological(
    tuning_df: pd.DataFrame,
    *,
    calibration_fraction: float = 0.50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split tuning chronologically into (calibration_df, eval_df) with zero date overlap."""
    if tuning_df.empty:
        raise ValueError("tuning_df is empty.")
    pub_dates = pd.to_datetime(tuning_df["publish_date"], errors="coerce", utc=True).dt.date
    unique_dates = sorted(d for d in pub_dates.dropna().unique())
    if len(unique_dates) >= 2:
        cut_idx = max(1, min(len(unique_dates) - 1, int(round(len(unique_dates) * calibration_fraction))))
        cal_cutoff = unique_dates[cut_idx - 1]
        cal_mask = pub_dates <= cal_cutoff
        eval_mask = pub_dates > cal_cutoff
    else:
        # Fallback if all tuning rows share a single calendar date
        n_cal = max(1, min(len(tuning_df) - 1, int(round(len(tuning_df) * calibration_fraction))))
        order = tuning_df.index.tolist()
        cal_mask = tuning_df.index.isin(order[:n_cal])
        eval_mask = ~cal_mask

    cal_df = tuning_df.loc[cal_mask].copy()
    eval_df = tuning_df.loc[eval_mask].copy()
    if cal_df.empty or eval_df.empty:
        raise ValueError("Unable to split tuning into non-empty calibration and evaluation subsets.")
    return cal_df, eval_df


@dataclass(frozen=True)
class ConformalCalibrator:
    """Split Conformalized Quantile Regression (CQR) adjustment for [q_low, q_high]."""

    q_hat: float
    alpha: float
    n_cal: int

    @classmethod
    def fit(
        cls,
        y_cal: np.ndarray,
        q_low_cal: np.ndarray,
        q_high_cal: np.ndarray,
        *,
        alpha: float = 0.20,
    ) -> "ConformalCalibrator":
        yt = np.asarray(y_cal, dtype=float)
        lo = np.asarray(q_low_cal, dtype=float)
        hi = np.asarray(q_high_cal, dtype=float)
        if not (yt.shape == lo.shape == hi.shape) or yt.size == 0:
            raise ValueError("y_cal, q_low_cal, and q_high_cal must be non-empty arrays with equal shape.")
        scores = np.maximum(lo - yt, yt - hi)
        n = scores.size
        level = min(1.0, math.ceil((n + 1) * (1.0 - alpha)) / n)
        try:
            q_hat = float(np.quantile(scores, level, method="higher"))
        except TypeError:
            q_hat = float(np.quantile(scores, level))
        return cls(q_hat=q_hat, alpha=float(alpha), n_cal=int(n))

    def apply(
        self,
        q_low: np.ndarray,
        q_high: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        lo = np.asarray(q_low, dtype=float) - self.q_hat
        hi = np.asarray(q_high, dtype=float) + self.q_hat
        # Ensure ordering even if negative q_hat overly tightens a narrow predicted band
        swap_mask = lo > hi
        if np.any(swap_mask):
            mid = 0.5 * (lo + hi)
            lo = np.where(swap_mask, mid, lo)
            hi = np.where(swap_mask, mid, hi)
        return lo, hi


class QuantileIntelModel:
    """Bundle of quantile regressors (0.1, 0.25, 0.5, 0.75, 0.9) + optional title PCA."""

    def __init__(
        self,
        config: IntelConfig,
        *,
        mode: str = "with_title",
        embedder: TextEmbedder | None = None,
        regressor_factory: Callable[[float, int, dict[str, Any]], RegressorProtocol] | None = None,
    ) -> None:
        if mode not in VALID_MODES:
            raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
        self.config = config
        self.mode = mode
        self._embedder = embedder
        self._regressor_factory = regressor_factory or default_lgbm_quantile_factory
        self._title_pca: TitlePCAEmbedder | None = None
        self.models: dict[float, RegressorProtocol] = {}
        self.feature_columns_: list[str] = []
        self.calibrator: ConformalCalibrator | None = None

    def _assemble_features(
        self,
        target_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        *,
        fit_pca: bool,
        min_lag_days: int = 7,
        max_history_posts: int | None = None,
    ) -> pd.DataFrame:
        X = build_feature_table(
            target_df,
            posts_df,
            mode=self.mode,
            min_lag_days=min_lag_days,
            recent_window=self.config.history_recent_window,
            max_history_posts=max_history_posts,
        )
        if self.mode == "with_title":
            titles = (
                target_df["title"]
                if "title" in target_df.columns
                else pd.Series([""] * len(target_df), index=target_df.index)
            )
            if fit_pca:
                embedder = self._embedder or default_sentence_embedder(self.config.embedding_model)
                self._title_pca = TitlePCAEmbedder(
                    embedder,
                    n_components=self.config.pca_components,
                    random_seed=self.config.random_seed,
                )
                pca_df = self._title_pca.fit_transform(titles, target_df.index)
            else:
                if self._title_pca is None:
                    raise RuntimeError("Title PCA is not fitted.")
                pca_df = self._title_pca.transform(titles, target_df.index)
            X = pd.concat([X, pca_df], axis=1)

        validate_feature_columns(X.columns)
        return X

    def fit(
        self,
        train_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        *,
        min_lag_days: int = 7,
    ) -> "QuantileIntelModel":
        X_train = self._assemble_features(
            train_df,
            posts_df,
            fit_pca=True,
            min_lag_days=min_lag_days,
        )
        y_train = train_df["z"].to_numpy(dtype=float)
        if not np.all(np.isfinite(y_train)):
            raise ValueError("train_df['z'] must contain only finite values.")

        self.feature_columns_ = list(X_train.columns)
        self.models = {}
        for q in self.config.quantiles:
            reg = self._regressor_factory(q, self.config.random_seed, self.config.lgbm_params)
            reg.fit(X_train, y_train)
            self.models[q] = reg
        return self

    def predict_quantiles(
        self,
        target_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        *,
        min_lag_days: int = 7,
        max_history_posts: int | None = None,
        apply_calibration: bool = False,
    ) -> pd.DataFrame:
        if not self.models:
            raise RuntimeError("Model must be fitted before calling predict_quantiles().")
        X = self._assemble_features(
            target_df,
            posts_df,
            fit_pca=False,
            min_lag_days=min_lag_days,
            max_history_posts=max_history_posts,
        )[self.feature_columns_]

        raw_preds = np.column_stack([np.asarray(self.models[q].predict(X), dtype=float) for q in self.config.quantiles])
        mono = enforce_monotonic_quantiles(raw_preds)
        col_names = [f"q{int(round(q * 100)):02d}" for q in self.config.quantiles]
        out = pd.DataFrame(mono, index=target_df.index, columns=col_names)

        if apply_calibration and self.calibrator is not None and "q10" in out.columns and "q90" in out.columns:
            cal_lo, cal_hi = self.calibrator.apply(out["q10"].to_numpy(), out["q90"].to_numpy())
            out["q10_raw"] = out["q10"]
            out["q90_raw"] = out["q90"]
            out["q10"] = cal_lo
            out["q90"] = cal_hi
        return out

    def calibrate(
        self,
        cal_df: pd.DataFrame,
        posts_df: pd.DataFrame,
        *,
        min_lag_days: int = 7,
    ) -> ConformalCalibrator:
        preds = self.predict_quantiles(cal_df, posts_df, min_lag_days=min_lag_days, apply_calibration=False)
        self.calibrator = ConformalCalibrator.fit(
            cal_df["z"].to_numpy(dtype=float),
            preds["q10"].to_numpy(dtype=float),
            preds["q90"].to_numpy(dtype=float),
            alpha=self.config.conformal_alpha,
        )
        return self.calibrator


def error_analysis_by_group(
    eval_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    group_col: str,
) -> dict[str, dict[str, Any]]:
    """Compute MAE, 80% coverage, width, and mean bias grouped by price_band or format."""
    if group_col not in eval_df.columns:
        return {}

    aligned = pd.DataFrame(
        {
            "group": eval_df[group_col],
            "channel_id": eval_df["channel_id"].astype(str),
            "y_true": eval_df["z"].to_numpy(dtype=float),
            "y_pred": preds_df["q50"].to_numpy(dtype=float),
            "q10": preds_df["q10"].to_numpy(dtype=float),
            "q90": preds_df["q90"].to_numpy(dtype=float),
        },
        index=eval_df.index,
    )
    if group_col == "is_short_estimated":
        def _fmt_label(val: Any) -> str:
            if pd.isna(val):
                return "unknown"
            return "short" if bool(val) else "long"

        aligned["group"] = aligned["group"].map(_fmt_label)
    else:
        aligned["group"] = aligned["group"].fillna("MISSING").astype(str)

    out: dict[str, dict[str, Any]] = {}
    for label, g in aligned.groupby("group", sort=True):
        m = compute_metrics(
            g["y_true"],
            g["y_pred"],
            g["q10"],
            g["q90"],
            creators=g["channel_id"],
        )
        m["mean_bias"] = float(np.mean(g["y_pred"] - g["y_true"]))
        out[str(label)] = m
    return out


def evaluate_unseen_creators_modes(
    model: QuantileIntelModel,
    unseen_eval_df: pd.DataFrame,
    posts_df: pd.DataFrame,
    *,
    min_lag_days: int = 7,
    cold_start_posts: int = 3,
) -> dict[str, Any]:
    """Compare unseen-creator accuracy using full history vs latest-3-post history.

    Caller must pass an explicitly authorized evaluation slice (never triggered
    automatically during tuning).
    """
    scorable = unseen_eval_df[
        unseen_eval_df["scorable"].astype(bool) & np.isfinite(unseen_eval_df["z"].to_numpy(dtype=float))
    ].copy()
    if scorable.empty:
        return {"n_rows": 0, "full_history": None, "latest_3_posts": None}

    y_true = scorable["z"].to_numpy(dtype=float)
    creators = scorable["channel_id"].astype(str).to_numpy()

    preds_full = model.predict_quantiles(scorable, posts_df, min_lag_days=min_lag_days, apply_calibration=True)
    preds_3 = model.predict_quantiles(
        scorable,
        posts_df,
        min_lag_days=min_lag_days,
        max_history_posts=cold_start_posts,
        apply_calibration=True,
    )

    return {
        "n_rows": int(len(scorable)),
        "n_creators": int(len(np.unique(creators))),
        "cold_start_posts": int(cold_start_posts),
        "full_history": compute_metrics(y_true, preds_full["q50"], preds_full["q10"], preds_full["q90"], creators=creators),
        "latest_3_posts": compute_metrics(y_true, preds_3["q50"], preds_3["q10"], preds_3["q90"], creators=creators),
        "bootstrap_full_vs_3_mae": bootstrap_creator_improvement(
            creators,
            np.abs(y_true - preds_3["q50"].to_numpy(dtype=float)),
            np.abs(y_true - preds_full["q50"].to_numpy(dtype=float)),
            n_bootstrap=1000,
            seed=model.config.random_seed,
            ci_level=0.95,
            higher_is_better=False,
        ),
    }


def train_and_evaluate_intel(
    scored_df: pd.DataFrame,
    intel_config: IntelConfig,
    *,
    mode: str = "with_title",
    min_lag_days: int = 7,
    bootstrap_iterations: int = 1000,
    bootstrap_ci_level: float = 0.95,
    embedder: TextEmbedder | None = None,
    regressor_factory: Callable[[float, int, dict[str, Any]], RegressorProtocol] | None = None,
) -> tuple[QuantileIntelModel, dict[str, Any]]:
    """Train on scorable `train`, calibrate on earlier `tuning`, evaluate on remaining `tuning`.

    Strictly excludes `final_test` and unseen creators (Rule 6).
    """
    train_df = scored_df[
        (scored_df["split"] == "train")
        & (scored_df["scorable"].astype(bool))
        & np.isfinite(scored_df["z"].to_numpy(dtype=float))
    ].copy()
    tuning_df = scored_df[
        (scored_df["split"] == "tuning")
        & (scored_df["scorable"].astype(bool))
        & np.isfinite(scored_df["z"].to_numpy(dtype=float))
    ].copy()

    if "is_unseen_creator" in train_df.columns and train_df["is_unseen_creator"].astype(bool).any():
        raise AssertionError("Unseen creators leaked into training split.")
    if "is_unseen_creator" in tuning_df.columns and tuning_df["is_unseen_creator"].astype(bool).any():
        raise AssertionError("Unseen creators leaked into tuning split.")
    if train_df.empty or tuning_df.empty:
        raise ValueError("Need non-empty scorable train and tuning splits to train/evaluate intel model.")

    cal_df, eval_df = split_tuning_chronological(
        tuning_df,
        calibration_fraction=intel_config.conformal_calibration_fraction,
    )

    model = QuantileIntelModel(
        intel_config,
        mode=mode,
        embedder=embedder,
        regressor_factory=regressor_factory,
    )
    model.fit(train_df, scored_df, min_lag_days=min_lag_days)
    calibrator = model.calibrate(cal_df, scored_df, min_lag_days=min_lag_days)

    raw_preds = model.predict_quantiles(eval_df, scored_df, min_lag_days=min_lag_days, apply_calibration=False)
    cal_preds = model.predict_quantiles(eval_df, scored_df, min_lag_days=min_lag_days, apply_calibration=True)

    y_eval = eval_df["z"].to_numpy(dtype=float)
    creators_eval = eval_df["channel_id"].astype(str).to_numpy()
    raw_metrics = compute_metrics(y_eval, raw_preds["q50"], raw_preds["q10"], raw_preds["q90"], creators=creators_eval)
    cal_metrics = compute_metrics(y_eval, cal_preds["q50"], cal_preds["q10"], cal_preds["q90"], creators=creators_eval)

    # Compare calibrated model MAE vs usual baseline (z_pred = 0) on tuning_eval.
    mae_vs_usual = bootstrap_creator_improvement(
        creators_eval,
        np.abs(y_eval - 0.0),
        np.abs(y_eval - cal_preds["q50"].to_numpy(dtype=float)),
        n_bootstrap=bootstrap_iterations,
        seed=intel_config.random_seed,
        ci_level=bootstrap_ci_level,
        higher_is_better=False,
    )

    in_band = (
        intel_config.conformal_target_coverage_low
        <= cal_metrics["coverage_80"]
        <= intel_config.conformal_target_coverage_high
    )

    report: dict[str, Any] = {
        "mode": mode,
        "evaluation_split": "tuning_eval",
        "quantiles": list(intel_config.quantiles),
        "feature_columns": model.feature_columns_,
        "train_n_rows": int(len(train_df)),
        "tuning_cal_n_rows": int(len(cal_df)),
        "tuning_eval_n_rows": int(len(eval_df)),
        "conformal": {
            "alpha": calibrator.alpha,
            "q_hat": calibrator.q_hat,
            "n_cal": calibrator.n_cal,
            "target_coverage_band": [
                intel_config.conformal_target_coverage_low,
                intel_config.conformal_target_coverage_high,
            ],
            "in_target_coverage_band": bool(in_band),
        },
        "raw_tuning_eval_metrics": raw_metrics,
        "calibrated_tuning_eval_metrics": cal_metrics,
        "bootstrap_mae_improvement_vs_usual": mae_vs_usual,
        "error_analysis": {
            "by_price_band": error_analysis_by_group(eval_df, cal_preds, "price_band"),
            "by_format": error_analysis_by_group(eval_df, cal_preds, "is_short_estimated"),
        },
    }
    return model, report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Train LightGBM quantile models (with_title and planner_no_title) and evaluate on tuning only."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--input", default=None, help="Override collected videos CSV path")
    parser.add_argument("--output", default=None, help="Override output JSON path")
    args = parser.parse_args(argv)

    split_cfg = load_split_config(args.config)
    base_cfg = load_baselines_config(args.config)
    intel_cfg = load_intel_config(args.config)

    input_path = Path(args.input) if args.input else split_cfg.input_csv
    if not input_path.exists():
        print(f"Input dataset not found: {input_path}. Run data collection first.")
        return 1

    df = pd.read_csv(input_path)
    scored_df, split_meta = prepare_scored_dataset(df, split_cfg)

    results: dict[str, Any] = {
        "split_dates": split_meta["dates"],
        "random_seed": intel_cfg.random_seed,
        "modes": {},
    }
    for mode in VALID_MODES:
        _, mode_report = train_and_evaluate_intel(
            scored_df,
            intel_cfg,
            mode=mode,
            min_lag_days=split_cfg.history_min_lag_days,
            bootstrap_iterations=base_cfg.bootstrap_iterations,
            bootstrap_ci_level=base_cfg.bootstrap_ci_level,
        )
        results["modes"][mode] = mode_report

    out_path = Path(args.output) if args.output else intel_cfg.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved intel tuning report to {out_path}")
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
