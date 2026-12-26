"""Baselines and tuning-only evaluation metrics for BackProof.

Target:
    z = log((views + 1) / (usual + 1))

Baselines:
    (a) Usual result: predicts z = 0.0 for every post.
    (b) Range: 10th to 90th percentile of training z (constant 80% interval).

Metrics (evaluated on `tuning` split ONLY — never `final_test`):
    - Mean Absolute Error (MAE)
    - 80% range coverage: fraction with lower <= z <= upper
    - 80% range width: mean(upper - lower)

Uncertainty for model comparison:
    - 95% creator-level cluster bootstrap interval for improvement,
      resampling creators with replacement 1000 times (configurable in config.yaml).
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.split import (
    SplitConfig,
    assign_splits,
    build_scoring_table,
    load_split_config,
)


@dataclass(frozen=True)
class BaselinesConfig:
    random_seed: int
    lower_quantile: float
    upper_quantile: float
    bootstrap_iterations: int
    bootstrap_ci_level: float
    output_json: Path


@dataclass(frozen=True)
class UsualBaseline:
    """(a) Predicts z = 0.0 (views equal to usual_views)."""

    prediction: float = 0.0

    def predict(self, n: int) -> np.ndarray:
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        return np.full(n, self.prediction, dtype=float)


@dataclass(frozen=True)
class QuantileRangeBaseline:
    """(b) Predicts [q_low, q_high] interval from training z quantiles."""

    q_low: float
    q_high: float
    lower_quantile: float
    upper_quantile: float

    @classmethod
    def fit(
        cls,
        train_z: np.ndarray | pd.Series,
        *,
        lower_quantile: float = 0.10,
        upper_quantile: float = 0.90,
    ) -> "QuantileRangeBaseline":
        if not (0.0 <= lower_quantile < upper_quantile <= 1.0):
            raise ValueError(
                f"Quantiles must satisfy 0 <= lower < upper <= 1, got ({lower_quantile}, {upper_quantile})"
            )
        arr = np.asarray(train_z, dtype=float)
        arr = arr[np.isfinite(arr)]
        if arr.size == 0:
            raise ValueError("Cannot fit QuantileRangeBaseline: no finite training z values.")
        return cls(
            q_low=float(np.quantile(arr, lower_quantile)),
            q_high=float(np.quantile(arr, upper_quantile)),
            lower_quantile=float(lower_quantile),
            upper_quantile=float(upper_quantile),
        )

    def predict_interval(self, n: int) -> tuple[np.ndarray, np.ndarray]:
        if n < 0:
            raise ValueError(f"n must be non-negative, got {n}")
        return (
            np.full(n, self.q_low, dtype=float),
            np.full(n, self.q_high, dtype=float),
        )

    def predict_views_range(self, usual_views: np.ndarray | pd.Series) -> tuple[np.ndarray, np.ndarray]:
        usual = np.asarray(usual_views, dtype=float)
        low_z, high_z = self.predict_interval(len(usual))
        return inverse_target_z(low_z, usual), inverse_target_z(high_z, usual)


def load_baselines_config(config_path: str | Path = "config.yaml") -> BaselinesConfig:
    """Load baseline, bootstrap, and random_seed settings from config.yaml."""
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "random_seed" not in raw or raw["random_seed"] is None:
        raise ValueError("config.yaml must define random_seed (Rule 3).")

    cfg = raw.get("baselines") or {}
    lower_q = float(cfg.get("lower_quantile", 0.10))
    upper_q = float(cfg.get("upper_quantile", 0.90))
    if not (0.0 <= lower_q < upper_q <= 1.0):
        raise ValueError(f"Invalid quantiles in config.yaml: ({lower_q}, {upper_q})")

    n_boot = int(cfg.get("bootstrap_iterations", 1000))
    if n_boot <= 0:
        raise ValueError(f"bootstrap_iterations must be positive, got {n_boot}")

    ci_level = float(cfg.get("bootstrap_ci_level", 0.95))
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"bootstrap_ci_level must be in (0, 1), got {ci_level}")

    return BaselinesConfig(
        random_seed=int(raw["random_seed"]),
        lower_quantile=lower_q,
        upper_quantile=upper_q,
        bootstrap_iterations=n_boot,
        bootstrap_ci_level=ci_level,
        output_json=Path(cfg.get("output_json", "reports/baselines_tuning.json")),
    )


def compute_target_z(
    views: np.ndarray | pd.Series,
    usual_views: np.ndarray | pd.Series,
) -> np.ndarray:
    """Compute z = log((views + 1) / (usual + 1)) with NaN preserved for missing inputs."""
    v = np.asarray(pd.to_numeric(pd.Series(views), errors="coerce"), dtype=float)
    u = np.asarray(pd.to_numeric(pd.Series(usual_views), errors="coerce"), dtype=float)
    if v.shape != u.shape:
        raise ValueError(f"views and usual_views must have the same shape, got {v.shape} vs {u.shape}")

    valid = np.isfinite(v) & np.isfinite(u)
    if np.any(v[valid] < 0) or np.any(u[valid] < 0):
        raise ValueError("views and usual_views must be non-negative to compute log((views+1)/(usual+1)).")

    z = np.full(v.shape, np.nan, dtype=float)
    z[valid] = np.log((v[valid] + 1.0) / (u[valid] + 1.0))
    return z


def inverse_target_z(
    z: np.ndarray | pd.Series,
    usual_views: np.ndarray | pd.Series,
) -> np.ndarray:
    """Convert log-ratio z back to views: (usual + 1) * exp(z) - 1."""
    z_arr = np.asarray(z, dtype=float)
    u_arr = np.asarray(usual_views, dtype=float)
    if z_arr.shape != u_arr.shape:
        raise ValueError(f"z and usual_views must have the same shape, got {z_arr.shape} vs {u_arr.shape}")
    return (u_arr + 1.0) * np.exp(z_arr) - 1.0


def prepare_scored_dataset(df: pd.DataFrame, split_config: SplitConfig) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply temporal/unseen splits and leak-free history()-based usual_views + target z."""
    split_df, split_meta = assign_splits(df, split_config)
    scored = build_scoring_table(
        split_df,
        min_lag_days=split_config.history_min_lag_days,
        window=split_config.usual_window_posts,
        target_col=split_config.target_column,
    )
    scored["z"] = compute_target_z(scored[split_config.target_column], scored["usual_views"])
    return scored, split_meta


def compute_metrics(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    lower: np.ndarray | pd.Series,
    upper: np.ndarray | pd.Series,
    *,
    creators: np.ndarray | pd.Series | None = None,
) -> dict[str, Any]:
    """Compute MAE, 80% interval coverage, and mean interval width."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)

    if not (yt.shape == yp.shape == lo.shape == hi.shape):
        raise ValueError("y_true, y_pred, lower, and upper must have identical shapes.")

    valid = np.isfinite(yt) & np.isfinite(yp) & np.isfinite(lo) & np.isfinite(hi)
    if not np.any(valid):
        raise ValueError("No valid finite rows available to compute metrics.")

    yt_v, yp_v, lo_v, hi_v = yt[valid], yp[valid], lo[valid], hi[valid]
    if np.any(lo_v > hi_v):
        raise ValueError("Interval lower bound exceeds upper bound.")

    mae = float(np.mean(np.abs(yt_v - yp_v)))
    coverage = float(np.mean((yt_v >= lo_v) & (yt_v <= hi_v)))
    width = float(np.mean(hi_v - lo_v))

    out: dict[str, Any] = {
        "n_rows": int(yt_v.size),
        "mae": mae,
        "coverage_80": coverage,
        "width_80": width,
    }
    if creators is not None:
        cr = np.asarray(creators)[valid]
        out["n_creators"] = int(len(np.unique(cr.astype(str))))
    return out


def bootstrap_creator_improvement(
    creators: np.ndarray | pd.Series,
    baseline_losses: np.ndarray | pd.Series,
    candidate_losses: np.ndarray | pd.Series,
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    ci_level: float = 0.95,
    higher_is_better: bool = False,
) -> dict[str, Any]:
    """95% creator-level cluster bootstrap CI for improvement over baseline.

    By default (`higher_is_better=False`, e.g. MAE or width), improvement is:
        baseline_metric - candidate_metric
    so positive values indicate the candidate improves on (reduces) the loss.
    Creators are resampled with replacement `n_bootstrap` times; all posts
    belonging to each sampled creator are included with that creator's draw count.
    """
    if n_bootstrap <= 0:
        raise ValueError(f"n_bootstrap must be positive, got {n_bootstrap}")
    if not (0.0 < ci_level < 1.0):
        raise ValueError(f"ci_level must be in (0, 1), got {ci_level}")

    cr = np.asarray(creators).astype(str)
    base = np.asarray(baseline_losses, dtype=float)
    cand = np.asarray(candidate_losses, dtype=float)
    if not (cr.shape == base.shape == cand.shape):
        raise ValueError("creators, baseline_losses, and candidate_losses must have identical shapes.")

    valid = np.isfinite(base) & np.isfinite(cand) & (cr != "") & (cr != "nan") & (cr != "None")
    if not np.any(valid):
        raise ValueError("No valid finite rows available for creator bootstrap.")

    cr_v, base_v, cand_v = cr[valid], base[valid], cand[valid]
    unique_creators, inverse_idx = np.unique(cr_v, return_inverse=True)
    n_creators = len(unique_creators)

    # Exact per-creator sums and counts for fast vectorized cluster resampling.
    counts = np.bincount(inverse_idx, minlength=n_creators).astype(float)
    base_sums = np.bincount(inverse_idx, weights=base_v, minlength=n_creators)
    cand_sums = np.bincount(inverse_idx, weights=cand_v, minlength=n_creators)

    point_base = float(base_sums.sum() / counts.sum())
    point_cand = float(cand_sums.sum() / counts.sum())
    point_imp = (point_cand - point_base) if higher_is_better else (point_base - point_cand)

    rng = np.random.default_rng(seed)
    boot_imps = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        sampled = rng.integers(0, n_creators, size=n_creators)
        weights = np.bincount(sampled, minlength=n_creators).astype(float)
        denom = float(np.dot(weights, counts))
        b_mean = float(np.dot(weights, base_sums) / denom)
        c_mean = float(np.dot(weights, cand_sums) / denom)
        boot_imps[b] = (c_mean - b_mean) if higher_is_better else (b_mean - c_mean)

    alpha = 1.0 - ci_level
    ci_low = float(np.quantile(boot_imps, alpha / 2.0))
    ci_high = float(np.quantile(boot_imps, 1.0 - alpha / 2.0))

    return {
        "point_estimate": point_imp,
        "baseline_mean": point_base,
        "candidate_mean": point_cand,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_level": float(ci_level),
        "n_bootstrap": int(n_bootstrap),
        "n_creators": int(n_creators),
        "n_rows": int(base_v.size),
        "seed": int(seed),
        "higher_is_better": bool(higher_is_better),
        "excludes_zero": bool(ci_low > 0.0 or ci_high < 0.0),
    }


def _assert_tuning_only(df: pd.DataFrame) -> None:
    if "split" not in df.columns:
        raise ValueError("Dataset must contain 'split' column to enforce tuning-only evaluation.")
    if (df["split"] == "final_test").any():
        raise AssertionError("Rule 6 violation: final_test rows must NEVER be passed into tuning evaluation.")
    if "is_unseen_creator" in df.columns and df["is_unseen_creator"].astype(bool).any():
        raise AssertionError("Unseen creators must be excluded from train and tuning evaluation.")


def evaluate_baselines_on_tuning(
    scored_df: pd.DataFrame,
    baselines_config: BaselinesConfig,
    *,
    candidate_predictions: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Fit baselines on scorable `train` rows and evaluate strictly on scorable `tuning` rows.

    Never reads or scores `final_test` rows (Rule 6).
    """
    required_cols = {"channel_id", "split", "scorable", "z"}
    missing = required_cols - set(scored_df.columns)
    if missing:
        raise ValueError(f"scored_df is missing required columns: {sorted(missing)}")

    # Strictly filter to train and tuning BEFORE any fitting or inspection.
    train_df = scored_df[
        (scored_df["split"] == "train")
        & (scored_df["scorable"].astype(bool))
        & (np.isfinite(scored_df["z"].to_numpy(dtype=float)))
    ].copy()
    tuning_df = scored_df[
        (scored_df["split"] == "tuning")
        & (scored_df["scorable"].astype(bool))
        & (np.isfinite(scored_df["z"].to_numpy(dtype=float)))
    ].copy()

    _assert_tuning_only(train_df)
    _assert_tuning_only(tuning_df)

    if train_df.empty:
        raise ValueError("No scorable training rows available to fit baselines.")
    if tuning_df.empty:
        raise ValueError("No scorable tuning rows available to evaluate baselines.")

    usual_model = UsualBaseline(prediction=0.0)
    range_model = QuantileRangeBaseline.fit(
        train_df["z"],
        lower_quantile=baselines_config.lower_quantile,
        upper_quantile=baselines_config.upper_quantile,
    )

    y_true = tuning_df["z"].to_numpy(dtype=float)
    y_pred = usual_model.predict(len(tuning_df))
    low, high = range_model.predict_interval(len(tuning_df))
    creators = tuning_df["channel_id"].astype(str).to_numpy()

    metrics = compute_metrics(y_true, y_pred, low, high, creators=creators)
    baseline_ae = np.abs(y_true - y_pred)

    result: dict[str, Any] = {
        "evaluation_split": "tuning",
        "target_formula": "log((views + 1) / (usual + 1))",
        "train_n_rows": int(len(train_df)),
        "train_n_creators": int(train_df["channel_id"].astype(str).nunique()),
        "usual_baseline": {
            "predicted_z": usual_model.prediction,
        },
        "quantile_range_baseline": {
            "lower_quantile": range_model.lower_quantile,
            "upper_quantile": range_model.upper_quantile,
            "q_low": range_model.q_low,
            "q_high": range_model.q_high,
            "constant_width": float(range_model.q_high - range_model.q_low),
        },
        "tuning_metrics": metrics,
        "bootstrap_self_check_mae_improvement": bootstrap_creator_improvement(
            creators,
            baseline_ae,
            baseline_ae,
            n_bootstrap=baselines_config.bootstrap_iterations,
            seed=baselines_config.random_seed,
            ci_level=baselines_config.bootstrap_ci_level,
            higher_is_better=False,
        ),
    }

    if candidate_predictions is not None:
        if len(candidate_predictions) != len(tuning_df):
            raise ValueError(
                f"candidate_predictions length ({len(candidate_predictions)}) must match "
                f"scorable tuning rows ({len(tuning_df)})."
            )
        cand_pred = candidate_predictions["z_pred"].to_numpy(dtype=float)
        cand_low = candidate_predictions["z_low"].to_numpy(dtype=float)
        cand_high = candidate_predictions["z_high"].to_numpy(dtype=float)
        cand_metrics = compute_metrics(y_true, cand_pred, cand_low, cand_high, creators=creators)
        cand_ae = np.abs(y_true - cand_pred)
        cand_width = cand_high - cand_low
        base_width = high - low

        result["candidate_metrics"] = cand_metrics
        result["bootstrap_mae_improvement"] = bootstrap_creator_improvement(
            creators,
            baseline_ae,
            cand_ae,
            n_bootstrap=baselines_config.bootstrap_iterations,
            seed=baselines_config.random_seed,
            ci_level=baselines_config.bootstrap_ci_level,
            higher_is_better=False,
        )
        result["bootstrap_width_improvement"] = bootstrap_creator_improvement(
            creators,
            base_width,
            cand_width,
            n_bootstrap=baselines_config.bootstrap_iterations,
            seed=baselines_config.random_seed,
            ci_level=baselines_config.bootstrap_ci_level,
            higher_is_better=False,
        )

    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fit usual and quantile baselines on train and evaluate on tuning only."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--input", default=None, help="Override collected videos CSV path")
    parser.add_argument("--output", default=None, help="Override output JSON path")
    args = parser.parse_args(argv)

    split_cfg = load_split_config(args.config)
    base_cfg = load_baselines_config(args.config)

    input_path = Path(args.input) if args.input else split_cfg.input_csv
    if not input_path.exists():
        print(f"Input dataset not found: {input_path}. Run data collection first.")
        return 1

    df = pd.read_csv(input_path)
    scored_df, split_meta = prepare_scored_dataset(df, split_cfg)
    report = evaluate_baselines_on_tuning(scored_df, base_cfg)
    report["split_dates"] = split_meta["dates"]
    report["random_seed"] = base_cfg.random_seed

    out_path = Path(args.output) if args.output else base_cfg.output_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved tuning baseline report to {out_path}")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
