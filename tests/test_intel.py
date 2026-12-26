"""Unit tests for src/intel.py (compatible with unittest and pytest).

Uses deterministic fake embeddings and sklearn QuantileRegressor (or linear stub)
so tests run offline without downloading Hugging Face models or touching final_test.
"""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import prepare_scored_dataset
from src.intel import (
    ConformalCalibrator,
    IntelConfig,
    QuantileIntelModel,
    TitlePCAEmbedder,
    build_feature_table,
    enforce_monotonic_quantiles,
    error_analysis_by_group,
    evaluate_unseen_creators_modes,
    split_tuning_chronological,
    train_and_evaluate_intel,
)
from src.split import SplitConfig


class _FakeEmbedder:
    """Deterministic bag-of-chars embedding (no network, no model download)."""

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), 8), dtype=float)
        for i, text in enumerate(texts):
            for ch in text.lower():
                vecs[i, ord(ch) % 8] += 1.0
            norm = float(np.linalg.norm(vecs[i]))
            if norm > 0:
                vecs[i] /= norm
        return vecs


class _StubQuantileRegressor:
    """Lightweight deterministic quantile estimator for unit tests."""

    def __init__(self, quantile: float) -> None:
        self.quantile = quantile
        self.q_val = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_StubQuantileRegressor":
        self.q_val = float(np.quantile(y, self.quantile))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.full(len(X), self.q_val, dtype=float)


def _stub_factory(q: float, seed: int, params: dict) -> _StubQuantileRegressor:
    return _StubQuantileRegressor(q)


def _make_split_cfg(tmp_path: Path) -> SplitConfig:
    return SplitConfig(
        random_seed=42,
        target_column="views",
        collection_date=date(2026, 12, 26),
        end_date_offset_days=30,
        tuning_weeks=8,
        final_test_weeks=8,
        unseen_creator_fraction=0.10,
        history_min_lag_days=7,
        usual_window_posts=10,
        input_csv=tmp_path / "videos.csv",
        metadata_path=tmp_path / "split_metadata.json",
        forbidden_features=("channel_subscriber_count", "subscriber_count", "subscribers", "subs"),
    )


def _make_intel_cfg(tmp_path: Path, **overrides) -> IntelConfig:
    defaults = dict(
        random_seed=42,
        quantiles=(0.10, 0.25, 0.50, 0.75, 0.90),
        embedding_model="fake-local",
        pca_components=4,
        history_recent_window=10,
        conformal_alpha=0.20,
        conformal_calibration_fraction=0.50,
        conformal_target_coverage_low=0.75,
        conformal_target_coverage_high=0.85,
        cold_start_history_posts=3,
        lgbm_params={},
        output_json=tmp_path / "intel_tuning.json",
    )
    defaults.update(overrides)
    return IntelConfig(**defaults)


def _build_synthetic_panel() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    start = date(2026, 2, 10)
    bands = ["Low", "Mid", "High"]
    rows = []
    for c_idx in range(10):
        cid = f"UC{c_idx:02d}"
        band = bands[c_idx % len(bands)]
        base = 500 * (c_idx + 1)
        for p_idx in range(28):
            pub = start + timedelta(days=p_idx * 10)
            noise = float(rng.normal(0.0, 0.35))
            views = max(0, int(round((base + 1) * math.exp(noise) - 1)))
            is_short = True if p_idx % 3 == 0 else (False if p_idx % 3 == 1 else None)
            rows.append(
                {
                    "video_id": f"{cid}_v{p_idx:02d}",
                    "channel_id": cid,
                    "title": f"Tutorial episode {p_idx} topic {c_idx % 4}",
                    "publish_date": pub.isoformat(),
                    "views": views,
                    "is_short_estimated": is_short,
                    "price_band": band,
                    "channel_subscriber_count": 99999,
                    "collection_date": "2026-12-26",
                }
            )
    return pd.DataFrame(rows)


class TestIntelFeatures(unittest.TestCase):
    def test_features_use_history_only_and_exclude_subscribers(self) -> None:
        df_a = _build_synthetic_panel()
        df_b = df_a.copy()
        target = df_a[df_a["video_id"] == "UC00_v15"].copy()
        # Mutate views/titles of target and future posts (<7d before target or after)
        target_pub = pd.to_datetime(target["publish_date"].iloc[0]).date()
        bad_mask = (df_b["channel_id"] == "UC00") & (
            pd.to_datetime(df_b["publish_date"]).dt.date > target_pub - timedelta(days=7)
        )
        df_b.loc[bad_mask, "views"] = 999_999_999
        df_b.loc[bad_mask, "title"] = "FUTURE MUTATED TITLE"

        fa = build_feature_table(target, df_a, mode="planner_no_title")
        fb = build_feature_table(target, df_b, mode="planner_no_title")
        pd.testing.assert_frame_equal(fa, fb)
        self.assertNotIn("channel_subscriber_count", fa.columns)
        self.assertNotIn("title_length", fa.columns)

    def test_planner_no_title_invariant_to_future_title(self) -> None:
        df = _build_synthetic_panel()
        target_a = df[df["video_id"] == "UC01_v20"].copy()
        target_b = target_a.copy()
        target_b["title"] = "Completely different much longer future title!!!"

        fa = build_feature_table(target_a, df, mode="planner_no_title")
        fb = build_feature_table(target_b, df, mode="planner_no_title")
        pd.testing.assert_frame_equal(fa, fb)

        wa = build_feature_table(target_a, df, mode="with_title")
        wb = build_feature_table(target_b, df, mode="with_title")
        self.assertNotEqual(wa["title_length"].iloc[0], wb["title_length"].iloc[0])

    def test_cold_start_3_posts_ignores_older_posts(self) -> None:
        df_a = _build_synthetic_panel()
        df_b = df_a.copy()
        target = df_a[df_a["video_id"] == "UC02_v20"].copy()
        target_pub = pd.to_datetime(target["publish_date"].iloc[0]).date()

        # Find UC02 posts eligible (>=7d before target), mutate all except the latest 3
        uc2 = df_b[
            (df_b["channel_id"] == "UC02")
            & (pd.to_datetime(df_b["publish_date"]).dt.date <= target_pub - timedelta(days=7))
        ].sort_values("publish_date")
        older_idx = uc2.index[:-3]
        df_b.loc[older_idx, "views"] = 123_456_789

        f_a = build_feature_table(target, df_a, mode="planner_no_title", max_history_posts=3)
        f_b = build_feature_table(target, df_b, mode="planner_no_title", max_history_posts=3)
        self.assertEqual(int(f_a["hist_post_count"].iloc[0]), 3)
        pd.testing.assert_frame_equal(f_a, f_b)

    def test_pca_fitted_on_train_only(self) -> None:
        emb = TitlePCAEmbedder(_FakeEmbedder(), n_components=4, random_seed=42)
        train_titles = pd.Series([f"Train title {i}" for i in range(10)])
        test_titles = pd.Series(["Brand new unseen title"])
        train_pca = emb.fit_transform(train_titles, train_titles.index)
        comp_snapshot = emb._pca.components_.copy()
        test_pca = emb.transform(test_titles, test_titles.index)

        self.assertEqual(train_pca.shape, (10, 4))
        self.assertEqual(test_pca.shape, (1, 4))
        np.testing.assert_array_equal(emb._pca.components_, comp_snapshot)


class TestConformalAndPipeline(unittest.TestCase):
    def test_monotonic_quantiles(self) -> None:
        raw = np.array([[0.2, -0.1, 0.0, 0.5, 0.3]])
        mono = enforce_monotonic_quantiles(raw)
        np.testing.assert_array_equal(mono, np.array([[-0.1, 0.0, 0.2, 0.3, 0.5]]))

    def test_conformal_calibration_widens_undercovering_band(self) -> None:
        rng = np.random.default_rng(42)
        y_cal = rng.normal(0.0, 1.0, size=200)
        # Deliberately too-narrow interval [-0.1, 0.1]
        cal = ConformalCalibrator.fit(y_cal, np.full(200, -0.1), np.full(200, 0.1), alpha=0.20)
        self.assertGreater(cal.q_hat, 0.0)
        y_eval = rng.normal(0.0, 1.0, size=200)
        lo, hi = cal.apply(np.full(200, -0.1), np.full(200, 0.1))
        cov = float(np.mean((y_eval >= lo) & (y_eval <= hi)))
        self.assertGreaterEqual(cov, 0.72)
        self.assertLessEqual(cov, 0.88)

    def test_split_tuning_chronological_no_overlap(self) -> None:
        dates = [date(2026, 8, 10) + timedelta(days=i * 3) for i in range(12)]
        df = pd.DataFrame({"publish_date": [d.isoformat() for d in dates], "z": np.zeros(12)})
        cal_df, eval_df = split_tuning_chronological(df, calibration_fraction=0.5)
        self.assertLess(
            pd.to_datetime(cal_df["publish_date"]).max(),
            pd.to_datetime(eval_df["publish_date"]).min(),
        )

    def test_end_to_end_both_modes_and_error_analysis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            split_cfg = _make_split_cfg(tmp_path)
            intel_cfg = _make_intel_cfg(tmp_path)
            scored, _ = prepare_scored_dataset(_build_synthetic_panel(), split_cfg)

            for mode in ("with_title", "planner_no_title"):
                model, report = train_and_evaluate_intel(
                    scored,
                    intel_cfg,
                    mode=mode,
                    embedder=_FakeEmbedder(),
                    regressor_factory=_stub_factory,
                )
                self.assertEqual(report["mode"], mode)
                self.assertEqual(report["evaluation_split"], "tuning_eval")
                self.assertEqual(len(report["quantiles"]), 5)
                if mode == "planner_no_title":
                    self.assertFalse(any(c.startswith("title_pca_") for c in report["feature_columns"]))
                    self.assertNotIn("title_length", report["feature_columns"])
                else:
                    self.assertTrue(any(c.startswith("title_pca_") for c in report["feature_columns"]))
                    self.assertIn("title_length", report["feature_columns"])
                self.assertIn("by_price_band", report["error_analysis"])
                self.assertIn("by_format", report["error_analysis"])
                self.assertTrue(report["error_analysis"]["by_format"])

                # Test unseen-creator helper on synthetic slice (unit test only)
                unseen_slice = scored[scored["is_unseen_creator"] & (scored["split"] == "final_test")]
                if not unseen_slice.empty:
                    u_rep = evaluate_unseen_creators_modes(model, unseen_slice, scored, cold_start_posts=3)
                    self.assertEqual(u_rep["cold_start_posts"], 3)
                    self.assertIsNotNone(u_rep["full_history"])
                    self.assertIsNotNone(u_rep["latest_3_posts"])

    def test_error_analysis_groups_format_labels(self) -> None:
        eval_df = pd.DataFrame(
            {
                "channel_id": ["UC1", "UC2", "UC3"],
                "z": [0.1, -0.2, 0.0],
                "price_band": ["Low", "High", "Low"],
                "is_short_estimated": [True, False, None],
            }
        )
        preds_df = pd.DataFrame(
            {
                "q10": [-0.5, -0.5, -0.5],
                "q50": [0.0, 0.0, 0.0],
                "q90": [0.5, 0.5, 0.5],
            }
        )
        by_fmt = error_analysis_by_group(eval_df, preds_df, "is_short_estimated")
        self.assertEqual(sorted(by_fmt.keys()), ["long", "short", "unknown"])
        by_band = error_analysis_by_group(eval_df, preds_df, "price_band")
        self.assertEqual(sorted(by_band.keys()), ["High", "Low"])


if __name__ == "__main__":
    unittest.main()
