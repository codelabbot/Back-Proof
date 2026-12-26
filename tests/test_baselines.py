"""Unit tests for src/baselines.py (compatible with unittest and pytest)."""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.baselines import (
    BaselinesConfig,
    QuantileRangeBaseline,
    UsualBaseline,
    _assert_tuning_only,
    bootstrap_creator_improvement,
    compute_metrics,
    compute_target_z,
    evaluate_baselines_on_tuning,
    inverse_target_z,
    prepare_scored_dataset,
)
from src.split import SplitConfig


def _make_baselines_cfg(tmp_path: Path, **overrides) -> BaselinesConfig:
    defaults = dict(
        random_seed=42,
        lower_quantile=0.10,
        upper_quantile=0.90,
        bootstrap_iterations=1000,
        bootstrap_ci_level=0.95,
        output_json=tmp_path / "baselines_tuning.json",
    )
    defaults.update(overrides)
    return BaselinesConfig(**defaults)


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


def _build_synthetic_panel() -> pd.DataFrame:
    """Create 10 creators with 25 posts spaced 10 days apart covering train, tuning, and final_test."""
    rng = np.random.default_rng(123)
    # collection_date = 2026-12-26 -> end = 2026-11-26
    # final_test = [2026-10-02, 2026-11-26]
    # tuning     = [2026-08-07, 2026-10-01]
    # train      <= 2026-08-06
    start = date(2026, 3, 20)
    rows = []
    for c_idx in range(10):
        cid = f"UC{c_idx:02d}"
        base_views = 1000 * (c_idx + 1)
        for p_idx in range(25):
            pub = start + timedelta(days=p_idx * 10)
            noise = float(rng.normal(0.0, 0.25))
            views = max(0, int(round((base_views + 1) * math.exp(noise) - 1)))
            rows.append(
                {
                    "video_id": f"{cid}_v{p_idx:02d}",
                    "channel_id": cid,
                    "publish_date": pub.isoformat(),
                    "views": views,
                    "channel_subscriber_count": 50000,
                    "collection_date": "2026-12-26",
                }
            )
    return pd.DataFrame(rows)


class TestTargetAndBaselines(unittest.TestCase):
    def test_target_z_and_inverse(self) -> None:
        views = np.array([99.0, 199.0, 0.0, np.nan])
        usual = np.array([99.0, 99.0, 99.0, 99.0])
        z = compute_target_z(views, usual)
        self.assertAlmostEqual(z[0], 0.0)
        self.assertAlmostEqual(z[1], math.log(2.0))
        self.assertAlmostEqual(z[2], math.log(1.0 / 100.0))
        self.assertTrue(math.isnan(z[3]))

        recovered = inverse_target_z(z[:3], usual[:3])
        np.testing.assert_allclose(recovered, views[:3], atol=1e-9)

    def test_target_z_rejects_negative_values(self) -> None:
        with self.assertRaises(ValueError):
            compute_target_z([-1.0], [10.0])
        with self.assertRaises(ValueError):
            compute_target_z([10.0], [-5.0])

    def test_usual_and_quantile_baselines(self) -> None:
        usual = UsualBaseline()
        np.testing.assert_array_equal(usual.predict(4), np.zeros(4))

        train_z = np.linspace(-1.0, 1.0, 101)
        qr = QuantileRangeBaseline.fit(train_z, lower_quantile=0.10, upper_quantile=0.90)
        self.assertAlmostEqual(qr.q_low, -0.8)
        self.assertAlmostEqual(qr.q_high, 0.8)
        lo, hi = qr.predict_interval(3)
        np.testing.assert_allclose(lo, -0.8)
        np.testing.assert_allclose(hi, 0.8)


class TestMetricsAndBootstrap(unittest.TestCase):
    def test_compute_metrics_exact(self) -> None:
        y_true = np.array([-0.5, 0.0, 0.5, 1.5])
        y_pred = np.zeros(4)
        lower = np.full(4, -1.0)
        upper = np.full(4, 1.0)
        creators = np.array(["A", "A", "B", "C"])

        m = compute_metrics(y_true, y_pred, lower, upper, creators=creators)
        self.assertEqual(m["n_rows"], 4)
        self.assertEqual(m["n_creators"], 3)
        self.assertAlmostEqual(m["mae"], (0.5 + 0.0 + 0.5 + 1.5) / 4.0)
        self.assertAlmostEqual(m["coverage_80"], 0.75)
        self.assertAlmostEqual(m["width_80"], 2.0)

    def test_creator_bootstrap_detects_improvement_and_is_deterministic(self) -> None:
        creators = np.repeat([f"C{i}" for i in range(12)], 5)
        base_loss = np.full(60, 1.0)
        cand_loss = np.full(60, 0.6)

        r1 = bootstrap_creator_improvement(creators, base_loss, cand_loss, n_bootstrap=1000, seed=42)
        r2 = bootstrap_creator_improvement(creators, base_loss, cand_loss, n_bootstrap=1000, seed=42)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["point_estimate"], 0.4)
        self.assertAlmostEqual(r1["ci_low"], 0.4)
        self.assertAlmostEqual(r1["ci_high"], 0.4)
        self.assertEqual(r1["n_bootstrap"], 1000)
        self.assertTrue(r1["excludes_zero"])

    def test_creator_bootstrap_resamples_creators_not_posts(self) -> None:
        # 20 creators with constant within-creator loss; variance reflects creator-level differences.
        creators = np.repeat([f"C{i}" for i in range(20)], 10)
        per_creator_imp = np.linspace(-0.2, 0.8, 20)
        base_loss = np.full(200, 1.0)
        cand_loss = 1.0 - np.repeat(per_creator_imp, 10)

        res = bootstrap_creator_improvement(creators, base_loss, cand_loss, n_bootstrap=1000, seed=42)
        self.assertEqual(res["n_creators"], 20)
        self.assertEqual(res["n_rows"], 200)
        self.assertAlmostEqual(res["point_estimate"], float(np.mean(per_creator_imp)))
        self.assertLess(res["ci_low"], res["point_estimate"])
        self.assertGreater(res["ci_high"], res["point_estimate"])


class TestTuningOnlyEvaluation(unittest.TestCase):
    def test_evaluate_on_tuning_only_ignores_final_test_mutations(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            split_cfg = _make_split_cfg(tmp_path)
            base_cfg = _make_baselines_cfg(tmp_path)

            df_a = _build_synthetic_panel()
            df_b = df_a.copy()
            # Wildly corrupt final_test views; tuning baseline evaluation MUST be identical!
            pub_dates = pd.to_datetime(df_b["publish_date"]).dt.date
            df_b.loc[pub_dates >= date(2026, 10, 2), "views"] = 999_999_999

            scored_a, _ = prepare_scored_dataset(df_a, split_cfg)
            scored_b, _ = prepare_scored_dataset(df_b, split_cfg)

            rep_a = evaluate_baselines_on_tuning(scored_a, base_cfg)
            rep_b = evaluate_baselines_on_tuning(scored_b, base_cfg)

            self.assertEqual(rep_a["evaluation_split"], "tuning")
            self.assertEqual(rep_a["tuning_metrics"], rep_b["tuning_metrics"])
            self.assertEqual(rep_a["quantile_range_baseline"], rep_b["quantile_range_baseline"])
            self.assertEqual(rep_a["bootstrap_self_check_mae_improvement"]["point_estimate"], 0.0)

    def test_assert_tuning_only_rejects_final_test_and_unseen(self) -> None:
        with self.assertRaises(AssertionError):
            _assert_tuning_only(pd.DataFrame([{"split": "final_test", "is_unseen_creator": False}]))
        with self.assertRaises(AssertionError):
            _assert_tuning_only(pd.DataFrame([{"split": "tuning", "is_unseen_creator": True}]))

    def test_evaluate_with_candidate_predictions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            split_cfg = _make_split_cfg(tmp_path)
            base_cfg = _make_baselines_cfg(tmp_path)
            scored, _ = prepare_scored_dataset(_build_synthetic_panel(), split_cfg)

            tuning_mask = (scored["split"] == "tuning") & scored["scorable"] & np.isfinite(scored["z"])
            n_tuning = int(tuning_mask.sum())
            y_tuning = scored.loc[tuning_mask, "z"].to_numpy(dtype=float)

            # Perfect oracle candidate (unit test only) should strictly beat baseline MAE & width
            cand_df = pd.DataFrame(
                {
                    "z_pred": y_tuning,
                    "z_low": y_tuning - 0.05,
                    "z_high": y_tuning + 0.05,
                }
            )
            self.assertEqual(len(cand_df), n_tuning)
            rep = evaluate_baselines_on_tuning(scored, base_cfg, candidate_predictions=cand_df)
            self.assertAlmostEqual(rep["candidate_metrics"]["mae"], 0.0)
            self.assertAlmostEqual(rep["candidate_metrics"]["coverage_80"], 1.0)
            self.assertGreater(rep["bootstrap_mae_improvement"]["ci_low"], 0.0)
            self.assertTrue(rep["bootstrap_mae_improvement"]["excludes_zero"])


if __name__ == "__main__":
    unittest.main()
