"""Unit tests for src/auditor.py (compatible with unittest and pytest)."""

from __future__ import annotations

import math
import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.auditor import (
    AuditorConfig,
    TrustWeights,
    check_avoid_list,
    compute_brief_fit,
    compute_gap_signal,
    compute_largest_jump_baseline,
    compute_spike_signal,
    compute_topic_drift_signal,
    generate_injection_draw,
    score_creator_trust,
    tune_and_evaluate_auditor,
)


class _TopicEmbedder:
    """Deterministic orthogonal topic embedder (zero network, exact semantic separation)."""

    def __init__(self, n_topics: int = 10) -> None:
        self.n_topics = n_topics

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.zeros((len(texts), self.n_topics), dtype=float)
        for i, text in enumerate(texts):
            low = text.lower()
            matched = False
            for t in range(self.n_topics):
                if f"topic{t}" in low:
                    vecs[i, t] = 1.0
                    matched = True
            if not matched:
                vecs[i, 0] = 1.0
        return vecs


def _make_creator_pool(n_creators: int = 60, n_posts: int = 24) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(19)
    pool: dict[str, pd.DataFrame] = {}
    start = date(2025, 6, 1)
    for c in range(n_creators):
        cid = f"UC{c:03d}"
        topic_idx = c % 10
        base_views = 1000 + 50 * (c % 5)
        rows = []
        for p in range(n_posts):
            # Space posts every 5 days so every 2-week window has 2-3 posts.
            pub = start + timedelta(days=p * 5)
            views = max(10, int(round(base_views * math.exp(float(rng.normal(0.0, 0.12))))))
            rows.append(
                {
                    "video_id": f"{cid}_v{p:02d}",
                    "channel_id": cid,
                    "title": f"Deep dive on topic{topic_idx} episode {p}",
                    "publish_date": pub.isoformat(),
                    "views": views,
                    "channel_subscriber_count": 50000,
                }
            )
        pool[cid] = pd.DataFrame(rows)
    return pool


def _make_auditor_cfg(tmp_path: Path, **overrides) -> AuditorConfig:
    defaults = dict(
        random_seed=42,
        spike_window_days=14,
        spike_min_posts_in_window=2,
        spike_multiplier=5.0,
        drift_recent_posts=5,
        usual_window_posts=10,
        sample_creators=50,
        n_spike_altered=3,
        n_gap_altered=3,
        n_drift_altered=4,
        flag_top_n=10,
        dev_draws=3,
        eval_draws=20,
        spike_floor=1.5,
        spike_scale=2.0,
        gap_floor=2.0,
        gap_scale=3.0,
        drift_floor=0.25,
        drift_scale=0.35,
        weight_spike=1.0,
        weight_gap=1.0,
        weight_drift=1.0,
        output_json=tmp_path / "auditor_eval.json",
    )
    defaults.update(overrides)
    return AuditorConfig(**defaults)


class TestAuditorSignals(unittest.TestCase):
    def test_spike_gap_and_drift_signals_trigger_plain_reasons(self) -> None:
        pool = _make_creator_pool(n_creators=5, n_posts=24)
        emb = _TopicEmbedder()
        clean = pool["UC000"]

        # Clean baseline trust score should be high
        clean_res = score_creator_trust("UC000", clean, embedder=emb)
        self.assertGreater(clean_res["trust_score"], 90.0)
        self.assertIn("No major anomalies detected.", clean_res["reasons"])

        # Spike x5 in 2-week window (posts 10, 11, 12)
        spiked = clean.copy()
        spiked.loc[[10, 11, 12], "views"] = spiked.loc[[10, 11, 12], "views"] * 5
        sp_sig = compute_spike_signal(spiked)
        self.assertGreater(sp_sig["max_robust_z"], 3.0)
        sp_res = score_creator_trust("UC000", spiked, embedder=emb)
        self.assertLess(sp_res["trust_score"], clean_res["trust_score"])
        self.assertTrue(any("2-week view spike" in r for r in sp_res["reasons"]))

        # Gap: delete middle 8 posts (1/3 of 24)
        gapped = clean.drop(index=list(range(8, 16))).reset_index(drop=True)
        g_sig = compute_gap_signal(gapped)
        self.assertGreater(g_sig["gap_ratio"], 5.0)
        g_res = score_creator_trust("UC000", gapped, embedder=emb)
        self.assertLess(g_res["trust_score"], clean_res["trust_score"])
        self.assertTrue(any("Long posting gap" in r for r in g_res["reasons"]))

        # Drift: replace last 5 titles with unrelated topic9 (clean is topic0)
        drifted = clean.copy()
        drifted.loc[drifted.index[-5:], "title"] = [f"All about topic9 part {i}" for i in range(5)]
        d_sig = compute_topic_drift_signal(drifted, emb, recent_posts=5)
        self.assertAlmostEqual(d_sig["cosine_distance"], 1.0)
        d_res = score_creator_trust("UC000", drifted, embedder=emb)
        self.assertLess(d_res["trust_score"], clean_res["trust_score"])
        self.assertTrue(any("Topic drift" in r for r in d_res["reasons"]))

    def test_brief_fit_and_avoid_list(self) -> None:
        pool = _make_creator_pool(n_creators=2, n_posts=15)
        emb = _TopicEmbedder()
        c0 = pool["UC000"]  # topic0

        fit_match = compute_brief_fit(c0, "Campaign about topic0", emb)
        fit_miss = compute_brief_fit(c0, "Campaign about topic7", emb)
        self.assertGreater(fit_match["cosine_similarity"], fit_miss["cosine_similarity"])

        avoid = check_avoid_list(
            "UC000",
            c0,
            channel_name="BadChannel",
            avoid_channel_ids=["uc000"],
            avoid_keywords=["deep dive"],
        )
        self.assertTrue(avoid["blocked"])
        self.assertTrue(avoid["matched_id"])
        self.assertIn("deep dive", avoid["matched_keywords"])

    def test_largest_jump_baseline_exact(self) -> None:
        # 12 posts: first 10 all 100 views -> usual=100; posts 10 & 11 = 500 & 300 -> min(5, 3) = 3.0
        rows = [
            {
                "channel_id": "UC1",
                "publish_date": (date(2026, 1, 1) + timedelta(days=i * 5)).isoformat(),
                "views": 100 if i < 10 else (500 if i == 10 else 300),
            }
            for i in range(12)
        ]
        jump = compute_largest_jump_baseline(pd.DataFrame(rows), usual_window=10)
        self.assertAlmostEqual(jump, 3.0)


class TestInjectionEvaluation(unittest.TestCase):
    def test_injection_draw_counts_and_mutations(self) -> None:
        pool = _make_creator_pool(n_creators=60, n_posts=24)
        emb = _TopicEmbedder()
        draw, labels = generate_injection_draw(pool, seed=42, sample_creators=50, embedder=emb)
        self.assertEqual(len(draw), 50)
        self.assertEqual(sum(1 for v in labels.values() if v == "spike"), 3)
        self.assertEqual(sum(1 for v in labels.values() if v == "gap"), 3)
        self.assertEqual(sum(1 for v in labels.values() if v == "drift"), 4)
        self.assertEqual(sum(1 for v in labels.values() if v == "clean"), 40)

        for cid, kind in labels.items():
            if kind == "gap":
                # 1/3 of 24 = 8 removed -> 16 remain
                self.assertEqual(len(draw[cid]), 16)
            elif kind == "spike":
                ratios = draw[cid]["views"].to_numpy() / pool[cid]["views"].to_numpy()
                self.assertGreaterEqual(int(np.sum(np.isclose(ratios, 5.0))), 2)
            elif kind == "drift":
                orig_last5 = pool[cid]["title"].iloc[-5:].tolist()
                new_last5 = draw[cid]["title"].iloc[-5:].tolist()
                self.assertNotEqual(orig_last5, new_last5)

    def test_tune_on_dev_and_report_on_20_separate_draws(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_auditor_cfg(Path(tmp), dev_draws=3, eval_draws=20)
            pool = _make_creator_pool(n_creators=60, n_posts=24)
            emb = _TopicEmbedder()
            grid = [
                TrustWeights(weight_spike=1.0, weight_gap=1.0, weight_drift=1.0),
                TrustWeights(weight_spike=1.0, weight_gap=1.0, weight_drift=2.0),
            ]
            rep = tune_and_evaluate_auditor(pool, emb, cfg, weight_grid=grid)

            # Dev and eval seeds must be completely disjoint
            self.assertTrue(set(rep["dev_seeds"]).isdisjoint(set(rep["eval_seeds"])))
            self.assertEqual(rep["eval_summary"]["n_draws"], 20)
            # Auditor should outperform largest-jump baseline across all types on clean synthetic pool
            self.assertGreater(
                rep["eval_summary"]["auditor_overall_recall_mean"],
                rep["eval_summary"]["baseline_overall_recall_mean"],
            )
            self.assertGreaterEqual(rep["eval_summary"]["auditor_recall_by_type"]["spike"], 0.90)
            self.assertGreaterEqual(rep["eval_summary"]["auditor_recall_by_type"]["gap"], 0.90)
            self.assertGreaterEqual(rep["eval_summary"]["auditor_recall_by_type"]["drift"], 0.90)


if __name__ == "__main__":
    unittest.main()
