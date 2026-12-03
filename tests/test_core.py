"""Unit tests verifying Dist-MiniRAG core invariants from the paper."""

import os
import sys
import unittest
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from dist_minirag.entities import compute_hub_entities, extract_entities
from dist_minirag.in_memory_harness import InMemoryCluster
from dist_minirag.local_index import CandidateHit, global_max_score_fusion
from dist_minirag.metrics import compute_em_f1, compute_query_retrieval_metrics, paired_bootstrap_ci
from dist_minirag.partitioner import assign_semantic_shards, compute_pair_cut_ratio
from dist_minirag.routing import compute_score_mass_weights, score_shards, select_shards


class TestDistMiniRAGCore(unittest.TestCase):
    def test_capacity_balanced_respects_upper_cap(self):
        rng = np.random.default_rng(7)
        embs = rng.normal(size=(200, 32)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        assignments, _ = assign_semantic_shards(embs, num_shards=8, balanced=True, slack_gamma=1.15, seed=42)
        cap = int(np.ceil((200 / 8) * 1.15))
        for m in range(8):
            self.assertLessEqual(int(np.sum(assignments == m)), cap)

    def test_routing_temperature_dispersion_and_bounds(self):
        scores = np.array([0.82, 0.78, 0.75, 0.70, 0.68, 0.65, 0.60, 0.55])
        w_flat = compute_score_mass_weights(scores, tau=0.20)
        w_sharp = compute_score_mass_weights(scores, tau=0.05)
        self.assertAlmostEqual(float(np.sum(w_flat)), 1.0, places=6)
        self.assertGreater(float(w_sharp[0]), float(w_flat[0]))
        sel_flat, _ = select_shards(scores, policy="score_mass", theta=0.80, tau=0.20)
        sel_sharp, _ = select_shards(scores, policy="score_mass", theta=0.80, tau=0.05)
        self.assertGreaterEqual(len(sel_flat), len(sel_sharp))
        self.assertGreaterEqual(len(sel_sharp), 2)

    def test_normalized_coordinator_prevents_unbounded_growth(self):
        centroids = np.eye(4, dtype=np.float32)
        q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        shard_ents = [{"a", "b", "c", "d"}, {"e"}, set(), set()]
        s_unb = score_shards(q_vec, ["a", "b", "c", "d"], centroids, shard_ents, "unbounded", 0.35)
        s_norm = score_shards(q_vec, ["a", "b", "c", "d"], centroids, shard_ents, "normalized", 0.20)
        self.assertAlmostEqual(float(s_unb[0]), 1.0 + 4 * 0.35, places=6)
        self.assertAlmostEqual(float(s_norm[0]), 1.0 + 0.20, places=6)

    def test_owner_coverage_upper_bound_and_decomposition(self):
        m = compute_query_retrieval_metrics(
            retrieved_ids=["c1", "c3", "c4"],
            gold_ids={"c1", "c2"},
            owner_map={"c1": 0, "c2": 0, "c3": 1, "c4": 2},
            contacted_shards={0, 1},
            k=3,
        )
        self.assertLessEqual(m["recall_at_k"], m["owner_cov_u"])
        self.assertAlmostEqual(
            1.0 - m["recall_at_k"],
            m["routing_omission"] + m["post_routing_ranking_loss"],
            places=6,
        )

    def test_global_max_score_fusion_deduplicates(self):
        w0 = [CandidateHit("c1", 0.70, "t1", 0), CandidateHit("c2", 0.80, "t2", 0)]
        w1 = [CandidateHit("c1", 0.90, "t1", 1), CandidateHit("c3", 0.75, "t3", 1)]
        fused = global_max_score_fusion([w0, w1], top_k=2)
        self.assertEqual([h.chunk_id for h in fused], ["c1", "c2"])
        self.assertAlmostEqual(fused[0].score, 0.90, places=6)

    def test_em_f1_strict_yes_no_and_bootstrap_ci(self):
        self.assertEqual(compute_em_f1("Yes, indeed", "yes"), (0.0, 0.0))
        self.assertEqual(compute_em_f1("The Eiffel Tower.", "Eiffel Tower"), (1.0, 1.0))
        delta, lo, hi = paired_bootstrap_ci([1.0, 1.0, 0.5, 1.0], [0.5, 0.5, 0.5, 0.5], seed=2026)
        self.assertGreater(delta, 0.0)
        self.assertLessEqual(lo, delta)
        self.assertLessEqual(delta, hi)

    def test_end_to_end_in_memory_broadcast_equals_global_exact(self):
        rng = np.random.default_rng(123)
        embs = rng.normal(size=(60, 16)).astype(np.float32)
        embs /= np.linalg.norm(embs, axis=1, keepdims=True)
        chunks = [{"chunk_id": f"c{i:03d}", "text": f"Alpha{i} Beta{i % 5}"} for i in range(60)]
        q_embs = embs[:5].copy()
        queries = [{"id": f"q{i}", "query": f"Alpha{i}", "gold_ids": [f"c{i:03d}"]} for i in range(5)]

        cluster = InMemoryCluster(chunks, embs, num_shards=4, placement="semantic", balanced=False)
        res = cluster.evaluate(queries, q_embs, policy="broadcast", coordinator_mode="vector_only", top_k=5)
        self.assertAlmostEqual(res["owner_cov_pct"], 100.0, places=5)
        self.assertAlmostEqual(res["recall_at_10_pct"], 100.0, places=5)


if __name__ == "__main__":
    unittest.main()
