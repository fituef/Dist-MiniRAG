#!/usr/bin/env python3
"""Self-contained CPU demo verifying semantic vs. hash placement, calibrated graph, and routing."""

import os
import sys
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from dist_minirag.in_memory_harness import InMemoryCluster
from dist_minirag.metrics import paired_bootstrap_ci


def build_synthetic_multihop_corpus(num_topics: int = 8, docs_per_topic: int = 40, dim: int = 64, seed: int = 2026):
    rng = np.random.default_rng(seed)
    topic_centers = rng.normal(size=(num_topics, dim)).astype(np.float32)
    topic_centers /= np.linalg.norm(topic_centers, axis=1, keepdims=True)

    chunks = []
    embs = []
    queries = []
    q_embs = []

    for t in range(num_topics):
        for j in range(docs_per_topic):
            cid = f"t{t}_d{j:03d}"
            ent_a = f"EntityT{t}A{j // 2}"
            ent_b = f"EntityT{t}B{j // 2}"
            hub = "CommonWikiHub"
            text = f"Topic {t} passage {j}: {ent_a} relates to {ent_b} inside {hub}."
            vec = topic_centers[t] + 0.18 * rng.normal(size=dim).astype(np.float32)
            vec /= np.linalg.norm(vec)
            chunks.append({"chunk_id": cid, "text": text})
            embs.append(vec)

        # Build 2-hop queries whose two gold paragraphs share an entity within topic t
        for pair_idx in range(0, 10, 2):
            g1 = f"t{t}_d{pair_idx:03d}"
            g2 = f"t{t}_d{pair_idx + 1:03d}"
            ent_a = f"EntityT{t}A{pair_idx // 2}"
            q_text = f"How does {ent_a} connect to Topic {t}?"
            q_vec = 0.5 * (embs[t * docs_per_topic + pair_idx] + embs[t * docs_per_topic + pair_idx + 1])
            q_vec /= np.linalg.norm(q_vec)
            queries.append({"id": f"q_{t}_{pair_idx}", "query": q_text, "gold_ids": [g1, g2]})
            q_embs.append(q_vec)

    return chunks, np.stack(embs), queries, np.stack(q_embs)


def main() -> None:
    chunks, embs, queries, q_embs = build_synthetic_multihop_corpus()
    print(f"Loaded synthetic demo: {len(chunks)} passages, {len(queries)} 2-hop queries, M=8 shards.")

    hash_cluster = InMemoryCluster(chunks, embs, num_shards=8, placement="hash")
    sem_cluster = InMemoryCluster(chunks, embs, num_shards=8, placement="semantic", balanced=True, slack_gamma=1.15)

    res_hash = hash_cluster.evaluate(queries, q_embs, policy="fixed", fixed_k=3, coordinator_mode="vector_only")
    res_sem_f3 = sem_cluster.evaluate(queries, q_embs, policy="fixed", fixed_k=3, coordinator_mode="vector_only")
    res_sem_sm = sem_cluster.evaluate(queries, q_embs, policy="score_mass", theta=0.80, tau=0.05, coordinator_mode="vector_only")
    res_sem_graph = sem_cluster.evaluate(
        queries, q_embs, policy="fixed", fixed_k=3, coordinator_mode="vector_only",
        use_graph=True, b1=0.02, b2=0.01, prune_hubs=True
    )

    delta, lo, hi = paired_bootstrap_ci(
        [r["recall_at_k"] for r in res_sem_f3["per_query"]],
        [r["recall_at_k"] for r in res_hash["per_query"]],
    )

    print(f"\nPartition diagnostics (Balanced Semantic M=8): {sem_cluster.diagnostics}")
    print(f"  Hash Fixed-3          : U(q)={res_hash['owner_cov_pct']:.2f}% | R@10={res_hash['recall_at_10_pct']:.2f}% | AS@10={res_hash['all_support_at_10_pct']:.2f}%")
    print(f"  Semantic Fixed-3      : U(q)={res_sem_f3['owner_cov_pct']:.2f}% | R@10={res_sem_f3['recall_at_10_pct']:.2f}% | AS@10={res_sem_f3['all_support_at_10_pct']:.2f}%")
    print(f"  Semantic SM (tau=0.05): Fan={res_sem_sm['avg_fanout']:.2f} | U(q)={res_sem_sm['owner_cov_pct']:.2f}% | R@10={res_sem_sm['recall_at_10_pct']:.2f}%")
    print(f"  Calibrated Graph F-3  : U(q)={res_sem_graph['owner_cov_pct']:.2f}% | R@10={res_sem_graph['recall_at_10_pct']:.2f}% | MRR={res_sem_graph['mrr_pct']:.2f}%")
    print(f"  Paired Delta (Sem F-3 vs Hash F-3): {delta:+.2f} pts [95% CI: {lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
