"""Standalone deterministic in-memory exact-FAISS harness (Stage III ablations & Stage IV)."""

import time
from typing import Any, Dict, List, Optional, Set
import numpy as np

from .entities import compute_hub_entities, extract_entities
from .local_index import LocalShardIndex, global_max_score_fusion
from .metrics import compute_query_retrieval_metrics
from .partitioner import (
    assign_hash_shards,
    assign_semantic_shards,
    build_bridge_replicas,
    build_directory,
    summarize_partition,
)
from .routing import score_shards, select_shards


class InMemoryCluster:
    """Single-process deterministic sharded cluster for ablations and large-M sweeps."""

    def __init__(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
        num_shards: int,
        placement: str = "semantic",
        balanced: bool = False,
        slack_gamma: float = 1.15,
        replicate_bridge: bool = False,
        seed: int = 42,
    ):
        self.num_shards = num_shards
        self.chunks = chunks
        self.chunk_ids = [c["chunk_id"] for c in chunks]
        self.passage_entities: Dict[str, List[str]] = {
            c["chunk_id"]: (c.get("entities") if c.get("entities") is not None else extract_entities(c["text"]))
            for c in chunks
        }
        self.hub_entities: Set[str] = compute_hub_entities(self.passage_entities, percentile=95.0)

        if placement == "hash":
            self.assignments = assign_hash_shards(self.chunk_ids, num_shards)
        elif placement == "semantic":
            self.assignments, _ = assign_semantic_shards(
                embeddings,
                num_shards=num_shards,
                balanced=balanced,
                slack_gamma=slack_gamma,
                seed=seed,
            )
        else:
            raise ValueError(f"Unsupported placement strategy: {placement}")

        self.owner_map: Dict[str, int] = {
            cid: int(m) for cid, m in zip(self.chunk_ids, self.assignments)
        }
        self.diagnostics = summarize_partition(
            self.chunk_ids,
            self.assignments,
            self.passage_entities,
            num_shards=num_shards,
            mode=f"{placement}_{'balanced' if balanced else 'unconstrained'}",
        )
        self.directory = build_directory(
            self.chunk_ids,
            embeddings,
            self.assignments,
            self.passage_entities,
            num_shards=num_shards,
        )
        self.centroids = np.array([d["centroid"] for d in self.directory], dtype=np.float32)
        self.shard_entity_sets = [set(d["top_entities"]) for d in self.directory]

        replicas = (
            build_bridge_replicas(chunks, embeddings, self.assignments, self.passage_entities, num_shards)
            if replicate_bridge
            else {m: [] for m in range(num_shards)}
        )

        self.workers: List[LocalShardIndex] = []
        for m in range(num_shards):
            idxs = np.nonzero(self.assignments == m)[0]
            local_chunks = [chunks[int(i)] for i in idxs]
            local_embs = embeddings[idxs] if len(idxs) > 0 else np.zeros((0, embeddings.shape[1]), dtype=np.float32)

            if replicas[m]:
                rep_vecs = np.stack([r["vector"] for r in replicas[m]], axis=0).astype(np.float32)
                local_chunks = local_chunks + [
                    {
                        "chunk_id": r["chunk_id"],
                        "text": r["text"],
                        "entities": r["entities"],
                        "is_replica": True,
                    }
                    for r in replicas[m]
                ]
                local_embs = np.vstack([local_embs, rep_vecs]) if len(local_embs) > 0 else rep_vecs

            self.workers.append(
                LocalShardIndex(
                    worker_id=m,
                    chunks=local_chunks,
                    embeddings=local_embs,
                    passage_entities=self.passage_entities,
                    hub_entities=self.hub_entities,
                )
            )

    def evaluate(
        self,
        queries: List[Dict[str, Any]],
        query_embeddings: np.ndarray,
        policy: str = "fixed",
        fixed_k: int = 5,
        theta: float = 0.80,
        tau: float = 0.20,
        coordinator_mode: str = "vector_only",
        entity_weight: float = 0.35,
        use_graph: bool = False,
        b1: float = 0.02,
        b2: float = 0.01,
        prune_hubs: bool = True,
        top_k: int = 10,
        timed_repeats: int = 1,
    ) -> Dict[str, Any]:
        """Run deterministic retrieval evaluation and return aggregate + per-query records."""
        all_latencies_ms: List[float] = []
        per_query_records: List[Dict[str, Any]] = []

        for rep in range(max(1, timed_repeats)):
            rep_records = []
            for idx, q in enumerate(queries):
                q_vec = query_embeddings[idx]
                q_ents = q.get("entities") if q.get("entities") is not None else extract_entities(q["query"])

                t0 = time.perf_counter()
                shard_scores = score_shards(
                    q_vec,
                    q_ents,
                    self.centroids,
                    self.shard_entity_sets,
                    coordinator_mode=coordinator_mode,
                    entity_weight=entity_weight,
                )
                selected, top1_w = select_shards(
                    shard_scores, policy=policy, fixed_k=fixed_k, theta=theta, tau=tau
                )
                worker_lists = [
                    self.workers[m].search(
                        q_vec,
                        query_entities=q_ents,
                        top_k=top_k,
                        use_graph=use_graph,
                        b1=b1,
                        b2=b2,
                        prune_hubs=prune_hubs,
                    )
                    for m in selected
                ]
                fused = global_max_score_fusion(worker_lists, top_k=top_k)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                all_latencies_ms.append(elapsed_ms)

                if rep == 0:
                    payload_bytes = sum(len(h.text.encode("utf-8")) for wl in worker_lists for h in wl)
                    gold_ids = set(q.get("gold_ids", []))
                    qm = compute_query_retrieval_metrics(
                        [h.chunk_id for h in fused],
                        gold_ids=gold_ids,
                        owner_map=self.owner_map,
                        contacted_shards=set(selected),
                        k=top_k,
                    )
                    rep_records.append({
                        "query_id": q.get("id", str(idx)),
                        "fanout": len(selected),
                        "top1_w": top1_w,
                        "est_kib": payload_bytes / 1024.0,
                        "retrieved_ids": [h.chunk_id for h in fused],
                        **qm,
                    })
            if rep == 0:
                per_query_records = rep_records

        lat_arr = np.asarray(all_latencies_ms, dtype=np.float64)
        return {
            "avg_fanout": float(np.mean([r["fanout"] for r in per_query_records])),
            "avg_top1_w": float(np.mean([r["top1_w"] for r in per_query_records])),
            "owner_cov_pct": float(np.mean([r["owner_cov_u"] for r in per_query_records])) * 100.0,
            "recall_at_10_pct": float(np.mean([r["recall_at_k"] for r in per_query_records])) * 100.0,
            "all_support_at_10_pct": float(np.mean([r["all_support_at_k"] for r in per_query_records])) * 100.0,
            "mrr_pct": float(np.mean([r["mrr"] for r in per_query_records])) * 100.0,
            "ranking_loss_pct": float(np.mean([r["post_routing_ranking_loss"] for r in per_query_records])) * 100.0,
            "est_kib_per_q": float(np.mean([r["est_kib"] for r in per_query_records])),
            "mean_ms": float(np.mean(lat_arr)),
            "p95_ms": float(np.percentile(lat_arr, 95)),
            "per_query": per_query_records,
        }
