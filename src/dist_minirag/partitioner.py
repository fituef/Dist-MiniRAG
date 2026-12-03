"""Offline corpus placement: Hash, Unconstrained MiniBatchKMeans, and Capacity-Balanced KMeans.

Also computes the projected chunk-pair cut ratio L_pair (Eq. 1), shard skew diagnostics,
directory summaries (centroids + top entities), and optional Stage I bridge-entity replication.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans


@dataclass
class PartitionDiagnostics:
    num_shards: int
    mode: str
    min_shard: int
    max_shard: int
    mean_shard: float
    std_shard: float
    skew_ratio: float
    tiny_shards_lt100: int
    pair_cut_ratio: float


def compute_pair_cut_ratio(
    passage_entities: Dict[str, List[str]],
    owner_map: Dict[str, int],
) -> float:
    """Compute projected chunk-pair cut ratio L_pair (Eq. 1 in the paper)."""
    entity_shards: Dict[str, Counter] = defaultdict(Counter)
    entity_totals: Counter = Counter()

    for cid, ents in passage_entities.items():
        if cid not in owner_map:
            continue
        shard = owner_map[cid]
        for e in set(ents):
            entity_shards[e][shard] += 1
            entity_totals[e] += 1

    total_pairs = 0
    same_shard_pairs = 0
    for e, n_e in entity_totals.items():
        if n_e >= 2:
            total_pairs += n_e * (n_e - 1) // 2
            for n_em in entity_shards[e].values():
                if n_em >= 2:
                    same_shard_pairs += n_em * (n_em - 1) // 2

    if total_pairs == 0:
        return 0.0
    return 1.0 - (same_shard_pairs / total_pairs)


def _normalize_rows(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms > 0, norms, 1.0)
    return (mat / norms).astype(np.float32)


def assign_hash_shards(chunk_ids: List[str], num_shards: int) -> np.ndarray:
    """Deterministic MD5(chunk_id) mod M hash placement."""
    return np.array(
        [int(hashlib.md5(cid.encode("utf-8")).hexdigest(), 16) % num_shards for cid in chunk_ids],
        dtype=np.int32,
    )


def assign_semantic_shards(
    embeddings: np.ndarray,
    num_shards: int,
    balanced: bool = False,
    slack_gamma: float = 1.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Partition unit-normalized embeddings into M semantic shards.

    When ``balanced=True``, applies regret-ordered greedy assignment with upper per-shard cap
    ceil((N / M) * slack_gamma), ordering passages by descending margin between top-1 and top-2
    centroid similarities. Note that this enforces an upper capacity cap without a lower-bound floor.
    """
    n = embeddings.shape[0]
    if num_shards == 1:
        assignments = np.zeros(n, dtype=np.int32)
        centroids = _normalize_rows(embeddings.mean(axis=0, keepdims=True))
        return assignments, centroids

    batch_size = max(256, 16 * num_shards)
    kmeans = MiniBatchKMeans(
        n_clusters=min(num_shards, n),
        random_state=seed,
        batch_size=batch_size,
        n_init="auto",
    )
    raw_assignments = kmeans.fit_predict(embeddings).astype(np.int32)
    raw_centroids = _normalize_rows(kmeans.cluster_centers_)

    if not balanced:
        centroids = recompute_centroids(embeddings, raw_assignments, num_shards)
        return raw_assignments, centroids

    # Regret-ordered greedy capacity-balanced assignment (upper cap only)
    cap = int(math.ceil((n / num_shards) * slack_gamma))
    sims = embeddings @ raw_centroids.T  # shape (N, M)
    top2_idx = np.argpartition(sims, -2, axis=1)[:, -2:]
    top2_vals = np.take_along_axis(sims, top2_idx, axis=1)
    regrets = np.abs(top2_vals[:, 1] - top2_vals[:, 0])
    order = np.argsort(-regrets)

    assignments = np.empty(n, dtype=np.int32)
    counts = np.zeros(num_shards, dtype=np.int32)
    for idx in order:
        ranked_shards = np.argsort(-sims[idx])
        chosen = int(ranked_shards[0])
        for m in ranked_shards:
            m_int = int(m)
            if counts[m_int] < cap:
                chosen = m_int
                break
        assignments[idx] = chosen
        counts[chosen] += 1

    centroids = recompute_centroids(embeddings, assignments, num_shards)
    return assignments, centroids


def recompute_centroids(
    embeddings: np.ndarray,
    assignments: np.ndarray,
    num_shards: int,
) -> np.ndarray:
    """Compute unit-normalized mean embedding centroid for each shard."""
    dim = embeddings.shape[1]
    centroids = np.zeros((num_shards, dim), dtype=np.float32)
    for m in range(num_shards):
        mask = assignments == m
        if np.any(mask):
            vec = embeddings[mask].mean(axis=0)
            norm = float(np.linalg.norm(vec))
            centroids[m] = (vec / norm) if norm > 0 else vec
    return centroids


def build_directory(
    chunk_ids: List[str],
    embeddings: np.ndarray,
    assignments: np.ndarray,
    passage_entities: Dict[str, List[str]],
    num_shards: int,
    top_entities_per_shard: int = 200,
) -> List[Dict[str, Any]]:
    """Build compact coordinator directory D = {(mu_m, T_m)}_{m=1}^M."""
    centroids = recompute_centroids(embeddings, assignments, num_shards)
    shard_ent_counts: List[Counter] = [Counter() for _ in range(num_shards)]
    shard_sizes = [0] * num_shards

    for cid, m in zip(chunk_ids, assignments):
        m_int = int(m)
        shard_sizes[m_int] += 1
        for e in set(passage_entities.get(cid, [])):
            shard_ent_counts[m_int][e] += 1

    directory = []
    for m in range(num_shards):
        top_ents = [e for e, _ in shard_ent_counts[m].most_common(top_entities_per_shard)]
        directory.append({
            "worker_id": m,
            "num_passages": shard_sizes[m],
            "centroid": centroids[m].tolist(),
            "top_entities": top_ents,
        })
    return directory


def build_bridge_replicas(
    chunks: List[Dict[str, Any]],
    embeddings: np.ndarray,
    assignments: np.ndarray,
    passage_entities: Dict[str, List[str]],
    num_shards: int,
    max_digests_per_bridge: int = 3,
    digest_chars: int = 220,
) -> Dict[int, List[Dict[str, Any]]]:
    """Stage I bridge-entity replication (truncated 220-char digests + original vectors)."""
    ent_to_items: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
    ent_shards: Dict[str, Set[int]] = defaultdict(set)

    for idx, (ch, m) in enumerate(zip(chunks, assignments)):
        m_int = int(m)
        for e in set(passage_entities.get(ch["chunk_id"], [])):
            ent_to_items[e].append((idx, m_int))
            ent_shards[e].add(m_int)

    bridge_entities = {e for e, shards in ent_shards.items() if len(shards) >= 2}
    replicas_per_shard: Dict[int, List[Dict[str, Any]]] = {m: [] for m in range(num_shards)}
    seen_per_shard: Dict[int, Set[str]] = {m: set() for m in range(num_shards)}

    for e in sorted(bridge_entities):
        items = ent_to_items[e]
        for target_m in sorted(ent_shards[e]):
            added = 0
            for idx, src_m in items:
                if src_m == target_m:
                    continue
                cid = chunks[idx]["chunk_id"]
                if cid in seen_per_shard[target_m]:
                    continue
                seen_per_shard[target_m].add(cid)
                replicas_per_shard[target_m].append({
                    "chunk_id": cid,
                    "text": chunks[idx]["text"][:digest_chars],
                    "vector": embeddings[idx],
                    "entities": passage_entities.get(cid, []),
                    "is_replica": True,
                })
                added += 1
                if added >= max_digests_per_bridge:
                    break
    return replicas_per_shard


def summarize_partition(
    chunk_ids: List[str],
    assignments: np.ndarray,
    passage_entities: Dict[str, List[str]],
    num_shards: int,
    mode: str,
) -> PartitionDiagnostics:
    """Compute shard-size distribution, max/min skew ratio, tiny shards, and L_pair."""
    counts = [int(np.sum(assignments == m)) for m in range(num_shards)]
    min_s = min(counts)
    max_s = max(counts)
    mean_s = float(np.mean(counts))
    std_s = float(np.std(counts))
    skew = (max_s / min_s) if min_s > 0 else float("inf")
    tiny = sum(1 for c in counts if c < 100)
    owner_map = {cid: int(m) for cid, m in zip(chunk_ids, assignments)}
    l_pair = compute_pair_cut_ratio(passage_entities, owner_map)
    return PartitionDiagnostics(
        num_shards=num_shards,
        mode=mode,
        min_shard=min_s,
        max_shard=max_s,
        mean_shard=round(mean_s, 1),
        std_shard=round(std_s, 1),
        skew_ratio=round(skew, 2),
        tiny_shards_lt100=tiny,
        pair_cut_ratio=round(l_pair, 4),
    )
