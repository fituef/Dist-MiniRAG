"""Coordinator shard ranking (Eq. 2) and selective fanout policies (Eqs. 3-4)."""

from typing import List, Sequence, Set, Tuple
import numpy as np


def score_shards(
    query_vector: np.ndarray,
    query_entities: Sequence[str],
    centroids: np.ndarray,
    shard_entity_sets: Sequence[Set[str]],
    coordinator_mode: str = "vector_only",
    entity_weight: float = 0.35,
) -> np.ndarray:
    """Score all M shards via s_m = v_q^T mu_m + w_e * phi(E_q, T_m) (Eq. 2).

    Supported ``coordinator_mode`` values:
      - ``vector_only``: w_e = 0
      - ``unbounded``: phi = |E_q cap T_m| with w_e = entity_weight (default 0.35)
      - ``normalized``: phi = |E_q cap T_m| / max(1, |E_q|) with w_e = entity_weight (default 0.20)
    """
    scores = (centroids @ query_vector).astype(np.float64)
    if coordinator_mode == "vector_only" or entity_weight == 0.0:
        return scores

    q_set = {e.lower() for e in query_entities}
    if not q_set:
        return scores

    denom = 1.0 if coordinator_mode == "unbounded" else float(max(1, len(q_set)))
    if coordinator_mode not in ("unbounded", "normalized"):
        raise ValueError(f"Unknown coordinator_mode: {coordinator_mode}")

    for m, t_set in enumerate(shard_entity_sets):
        overlap = len(q_set.intersection(t_set))
        if overlap > 0:
            scores[m] += entity_weight * (overlap / denom)
    return scores


def compute_score_mass_weights(sorted_scores: np.ndarray, tau: float) -> np.ndarray:
    """Compute temperature-scaled relative score weights w_(i) (Eq. 3)."""
    if tau <= 0:
        raise ValueError("Temperature tau must be strictly positive.")
    shifted = (sorted_scores - sorted_scores[0]) / tau
    exps = np.exp(shifted)
    return exps / np.sum(exps)


def select_shards(
    scores: np.ndarray,
    policy: str = "fixed",
    fixed_k: int = 5,
    theta: float = 0.80,
    tau: float = 0.20,
) -> Tuple[List[int], float]:
    """Select target worker IDs and return (selected_ids, top1_softmax_weight).

    Policies:
      - ``broadcast``: all M workers
      - ``fixed``: top min(M, fixed_k) workers
      - ``score_mass``: k(q) = min(M, max(2, min{j : sum_{i<=j} w_(i) >= theta})) (Eq. 4)
    """
    num_shards = len(scores)
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    weights = compute_score_mass_weights(sorted_scores, tau=tau)
    top1_w = float(weights[0])

    if policy == "broadcast":
        k = num_shards
    elif policy == "fixed":
        k = min(num_shards, max(1, fixed_k))
    elif policy == "score_mass":
        cum_mass = np.cumsum(weights)
        reached = np.nonzero(cum_mass >= theta)[0]
        j = int(reached[0]) + 1 if len(reached) > 0 else num_shards
        k = min(num_shards, max(2, j))
    else:
        raise ValueError(f"Unknown routing policy: {policy}")

    return [int(m) for m in order[:k]], top1_w
