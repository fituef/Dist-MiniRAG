"""Retrieval, answer, primary-owner coverage, and paired bootstrap CI metrics."""

from collections import Counter
import re
import string
from typing import Dict, Iterable, List, Sequence, Set, Tuple
import numpy as np


def compute_query_retrieval_metrics(
    retrieved_ids: Sequence[str],
    gold_ids: Set[str],
    owner_map: Dict[str, int],
    contacted_shards: Set[int],
    k: int = 10,
) -> Dict[str, float]:
    """Compute Recall@K, All-Support@K, MRR, U(q), routing omission, and post-routing ranking loss."""
    top_ids = list(retrieved_ids[:k])
    top_set = set(top_ids)
    n_gold = len(gold_ids)

    if n_gold == 0:
        return {
            "recall_at_k": 0.0,
            "all_support_at_k": 0.0,
            "mrr": 0.0,
            "owner_cov_u": 0.0,
            "routing_omission": 0.0,
            "post_routing_ranking_loss": 0.0,
        }

    recall = len(gold_ids.intersection(top_set)) / n_gold
    all_support = 1.0 if gold_ids.issubset(top_set) else 0.0

    mrr = 0.0
    for rank, cid in enumerate(top_ids, start=1):
        if cid in gold_ids:
            mrr = 1.0 / rank
            break

    covered = sum(1 for cid in gold_ids if owner_map.get(cid) in contacted_shards)
    owner_cov_u = covered / n_gold

    # Exact decomposition: 1 - Recall@K = (1 - U(q)) + (U(q) - Recall@K)
    routing_omission = 1.0 - owner_cov_u
    post_routing_ranking_loss = max(0.0, owner_cov_u - recall)

    return {
        "recall_at_k": recall,
        "all_support_at_k": all_support,
        "mrr": mrr,
        "owner_cov_u": owner_cov_u,
        "routing_omission": routing_omission,
        "post_routing_ranking_loss": post_routing_ranking_loss,
    }


def normalize_answer(text: str) -> str:
    """Standard HotpotQA / 2WikiMultiHopQA / MuSiQue answer normalization."""
    s = text.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = " ".join(s.split())
    return s


def compute_em_f1(prediction: str, ground_truth: str) -> Tuple[float, float]:
    """Compute normalized Exact Match and token F1 with strict yes/no/noanswer check."""
    pred_norm = normalize_answer(prediction)
    gold_norm = normalize_answer(ground_truth)

    if pred_norm in {"yes", "no", "noanswer"} and pred_norm != gold_norm:
        return 0.0, 0.0
    if gold_norm in {"yes", "no", "noanswer"} and pred_norm != gold_norm:
        return 0.0, 0.0

    em = 1.0 if pred_norm == gold_norm else 0.0
    pred_tokens = pred_norm.split()
    gold_tokens = gold_norm.split()
    if not pred_tokens or not gold_tokens:
        return em, float(pred_tokens == gold_tokens)

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return em, 0.0

    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    f1 = 2 * precision * recall / (precision + recall)
    return em, f1


def paired_bootstrap_ci(
    values_a: Sequence[float],
    values_b: Sequence[float],
    num_resamples: int = 2000,
    seed: int = 2026,
    scale: float = 100.0,
) -> Tuple[float, float, float]:
    """Compute mean paired difference (A - B) and pointwise 95% percentile bootstrap CI."""
    a = np.asarray(values_a, dtype=np.float64)
    b = np.asarray(values_b, dtype=np.float64)
    if a.shape != b.shape or len(a) == 0:
        raise ValueError("values_a and values_b must be non-empty arrays of equal length.")

    diffs = (a - b) * scale
    point_est = float(np.mean(diffs))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diffs), size=(num_resamples, len(diffs)))
    boot_means = np.mean(diffs[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return point_est, float(lo), float(hi)
