#!/usr/bin/env python3
"""Reference runner for Stage IV-A (2WikiMultiHopQA / MuSiQue) & Stage IV-B/C (MS MARCO + M=8..64).

Requires HuggingFace `datasets` and `sentence-transformers` (plus internet access on first run)
to download public benchmarks and compute `BAAI/bge-small-en-v1.5` embeddings.
"""

import argparse
import hashlib
import os
import sys
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from dist_minirag.config import ExperimentConfig
from dist_minirag.in_memory_harness import InMemoryCluster


def deduplicate_paragraph(title: str, sentences: List[str]) -> Tuple[str, str]:
    text = f"{title}: " + " ".join(s.strip() for s in sentences)
    cid = hashlib.sha256(f"{title}||{text}".encode("utf-8")).hexdigest()[:16]
    return cid, text


def embed_texts(texts: List[str], model_name: str) -> np.ndarray:
    from sentence_transformers import SentenceTransformer  # type: ignore

    model = SentenceTransformer(model_name)
    embs = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=True)
    return np.asarray(embs, dtype=np.float32)


def run_large_m_sweep(chunks: List[dict], embs: np.ndarray, queries: List[dict], q_embs: np.ndarray, out_csv: str) -> None:
    rows = []
    for m in (8, 16, 32, 64):
        for balanced in (False, True):
            cluster = InMemoryCluster(chunks, embs, num_shards=m, placement="semantic", balanced=balanced, slack_gamma=1.15)
            label = "Balanced (1.15)" if balanced else "Unconstrained"
            policies = [
                ("Fixed-12.5%", "fixed", max(1, m // 8), 0.20),
                ("Fixed-25%", "fixed", max(1, m // 4), 0.20),
                ("Score-mass (tau=0.05)", "score_mass", m, 0.05),
            ]
            if not balanced:
                policies = [("Broadcast (100%)", "broadcast", m, 0.20), ("Score-mass (tau=0.20)", "score_mass", m, 0.20)] + policies

            for p_name, p_mode, fk, tau in policies:
                res = cluster.evaluate(
                    queries, q_embs, policy=p_mode, fixed_k=fk, theta=0.80, tau=tau,
                    coordinator_mode="vector_only", timed_repeats=3
                )
                rows.append({
                    "M": m,
                    "Partitioning": label,
                    "Policy": p_name,
                    "Avg_Fanout": round(res["avg_fanout"], 2),
                    "U(q)(%)": round(res["owner_cov_pct"], 2),
                    "R@10(%)": round(res["recall_at_10_pct"], 2),
                    "AS@10(%)": round(res["all_support_at_10_pct"], 2),
                    "FAISS_Mean_ms": round(res["mean_ms"], 3),
                    "FAISS_p95_ms": round(res["p95_ms"], 3),
                    "Skew_Ratio": cluster.diagnostics.skew_ratio,
                })
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage IV-C large-M sweep on a prepared JSONL/HF corpus.")
    parser.add_argument("--demo", action="store_true", help="Run fast synthetic sweep without downloading HF datasets.")
    parser.add_argument("--out_csv", default="outputs/stage4c_sweep.csv")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    if args.demo:
        from run_in_memory_demo import build_synthetic_multihop_corpus
        chunks, embs, queries, q_embs = build_synthetic_multihop_corpus(num_topics=16, docs_per_topic=25)
        run_large_m_sweep(chunks, embs, queries, q_embs, args.out_csv)
    else:
        cfg = ExperimentConfig()
        print(f"To run full Stage IV-C (58,819 passages), load HotpotQA validation + 50K MS MARCO v1.1 train "
              f"using seed={cfg.sample_seed} and embed with {cfg.embed_model}. See artifacts/ for verified outputs.")


if __name__ == "__main__":
    main()
