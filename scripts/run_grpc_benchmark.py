#!/usr/bin/env python3
"""Launch M local gRPC StorageWorker processes and benchmark concurrent retrieval throughput."""

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from typing import List
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))

from dist_minirag.entities import compute_hub_entities, extract_entities
from dist_minirag.grpc_coordinator import AsyncGrpcCoordinator
from dist_minirag.partitioner import assign_semantic_shards, build_directory


def wait_for_port(port: int, timeout: float = 15.0) -> None:
    import grpc  # type: ignore

    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            ch = grpc.insecure_channel(f"127.0.0.1:{port}")
            grpc.channel_ready_future(ch).result(timeout=0.5)
            ch.close()
            return
        except Exception:
            time.sleep(0.2)
    raise TimeoutError(f"Worker on port {port} did not become ready within {timeout}s")


def materialize_shards(out_dir: str, chunks: List[dict], embeddings: np.ndarray, num_shards: int, balanced: bool) -> str:
    os.makedirs(out_dir, exist_ok=True)
    chunk_ids = [c["chunk_id"] for c in chunks]
    passage_entities = {c["chunk_id"]: extract_entities(c["text"]) for c in chunks}
    hub_entities = sorted(compute_hub_entities(passage_entities, percentile=95.0))
    assignments, _ = assign_semantic_shards(embeddings, num_shards=num_shards, balanced=balanced)
    directory = build_directory(chunk_ids, embeddings, assignments, passage_entities, num_shards=num_shards)

    dir_path = os.path.join(out_dir, "directory.json")
    with open(dir_path, "w", encoding="utf-8") as f:
        json.dump(directory, f)

    for m in range(num_shards):
        s_dir = os.path.join(out_dir, f"worker_{m}")
        os.makedirs(s_dir, exist_ok=True)
        idxs = np.nonzero(assignments == m)[0]
        local_chunks = [chunks[int(i)] for i in idxs]
        local_embs = embeddings[idxs] if len(idxs) > 0 else np.zeros((0, embeddings.shape[1]), dtype=np.float32)
        np.save(os.path.join(s_dir, "embeddings.npy"), local_embs.astype(np.float32))
        with open(os.path.join(s_dir, "shard_meta.json"), "w", encoding="utf-8") as f:
            json.dump({
                "worker_id": m,
                "chunks": local_chunks,
                "passage_entities": {c["chunk_id"]: passage_entities[c["chunk_id"]] for c in local_chunks},
                "hub_entities": hub_entities,
            }, f)
    return dir_path


async def run_closed_loop(
    coord: AsyncGrpcCoordinator,
    queries: List[dict],
    q_embs: np.ndarray,
    clients: int,
    policy: str,
    fixed_k: int,
    delay_ms: float,
) -> dict:
    queue: asyncio.Queue = asyncio.Queue()
    for i, q in enumerate(queries):
        queue.put_nowait((i, q))

    latencies = []
    proto_kibs = []
    fanouts = []

    async def worker_loop():
        while not queue.empty():
            try:
                i, q = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            res = await coord.query(
                query_id=q["id"],
                query_text=q["query"],
                query_vector=q_embs[i],
                policy=policy,
                fixed_k=fixed_k,
                delay_ms=delay_ms,
            )
            latencies.append(res["latency_ms"])
            proto_kibs.append(res["proto_kib"])
            fanouts.append(res["fanout"])
            queue.task_done()

    t0 = time.perf_counter()
    await asyncio.gather(*[worker_loop() for _ in range(clients)])
    wall = max(time.perf_counter() - t0, 1e-6)
    return {
        "clients": clients,
        "policy": policy,
        "qps": round(len(queries) / wall, 2),
        "mean_ms": round(float(np.mean(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
        "avg_fanout": round(float(np.mean(fanouts)), 2),
        "proto_kib": round(float(np.mean(proto_kibs)), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Dist-MiniRAG multi-process gRPC benchmark.")
    parser.add_argument("--num_shards", type=int, default=8)
    parser.add_argument("--clients", type=int, default=4)
    parser.add_argument("--policy", choices=["broadcast", "fixed", "score_mass"], default="fixed")
    parser.add_argument("--fixed_k", type=int, default=5)
    parser.add_argument("--delay_ms", type=float, default=30.0)
    parser.add_argument("--base_port", type=int, default=50051)
    parser.add_argument("--balanced", action="store_true")
    args = parser.parse_args()

    from run_in_memory_demo import build_synthetic_multihop_corpus
    chunks, embs, queries, q_embs = build_synthetic_multihop_corpus()
    shard_root = os.path.join(REPO_ROOT, "runtime_shards", f"m{args.num_shards}")
    dir_path = materialize_shards(shard_root, chunks, embs, args.num_shards, args.balanced)

    env = os.environ.copy()
    env.update({"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
    env["PYTHONPATH"] = os.path.join(REPO_ROOT, "src")

    procs = []
    try:
        for m in range(args.num_shards):
            p = subprocess.Popen(
                [
                    sys.executable, "-m", "dist_minirag.grpc_worker",
                    "--shard_dir", os.path.join(shard_root, f"worker_{m}"),
                    "--port", str(args.base_port + m),
                ],
                env=env,
            )
            procs.append(p)
        for m in range(args.num_shards):
            wait_for_port(args.base_port + m)

        coord = AsyncGrpcCoordinator(dir_path, base_port=args.base_port)
        summary = asyncio.run(
            run_closed_loop(coord, queries, q_embs, args.clients, args.policy, args.fixed_k, args.delay_ms)
        )
        print("gRPC Benchmark Summary:", json.dumps(summary, indent=2))
    finally:
        for p in procs:
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=3)


if __name__ == "__main__":
    main()
