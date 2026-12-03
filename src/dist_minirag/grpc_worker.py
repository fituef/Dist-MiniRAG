"""gRPC StorageWorker process serving one semantic shard (Stages I-III)."""

import argparse
from concurrent import futures
import json
import os
import sys
import time
import numpy as np

from .local_index import LocalShardIndex


def _import_proto():
    proto_gen = os.path.abspath(os.path.join(os.path.dirname(__file__), "proto_gen"))
    if proto_gen not in sys.path:
        sys.path.insert(0, proto_gen)
    import dist_minirag_pb2 as pb2  # type: ignore
    import dist_minirag_pb2_grpc as pb2_grpc  # type: ignore
    return pb2, pb2_grpc


def serve_worker(shard_dir: str, port: int, max_workers: int = 8) -> None:
    import grpc  # type: ignore

    pb2, pb2_grpc = _import_proto()

    with open(os.path.join(shard_dir, "shard_meta.json"), "r", encoding="utf-8") as f:
        meta = json.load(f)
    embeddings = np.load(os.path.join(shard_dir, "embeddings.npy"))

    local_idx = LocalShardIndex(
        worker_id=meta["worker_id"],
        chunks=meta["chunks"],
        embeddings=embeddings,
        passage_entities=meta["passage_entities"],
        hub_entities=set(meta.get("hub_entities", [])),
    )

    class StorageWorkerServicer(pb2_grpc.StorageWorkerServicer):
        def LocalSearch(self, request, context):
            t0 = time.perf_counter()
            q_vec = np.asarray(request.query_vector, dtype=np.float32)
            hits = local_idx.search(
                query_vector=q_vec,
                query_entities=list(request.query_entities),
                top_k=max(1, request.top_k),
                use_graph=bool(request.use_graph),
                b1=float(request.bonus_hop1),
                b2=float(request.bonus_hop2),
                prune_hubs=bool(request.prune_hubs),
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return pb2.SearchResponse(
                worker_id=local_idx.worker_id,
                passages=[
                    pb2.ScoredPassage(
                        chunk_id=h.chunk_id,
                        score=h.score,
                        text=h.text,
                        worker_id=h.worker_id,
                        is_replica=h.is_replica,
                    )
                    for h in hits
                ],
                local_search_ms=elapsed_ms,
            )

        def HealthCheck(self, request, context):
            num_rep = sum(1 for c in meta["chunks"] if c.get("is_replica", False))
            return pb2.WorkerStats(
                worker_id=local_idx.worker_id,
                num_primary_passages=len(meta["chunks"]) - num_rep,
                num_replicas=num_rep,
                num_entities=len(local_idx.entity_to_indices),
                index_bytes=float(embeddings.nbytes),
            )

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    pb2_grpc.add_StorageWorkerServicer_to_server(StorageWorkerServicer(), server)
    server.add_insecure_port(f"127.0.0.1:{port}")
    server.start()
    server.wait_for_termination()


def main() -> None:
    parser = argparse.ArgumentParser(description="Start one Dist-MiniRAG gRPC StorageWorker.")
    parser.add_argument("--shard_dir", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--max_workers", type=int, default=8)
    args = parser.parse_args()
    serve_worker(args.shard_dir, args.port, args.max_workers)


if __name__ == "__main__":
    main()
