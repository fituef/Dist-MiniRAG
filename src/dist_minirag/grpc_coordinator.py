"""Asynchronous gRPC coordinator with selective routing and controlled delay emulation."""

import asyncio
import json
import os
import sys
import time
from typing import Any, Dict, List, Sequence, Tuple
import numpy as np

from .entities import match_query_entities_in_vocab
from .local_index import CandidateHit, global_max_score_fusion
from .routing import score_shards, select_shards


def _import_proto():
    proto_gen = os.path.abspath(os.path.join(os.path.dirname(__file__), "proto_gen"))
    if proto_gen not in sys.path:
        sys.path.insert(0, proto_gen)
    import dist_minirag_pb2 as pb2  # type: ignore
    import dist_minirag_pb2_grpc as pb2_grpc  # type: ignore
    return pb2, pb2_grpc


class AsyncGrpcCoordinator:
    """Async gRPC coordinator (grpc.aio) matching Algorithm 1 in the paper."""

    def __init__(self, directory_path: str, base_port: int = 50051):
        with open(directory_path, "r", encoding="utf-8") as f:
            self.directory = json.load(f)
        self.num_shards = len(self.directory)
        self.base_port = base_port
        self.centroids = np.array([d["centroid"] for d in self.directory], dtype=np.float32)
        self.shard_entity_sets = [set(d["top_entities"]) for d in self.directory]
        self.vocab = sorted({e for s in self.shard_entity_sets for e in s})

    async def _call_worker(
        self,
        worker_id: int,
        request,
        delay_ms: float,
    ) -> Tuple[List[CandidateHit], int]:
        import grpc  # type: ignore
        _, pb2_grpc = _import_proto()

        if delay_ms > 0:
            await asyncio.sleep(delay_ms / 1000.0)

        req_bytes = request.ByteSize()
        port = self.base_port + worker_id
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as ch:
            stub = pb2_grpc.StorageWorkerStub(ch)
            resp = await stub.LocalSearch(request)
        resp_bytes = resp.ByteSize()

        hits = [
            CandidateHit(
                chunk_id=p.chunk_id,
                score=float(p.score),
                text=p.text,
                worker_id=int(p.worker_id),
                is_replica=bool(p.is_replica),
            )
            for p in resp.passages
        ]
        return hits, req_bytes + resp_bytes

    async def query(
        self,
        query_id: str,
        query_text: str,
        query_vector: np.ndarray,
        policy: str = "fixed",
        fixed_k: int = 5,
        theta: float = 0.80,
        tau: float = 0.20,
        coordinator_mode: str = "unbounded",
        entity_weight: float = 0.35,
        use_graph: bool = False,
        b1: float = 0.10,
        b2: float = 0.05,
        prune_hubs: bool = False,
        top_k: int = 10,
        delay_ms: float = 30.0,
    ) -> Dict[str, Any]:
        pb2, _ = _import_proto()
        t0 = time.perf_counter()

        q_entities = match_query_entities_in_vocab(query_text, self.vocab)
        scores = score_shards(
            query_vector,
            q_entities,
            self.centroids,
            self.shard_entity_sets,
            coordinator_mode=coordinator_mode,
            entity_weight=entity_weight,
        )
        selected, top1_w = select_shards(scores, policy=policy, fixed_k=fixed_k, theta=theta, tau=tau)

        req = pb2.SearchRequest(
            query_id=query_id,
            query_text=query_text,
            query_vector=query_vector.tolist(),
            query_entities=q_entities,
            top_k=top_k,
            use_graph=use_graph,
            bonus_hop1=b1,
            bonus_hop2=b2,
            prune_hubs=prune_hubs,
        )
        responses = await asyncio.gather(*[self._call_worker(m, req, delay_ms) for m in selected])
        worker_lists = [hits for hits, _ in responses]
        total_proto_bytes = sum(n_bytes for _, n_bytes in responses)
        fused = global_max_score_fusion(worker_lists, top_k=top_k)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        return {
            "query_id": query_id,
            "selected_workers": selected,
            "fanout": len(selected),
            "top1_w": top1_w,
            "passages": fused,
            "proto_kib": total_proto_bytes / 1024.0,
            "latency_ms": elapsed_ms,
        }
