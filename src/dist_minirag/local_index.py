"""Local shard exact inner-product search, optional calibrated graph expansion, and global max-score fusion."""

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Set, Tuple
import numpy as np

try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False


@dataclass
class CandidateHit:
    chunk_id: str
    score: float
    text: str
    worker_id: int
    is_replica: bool = False


class LocalShardIndex:
    """Single-worker exact FAISS IndexFlatIP (with NumPy exact fallback) + lexical entity graph."""

    def __init__(
        self,
        worker_id: int,
        chunks: List[Dict],
        embeddings: np.ndarray,
        passage_entities: Dict[str, List[str]],
        hub_entities: Optional[Set[str]] = None,
    ):
        self.worker_id = worker_id
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32)
        self.dim = self.embeddings.shape[1] if len(self.embeddings) > 0 else 0
        self.cid_to_idx: Dict[str, int] = {c["chunk_id"]: i for i, c in enumerate(chunks)}
        self.hub_entities: Set[str] = set(hub_entities) if hub_entities else set()

        # Entity <-> Chunk local adjacency maps
        self.entity_to_indices: Dict[str, List[int]] = defaultdict(list)
        self.idx_to_entities: List[List[str]] = []
        for idx, ch in enumerate(chunks):
            ents = list(dict.fromkeys(passage_entities.get(ch["chunk_id"], ch.get("entities", []))))
            self.idx_to_entities.append(ents)
            for e in ents:
                self.entity_to_indices[e].append(idx)

        self._faiss_index = None
        if _HAS_FAISS and len(self.embeddings) > 0:
            self._faiss_index = faiss.IndexFlatIP(self.dim)
            self._faiss_index.add(self.embeddings)

    def search(
        self,
        query_vector: np.ndarray,
        query_entities: Optional[Iterable[str]] = None,
        top_k: int = 10,
        use_graph: bool = False,
        b1: float = 0.02,
        b2: float = 0.01,
        prune_hubs: bool = True,
    ) -> List[CandidateHit]:
        """Retrieve local top-K candidates with optional 1-hop / 2-hop non-cumulative graph bonuses."""
        n = len(self.chunks)
        if n == 0:
            return []

        q_vec = query_vector.astype(np.float32)
        dense_k = min(2 * top_k, n)

        if self._faiss_index is not None:
            scores_arr, indices_arr = self._faiss_index.search(q_vec.reshape(1, -1), dense_k)
            dense_pairs = [
                (int(idx), float(sc))
                for idx, sc in zip(indices_arr[0], scores_arr[0])
                if idx >= 0
            ]
        else:
            all_scores = self.embeddings @ q_vec
            top_idx = np.argsort(-all_scores, kind="mergesort")[:dense_k]
            dense_pairs = [(int(idx), float(all_scores[idx])) for idx in top_idx]

        # Candidate score dictionary keyed by local index
        cand_scores: Dict[int, float] = {idx: sc for idx, sc in dense_pairs}

        if use_graph and query_entities:
            q_ents = [e.lower() for e in query_entities]
            if prune_hubs and self.hub_entities:
                q_ents = [e for e in q_ents if e not in self.hub_entities]

            hop1_indices: Set[int] = set()
            for e in q_ents:
                for idx in self.entity_to_indices.get(e, ()):
                    hop1_indices.add(idx)

            hop2_indices: Set[int] = set()
            for idx in hop1_indices:
                for neighbor_e in self.idx_to_entities[idx]:
                    if prune_hubs and neighbor_e in self.hub_entities:
                        continue
                    for idx2 in self.entity_to_indices.get(neighbor_e, ()):
                        if idx2 not in hop1_indices:
                            hop2_indices.add(idx2)

            # Non-cumulative bounded bonus b(q, c) in {b1, b2, 0} added to exact inner product
            for idx in hop1_indices:
                base_sc = cand_scores.get(idx)
                if base_sc is None:
                    base_sc = float(np.dot(self.embeddings[idx], q_vec))
                cand_scores[idx] = base_sc + b1

            for idx in hop2_indices:
                base_sc = cand_scores.get(idx)
                if base_sc is None:
                    base_sc = float(np.dot(self.embeddings[idx], q_vec))
                cand_scores[idx] = base_sc + b2

        # Deterministic tie-breaking by chunk_id
        ranked = sorted(
            cand_scores.items(),
            key=lambda kv: (-kv[1], self.chunks[kv[0]]["chunk_id"]),
        )[:top_k]

        return [
            CandidateHit(
                chunk_id=self.chunks[idx]["chunk_id"],
                score=float(sc),
                text=self.chunks[idx]["text"],
                worker_id=self.worker_id,
                is_replica=bool(self.chunks[idx].get("is_replica", False)),
            )
            for idx, sc in ranked
        ]


def global_max_score_fusion(
    worker_results: Iterable[List[CandidateHit]],
    top_k: int = 10,
) -> List[CandidateHit]:
    """Merge local top-K lists by chunk_id retaining maximum score per distinct ID."""
    best: Dict[str, CandidateHit] = {}
    for hits in worker_results:
        for h in hits:
            prev = best.get(h.chunk_id)
            if prev is None or h.score > prev.score:
                best[h.chunk_id] = h

    ranked = sorted(best.values(), key=lambda h: (-h.score, h.chunk_id))
    return ranked[:top_k]
