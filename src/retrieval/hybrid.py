"""Hybrid retrieval: vector search + BM25, merged with Reciprocal Rank Fusion (RRF).

RRF scores a chunk by sum over retrievers of 1 / (k + rank). It uses ranks only, so the incomparable
raw scales (cosine distance vs BM25) never need normalising, and a chunk found by BOTH retrievers
outranks one found by a single retriever at a similar rank.
"""
from __future__ import annotations

import time
from collections.abc import Sequence

from src.config import Settings, settings as default_settings
from src.index import LoadedIndex, open_vectorstore
from src.models import Candidate, Chunk, RetrievalResult
from src.retrieval.bm25 import BM25Index, tokenize


def rrf_fuse(rank_lists: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Fuse ranked id lists. Returns (id, score) best first.

    Duplicates inside one list count once (first occurrence). Ties break by best rank in any list, then id,
    so results are deterministic.
    """
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    for ranked in rank_lists:
        seen: set[str] = set()
        rank = 0
        for cid in ranked:
            if cid in seen:
                continue
            seen.add(cid)
            rank += 1
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            best_rank[cid] = min(best_rank.get(cid, rank), rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], best_rank[kv[0]], kv[0]))


class HybridRetriever:
    def __init__(self, index: LoadedIndex, embeddings, cfg: Settings | None = None) -> None:
        self.cfg = cfg or default_settings
        self.embeddings = embeddings
        self.chunks: list[Chunk] = index.load_chunks()
        self.by_id: dict[str, Chunk] = {c.chunk_id: c for c in self.chunks}
        self.bm25 = BM25Index.from_chunks(self.chunks)
        self.vectorstore = open_vectorstore(index, embeddings)

    def _vector_search(self, query_vec: list[float]) -> list[tuple[str, float | None]]:
        k = self.cfg.vector_top_k
        if self.cfg.use_mmr:
            docs = self.vectorstore.max_marginal_relevance_search_by_vector(query_vec, k=k, fetch_k=max(3 * k, 20))
            return [(d.metadata["chunk_id"], None) for d in docs]
        pairs = self.vectorstore.similarity_search_by_vector_with_relevance_scores(query_vec, k=k)
        return [(d.metadata["chunk_id"], float(dist)) for d, dist in pairs]

    def retrieve(self, query: str) -> RetrievalResult:
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        query_vec = self.embeddings.embed_query(query)  # the single embedding API call of retrieval
        timings["embed"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        vector_hits = [(cid, d) for cid, d in self._vector_search(query_vec) if cid in self.by_id]
        timings["vector"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        bm25_hits = [(cid, s) for cid, s in self.bm25.search(query, self.cfg.bm25_top_k) if cid in self.by_id]
        timings["bm25"] = (time.perf_counter() - t0) * 1000

        v_rank = {cid: i for i, (cid, _) in enumerate(vector_hits, 1)}
        v_dist = {cid: d for cid, d in vector_hits}
        b_rank = {cid: i for i, (cid, _) in enumerate(bm25_hits, 1)}
        b_score = {cid: s for cid, s in bm25_hits}

        fused = rrf_fuse([[c for c, _ in vector_hits], [c for c, _ in bm25_hits]], self.cfg.rrf_k)
        candidates = [
            Candidate(
                chunk=self.by_id[cid], rrf_score=score,
                vector_rank=v_rank.get(cid), vector_distance=v_dist.get(cid),
                bm25_rank=b_rank.get(cid), bm25_score=b_score.get(cid),
            )
            for cid, score in fused[: self.cfg.candidate_count]
        ]
        return RetrievalResult(
            query=query, candidates=candidates, vector_hits=vector_hits, bm25_hits=bm25_hits,
            query_tokens=tokenize(query), timings_ms=timings,
        )
