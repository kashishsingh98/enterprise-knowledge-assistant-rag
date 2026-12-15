"""Phase 2 tests: tokenizer, BM25, RRF math, and the hybrid retriever. No network."""
from __future__ import annotations

import math
import shutil
import zlib
from pathlib import Path

import pytest

from src.config import Settings
from src.index import build_index, load_and_chunk, load_index
from src.retrieval.bm25 import BM25Index, tokenize
from src.retrieval.hybrid import HybridRetriever, rrf_fuse

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "documents"


class BagOfWordsEmbeddings:
    """Deterministic stand-in for OpenAI: hashed bag-of-words, so lexically similar texts are close."""

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.query_calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for tok in tokenize(text):
            v[zlib.crc32(tok.encode()) % self.dim] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.query_calls += 1
        return self._vec(text)

    def __call__(self, text):  # Chroma may call the embedding function object directly
        return self._vec(text)


@pytest.fixture(scope="module")
def sample_chunks():
    return load_and_chunk(SAMPLE_DIR, Settings(_env_file=None))[1]


@pytest.fixture(scope="module")
def bm25(sample_chunks):
    return BM25Index.from_chunks(sample_chunks)


@pytest.fixture(scope="module")
def retriever_env(tmp_path_factory):
    base = tmp_path_factory.mktemp("retr")
    cfg = Settings(_env_file=None, documents_dir=base / "docs", storage_dir=base / "storage")
    shutil.copytree(SAMPLE_DIR, cfg.documents_dir, ignore=shutil.ignore_patterns(".*"))
    emb = BagOfWordsEmbeddings()
    build_index(cfg.documents_dir, cfg.storage_dir, cfg=cfg, embeddings=emb, log=lambda _m: None)
    return cfg, emb, load_index(cfg.storage_dir)


# ---- tokenizer ------------------------------------------------------------------------

@pytest.mark.parametrize("text,expected", [
    ("HR-104", ["hr-104", "hr", "104"]),
    ("FIN-210 policy", ["fin-210", "fin", "210", "policy"]),
    ("What is the 401(k) match?", ["401k", "match"]),
    ("$1,500 learning budget", ["1500", "learning", "budget"]),
    ("core hours 10:00 to 16:00", ["core", "hour", "10:00", "16:00"]),
    ("$0.60 per mile", ["0.60", "per", "mile"]),
    ("the employee's days", ["employee", "day"]),
    ("security@acme.example", ["security", "acme.example"]),
])
def test_tokenizer_keeps_identifiers_and_numbers(text, expected):
    assert tokenize(text) == expected


def test_tokenizer_drops_stopwords_and_punctuation_and_folds_plurals():
    assert tokenize("How can I carry forward my leave days?!") == ["carry", "forward", "leave", "day"]
    assert tokenize("") == [] and tokenize("the of and") == []
    assert tokenize("policies") == ["policy"] and tokenize("days") == ["day"]
    assert tokenize("access") == ["access"]  # 'ss' words are not stripped


def test_policy_id_query_matches_both_whole_and_partial_forms():
    assert set(tokenize("HR-104")) >= {"hr-104", "104"}
    assert "104" in tokenize("policy 104")  # a user who types the number alone still matches the id's parts


# ---- BM25 -----------------------------------------------------------------------------

@pytest.mark.parametrize("query,source,section_part", [
    ("HR-104", "Leave_Policy.pdf", "Document control"),
    ("401(k) match", "Benefits_Guide.pdf", "401(k)"),
    ("$1,500 learning budget", "Benefits_Guide.pdf", "Learning"),
    ("$0.60 per mile", "Travel_Policy.pdf", "Mileage"),
    ("Ethics Hotline 1-800-555-0142", "Code_of_Conduct.docx", ""),
    ("cliff vesting", "Benefits_Guide.pdf", "401(k)"),
    ("AcmeTravel portal", "Travel_Policy.pdf", ""),
])
def test_bm25_finds_exact_terms_in_top_results(bm25, sample_chunks, query, source, section_part):
    by_id = {c.chunk_id: c for c in sample_chunks}
    top = [by_id[cid] for cid, _ in bm25.search(query, 3)]
    assert any(c.source == source and section_part in c.section for c in top), [(c.source, c.section) for c in top]


def test_bm25_returns_only_matching_chunks_sorted_and_empty_for_no_overlap(bm25):
    hits = bm25.search("carry forward leave", 10)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True) and all(s > 0 for s in scores)
    assert bm25.search("zzzzqqq xylophone", 10) == []
    assert bm25.search("the of and", 10) == []  # only stopwords


def test_bm25_rejects_empty_corpus():
    with pytest.raises(ValueError):
        BM25Index.from_chunks([])


# ---- RRF ------------------------------------------------------------------------------

def test_rrf_math_matches_hand_calculation():
    fused = dict(rrf_fuse([["a", "b", "c"], ["b", "d", "a"]], k=60))
    assert fused["a"] == pytest.approx(1 / 61 + 1 / 63)
    assert fused["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert fused["c"] == pytest.approx(1 / 63)
    assert fused["d"] == pytest.approx(1 / 62)


def test_rrf_chunk_in_both_lists_beats_single_list_chunk():
    order = [cid for cid, _ in rrf_fuse([["x", "both"], ["y", "both"]], k=60)]
    assert order[0] == "both"   # 1/62 + 1/62 > 1/61


def test_rrf_dedupes_ties_deterministically_and_handles_empty():
    assert rrf_fuse([[], []]) == []
    assert [c for c, _ in rrf_fuse([["a", "a", "a"]])] == ["a"]           # duplicates count once
    assert dict(rrf_fuse([["a", "a"]]))["a"] == pytest.approx(1 / 61)
    assert [c for c, _ in rrf_fuse([["b"], ["a"]])] == ["a", "b"]          # equal score+rank: by id
    assert [c for c, _ in rrf_fuse([["only", "second"]])] == ["only", "second"]


def test_rrf_uses_configured_k():
    assert dict(rrf_fuse([["a"]], k=10))["a"] == pytest.approx(1 / 11)


# ---- hybrid retriever ----------------------------------------------------------------------

def test_retrieve_returns_fused_unique_sorted_candidates_with_one_embedding_call(retriever_env):
    cfg, emb, idx = retriever_env
    r = HybridRetriever(idx, emb, cfg)
    before = emb.query_calls
    res = r.retrieve("How many unused leave days can I carry forward?")
    assert emb.query_calls - before == 1                       # exactly one embedding API call
    ids = [c.chunk.chunk_id for c in res.candidates]
    assert 0 < len(ids) <= cfg.candidate_count and len(ids) == len(set(ids))
    scores = [c.rrf_score for c in res.candidates]
    assert scores == sorted(scores, reverse=True)
    top = res.candidates[0].chunk
    assert top.source == "Leave_Policy.pdf" and "Carry-Forward" in top.section


def test_candidate_ranks_are_consistent_with_raw_lists(retriever_env):
    cfg, emb, idx = retriever_env
    res = HybridRetriever(idx, emb, cfg).retrieve("per diem rate for international travel")
    v_ids = [cid for cid, _ in res.vector_hits]
    b_ids = [cid for cid, _ in res.bm25_hits]
    assert len(v_ids) <= cfg.vector_top_k and len(b_ids) <= cfg.bm25_top_k
    for c in res.candidates:
        cid = c.chunk.chunk_id
        assert c.vector_rank == (v_ids.index(cid) + 1 if cid in v_ids else None)
        assert c.bm25_rank == (b_ids.index(cid) + 1 if cid in b_ids else None)
        assert c.vector_rank or c.bm25_rank                    # every candidate came from at least one retriever
        expected = (1 / (cfg.rrf_k + c.vector_rank) if c.vector_rank else 0) + (
            1 / (cfg.rrf_k + c.bm25_rank) if c.bm25_rank else 0)
        assert c.rrf_score == pytest.approx(expected)
    both = [c for c in res.candidates if c.vector_rank and c.bm25_rank]
    single = [c for c in res.candidates if not (c.vector_rank and c.bm25_rank)]
    if both and single:                                        # found-by-both ranks above single-list at similar depth
        assert res.candidates[0] in both
    assert {"embed", "vector", "bm25"} <= set(res.timings_ms)


def test_exact_identifier_is_recovered_by_bm25_even_when_vectors_miss(retriever_env):
    cfg, emb, idx = retriever_env
    res = HybridRetriever(idx, emb, cfg).retrieve("extension 4357")
    sources = {c.chunk.source for c in res.candidates}
    assert {"IT_Security_Policy.docx", "Company_FAQ.md"} & sources
    assert any(c.bm25_rank and "4357" in c.chunk.text for c in res.candidates)


def test_candidate_count_and_top_k_follow_settings(retriever_env):
    cfg, emb, idx = retriever_env
    small = cfg.model_copy(update={"candidate_count": 3, "vector_top_k": 4, "bm25_top_k": 4})
    res = HybridRetriever(idx, emb, small).retrieve("annual leave entitlement")
    assert len(res.candidates) <= 3 and len(res.vector_hits) <= 4 and len(res.bm25_hits) <= 4


def test_query_with_only_stopwords_still_returns_vector_candidates(retriever_env):
    cfg, emb, idx = retriever_env
    res = HybridRetriever(idx, emb, cfg).retrieve("what is the")
    assert res.bm25_hits == [] and res.query_tokens == []
    assert res.candidates and all(c.bm25_rank is None for c in res.candidates)


def test_mmr_mode_returns_unique_candidates_without_distances(retriever_env):
    cfg, emb, idx = retriever_env
    mmr = cfg.model_copy(update={"use_mmr": True})
    res = HybridRetriever(idx, emb, mmr).retrieve("leave policy")
    ids = [cid for cid, _ in res.vector_hits]
    assert ids and len(ids) == len(set(ids))
    assert all(d is None for _, d in res.vector_hits)
    assert all(c.vector_distance is None for c in res.candidates)


def test_retrieval_is_deterministic(retriever_env):
    cfg, emb, idx = retriever_env
    r = HybridRetriever(idx, emb, cfg)
    a = [c.chunk.chunk_id for c in r.retrieve("health insurance premium").candidates]
    b = [c.chunk.chunk_id for c in r.retrieve("health insurance premium").candidates]
    assert a == b
