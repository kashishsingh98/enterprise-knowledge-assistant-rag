"""Shared pydantic schemas. More models (rerank, verification, RAG response) arrive in later phases."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    """One retrievable unit of text with the metadata needed for citations."""

    chunk_id: str
    source: str                      # path relative to the documents folder, POSIX style
    doc_title: str
    doc_id: str | None = None        # e.g. "HR-104"
    section: str = "Document control"  # e.g. "3. Carry-Forward and Encashment > 3.1 Carry-forward rules"
    page: int | None = None          # 1-based; None for formats without pages (DOCX, MD, TXT)
    chunk_index: int = 0             # position within the document
    text: str = Field(min_length=1)

    def embed_text(self) -> str:
        """Text that is embedded and BM25-indexed: content prefixed with its document and section."""
        head = f"{self.doc_title} ({self.doc_id})" if self.doc_id else self.doc_title
        return f"{head} | {self.section}\n{self.text}"

    def citation_label(self) -> str:
        loc = f"page {self.page}" if self.page is not None else self.section.split(" > ")[0]
        return f"{self.source}, {loc}"


class Candidate(BaseModel):
    """A chunk produced by hybrid retrieval, with the evidence for why it ranked where it did."""

    chunk: Chunk
    rrf_score: float
    vector_rank: int | None = None       # 1-based rank in the vector list; None if not retrieved by vector
    vector_distance: float | None = None  # cosine distance (lower = closer); None under MMR or if absent
    bm25_rank: int | None = None
    bm25_score: float | None = None


class RetrievalResult(BaseModel):
    """Output of one hybrid retrieval: the fused candidates plus the raw per-retriever lists."""

    query: str
    candidates: list[Candidate]
    vector_hits: list[tuple[str, float | None]] = Field(default_factory=list)  # (chunk_id, distance), best first
    bm25_hits: list[tuple[str, float]] = Field(default_factory=list)           # (chunk_id, score), best first
    query_tokens: list[str] = Field(default_factory=list)
    timings_ms: dict[str, float] = Field(default_factory=dict)


# ---- reranking ----------------------------------------------------------------------------

class ChunkScore(BaseModel):
    """One relevance judgement returned by the reranking LLM."""

    id: str = Field(description="The passage label exactly as given, e.g. 'C3'.")
    score: int = Field(ge=0, le=10, description="Relevance of the passage to the question, 0 (irrelevant) to 10.")


class RerankOutput(BaseModel):
    """Structured output of the single batched rerank call."""

    scores: list[ChunkScore] = Field(description="One entry per passage.")


class ScoredCandidate(BaseModel):
    candidate: Candidate
    score: float


class RerankSelection(BaseModel):
    """Result of reranking plus the grounding-gate decision.

    status:
      ok           - at least one chunk passed the policy; `kept` is the final context
      no_relevant  - the reranker ran, but nothing was relevant enough (answer: not found)
      failed       - the reranker could not produce valid scores after a retry (fail closed)
    """

    status: Literal["ok", "no_relevant", "failed"]
    kept: list[ScoredCandidate] = Field(default_factory=list)
    scored: list[ScoredCandidate] = Field(default_factory=list)  # every candidate, best first
    unknown_ids: list[str] = Field(default_factory=list)          # ids returned by the model that we did not send
    sanitized: list[str] = Field(default_factory=list)            # sentences removed by the injection guard
    attempts: int = 0
    error: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0


# ---- answers ------------------------------------------------------------------------------

class SourceCard(BaseModel):
    """One cited source, shown under an answer. `n` is the citation number used inside the answer text."""

    n: int
    source: str
    page: int | None = None
    section: str
    excerpt: str
    chunk_id: str


class RAGResponse(BaseModel):
    answer: str
    sources: list[SourceCard] = Field(default_factory=list)
    original_query: str
    standalone_query: str
    status: Literal["answered", "not_found", "retrieval_failed", "verification_failed", "chitchat", "clarify"]
    grounded: bool | None = None   # True = verified against the sources; False = limited to verified content; None = check disabled
    repaired: bool = False         # a regeneration (or rebuild from confirmed claims) was needed
    limited: bool = False          # answer rebuilt from verifier-confirmed claims only
    diagnostics: dict = Field(default_factory=dict)  # stage timings, ranks, scores, call counts; shown only in debug mode


# ---- groundedness verification ------------------------------------------------------------------

Verdict = Literal["supported", "partially_supported", "unsupported", "not_verifiable"]


class ClaimVerdict(BaseModel):
    claim: str = Field(description="One factual claim, copied VERBATIM from the answer without citation markers.")
    verdict: Verdict = Field(description="supported | partially_supported | unsupported | not_verifiable")
    supporting_blocks: list[int] = Field(default_factory=list,
                                         description="Numbers of the CITED context blocks that actually support the claim.")
    reason: str = Field(default="", description="At most 15 words.")


class VerifyOutput(BaseModel):
    claims: list[ClaimVerdict]


class VerificationResult(BaseModel):
    status: Literal["ok", "failed"]
    claims: list[ClaimVerdict] = Field(default_factory=list)
    attempts: int = 0
    error: str | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
