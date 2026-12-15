"""Orchestration: intent routing -> condense -> hybrid retrieve -> LLM rerank (+ grounding gate) -> answer -> citation check.

then groundedness verification with at most ONE repair.

API calls per question (including the query embedding):
  standalone answered, verified first time : embed + rerank + answer + verify          = 4
  follow-up answered                       : + condense                                = 5
  answered after repair                    : + regenerate + re-verify                  = 6 / 7
  not found at the gate                    : embed + rerank (+ scope check)            = 2 (+1) (3 on a follow-up)
  greeting / thanks / unclear input        : answered by the intent router             = 0
  each rerank/verify retry                 : +1
"""
from __future__ import annotations

import re
import time

from src.citations import CitationCheck, build_sources, check_citations, strip_invalid_citations
from src.config import Settings, settings as default_settings
from src.grounding import GroundingVerifier, assess, auto_cite, compose_from_confirmed
from src.index import LoadedIndex, make_embeddings
from src.llm import make_chat_model, token_usage
from src.memory import ConversationMemory
from src.models import RAGResponse
from src.router import OUT_OF_SCOPE_MESSAGE, SCOPE_SYSTEM, classify_intent, parse_scope
from src.telemetry import QueryLogger, build_error_record, build_record, stage_breakdown, total_cost
from src.prompts import (
    ANSWER_SYSTEM, CONDENSE_SYSTEM, NOT_FOUND_MESSAGE, NOT_FOUND_SENTINEL, RETRIEVAL_FAILED_MESSAGE,
    PARTIAL_NOTE, VERIFICATION_FAILED_MESSAGE, build_answer_user, build_condense_user, build_context, build_repair_suffix,
)

MAX_QUESTION_CHARS = 2000


def _norm(s: str) -> str:
    return " ".join(s.lower().strip().rstrip("?.! ").split())


class RAGChain:
    def __init__(self, index: LoadedIndex, cfg: Settings | None = None, *, memory: ConversationMemory | None = None,
                 retriever=None, reranker=None, chat_llm=None, embeddings=None, verifier=None,
                 logger: QueryLogger | None = None) -> None:
        """Dependencies are injectable so every branch can be tested without the network.
        `logger` is explicit: pass `default_logger()` to write logs/queries.jsonl; None (the default) logs nothing."""
        self.cfg = cfg or default_settings
        self.index = index
        self.memory = memory or ConversationMemory(self.cfg.memory_window_turns)
        self.memory.bind(index.index_id)
        self._retriever = retriever
        self._reranker = reranker
        self._chat = chat_llm
        self._embeddings = embeddings
        self._verifier = verifier
        self.logger = logger

    # lazy construction keeps imports and API-key checks out of tests that inject fakes
    @property
    def retriever(self):
        if self._retriever is None:
            from src.retrieval.hybrid import HybridRetriever
            self._embeddings = self._embeddings or make_embeddings(self.cfg)
            self._retriever = HybridRetriever(self.index, self._embeddings, self.cfg)
        return self._retriever

    @property
    def reranker(self):
        if self._reranker is None:
            from src.retrieval.reranker import LLMReranker
            self._reranker = LLMReranker(cfg=self.cfg)
        return self._reranker

    @property
    def verifier(self):
        if self._verifier is None:
            self._verifier = GroundingVerifier(cfg=self.cfg)
        return self._verifier

    @property
    def chat(self):
        if self._chat is None:
            self._chat = make_chat_model(self.cfg)
        return self._chat

    def reset(self) -> None:
        self.memory.reset()

    # ---- stages ------------------------------------------------------------------------------

    @staticmethod
    def _count(diag: dict, stage: str, n: int = 1) -> None:
        """Count API calls in total and per stage (condense, retrieve, rerank, answer, verify, repair, reverify)."""
        diag["api_calls"] += n
        diag["calls"][stage] = diag["calls"].get(stage, 0) + n

    def _condense(self, question: str, diag: dict) -> str:
        """Rewrite a follow-up into a standalone question. Skipped when there is no history. On any failure or odd
        output we fall back to the original question: retrieval still works, it is just less context-aware."""
        if len(self.memory) == 0:
            diag["condense"] = "skipped (no history)"
            return question
        t0 = time.perf_counter()
        try:
            msg = self.chat.invoke([("system", CONDENSE_SYSTEM),
                                    ("human", build_condense_user(self.memory.format_history(), question))])
            self._count(diag, "condense")
            diag["tokens"]["condense"] = token_usage(msg)
            text = (msg.content or "").strip().strip('"').strip()
        except Exception as e:  # noqa: BLE001 - degrade gracefully, but say so in diagnostics
            self._count(diag, "condense")
            diag["condense"] = f"failed ({type(e).__name__}); used original question"
            return question
        finally:
            diag["timings_ms"]["condense"] = (time.perf_counter() - t0) * 1000
        if not text or "\n" in text or len(text) > max(300, 3 * len(question)):
            diag["condense"] = "rejected odd output; used original question"
            return question
        if _norm(text) == _norm(question):
            diag["condense"] = "unchanged (already standalone)"
            return question
        diag["condense"] = "rewritten"
        return text

    def _is_general_question(self, standalone: str, diag: dict) -> bool:
        """Only on the not-found path: is this a general-knowledge question rather than an undocumented company one?
        Any failure means "company", i.e. the ordinary not-found message (never worse than before)."""
        if not self.cfg.enable_scope_check:
            return False
        t0 = time.perf_counter()
        try:
            msg = self.chat.invoke([("system", SCOPE_SYSTEM), ("human", f"Message: {standalone}\n\nOne word:")])
            self._count(diag, "scope")
            diag["tokens"]["scope"] = token_usage(msg)
            return parse_scope(msg.content or "") == "general"
        except Exception as e:  # noqa: BLE001
            self._count(diag, "scope")
            diag["scope"] = f"failed ({type(e).__name__})"
            return False
        finally:
            diag["timings_ms"]["scope"] = (time.perf_counter() - t0) * 1000

    def _respond(self, status: str, answer: str, original: str, standalone: str, diag: dict, sources=None, *,
                 grounded: bool | None = None, repaired: bool = False, limited: bool = False) -> RAGResponse:
        """The single exit for every question: finalises timings, cost and the log line."""
        diag["total_ms"] = (time.perf_counter() - diag.pop("_t0")) * 1000
        diag["stages"] = stage_breakdown(diag, self.cfg)
        diag["cost_usd"] = total_cost(diag["stages"])[0]
        resp = RAGResponse(answer=answer, sources=sources or [], original_query=original, standalone_query=standalone,
                           status=status, grounded=grounded, repaired=repaired, limited=limited, diagnostics=diag)
        if self.logger is not None:
            self.logger.write(build_record(resp, self.cfg, self.index.index_id))
        return resp

    # ---- main entry --------------------------------------------------------------------------

    def ask(self, question: str) -> RAGResponse:
        question = (question or "").strip()
        if not question:
            raise ValueError("Please enter a question.")
        if len(question) > MAX_QUESTION_CHARS:
            raise ValueError(f"Question is too long ({len(question)} characters; the limit is {MAX_QUESTION_CHARS}).")
        diag: dict = {"_t0": time.perf_counter(), "api_calls": 0, "calls": {}, "timings_ms": {}, "tokens": {}}
        try:
            if self.cfg.enable_intent_routing:
                intent = classify_intent(question, has_history=len(self.memory) > 0)
                diag["intent"] = intent.label
                if intent.reply is not None:  # greeting / small talk / unclear: fixed reply, no API call, nothing remembered
                    diag["router_rule"] = intent.rule
                    status = "clarify" if intent.label == "unclear" else "chitchat"
                    return self._respond(status, intent.reply, question, question, diag)
                question = intent.question or question  # a leading "Hi," / "Thanks!" is dropped before the pipeline
            else:
                diag["intent"] = "knowledge_question"
            return self._run(question, diag)
        except Exception as e:  # noqa: BLE001 - record the failure (class name only), then let the caller handle it
            if self.logger is not None:
                self.logger.write(build_error_record(e, diag, self.cfg, self.index.index_id, len(question)))
            raise

    def _run(self, question: str, diag: dict) -> RAGResponse:
        standalone = self._condense(question, diag)

        # 1) hybrid retrieval (one embedding call)
        t0 = time.perf_counter()
        retrieval = self.retriever.retrieve(standalone)
        self._count(diag, "retrieve")  # the one embedding call
        diag["embed_chars"] = len(standalone)
        diag["timings_ms"]["retrieve"] = (time.perf_counter() - t0) * 1000
        diag["candidates"] = [
            {"chunk_id": c.chunk.chunk_id, "source": c.chunk.source, "section": c.chunk.section,
             "vector_rank": c.vector_rank, "bm25_rank": c.bm25_rank, "rrf": round(c.rrf_score, 5)}
            for c in retrieval.candidates]

        # 2) rerank + grounding gate
        selection = self.reranker.rerank(standalone, retrieval.candidates)
        self._count(diag, "rerank", selection.attempts)
        diag["timings_ms"]["rerank"] = selection.latency_ms
        diag["tokens"]["rerank"] = (selection.input_tokens, selection.output_tokens)
        diag["rerank"] = {"status": selection.status, "scores": [
            {"chunk_id": s.candidate.chunk.chunk_id, "score": s.score} for s in selection.scored],
            "kept": [s.candidate.chunk.chunk_id for s in selection.kept], "sanitized": selection.sanitized,
            "error": selection.error}
        diag["kept_sources"] = [{"source": s.candidate.chunk.source, "page": s.candidate.chunk.page,
                                 "section": s.candidate.chunk.section} for s in selection.kept]

        if selection.status == "failed":  # fail closed; nothing is stored in memory for a failed turn
            return self._respond("retrieval_failed", RETRIEVAL_FAILED_MESSAGE, question, standalone, diag)
        if selection.status == "no_relevant":
            if self._is_general_question(standalone, diag):  # "Who won the World Cup?": say what the assistant is for
                diag["intent"] = "general_out_of_scope"
                return self._respond("not_found", OUT_OF_SCOPE_MESSAGE, question, standalone, diag)
            self.memory.add(question, NOT_FOUND_MESSAGE)
            return self._respond("not_found", NOT_FOUND_MESSAGE, question, standalone, diag)

        # 3) answer from the kept chunks only
        kept = selection.kept
        t0 = time.perf_counter()
        msg = self.chat.invoke([("system", ANSWER_SYSTEM),
                                ("human", build_answer_user(standalone, build_context(kept)))])
        self._count(diag, "answer")
        diag["timings_ms"]["answer"] = (time.perf_counter() - t0) * 1000
        diag["tokens"]["answer"] = token_usage(msg)
        raw = (msg.content or "").strip()

        if self._is_not_found(raw):
            return self._not_found(question, standalone, diag)
        raw, partial = self._split_sentinel(raw)
        diag["partial"] = partial

        # 4) deterministic citation check, then groundedness verification with at most one repair
        answer, check = self._prepare(raw, len(kept))
        diag["citations"] = _cit(check)
        if not self.cfg.enable_groundedness_check:
            return self._finish(answer, check, kept, question, standalone, diag, grounded=None)
        return self._verify_and_repair(answer, check, kept, question, standalone, diag)

    # ---- helpers for the verification flow -------------------------------------------------------

    @staticmethod
    def _is_not_found(raw: str) -> bool:
        return _norm(raw).replace(" ", "_") == NOT_FOUND_SENTINEL.lower() or raw.upper().startswith(NOT_FOUND_SENTINEL)

    @staticmethod
    def _split_sentinel(raw: str) -> tuple[str, bool]:
        """A model that answers part of the question and still appends NOT_FOUND: drop the token, remember it happened."""
        stripped = re.sub(rf"(?:\s*\b{NOT_FOUND_SENTINEL}\b[.\s]*)+$", "", raw).strip()
        return (stripped, True) if stripped and stripped != raw.strip() else (raw, False)

    @staticmethod
    def _prepare(raw: str, n: int) -> tuple[str, CitationCheck]:
        """Citation check; numbers that do not exist are removed so a fake source can never be shown."""
        check = check_citations(raw, n)
        return (strip_invalid_citations(raw, n) if check.invalid else raw), check

    def _not_found(self, question, standalone, diag) -> RAGResponse:
        self.memory.add(question, NOT_FOUND_MESSAGE)
        return self._respond("not_found", NOT_FOUND_MESSAGE, question, standalone, diag)

    def _finish(self, answer, check, kept, question, standalone, diag, *, grounded, repaired=False, limited=False) -> RAGResponse:
        sources = build_sources(check.cited, kept)
        if diag.get("partial"):  # added AFTER verification so the note is never treated as an unsupported claim
            answer = f"{answer.rstrip()}\n\n{PARTIAL_NOTE}"
        self.memory.add(question, answer)
        return self._respond("answered", answer, question, standalone, diag, sources,
                             grounded=grounded, repaired=repaired, limited=limited)

    def _verify(self, question, answer, kept, check, diag, label: str):
        t0 = time.perf_counter()
        result = self.verifier.verify(question, answer, kept, check)
        self._count(diag, label, result.attempts)
        diag["timings_ms"][label] = (time.perf_counter() - t0) * 1000
        diag["tokens"][label] = (result.input_tokens, result.output_tokens)
        assessment = assess(result, answer, check, kept, question) if result.status == "ok" else None
        diag.setdefault("verification", []).append({
            "round": label, "status": result.status, "error": result.error,
            "passed": bool(assessment and assessment.passed),
            "claims": [{"claim": c.claim, "verdict": c.verdict, "blocks": c.supporting_blocks} for c in result.claims],
            "uncovered": assessment.uncovered if assessment else [], "problems": assessment.problems if assessment else [],
            "citations": _cit(check)})
        return result, assessment

    def _verify_and_repair(self, answer, check, kept, question, standalone, diag) -> RAGResponse:
        n = len(kept)
        result, a1 = self._verify(standalone, answer, kept, check, diag, "verify")
        if a1 is None:  # verifier unavailable: fail closed rather than show an unchecked answer
            return self._respond("verification_failed", VERIFICATION_FAILED_MESSAGE, question, standalone, diag)
        if a1.passed:
            return self._finish(answer, check, kept, question, standalone, diag, grounded=True)

        # If the only problem is missing citations on claims the verifier confirmed, add them deterministically (no API call).
        patched = auto_cite(answer, check, a1)
        if patched is not None:
            patched_check = check_citations(patched, n)
            if patched_check.ok:
                diag["auto_cited"] = len(check.uncited_sentences)
                diag["repair_outcome"] = f"added citations to {len(check.uncited_sentences)} verified sentence(s) automatically"
                diag["citations"] = _cit(patched_check)
                return self._finish(patched, patched_check, kept, question, standalone, diag, grounded=True)

        # Otherwise ONE regeneration with the verifier's feedback, then re-verify. No further loops.
        t0 = time.perf_counter()
        msg = self.chat.invoke([("system", ANSWER_SYSTEM), ("human", build_answer_user(standalone, build_context(kept))
                                                            + build_repair_suffix(a1.problems, answer))])
        self._count(diag, "repair")
        diag["timings_ms"]["repair"] = (time.perf_counter() - t0) * 1000
        diag["tokens"]["repair"] = token_usage(msg)
        raw2 = (msg.content or "").strip()
        if self._is_not_found(raw2):
            diag["repair_outcome"] = "regeneration returned NOT_FOUND"
            return self._not_found(question, standalone, diag)
        raw2, partial2 = self._split_sentinel(raw2)
        diag["partial"] = diag.get("partial") or partial2
        answer2, check2 = self._prepare(raw2, n)
        _, a2 = self._verify(standalone, answer2, kept, check2, diag, "reverify")
        if a2 is None:
            return self._respond("verification_failed", VERIFICATION_FAILED_MESSAGE, question, standalone, diag)
        if a2.passed:
            diag["repair_outcome"] = "regenerated answer verified"
            return self._finish(answer2, check2, kept, question, standalone, diag, grounded=True, repaired=True)

        # Still failing: keep only what the verifier confirmed (verbatim claims with their citations).
        composed = compose_from_confirmed(a2.confirmed, answer2)
        check3 = check_citations(composed, n) if composed else None
        if composed and check3.cited:
            diag["repair_outcome"] = f"rebuilt from {len(a2.confirmed)} confirmed claim(s)"
            return self._finish(composed, check3, kept, question, standalone, diag, grounded=False, repaired=True, limited=True)
        diag["repair_outcome"] = "nothing verifiable left"
        return self._not_found(question, standalone, diag)


def _cit(check: CitationCheck) -> dict:
    return {"cited": check.cited, "invalid": check.invalid, "uncited_sentences": check.uncited_sentences}
