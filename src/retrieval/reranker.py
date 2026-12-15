"""LLM reranker: ONE batched structured call scores all candidates, then a selection policy decides what
reaches the answer prompt. This is also the grounding gate:

  * top score below MIN_TOP_SCORE            -> nothing is relevant     -> status "no_relevant"
  * scores below max(top - MAX_SCORE_GAP, MIN_TOP_SCORE) -> dropped (weaker evidence, and a kept chunk must
    itself be "relevant enough", so an irrelevant chunk is never kept just because the top score is low)
  * at most MAX_CONTEXT_CHUNKS kept
  * invalid output / API error after 1 retry -> FAIL CLOSED (status "failed"); never fall back to raw retrieval
"""
from __future__ import annotations

import time
from collections.abc import Callable

from src.config import MissingAPIKeyError, Settings, settings as default_settings
from src.llm import make_chat_model, token_usage
from src.models import Candidate, RerankOutput, RerankSelection, ScoredCandidate
from src.prompts import RERANK_SYSTEM, build_rerank_user, passage_label
from src.safety import sanitize_text

MAX_ATTEMPTS = 2  # one call + one retry
NO_RETRY_ERRORS = {"AuthenticationError", "PermissionDeniedError", "NotFoundError"}


def apply_policy(scored: list[ScoredCandidate], min_top: float, max_gap: float, max_keep: int) -> list[ScoredCandidate]:
    """Pure selection policy. `scored` must be sorted best first."""
    if not scored or scored[0].score < min_top:
        return []
    cutoff = max(scored[0].score - max_gap, min_top)
    return [s for s in scored if s.score >= cutoff][:max_keep]


class LLMReranker:
    def __init__(self, llm=None, cfg: Settings | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        """`llm` must behave like `ChatModel.with_structured_output(RerankOutput, include_raw=True)`:
        `.invoke(messages)` -> {"raw": AIMessage, "parsed": RerankOutput | None, "parsing_error": Exception | None}."""
        self.cfg = cfg or default_settings
        self._llm = llm
        self._sleep = sleep

    @property
    def llm(self):
        if self._llm is None:
            self._llm = make_chat_model(self.cfg).with_structured_output(RerankOutput, include_raw=True)
        return self._llm

    def _score_once(self, messages, labels: dict[str, int], usage: list[int]) -> tuple[dict[int, int], list[str]]:
        """One API call. Returns ({candidate index: score}, unknown ids) or raises. Tokens are added to `usage`
        as soon as the response arrives, so attempts that later turn out invalid are still counted."""
        out = self.llm.invoke(messages)
        in_tok, out_tok = token_usage(out.get("raw"))
        usage[0] += in_tok
        usage[1] += out_tok
        if out.get("parsing_error") is not None or out.get("parsed") is None:
            raise ValueError(f"unparseable rerank output: {out.get('parsing_error')}")
        scores: dict[int, int] = {}
        unknown: list[str] = []
        for item in out["parsed"].scores:
            label = item.id.strip().upper()
            if label not in labels:
                unknown.append(item.id)          # ids we never sent are discarded
            elif labels[label] not in scores:    # duplicate ids: first one wins
                scores[labels[label]] = item.score
        if not scores:
            raise ValueError("rerank output contained no valid passage ids")
        return scores, unknown

    def rerank(self, query: str, candidates: list[Candidate]) -> RerankSelection:
        if not candidates:
            return RerankSelection(status="no_relevant")
        sanitized: list[str] = []
        if self.cfg.sanitize_instructions:
            cleaned = []
            for cand in candidates:
                text, removed = sanitize_text(cand.chunk.text)
                sanitized.extend(removed)
                cleaned.append(cand.model_copy(update={"chunk": cand.chunk.model_copy(update={"text": text})}) if removed else cand)
            candidates = cleaned  # everything downstream (rerank prompt, answer context, source cards) sees clean text
        labels = {passage_label(i).upper(): i - 1 for i in range(1, len(candidates) + 1)}
        messages = [("system", RERANK_SYSTEM), ("human", build_rerank_user(query, candidates))]

        t0 = time.perf_counter()
        usage = [0, 0]  # input, output tokens across all attempts
        last_error = "unknown error"
        result = None
        attempts = 0
        for attempts in range(1, MAX_ATTEMPTS + 1):
            try:
                result = self._score_once(messages, labels, usage)
                break
            except MissingAPIKeyError:
                raise
            except Exception as e:  # API error, timeout, invalid structured output
                last_error = f"{type(e).__name__}: {e}"[:300]
                if type(e).__name__ in NO_RETRY_ERRORS:
                    break
                if attempts < MAX_ATTEMPTS:
                    self._sleep(1.0 if type(e).__name__ == "RateLimitError" else 0.3)
        latency = (time.perf_counter() - t0) * 1000

        if result is None:  # fail closed: do NOT pass unreranked candidates on to the answer stage
            return RerankSelection(status="failed", attempts=attempts, error=last_error, latency_ms=latency,
                                   input_tokens=usage[0], output_tokens=usage[1], sanitized=sanitized)

        scores, unknown = result
        scored = [ScoredCandidate(candidate=c, score=float(scores.get(i, 0))) for i, c in enumerate(candidates)]
        scored.sort(key=lambda s: -s.score)  # stable sort: ties keep fused (RRF) order
        kept = apply_policy(scored, self.cfg.min_top_score, self.cfg.max_score_gap, self.cfg.max_context_chunks)
        return RerankSelection(
            status="ok" if kept else "no_relevant", kept=kept, scored=scored, unknown_ids=unknown, sanitized=sanitized,
            attempts=attempts, latency_ms=latency, input_tokens=usage[0], output_tokens=usage[1],
        )
