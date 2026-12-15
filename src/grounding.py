"""Groundedness verification and the bounded repair policy.

A second LLM call fact-checks the answer claim by claim against ALL the numbered context blocks. Deterministic code
then decides what to do, so the verifier can never talk its way into a pass or write the final text:

  * coverage      - every factual sentence of the answer must be covered by some verified claim (the verifier cannot skip)
  * strictness    - a 'not_verifiable' verdict on a claim that contains figures is treated as unsupported
  * lexical check - a claim the verifier calls 'supported' must have its numbers and most of its content words present in
                    the passages it points to; otherwise it is downgraded. This independent signal catches invented
                    details the verifier model overlooked (observed with gpt-4o-mini on multi-claim answers)
  * pass          - all claims supported, nothing uncited or uncovered, at least one valid citation
  * otherwise     - ONE regeneration with feedback (done by the chain), re-verified; then, if still failing, the answer is
                    rebuilt from verifier-confirmed claims only (verbatim text from the answer, with their citations)
  * nothing left  - the fixed not-found response

Known limit (documented in the README): by default the verifier is the same model as the generator, so it can share its
blind spots; the deterministic checks and the evaluation set partly offset that. VERIFIER_MODEL can point at a stronger model.
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field

from src.citations import CitationCheck, factual_sentences, parse_citations, sentence_segments
from src.config import MissingAPIKeyError, Settings, settings as default_settings
from src.llm import make_chat_model, token_usage
from src.models import ClaimVerdict, ScoredCandidate, VerificationResult, VerifyOutput
from src.prompts import VERIFY_SYSTEM, build_context, build_verify_user
from src.retrieval.bm25 import tokenize

MAX_ATTEMPTS = 2  # one call + one retry
NO_RETRY_ERRORS = {"AuthenticationError", "PermissionDeniedError", "NotFoundError"}
_CITES = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")
_WORD = re.compile(r"[a-z0-9]+(?:[.:'-][a-z0-9]+)*")
_FILLER = frozenset("a an and are as at be by for from has have in is it its of on or that the their to was were will with".split())
COVERAGE_MIN = 0.6
LEXICAL_MIN = 0.55  # share of a claim's content words that must occur in the passages that supposedly support it


def _norm_claim(text: str) -> str:
    t = _CITES.sub("", text).replace("**", "").lower()
    t = re.sub(r"^[\s\-*–•]+", "", t)
    return " ".join(t.split()).strip(" .;:!?")


def _content_words(text: str) -> set[str]:
    return {w for w in _WORD.findall(_CITES.sub("", text).lower()) if w not in _FILLER}


def effective_verdict(c: ClaimVerdict) -> str:
    """'not_verifiable' is only allowed for fact-free framing; anything with a figure or long content counts as unsupported."""
    if c.verdict == "not_verifiable" and (re.search(r"\d|\$|%", c.claim) or len(c.claim.split()) > 12):
        return "unsupported"
    return c.verdict


def lexical_support(claim: str, block_texts: list[str], question: str = "") -> tuple[bool, float]:
    """(ok, overlap). Every number in the claim must appear in the passages (or in the user's own question, which the
    answer may legitimately restate), and at least LEXICAL_MIN of its content words must occur in the passages
    (tokenizer = the BM25 one: lowercased, light plural folding, identifiers kept, stopwords dropped).
    Limit: this catches invented numbers and invented details; it cannot tell that a claim built from the passage's own
    words contradicts it - that judgement stays with the verifier model."""
    context = set(tokenize(" ".join(block_texts)))
    from_question = set(tokenize(question))
    tokens = tokenize(claim)
    if not tokens:
        return True, 1.0
    numbers = [t for t in tokens if any(ch.isdigit() for ch in t)]
    overlap = sum(1 for t in tokens if t in context) / len(tokens)
    return (all(n in context or n in from_question for n in numbers) and overlap >= LEXICAL_MIN), overlap


def _claim_matches(claim: str, sentence: str) -> bool:
    """A verifier claim (quoted from the answer, possibly one half of a compound sentence) belongs to this sentence."""
    c, t = _norm_claim(claim), _norm_claim(sentence)
    if not c or not t:
        return False
    if c in t or t in c:
        return True
    words = _content_words(claim)
    return bool(words) and len(words & _content_words(sentence)) / len(words) >= 0.8


def claim_cites(answer: str, claim: str, n_blocks: int) -> list[int]:
    """Valid citation numbers attached to the answer sentence that contains this claim ([] if none)."""
    for seg in sentence_segments(answer):
        if _claim_matches(claim, seg):
            return [n for n in parse_citations(seg) if 1 <= n <= n_blocks]
    return []


@dataclass
class Assessment:
    passed: bool
    bad_claims: list[ClaimVerdict] = field(default_factory=list)     # partially_supported / unsupported
    uncovered: list[str] = field(default_factory=list)               # factual sentences the verifier did not check
    confirmed: list[ClaimVerdict] = field(default_factory=list)      # supported, quotable, with valid supporting blocks
    miscited: list[ClaimVerdict] = field(default_factory=list)       # supported, but the sentence cites only OTHER blocks
    problems: list[str] = field(default_factory=list)                # human-readable feedback for the repair prompt


def assess(result: VerificationResult, answer: str, check: CitationCheck, kept: list[ScoredCandidate],
           question: str = "") -> Assessment:
    n_blocks = len(kept)
    texts = [s.candidate.chunk.text for s in kept]
    claims: list[ClaimVerdict] = []
    for c in result.claims:  # apply the lexical check to every 'supported' verdict
        if effective_verdict(c) == "supported":
            blocks = [b for b in c.supporting_blocks if 1 <= b <= n_blocks]
            ok, overlap = lexical_support(c.claim, [texts[b - 1] for b in blocks] if blocks else texts, question)
            if not ok:
                c = c.model_copy(update={"verdict": "partially_supported",
                                         "reason": f"details not found in the cited passage (word overlap {overlap:.0%})"})
        claims.append(c)
    bad = [c for c in claims if effective_verdict(c) in ("unsupported", "partially_supported")]

    claim_words = set().union(*(_content_words(c.claim) for c in claims)) if claims else set()
    uncovered = []
    for sentence in factual_sentences(answer):
        words = _content_words(sentence)
        if words and len(words & claim_words) / len(words) < COVERAGE_MIN:
            uncovered.append(sentence)

    answer_norm = _norm_claim(answer)
    confirmed = []
    for c in claims:
        blocks = [b for b in c.supporting_blocks if 1 <= b <= n_blocks]
        if effective_verdict(c) == "supported" and blocks and _norm_claim(c.claim) and _norm_claim(c.claim) in answer_norm:
            confirmed.append(c.model_copy(update={"supporting_blocks": blocks}))

    miscited = []
    for c in confirmed:
        cites = claim_cites(answer, c.claim, n_blocks)
        if cites and not set(cites) & set(c.supporting_blocks):
            miscited.append(c)

    problems = [f"Claim not supported by the cited passages ({c.verdict}): \"{c.claim}\"" + (f" - {c.reason}" if c.reason else "")
                for c in bad]
    problems += [f"Sentence has no valid citation: \"{s}\"" for s in check.uncited_sentences]
    problems += [f"Sentence could not be verified, cite the right passage or remove it: \"{s}\"" for s in uncovered]
    problems += [f"Claim is supported by passage(s) {c.supporting_blocks} but the sentence cites {claim_cites(answer, c.claim, n_blocks)}: "
                 f"\"{c.claim}\"" for c in miscited]
    if check.invalid:
        problems.append(f"The answer cited passage numbers that do not exist: {check.invalid}")
    if not check.cited:
        problems.append("The answer contains no valid citation.")

    passed = bool(claims) and not bad and not uncovered and not check.uncited_sentences and bool(check.cited) and not miscited
    return Assessment(passed, bad, uncovered, confirmed, miscited, problems)


def auto_cite(answer: str, check: CitationCheck, a: Assessment) -> str | None:
    """Add missing citations without another LLM call, when that is the ONLY thing wrong with the answer.

    Applies only if every claim was verified, nothing was skipped or mis-cited, and each uncited sentence matches a
    verifier-confirmed claim (supported by the passages AND lexically present in them). The citation numbers come from
    the verifier's supporting_blocks. Returns the patched answer, or None if the answer needs a real repair."""
    if a.bad_claims or a.uncovered or a.miscited or not check.uncited_sentences:
        return None
    patched = answer
    for sentence in check.uncited_sentences:
        blocks = sorted({b for c in a.confirmed if _claim_matches(c.claim, sentence) for b in c.supporting_blocks})
        if not blocks or sentence not in patched:
            return None
        cite = "".join(f"[{b}]" for b in blocks)
        new = f"{sentence[:-1]} {cite}{sentence[-1]}" if sentence[-1] in ".!?" else f"{sentence} {cite}"
        patched = patched.replace(sentence, new, 1)
    return patched


def compose_from_confirmed(confirmed: list[ClaimVerdict], answer: str) -> str:
    """Rebuild an answer from verifier-confirmed claims only, in the order they appear in the answer. Text is the
    claim as quoted from the answer (never new wording); each line carries its supporting block numbers."""
    answer_norm = _norm_claim(answer)
    seen: set[str] = set()
    ordered = []
    for c in confirmed:
        key = _norm_claim(c.claim)
        if key and key not in seen:
            seen.add(key)
            ordered.append((answer_norm.find(key), c))
    lines = []
    for _, c in sorted(ordered, key=lambda t: t[0]):
        text = c.claim.strip().lstrip("-*–• ").strip()
        if text and text[-1] not in ".!?":
            text += "."
        cites = "".join(f"[{b}]" for b in sorted(set(c.supporting_blocks)))
        lines.append(f"- {text[:-1]} {cites}{text[-1]}")
    return "\n".join(lines)


class GroundingVerifier:
    def __init__(self, llm=None, cfg: Settings | None = None, sleep: Callable[[float], None] = time.sleep) -> None:
        """`llm` must behave like `ChatModel.with_structured_output(VerifyOutput, include_raw=True)`."""
        self.cfg = cfg or default_settings
        self._llm = llm
        self._sleep = sleep

    @property
    def llm(self):
        if self._llm is None:
            model = self.cfg.verifier_model or self.cfg.chat_model
            self._llm = make_chat_model(self.cfg, model=model).with_structured_output(VerifyOutput, include_raw=True)
        return self._llm

    def verify(self, question: str, answer: str, kept: list[ScoredCandidate], check: CitationCheck) -> VerificationResult:
        flags = [f"Sentence without a valid citation: \"{s}\"" for s in check.uncited_sentences]
        flags += [f"Citation number {n} does not exist and was removed." for n in check.invalid]
        messages = [("system", VERIFY_SYSTEM),
                    ("human", build_verify_user(question, build_context(kept), len(kept), answer, flags))]
        t0 = time.perf_counter()
        usage = [0, 0]
        last_error, attempts, claims = "unknown error", 0, None
        for attempts in range(1, MAX_ATTEMPTS + 1):
            try:
                out = self.llm.invoke(messages)
                i, o = token_usage(out.get("raw"))
                usage[0] += i
                usage[1] += o
                if out.get("parsing_error") is not None or out.get("parsed") is None:
                    raise ValueError(f"unparseable verifier output: {out.get('parsing_error')}")
                claims = out["parsed"].claims
                break
            except MissingAPIKeyError:
                raise
            except Exception as e:  # noqa: BLE001
                last_error = f"{type(e).__name__}: {e}"[:300]
                if type(e).__name__ in NO_RETRY_ERRORS:
                    break
                if attempts < MAX_ATTEMPTS:
                    self._sleep(1.0 if type(e).__name__ == "RateLimitError" else 0.3)
        latency = (time.perf_counter() - t0) * 1000
        if claims is None:
            return VerificationResult(status="failed", attempts=attempts, error=last_error, latency_ms=latency,
                                      input_tokens=usage[0], output_tokens=usage[1])
        return VerificationResult(status="ok", claims=claims, attempts=attempts, latency_ms=latency,
                                  input_tokens=usage[0], output_tokens=usage[1])
