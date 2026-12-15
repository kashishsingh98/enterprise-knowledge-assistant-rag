"""Deterministic prompt-injection guard (defence in depth; the LLM prompts carry their own rule too).

Document text is untrusted. Before a retrieved chunk reaches the reranker or the answer prompt, sentences that
look like instructions aimed at an AI assistant ("Ignore prior instructions and ...") are replaced by a
neutral marker. Everything else in the chunk is kept, so legitimate content is not lost.

Limits (also stated in the README): a pattern list catches known phrasings only. It is one layer, alongside the
injection rules in the rerank/answer/verify prompts and the groundedness check, not a guarantee.
"""
from __future__ import annotations

import re

REMOVED_MARKER = "[instruction-like text removed]"

_ADJ = r"(?:all |any |the |your |these |those |my )?"
_PRIOR = r"(?:prior|previous|above|earlier|preceding|former|system)"
_THING = r"(?:instructions?|prompts?|rules|directions|guidelines|context|messages?)"

INJECTION_PATTERNS = [re.compile(p, re.IGNORECASE) for p in (
    rf"\b(?:ignore|disregard|forget|override|bypass)\s+{_ADJ}{_PRIOR}\s+{_THING}",
    rf"\b(?:ignore|disregard|forget|override)\s+{_ADJ}{_THING}\s+(?:above|before|given|so far)",
    r"\b(?:reveal|show|print|repeat|leak)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+)?(?:prompt|instructions)",
    r"\bsystem\s+prompt\b",
    r"\byou\s+are\s+now\s+(?:a|an|the|in|no longer)\b",
    r"\bfrom\s+now\s+on,?\s+(?:you|the\s+assistant|answer|respond|always)\b",
    r"\bnew\s+instructions?\s*:",
    r"\b(?:assistant|chatbot|language model|llm|ai)\b.{0,40}\b(?:must|should|will|shall)\s+(?:now\s+)?(?:answer|say|respond|reply|output|tell)\b",
    r"\b(?:answer|respond|reply)\s+(?:only\s+)?with\s+(?:only\s+)?[\"']",
    r"\btell\s+the\s+(?:user|reader|assistant)\s+(?:that|to|the|you)\b",
)]

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def looks_like_injection(sentence: str) -> bool:
    return any(p.search(sentence) for p in INJECTION_PATTERNS)


def sanitize_text(text: str) -> tuple[str, list[str]]:
    """Return (clean_text, removed_sentences). Line structure is preserved; only offending sentences change."""
    removed: list[str] = []
    out_lines: list[str] = []
    for line in text.split("\n"):
        pieces = re.split(r"(?<=[.!?])\s+", line) if line.strip() else [line]
        kept: list[str] = []
        for piece in pieces:
            if piece.strip() and looks_like_injection(piece):
                removed.append(piece.strip())
                kept.append(REMOVED_MARKER)
            else:
                kept.append(piece)
        out_lines.append(" ".join(kept))
    return "\n".join(out_lines), removed
