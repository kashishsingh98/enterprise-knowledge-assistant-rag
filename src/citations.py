"""Citation handling: parse [n] markers, validate them against the context blocks, flag uncited factual
sentences, and build the source cards shown to the user. All deterministic - no LLM involved."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from src.ingestion.loaders import _heading
from src.models import ScoredCandidate, SourceCard

CITATION_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
_LEADING_CITES = re.compile(r"^((?:\s*\[\d+(?:\s*,\s*\d+)*\])+)\s*[.!?]?\s*(.*)$", re.DOTALL)
_ABSENCE = re.compile(
    r"(could not|couldn't|cannot|can't|do not|don't|does not|doesn't|did not|is not|isn't|are not|aren't|not)\s+"
    r"(find|specif|mention|cover|include|state|provide|say|address|contain|available|stated)|no information|not covered|"
    r"not (?:specified|mentioned|stated|available)", re.IGNORECASE)


@dataclass
class CitationCheck:
    cited: list[int] = field(default_factory=list)            # valid block numbers, in order of first use
    invalid: list[int] = field(default_factory=list)          # numbers that do not exist in the context
    uncited_sentences: list[str] = field(default_factory=list)  # factual sentences with no valid citation

    @property
    def ok(self) -> bool:
        return not self.invalid and not self.uncited_sentences and bool(self.cited)


def parse_citations(text: str) -> list[int]:
    """All cited numbers in order of appearance (duplicates kept)."""
    out: list[int] = []
    for m in CITATION_RE.finditer(text):
        out.extend(int(x) for x in re.split(r"\s*,\s*", m.group(1)))
    return out


def _segments(answer: str) -> list[str]:
    segs: list[str] = []
    for line in answer.split("\n"):
        line = line.strip().lstrip("-*•").strip()
        if not line:
            continue
        for part in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\[])", line):
            lead = _LEADING_CITES.match(part)
            if segs and lead:
                # "...days. [1] Next sentence" -> the leading citation belongs to the sentence before it
                segs[-1] += " " + lead.group(1).strip()
                part = lead.group(2)
                if not part.strip():
                    continue
            segs.append(part)
    return segs


def sentence_segments(answer: str) -> list[str]:
    """The answer split into sentences/bullets, with citation markers kept and attached to the sentence they follow."""
    return _segments(answer)


def strip_markers(segment: str) -> str:
    """Remove [n] markers and the stray space they leave before punctuation."""
    out = CITATION_RE.sub("", segment).replace("**", "")
    return re.sub(r"\s+([.,;:!?])", r"\1", out).strip()


def _needs_citation(segment: str) -> bool:
    text = CITATION_RE.sub("", segment).replace("**", "").strip()
    if len(text.split()) < 4 or text.endswith(":") or _ABSENCE.search(text):
        return False  # framing ("Here is what the policy says:") and statements of absence need no source
    return True


def check_citations(answer: str, n_blocks: int) -> CitationCheck:
    valid_range = set(range(1, n_blocks + 1))
    cited: list[int] = []
    invalid: list[int] = []
    for n in parse_citations(answer):
        if n in valid_range:
            if n not in cited:
                cited.append(n)
        elif n not in invalid:
            invalid.append(n)
    uncited = []
    for seg in _segments(answer):
        if _needs_citation(seg) and not any(n in valid_range for n in parse_citations(seg)):
            uncited.append(strip_markers(seg))
    return CitationCheck(cited=cited, invalid=invalid, uncited_sentences=uncited)


def strip_invalid_citations(answer: str, n_blocks: int) -> str:
    """Remove citation numbers that do not exist ([9] -> nothing, [1, 9] -> [1]); never keep a fake source."""
    def repl(m: re.Match) -> str:
        nums = [int(x) for x in re.split(r"\s*,\s*", m.group(1))]
        good = [str(n) for n in nums if 1 <= n <= n_blocks]
        return f"[{', '.join(good)}]" if good else ""

    out = CITATION_RE.sub(repl, answer)
    out = re.sub(r"[ \t]{2,}", " ", out)
    return re.sub(r"\s+([.,;:!?])", r"\1", out).strip()


def excerpt_of(text: str, limit: int = 240) -> str:
    lines = [ln for ln in text.split("\n")]
    while len(lines) > 1 and (not lines[0].strip() or _heading(lines[0].strip())):
        lines.pop(0)                                  # skip leading section-heading lines
    flat = " ".join(" ".join(lines).split()).lstrip("-\u2013\u2022 ")
    if len(flat) <= limit:
        return flat
    return flat[:limit].rsplit(" ", 1)[0] + "…"


def build_sources(cited: list[int], kept: list[ScoredCandidate]) -> list[SourceCard]:
    """Cards for the blocks actually cited, in order of first citation. `n` matches the number in the answer."""
    cards = []
    for n in cited:
        c = kept[n - 1].candidate.chunk
        cards.append(SourceCard(n=n, source=c.source, page=c.page, section=c.section,
                                excerpt=excerpt_of(c.text), chunk_id=c.chunk_id))
    return cards


def factual_sentences(answer: str) -> list[str]:
    """Sentences of the answer that assert facts (citation markers removed). Framing and statements of absence excluded."""
    return [strip_markers(seg) for seg in _segments(answer) if _needs_citation(seg)]
