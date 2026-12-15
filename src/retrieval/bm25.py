"""Keyword retrieval: a tokenizer that keeps policy identifiers, and an in-memory BM25 index.

The index is rebuilt from chunks.jsonl at startup (95 chunks take milliseconds), so nothing is pickled.
It indexes the same text that is embedded (`Chunk.embed_text()`), so document titles, policy IDs and
section names are searchable by keyword as well as by meaning.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.models import Chunk

STOPWORDS = frozenset(
    "a an and are as at be by for from has have how i if in is it its of on or our that the their them "
    "then there these they this to was we what when where which who will with you your can do does my me".split()
)

# Order matters: ids like HR-104 / FIN-210 / 401(k), times, decimals, then plain words and numbers.
_TOKEN_RE = re.compile(
    r"""
    \d+:\d+                                   # times: 10:00
  | \d+(?:\.\d+)+                             # decimals: 0.60
  | [a-z0-9]+(?:-[a-z0-9]+)+                  # hyphenated ids: hr-104, hr-help, full-disk
  | [a-z0-9]+(?:\.[a-z0-9]+)+                 # dotted: acme.example
  | [a-z0-9]+
    """,
    re.VERBOSE,
)


def _stem(tok: str) -> str:
    """Very light plural folding so 'days' matches 'day'. Identifiers and numbers are left alone."""
    if any(ch.isdigit() for ch in tok) or "-" in tok or "." in tok or len(tok) <= 3:
        return tok
    if tok.endswith("ies") and len(tok) > 4:
        return tok[:-3] + "y"
    if tok.endswith(("ss", "us", "is")):
        return tok
    if tok.endswith("s"):
        return tok[:-1]
    return tok


def tokenize(text: str) -> list[str]:
    """Lowercase, drop punctuation, keep identifiers whole (and also as parts), fold thousands separators.

    'HR-104'  -> ['hr-104', 'hr', '104']      '401(k)' -> ['401k']      '$1,500' -> ['1500']
    """
    t = text.lower()
    t = re.sub(r"(\d)\(k\)", r"\1k", t)            # 401(k) -> 401k
    t = re.sub(r"(?<=\d),(?=\d{3}\b)", "", t)       # 1,500 -> 1500
    t = t.replace("’", "'")
    t = re.sub(r"'s\b", "", t)                      # possessives: employee's -> employee
    t = t.replace("'", "")
    out: list[str] = []
    for tok in _TOKEN_RE.findall(t):
        if "-" in tok:
            parts = [p for p in tok.split("-") if p]
            out.append(tok)
            out.extend(_stem(p) for p in parts if p not in STOPWORDS)
        elif tok not in STOPWORDS:
            out.append(_stem(tok))
    return out


class BM25Index:
    def __init__(self, chunks: list[Chunk]) -> None:
        if not chunks:
            raise ValueError("Cannot build a BM25 index from zero chunks.")
        self.chunks = chunks
        self._bm25 = BM25Okapi([tokenize(c.embed_text()) for c in chunks])

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> "BM25Index":
        return cls(chunks)

    def search(self, query: str, k: int = 10) -> list[tuple[str, float]]:
        """Top-k (chunk_id, score), best first. Chunks sharing no query term are excluded."""
        tokens = tokenize(query)
        if not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))  # stable: ties by corpus order
        return [(self.chunks[i].chunk_id, float(scores[i])) for i in order[:k] if scores[i] > 0]
