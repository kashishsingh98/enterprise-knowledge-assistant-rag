"""Document model shared by all renderers (PDF, DOCX, Markdown, plain text)."""
from __future__ import annotations

import re
from dataclasses import dataclass

COMPANY = "Acme Corp"
DISCLAIMER = "Fictional sample document for testing"
AUTHOR = "Acme Corp (fictional sample data)"
FIXED_DATETIME = (2025, 1, 1, 9, 0, 0)  # used for every embedded timestamp


@dataclass(frozen=True)
class H1:
    text: str


@dataclass(frozen=True)
class H2:
    text: str


@dataclass(frozen=True)
class P:
    text: str


@dataclass(frozen=True)
class Bullets:
    items: tuple[str, ...]


@dataclass(frozen=True)
class Table:
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    widths: tuple[float, ...] | None = None  # relative column weights


Block = H1 | H2 | P | Bullets | Table


@dataclass(frozen=True)
class Doc:
    filename: str
    fmt: str  # pdf | docx | md | txt
    title: str
    doc_id: str
    owner: str
    effective: str
    version: str
    reviewed: str
    scope: str
    contact: str
    blocks: tuple[Block, ...]
    kind: str = "Policy"  # label prefix for the control block: Policy | Document

    def control_rows(self) -> list[tuple[str, str]]:
        k = self.kind
        return [
            ("Company", COMPANY),
            (f"{k} title", self.title),
            (f"{k} ID", self.doc_id),
            (f"{k} owner", self.owner),
            ("Effective date", self.effective),
            ("Version", self.version),
            ("Last reviewed", self.reviewed),
            ("Applies to", self.scope),
            ("Contact", self.contact),
            ("Document status", DISCLAIMER),
        ]

    def headings(self) -> list[str]:
        """Numbered heading strings exactly as rendered (used by validation)."""
        out = []
        for blk, label in numbered(self.blocks):
            if not label:
                continue
            # Markdown level-2 headings are FAQ questions and are rendered without numbers.
            out.append(blk.text if (self.fmt == "md" and isinstance(blk, H2)) else f"{label} {blk.text}")
        return out


# ---- authoring helpers -----------------------------------------------------

def h1(text: str) -> H1:
    return H1(text)


def h2(text: str) -> H2:
    return H2(text)


def p(text: str) -> P:
    return P(text)


def b(*items: str) -> Bullets:
    return Bullets(tuple(items))


def t(headers: tuple[str, ...], rows: list[tuple[str, ...]], widths: tuple[float, ...] | None = None) -> Table:
    return Table(tuple(headers), tuple(tuple(r) for r in rows), widths)


# ---- numbering & inline markup ---------------------------------------------

def numbered(blocks) -> list[tuple[Block, str]]:
    """Pair each block with its heading label ('1.', '1.1') or '' for body blocks."""
    n1 = n2 = 0
    out: list[tuple[Block, str]] = []
    for blk in blocks:
        if isinstance(blk, H1):
            n1, n2 = n1 + 1, 0
            out.append((blk, f"{n1}."))
        elif isinstance(blk, H2):
            n2 += 1
            out.append((blk, f"{n1}.{n2}"))
        else:
            out.append((blk, ""))
    return out


_BOLD = re.compile(r"\*\*(.+?)\*\*")


def split_bold(text: str) -> list[tuple[str, bool]]:
    """'a **b** c' -> [('a ', False), ('b', True), (' c', False)]"""
    parts: list[tuple[str, bool]] = []
    pos = 0
    for m in _BOLD.finditer(text):
        if m.start() > pos:
            parts.append((text[pos:m.start()], False))
        parts.append((m.group(1), True))
        pos = m.end()
    if pos < len(text):
        parts.append((text[pos:], False))
    return parts


def plain(text: str) -> str:
    return _BOLD.sub(r"\1", text)
