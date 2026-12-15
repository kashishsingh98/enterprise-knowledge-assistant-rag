"""Document loaders: PDF, DOCX, Markdown, plain text -> sections with page/section metadata.

Each loader returns `Segment`s: a run of text that belongs to ONE section (and one page for PDFs).
Chunking later happens inside a segment, so a chunk never crosses a section or page boundary and
every chunk can be cited as file + page + section.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".md", ".txt"}
# Bump when extraction changes in a way that alters chunk text. It is stored in the index manifest, so an index built by
# an older parser is reported as incompatible and must be rebuilt (the corpus fingerprint only covers file contents).
LOADER_VERSION = 2  # 2: PDF tables extracted row-wise ("Lunch | 30%")
CONTROL_SECTION = "Document control"
DISCLAIMER = "Fictional sample document for testing"

# "1. Purpose and Scope", "2.1 Entitlement and accrual" - short, no sentence punctuation.
# The dot after the number is mandatory, so a date line such as "1 January 2025" is not a heading.
_HEADING_RE = re.compile(r"^(\d+)\.(?:(\d+)(?=\s))?\s+([A-Z0-9][^.!?:;]{1,85})$")
_TITLE_ID_RE = re.compile(r"^(?P<title>.+?)\s*\((?P<id>[A-Z]+(?:-[A-Z0-9]+)+)\)\s*$")
_FOOTER_PAGE_RE = re.compile(r"^Page \d+ of \d+$")
_FOOTER_ID_RE = re.compile(r"^.+ \| .+ \| Version \S+$")


@dataclass
class Segment:
    section: str
    text: str
    page: int | None = None


@dataclass
class LoadedDocument:
    source: str                       # relative POSIX path
    sha256: str
    doc_title: str
    doc_id: str | None
    segments: list[Segment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    pages: int | None = None


# ---- discovery & hashing ---------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def discover(documents_dir: Path) -> tuple[list[Path], list[str]]:
    """Supported files (sorted, non-hidden) and warnings for files that are skipped."""
    files, warnings = [], []
    for p in sorted(documents_dir.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or any(part.startswith(".") for part in p.relative_to(documents_dir).parts):
            continue
        if p.suffix.lower() in SUPPORTED_EXTENSIONS:
            files.append(p)
        else:
            warnings.append(f"{p.relative_to(documents_dir).as_posix()}: unsupported file type '{p.suffix}', skipped")
    return files, warnings


# ---- section tracking ------------------------------------------------------------

class _Sections:
    """Tracks the current H1/H2 heading and builds the section label."""

    def __init__(self) -> None:
        self.h1: str | None = None
        self.h2: str | None = None

    def enter(self, level: int, label: str) -> None:
        if level == 1:
            self.h1, self.h2 = label, None
        else:
            self.h2 = label

    @property
    def label(self) -> str:
        if self.h1 is None:
            return CONTROL_SECTION
        return f"{self.h1} > {self.h2}" if self.h2 else self.h1


def _heading(line: str) -> tuple[int, str] | None:
    """Return (level, 'N. Text' / 'N.M Text') if the line is a numbered heading."""
    m = _HEADING_RE.match(line.strip())
    if not m:
        return None
    major, minor, text = m.group(1), m.group(2), m.group(3).strip()
    return (2, f"{major}.{minor} {text}") if minor else (1, f"{major}. {text}")


def _split_title_id(raw: str | None, fallback: str) -> tuple[str, str | None]:
    if raw:
        m = _TITLE_ID_RE.match(raw.strip())
        if m:
            return m.group("title").strip(), m.group("id")
        return raw.strip(), None
    return fallback, None


# ---- PDF -------------------------------------------------------------------------

_CONTROL_RE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
_BULLET_LEAD_RE = re.compile(r"^[ \t]*[\x7f\uf0b7\u2022\u2023\u25aa\u25a0\u00b7\u25cf][ \t]*", re.MULTILINE)


def clean_extracted_text(text: str) -> str:
    """PDF extraction often yields bullet glyphs as control or private-use characters. Turn bullet glyphs at the
    start of a line into '- ' and drop any remaining control characters (newline and tab are kept)."""
    text = _BULLET_LEAD_RE.sub("- ", text)
    return _CONTROL_RE.sub("", text)


def _strip_pdf_chrome(text: str) -> str:
    """Remove the running header/footer that the generator appends after the body of each page."""
    lines = text.rstrip("\n").split("\n")
    if (
        len(lines) >= 4
        and _FOOTER_PAGE_RE.match(lines[-1].strip())
        and _FOOTER_ID_RE.match(lines[-2].strip())
        and lines[-3].strip() == DISCLAIMER
        and lines[-4].strip() == "Acme Corp"
    ):
        lines = lines[:-4]
    return "\n".join(lines).strip()


_CELL_GAP_RE = re.compile(r"\s{3,}")
_HEADER_LINE = "Acme Corp | " + DISCLAIMER
_FOOTER_LAYOUT_RE = re.compile(r"^.+ \| .+ \| Version \S+ \| Page \d+ of \d+$")


def extract_page_text(page) -> str:
    """Page text with table rows kept on one line.

    pypdf's default mode emits one table cell per line ('Lunch' / '30%'), which hides which value belongs to which
    row; both the answer model and the verifier then miss facts that are plainly in the table. Layout mode keeps a
    row's cells on one line separated by wide gaps, which we turn into ' | ' ('Lunch | 30%'). The running header and
    footer are removed here. Falls back to the default mode if layout extraction fails or is empty."""
    try:
        raw = page.extract_text(extraction_mode="layout")
    except Exception:  # noqa: BLE001 - odd PDFs: use the plain extractor
        raw = None
    if not raw or not raw.strip():
        return _strip_pdf_chrome(clean_extracted_text(page.extract_text() or ""))
    lines: list[str] = []
    for ln in clean_extracted_text(raw).split("\n"):
        ln = ln.strip()
        if not ln:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        lines.append(" | ".join(c for c in _CELL_GAP_RE.split(ln) if c))
    while lines and lines[0] == "":
        lines.pop(0)
    while lines and lines[-1] == "":
        lines.pop()
    # layout mode leaves a blank line between table rows; keep a table together as one block
    lines = [ln for i, ln in enumerate(lines)
             if not (ln == "" and 0 < i < len(lines) - 1 and " | " in lines[i - 1] and " | " in lines[i + 1])]
    if lines and lines[0] == _HEADER_LINE:
        lines.pop(0)
    if lines and _FOOTER_LAYOUT_RE.match(lines[-1]):
        lines.pop()
    return "\n".join(lines).strip()


def load_pdf(path: Path, source: str) -> LoadedDocument:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    meta_title = (reader.metadata.title if reader.metadata else None) or None
    title, doc_id = _split_title_id(meta_title, path.stem.replace("_", " "))
    doc = LoadedDocument(source, file_sha256(path), title, doc_id, pages=len(reader.pages))

    sections = _Sections()
    pages_with_text = 0
    for page_no, page in enumerate(reader.pages, start=1):
        body = extract_page_text(page)
        if not body:
            continue
        pages_with_text += 1
        buf: list[str] = []
        current = sections.label

        def flush() -> None:
            if buf:
                text = "\n".join(buf).strip()
                if text:
                    doc.segments.append(Segment(current, text, page_no))
                buf.clear()

        for line in body.split("\n"):
            h = _heading(line)
            if h:
                flush()
                sections.enter(*h)
                current = sections.label
                buf.append(line.strip())  # keep the heading text inside the chunk, too
            else:
                buf.append(line)
        flush()

    if pages_with_text == 0:
        doc.warnings.append(
            f"{source}: no extractable text (scanned PDF?). OCR is not supported, so the file was skipped."
        )
    elif pages_with_text < len(reader.pages):
        doc.warnings.append(f"{source}: {len(reader.pages) - pages_with_text} page(s) without text were skipped.")
    return doc


# ---- DOCX ------------------------------------------------------------------------

def load_docx(path: Path, source: str) -> LoadedDocument:
    import docx
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    d = docx.Document(str(path))
    title, doc_id = _split_title_id(d.core_properties.title or None, path.stem.replace("_", " "))
    doc = LoadedDocument(source, file_sha256(path), title, doc_id)

    sections = _Sections()
    buf: list[str] = []
    current = sections.label

    def flush() -> None:
        if buf:
            text = "\n\n".join(buf).strip()
            if text:
                doc.segments.append(Segment(current, text, None))
            buf.clear()

    for child in d.element.body.iterchildren():
        if child.tag == qn("w:p"):
            par = Paragraph(child, d)
            text = par.text.strip()
            if not text:
                continue
            style = par.style.name if par.style is not None else ""
            if style in ("Heading 1", "Heading 2"):
                flush()
                h = _heading(text)
                level, label = h if h else (1 if style == "Heading 1" else 2, text)
                sections.enter(level, label)
                current = sections.label
                buf.append(label)
            elif style.startswith("List"):
                buf.append(f"- {text}")
            else:
                buf.append(text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, d)
            has_header = table.rows[0]._tr.trPr is not None and table.rows[0]._tr.trPr.find(qn("w:tblHeader")) is not None
            rows = [[c.text.strip() for c in r.cells] for r in table.rows]
            if has_header:
                headers = rows[0]
                lines = ["; ".join(f"{h}: {v}" for h, v in zip(headers, r)) for r in rows[1:]]
            else:  # key/value table such as the document-control block
                lines = [f"{r[0]}: {' '.join(r[1:])}" for r in rows]
            buf.append("\n".join(lines))
    flush()

    if not doc.segments:
        doc.warnings.append(f"{source}: no text found, skipped.")
    return doc


# ---- Markdown / plain text ---------------------------------------------------------

def _meta_from_lines(lines: list[str], fallback: str) -> tuple[str, str | None]:
    """Read '<Policy|Document> title:' and '<Policy|Document> ID:' metadata lines."""
    title, doc_id = fallback, None
    for ln in lines[:20]:
        ln = ln.replace("**", "").strip()
        m = re.match(r"^(?:Policy|Document) title:\s*(.+)$", ln)
        if m:
            title = m.group(1).strip()
        m = re.match(r"^(?:Policy|Document) ID:\s*(.+)$", ln)
        if m:
            doc_id = m.group(1).strip()
    return title, doc_id


def load_markdown(path: Path, source: str) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    title, doc_id = _meta_from_lines(lines, path.stem.replace("_", " "))
    doc = LoadedDocument(source, file_sha256(path), title, doc_id)

    sections = _Sections()
    buf: list[str] = []
    current = sections.label

    def flush() -> None:
        if buf:
            text = "\n".join(buf).strip()
            if text:
                doc.segments.append(Segment(current, text, None))
            buf.clear()

    for line in lines:
        m = re.match(r"^(#{1,3})\s+(.*\S)\s*$", line)
        if m and len(m.group(1)) >= 2:
            flush()
            level = 1 if len(m.group(1)) == 2 else 2
            sections.enter(level, m.group(2).strip())
            current = sections.label
            buf.append(m.group(2).strip())
        elif m:  # '# Title' line
            continue
        else:
            buf.append(line.replace("**", "").rstrip())
    flush()
    if not doc.segments:
        doc.warnings.append(f"{source}: no text found, skipped.")
    return doc


def load_text(path: Path, source: str) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8")
    lines = raw.splitlines()
    title, doc_id = _meta_from_lines(lines, path.stem.replace("_", " "))
    doc = LoadedDocument(source, file_sha256(path), title, doc_id)

    sections = _Sections()
    buf: list[str] = []
    current = sections.label

    def flush() -> None:
        if buf:
            text = "\n".join(buf).strip()
            if text:
                doc.segments.append(Segment(current, text, None))
            buf.clear()

    for i, line in enumerate(lines):
        prev_blank = i == 0 or not lines[i - 1].strip()
        next_blank = i + 1 >= len(lines) or not lines[i + 1].strip()
        h = _heading(line) if (prev_blank and next_blank) else None
        if h:
            flush()
            sections.enter(*h)
            current = sections.label
            buf.append(h[1])
        else:
            buf.append(line.rstrip())
    flush()
    if not doc.segments:
        doc.warnings.append(f"{source}: no text found, skipped.")
    return doc


# ---- dispatch ----------------------------------------------------------------------

def load_document(path: Path, documents_dir: Path) -> LoadedDocument:
    source = path.relative_to(documents_dir).as_posix()
    ext = path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(path, source)
    if ext == ".docx":
        return load_docx(path, source)
    if ext == ".md":
        return load_markdown(path, source)
    if ext == ".txt":
        return load_text(path, source)
    raise ValueError(f"Unsupported file type: {path.suffix}")
