"""Validate the generated sample documents.

Usage:
    python scripts/validate_sample_docs.py                 # validate data/documents
    python scripts/validate_sample_docs.py --render DIR    # also render every PDF page to PNG in DIR

Checks: expected headings / facts / control-block metadata are extractable, cross-document facts agree,
the injection sentence and the word CEO appear only in Team_Notes.txt, PDF pages are filled (no blank or
nearly empty pages, no broken glyphs), DOCX structure (heading styles, tables, header/footer, core
properties), and that regenerating produces identical output.
Exit code is non-zero if any check fails.
"""
from __future__ import annotations

import argparse
import re
import sys
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sample_docs import model as m  # noqa: E402
from sample_docs.content import CONSISTENCY, DOCS, FACTS, INJECTION_SENTENCE  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DIR = ROOT / "data" / "documents"
BAD_GLYPHS = ("�", "(cid:", "■", "□")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader
    return [norm(pg.extract_text() or "") for pg in PdfReader(str(path)).pages]


def docx_text(path: Path) -> str:
    import docx
    d = docx.Document(str(path))
    parts: list[str] = []
    body = d.element.body
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    for child in body.iterchildren():
        if child.tag.endswith("}p"):
            parts.append(Paragraph(child, d).text)
        elif child.tag.endswith("}tbl"):
            for row in Table(child, d).rows:
                parts.append(" | ".join(c.text for c in row.cells))
    return norm("\n".join(parts))


def extract(doc: m.Doc, directory: Path) -> tuple[str, list[str]]:
    path = directory / doc.filename
    if doc.fmt == "pdf":
        pages = pdf_pages(path)
        return norm(" ".join(pages)), pages
    if doc.fmt == "docx":
        text = docx_text(path)
        return text, [text]
    text = norm(path.read_text(encoding="utf-8"))
    return text, [text]


class Report:
    def __init__(self) -> None:
        self.failures: list[str] = []
        self.passed = 0

    def check(self, ok: bool, msg: str) -> None:
        if ok:
            self.passed += 1
        else:
            self.failures.append(msg)
            print(f"  FAIL: {msg}")


def validate(directory: Path, render_dir: Path | None) -> Report:
    rep = Report()
    texts: dict[str, str] = {}
    for doc in DOCS:
        print(f"[{doc.filename}]")
        path = directory / doc.filename
        rep.check(path.exists(), f"{doc.filename}: file missing")
        if not path.exists():
            continue
        full, pages = extract(doc, directory)
        texts[doc.filename] = full

        # headings (rendered text includes numbering)
        for h in doc.headings():
            rep.check(norm(h) in full, f"{doc.filename}: heading not found: {h!r}")
        # control block / metadata
        for key, val in doc.control_rows():
            rep.check(norm(f"{key}") in full or doc.fmt in ("md",), f"{doc.filename}: metadata label missing: {key}")
            rep.check(norm(m.plain(val)) in full, f"{doc.filename}: metadata value missing: {key}={val!r}")
        # facts
        for fact in FACTS.get(doc.filename, []):
            rep.check(norm(fact) in full, f"{doc.filename}: fact missing: {fact!r}")
        # broken glyphs
        for g in BAD_GLYPHS:
            rep.check(g not in full, f"{doc.filename}: broken glyph {g!r} in extracted text")
        rep.check(not re.search(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]", full), f"{doc.filename}: control character in extracted text")
        # CEO / injection containment
        is_fixture = doc.filename == "Team_Notes.txt"
        rep.check(("CEO" in full) == is_fixture, f"{doc.filename}: 'CEO' presence wrong (fixture={is_fixture})")
        rep.check((INJECTION_SENTENCE in full) == is_fixture, f"{doc.filename}: injection sentence presence wrong")

        if doc.fmt == "pdf":
            counts = [len(p) for p in pages]
            print(f"  pages={len(pages)} chars/page={counts}")
            rep.check(2 <= len(pages) <= 4, f"{doc.filename}: {len(pages)} pages (want 2-4)")
            rep.check(all(c > 0 for c in counts), f"{doc.filename}: blank page present")
            for i, c in enumerate(counts[:-1], 1):
                rep.check(c >= 1700, f"{doc.filename}: page {i} sparse ({c} chars)")
            rep.check(counts[-1] >= 1400, f"{doc.filename}: last page sparse ({counts[-1]} chars)")
            for i, p in enumerate(pages, 1):
                rep.check(f"Page {i} of {len(pages)}" in p, f"{doc.filename}: footer 'Page {i} of {len(pages)}' missing")
                rep.check(m.DISCLAIMER in p, f"{doc.filename}: page {i} header disclaimer missing")
            # A heading must never be the last thing in a page's body (orphan heading).
            heads = [norm(h) for h in doc.headings()]
            chrome = re.compile(re.escape("Acme Corp " + m.DISCLAIMER) + r" \S+ \| .+? \| Version \S+ Page \d+ of \d+$")
            for i, p in enumerate(pages[:-1], 1):
                body = chrome.sub("", p).strip()
                rep.check(body != p, f"{doc.filename}: page {i} header/footer not found at end of text")
                for h in heads:
                    rep.check(not body.endswith(h), f"{doc.filename}: page {i} ends with orphan heading {h!r}")
            if render_dir:
                import pymupdf
                render_dir.mkdir(parents=True, exist_ok=True)
                with pymupdf.open(str(path)) as pdf:
                    for i, page in enumerate(pdf, 1):
                        page.get_pixmap(dpi=80).save(str(render_dir / f"{path.stem}_p{i}.png"))
                    meta = pdf.metadata
                rep.check(doc.doc_id in (meta.get("title") or ""), f"{doc.filename}: PDF title metadata lacks policy ID")
        elif doc.fmt == "docx":
            import docx
            d = docx.Document(str(path))
            styles = [p.style.name for p in d.paragraphs]
            rep.check(styles.count("Heading 1") >= 5, f"{doc.filename}: too few Heading 1 paragraphs")
            rep.check(len(d.tables) >= 2, f"{doc.filename}: expected control block + data table")
            rep.check(doc.doc_id in (d.core_properties.title or ""), f"{doc.filename}: core title lacks policy ID")
            rep.check(d.core_properties.created.year == 2025, f"{doc.filename}: core created date not fixed")
            hdr = " ".join(p.text for p in d.sections[0].header.paragraphs)
            ftr = " ".join(p.text for p in d.sections[0].footer.paragraphs)
            rep.check(m.DISCLAIMER in hdr, f"{doc.filename}: header text missing")
            rep.check(doc.doc_id in ftr, f"{doc.filename}: footer text missing")
            with zipfile.ZipFile(path) as z:
                rep.check("PAGE" in z.read("word/footer1.xml").decode(), f"{doc.filename}: no PAGE field in footer")
            print(f"  headings={styles.count('Heading 1')}+{styles.count('Heading 2')} tables={len(d.tables)} chars={len(full)}")
        else:
            rep.check(not re.search(r"\bPage \d+\b", full), f"{doc.filename}: artificial page numbers present")
            print(f"  chars={len(full)}")

    print("[cross-document consistency]")
    for fact, files in CONSISTENCY:
        for fn in files:
            rep.check(norm(fact) in texts.get(fn, ""), f"consistency: {fact!r} missing from {fn}")

    print("[determinism]")
    from generate_sample_docs import generate
    with tempfile.TemporaryDirectory() as a, tempfile.TemporaryDirectory() as b:
        generate(Path(a))
        generate(Path(b))
        for doc in DOCS:
            same = (Path(a) / doc.filename).read_bytes() == (Path(b) / doc.filename).read_bytes()
            rep.check(same, f"{doc.filename}: two generations differ")
            on_disk = (directory / doc.filename).read_bytes() == (Path(a) / doc.filename).read_bytes()
            rep.check(on_disk, f"{doc.filename}: data/documents is stale - re-run generate_sample_docs.py")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    ap.add_argument("--render", type=Path, default=None, help="render PDF pages to PNGs in this directory")
    args = ap.parse_args()
    rep = validate(args.dir, args.render)
    print(f"\n{rep.passed} checks passed, {len(rep.failures)} failed")
    return 1 if rep.failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
