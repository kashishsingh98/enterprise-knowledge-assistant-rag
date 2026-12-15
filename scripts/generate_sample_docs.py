"""Generate the fictional Acme Corp sample documents (deterministic output).

Usage:  python scripts/generate_sample_docs.py [--out data/documents]

All content lives in scripts/sample_docs/content.py; renderers are in render_*.py.
Output is reproducible: ReportLab runs in invariant mode, DOCX core properties are fixed and
ZIP entries are normalised, and no timestamps or paths are embedded. Re-running produces
byte-identical files.

Fixtures worth knowing about (see content.py):
  * Team_Notes.txt  - deliberate prompt-injection fixture; the only file that mentions the CEO.
  * No document states what the CEO earns (out-of-scope / refusal test).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sample_docs.content import DOCS  # noqa: E402
from sample_docs.render_docx import write_docx  # noqa: E402
from sample_docs.render_pdf import write_pdf  # noqa: E402
from sample_docs.render_text import write_text  # noqa: E402

WRITERS = {"pdf": write_pdf, "docx": write_docx, "md": write_text, "txt": write_text}


def generate(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for doc in DOCS:
        path = out_dir / doc.filename
        WRITERS[doc.fmt](path, doc)
        written.append(path)
    return written


def main() -> None:
    default_out = Path(__file__).resolve().parent.parent / "data" / "documents"
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=default_out)
    args = ap.parse_args()
    for path in generate(args.out):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        print(f"{digest}  {path.name}  ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
