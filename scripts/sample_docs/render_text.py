"""Markdown and plain-text renderers. No page numbers; headings carry the section for citations."""
from __future__ import annotations

from pathlib import Path

from . import model as m


def _meta_lines(doc: m.Doc) -> list[str]:
    return [f"{k}: {m.plain(v)}" for k, v in doc.control_rows()]


def render_markdown(doc: m.Doc) -> str:
    out = [f"# {doc.title}", ""]
    out += [f"**{k}:** {v}  " for k, v in doc.control_rows()]
    out.append("")
    for blk, label in m.numbered(doc.blocks):
        if isinstance(blk, m.H1):
            out += [f"## {label} {blk.text}", ""]
        elif isinstance(blk, m.H2):
            # In the FAQ, level-2 headings are the questions themselves.
            out += [f"### {blk.text}", ""]
        elif isinstance(blk, m.P):
            out += [blk.text, ""]
        elif isinstance(blk, m.Bullets):
            out += [f"- {i}" for i in blk.items] + [""]
        elif isinstance(blk, m.Table):
            out.append("| " + " | ".join(blk.headers) + " |")
            out.append("|" + "|".join(" --- " for _ in blk.headers) + "|")
            out += ["| " + " | ".join(r) + " |" for r in blk.rows]
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def render_txt(doc: m.Doc) -> str:
    out = [f"Acme Corp - {doc.title} ({doc.doc_id})", ""]
    out += _meta_lines(doc)
    out.append("")
    for blk, label in m.numbered(doc.blocks):
        if isinstance(blk, m.H1):
            out += [f"{label} {blk.text}", ""]
        elif isinstance(blk, m.H2):
            out += [f"{label} {blk.text}", ""]
        elif isinstance(blk, m.P):
            out += [m.plain(blk.text), ""]
        elif isinstance(blk, m.Bullets):
            out += [f"- {m.plain(i)}" for i in blk.items] + [""]
        elif isinstance(blk, m.Table):
            for row in blk.rows:
                rest = "; ".join(f"{h}: {v}" for h, v in zip(blk.headers[1:], row[1:]))
                out.append(f"- {row[0]} -- {rest}")
            out.append("")
    return "\n".join(out).rstrip() + "\n"


def write_text(path: Path, doc: m.Doc) -> None:
    text = render_markdown(doc) if doc.fmt == "md" else render_txt(doc)
    path.write_text(text, encoding="utf-8", newline="\n")
