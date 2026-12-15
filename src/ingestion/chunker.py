"""Chunking: split each section-segment into ~800-character chunks with 120 overlap, assign stable IDs."""
from __future__ import annotations

import hashlib

from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.ingestion.loaders import LoadedDocument, Segment
from src.models import Chunk


def normalize(text: str) -> str:
    return " ".join(text.split())


def make_chunk_id(source: str, page: int | None, content: str) -> str:
    """sha256(rel_path | page | normalised content) - stable across runs and machines."""
    raw = f"{source}|{'' if page is None else page}|{normalize(content)}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def pack_segments(segments: list[Segment], limit: int) -> list[Segment]:
    """Merge neighbouring segments on the same page and under the same top-level section while they fit
    in `limit` characters, so chunks are close to the target size instead of one tiny chunk per subsection.
    A merged segment is labelled with the top-level section; an unmerged one keeps its full label."""
    packed: list[Segment] = []
    cur: Segment | None = None
    cur_top = ""
    for seg in segments:
        top = seg.section.split(" > ")[0]
        if cur is not None and cur.page == seg.page and cur_top == top and len(cur.text) + 2 + len(seg.text) <= limit:
            cur.text += "\n\n" + seg.text
            if cur.section != seg.section:
                cur.section = top
        else:
            if cur is not None:
                packed.append(cur)
            cur, cur_top = Segment(seg.section, seg.text, seg.page), top
    if cur is not None:
        packed.append(cur)
    return packed


def chunk_document(doc: LoadedDocument, chunk_size: int = 800, chunk_overlap: int = 120) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks: list[Chunk] = []
    seen: dict[str, int] = {}
    for seg in pack_segments(doc.segments, chunk_size):
        for piece in splitter.split_text(seg.text):
            piece = piece.strip()
            if not piece:
                continue
            base = make_chunk_id(doc.source, seg.page, piece)
            seen[base] = seen.get(base, 0) + 1
            chunk_id = base if seen[base] == 1 else f"{base}-{seen[base]}"  # rare duplicate: occurrence counter
            chunks.append(
                Chunk(
                    chunk_id=chunk_id, source=doc.source, doc_title=doc.doc_title, doc_id=doc.doc_id,
                    section=seg.section, page=seg.page, chunk_index=len(chunks), text=piece,
                )
            )
    return chunks
