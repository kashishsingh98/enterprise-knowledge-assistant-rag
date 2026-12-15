"""Index lifecycle: build (atomically), validate, switch, load, and detect staleness.

Layout under settings.storage_dir:
    CURRENT                    text file holding the active index id (written via os.replace)
    index_<timestamp>/
        chroma/                ChromaDB persistent store (vectors)
        chunks.jsonl           one Chunk per line (source of truth for text; also feeds BM25) - no pickle
        manifest.json          written LAST; an index without a manifest is incomplete and never activated

A rebuild never touches the active index until the new one is fully built and validated; on any failure
the partial directory is deleted and CURRENT keeps pointing at the previous index.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import BaseModel

from src.config import Settings, settings as default_settings
from src.ingestion.chunker import chunk_document
from src.ingestion.loaders import LOADER_VERSION, LoadedDocument, discover, file_sha256, load_document
from src.models import Chunk

SCHEMA_VERSION = 1
COLLECTION_NAME = "chunks"
CURRENT_FILE = "CURRENT"

Log = Callable[[str], None]


class IndexBuildError(RuntimeError):
    pass


class DocSummary(BaseModel):
    source: str
    sha256: str
    doc_title: str
    doc_id: str | None = None
    pages: int | None = None
    chunks: int


class Manifest(BaseModel):
    schema_version: int = SCHEMA_VERSION
    index_id: str
    created_at: str
    corpus_hash: str
    embedding_model: str
    loader_version: int = 1  # manifests written before loader versions existed count as version 1
    chunk_size: int
    chunk_overlap: int
    chunk_count: int
    collection: str = COLLECTION_NAME
    documents: list[DocSummary]


class StatusCode(str, Enum):
    MISSING = "missing"            # no index built yet
    OK = "ok"
    STALE = "stale"                # documents changed since the index was built
    INCOMPATIBLE = "incompatible"  # embedding model / chunk settings / schema differ -> rebuild required
    CORRUPT = "corrupt"            # files missing or inconsistent -> rebuild required


@dataclass
class IndexStatus:
    code: StatusCode
    message: str
    manifest: Manifest | None = None

    @property
    def usable(self) -> bool:
        """True when the index can answer questions (stale indexes still work, with a warning)."""
        return self.code in (StatusCode.OK, StatusCode.STALE)


@dataclass
class LoadedIndex:
    index_id: str
    path: Path
    manifest: Manifest

    @property
    def chroma_dir(self) -> Path:
        return self.path / "chroma"

    @property
    def chunks_path(self) -> Path:
        return self.path / "chunks.jsonl"

    def load_chunks(self) -> list[Chunk]:
        return read_chunks(self.chunks_path)


# ---- small helpers ------------------------------------------------------------------

def atomic_write_text(path: Path, text: str) -> None:
    """Write via a temp file in the same directory, fsync, then os.replace (atomic on POSIX/Windows)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_chunks(path: Path, chunks: list[Chunk]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")


def read_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


def corpus_fingerprint(documents_dir: Path) -> tuple[str, dict[str, str]]:
    """sha256 over sorted (relative path, file sha256). Independent of parsers, so it is cheap and stable."""
    files, _ = discover(documents_dir)
    per_file = {p.relative_to(documents_dir).as_posix(): file_sha256(p) for p in files}
    h = hashlib.sha256()
    for rel in sorted(per_file):
        h.update(f"{rel}\0{per_file[rel]}\n".encode("utf-8"))
    return h.hexdigest(), per_file


def _new_index_id() -> str:
    return datetime.now(timezone.utc).strftime("index_%Y%m%dT%H%M%S%fZ")


def _release_chroma_cache() -> None:
    """Chroma caches clients per path; drop them so files can be deleted/reopened cleanly."""
    try:
        from chromadb.api.shared_system_client import SharedSystemClient
        SharedSystemClient.clear_system_cache()
    except Exception:  # pragma: no cover - best effort across chromadb versions
        pass


def make_embeddings(cfg: Settings):
    from langchain_openai import OpenAIEmbeddings
    from pydantic import SecretStr

    return OpenAIEmbeddings(model=cfg.embedding_model, api_key=SecretStr(cfg.require_api_key()))


def _vectorstore(chroma_dir: Path, embeddings):
    import chromadb
    from chromadb.config import Settings as ChromaSettings
    from langchain_chroma import Chroma

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(chroma_dir),
        collection_metadata={"hnsw:space": "cosine"},
        client_settings=ChromaSettings(anonymized_telemetry=False, is_persistent=True, persist_directory=str(chroma_dir)),
    )


def open_vectorstore(index: LoadedIndex, embeddings):
    """Vector store handle for retrieval (used from Phase 2)."""
    return _vectorstore(index.chroma_dir, embeddings)


# ---- load & status --------------------------------------------------------------------

def load_index(storage_dir: Path) -> LoadedIndex | None:
    """Return the active index, or None if there is none / it is unreadable."""
    current = storage_dir / CURRENT_FILE
    if not current.exists():
        return None
    index_id = current.read_text(encoding="utf-8").strip()
    path = storage_dir / index_id
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return LoadedIndex(index_id=index_id, path=path, manifest=manifest)


def get_status(documents_dir: Path | None = None, storage_dir: Path | None = None,
               cfg: Settings | None = None) -> IndexStatus:
    cfg = cfg or default_settings
    documents_dir = documents_dir or cfg.documents_dir
    storage_dir = storage_dir or cfg.storage_dir

    current = storage_dir / CURRENT_FILE
    if not current.exists():
        return IndexStatus(StatusCode.MISSING, "No index has been built yet. Run `python ingest.py`.")
    idx = load_index(storage_dir)
    if idx is None:
        return IndexStatus(StatusCode.CORRUPT, "The active index is missing or its manifest is unreadable. Rebuild it.")
    m = idx.manifest
    if not idx.chunks_path.exists() or not idx.chroma_dir.exists():
        return IndexStatus(StatusCode.CORRUPT, "Index files are missing. Rebuild it.", m)
    with idx.chunks_path.open(encoding="utf-8") as f:
        lines = sum(1 for ln in f if ln.strip())
    if lines != m.chunk_count:
        return IndexStatus(StatusCode.CORRUPT, f"Index is inconsistent ({lines} stored chunks, manifest says {m.chunk_count}). Rebuild it.", m)
    if m.schema_version != SCHEMA_VERSION:
        return IndexStatus(StatusCode.INCOMPATIBLE, "Index was built by an incompatible version. Rebuild it.", m)
    if m.loader_version != LOADER_VERSION:
        return IndexStatus(StatusCode.INCOMPATIBLE,
                           "Documents are now parsed differently than when the index was built. Rebuild it.", m)
    if m.embedding_model != cfg.embedding_model:
        return IndexStatus(
            StatusCode.INCOMPATIBLE,
            f"Index was built with embedding model '{m.embedding_model}' but '{cfg.embedding_model}' is configured. Rebuild it.", m)
    if (m.chunk_size, m.chunk_overlap) != (cfg.chunk_size, cfg.chunk_overlap):
        return IndexStatus(StatusCode.INCOMPATIBLE, "Chunking settings changed since the index was built. Rebuild it.", m)
    current_hash, _ = corpus_fingerprint(documents_dir)
    if current_hash != m.corpus_hash:
        return IndexStatus(StatusCode.STALE, "Documents changed since the index was built. Rebuild to include the changes.", m)
    return IndexStatus(StatusCode.OK, "Index is up to date.", m)


# ---- load documents + chunk (no API calls) ---------------------------------------------

def load_and_chunk(documents_dir: Path, cfg: Settings | None = None) -> tuple[list[LoadedDocument], list[Chunk], list[str]]:
    cfg = cfg or default_settings
    files, warnings = discover(documents_dir)
    docs: list[LoadedDocument] = []
    chunks: list[Chunk] = []
    for path in files:
        doc = load_document(path, documents_dir)
        warnings.extend(doc.warnings)
        docs.append(doc)
        chunks.extend(chunk_document(doc, cfg.chunk_size, cfg.chunk_overlap))
    ids = [c.chunk_id for c in chunks]
    if len(ids) != len(set(ids)):  # pragma: no cover - counter makes ids unique per document
        raise IndexBuildError("Duplicate chunk ids across documents.")
    return docs, chunks, warnings


# ---- build ---------------------------------------------------------------------------

def build_index(documents_dir: Path | None = None, storage_dir: Path | None = None, *,
                cfg: Settings | None = None, embeddings=None, log: Log = print) -> Manifest:
    """Build a new index atomically and make it current. Raises IndexBuildError on failure."""
    cfg = cfg or default_settings
    documents_dir = documents_dir or cfg.documents_dir
    storage_dir = storage_dir or cfg.storage_dir
    if not documents_dir.exists():
        raise IndexBuildError(f"Documents folder not found: {documents_dir}")

    docs, chunks, warnings = load_and_chunk(documents_dir, cfg)
    for w in warnings:
        log(f"  warning: {w}")
    if not chunks:
        raise IndexBuildError("No text could be extracted from any document; nothing to index.")

    corpus_hash, per_file = corpus_fingerprint(documents_dir)
    embeddings = embeddings or make_embeddings(cfg)
    index_id = _new_index_id()
    new_dir = storage_dir / index_id
    storage_dir.mkdir(parents=True, exist_ok=True)

    try:
        new_dir.mkdir()
        write_chunks(new_dir / "chunks.jsonl", chunks)

        vs = _vectorstore(new_dir / "chroma", embeddings)
        bs = cfg.embedding_batch_size
        for start in range(0, len(chunks), bs):
            batch = chunks[start:start + bs]
            vs.add_texts(
                texts=[c.embed_text() for c in batch],
                metadatas=[{"chunk_id": c.chunk_id, "source": c.source, "page": c.page if c.page is not None else -1,
                            "section": c.section} for c in batch],
                ids=[c.chunk_id for c in batch],
            )
            log(f"  embedded {min(start + bs, len(chunks))}/{len(chunks)} chunks")

        # Validate before activating: vector count must match the JSONL line count.
        stored = vs._collection.count()
        n_lines = len(read_chunks(new_dir / "chunks.jsonl"))
        if not (stored == n_lines == len(chunks) > 0):
            raise IndexBuildError(f"Validation failed: chroma={stored}, jsonl={n_lines}, expected={len(chunks)}")
        del vs
        _release_chroma_cache()

        by_source: dict[str, int] = {}
        for c in chunks:
            by_source[c.source] = by_source.get(c.source, 0) + 1
        manifest = Manifest(
            index_id=index_id,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            corpus_hash=corpus_hash,
            embedding_model=cfg.embedding_model,
            loader_version=LOADER_VERSION,
            chunk_size=cfg.chunk_size,
            chunk_overlap=cfg.chunk_overlap,
            chunk_count=len(chunks),
            documents=[
                DocSummary(source=d.source, sha256=per_file[d.source], doc_title=d.doc_title, doc_id=d.doc_id,
                           pages=d.pages, chunks=by_source.get(d.source, 0))
                for d in docs
            ],
        )
        atomic_write_text(new_dir / "manifest.json", manifest.model_dump_json(indent=2) + "\n")
        atomic_write_text(storage_dir / CURRENT_FILE, index_id + "\n")  # the switch
    except BaseException:
        _release_chroma_cache()
        shutil.rmtree(new_dir, ignore_errors=True)  # previous index (and CURRENT) are untouched
        raise

    # Remove superseded indexes only after the switch succeeded.
    for old in storage_dir.glob("index_*"):
        if old.is_dir() and old.name != index_id:
            shutil.rmtree(old, ignore_errors=True)
    return manifest
