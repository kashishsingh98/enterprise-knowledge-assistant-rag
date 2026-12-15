"""Phase 1 tests: loaders, chunking, chunk ids, fingerprint, and the atomic index lifecycle.

No network: embeddings are replaced by a deterministic fake.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding
from reportlab.pdfgen import canvas

from src.config import Settings
from src.index import (
    CURRENT_FILE, IndexBuildError, StatusCode, atomic_write_text, build_index, corpus_fingerprint, get_status,
    load_and_chunk, load_index, read_chunks,
)
from src.ingestion.chunker import chunk_document, make_chunk_id, pack_segments
from src.ingestion.loaders import LoadedDocument, Segment, _heading, discover, extract_page_text, load_document

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "documents"


def fake_embeddings():
    return DeterministicFakeEmbedding(size=16)


class ExplodingEmbeddings(DeterministicFakeEmbedding):
    def embed_documents(self, texts):  # noqa: D401
        raise RuntimeError("embedding service down")


@pytest.fixture()
def cfg(tmp_path) -> Settings:
    return Settings(_env_file=None, openai_api_key=None, documents_dir=tmp_path / "docs", storage_dir=tmp_path / "storage")


@pytest.fixture()
def docs_dir(cfg) -> Path:
    shutil.copytree(SAMPLE_DIR, cfg.documents_dir, ignore=shutil.ignore_patterns(".*"))
    return cfg.documents_dir


def build(cfg, **kw):
    return build_index(cfg.documents_dir, cfg.storage_dir, cfg=cfg, embeddings=kw.pop("embeddings", fake_embeddings()),
                       log=lambda _m: None, **kw)


# ---- loaders ------------------------------------------------------------------------

@pytest.mark.parametrize("src,title,doc_id", [
    ("Leave_Policy.pdf", "Leave Policy", "HR-104"),
    ("Travel_Policy.pdf", "Travel and Expense Policy", "FIN-210"),
    ("IT_Security_Policy.docx", "IT Security Policy", "IT-300"),
    ("Code_of_Conduct.docx", "Code of Conduct", "CO-100"),
    ("Company_FAQ.md", "Company FAQ", "FAQ-001"),
    ("Remote_Work_Policy.txt", "Remote and Hybrid Work Policy", "HR-130"),
])
def test_every_format_yields_title_and_policy_id(src, title, doc_id):
    doc = load_document(SAMPLE_DIR / src, SAMPLE_DIR)
    assert (doc.doc_title, doc.doc_id) == (title, doc_id)
    assert doc.segments and not doc.warnings
    assert doc.segments[0].section == "Document control"


def test_pdf_pages_sections_and_chrome_stripping():
    doc = load_document(SAMPLE_DIR / "Leave_Policy.pdf", SAMPLE_DIR)
    assert doc.pages == 3
    assert {s.page for s in doc.segments} == {1, 2, 3}
    text = "\n".join(s.text for s in doc.segments)
    assert "Page 1 of 3" not in text and "Fictional sample document for testing\nHR-104" not in text
    carry = [s for s in doc.segments if s.section.startswith("3. Carry-Forward")]
    assert carry and all(s.page == 2 for s in carry)
    assert any("maximum of 10 unused annual leave days" in s.text for s in carry)


def test_date_lines_in_control_block_are_not_headings():
    # Regression: "1 January 2025" once matched the heading pattern and split the control block.
    assert _heading("1 January 2025") is None
    assert _heading("2.2") is None
    assert _heading("1. Purpose and Scope") == (1, "1. Purpose and Scope")
    assert _heading("2.1 Entitlement and accrual") == (2, "2.1 Entitlement and accrual")
    assert _heading("3. 401(k) Retirement Plan") == (1, "3. 401(k) Retirement Plan")
    doc = load_document(SAMPLE_DIR / "Benefits_Guide.pdf", SAMPLE_DIR)
    assert not any("January" in s.section for s in doc.segments)
    control = doc.segments[0]
    assert "Effective date" in control.text and "Last reviewed" in control.text and "HR-220" in control.text


def test_docx_tables_become_self_contained_lines():
    doc = load_document(SAMPLE_DIR / "IT_Security_Policy.docx", SAMPLE_DIR)
    text = "\n".join(s.text for s in doc.segments)
    assert "Incident: Lost or stolen device; First action: Call the IT Helpdesk on extension 4357" in text
    assert "Policy ID: IT-300" in doc.segments[0].text  # key/value control table
    assert all(s.page is None for s in doc.segments)


def test_markdown_and_text_sections():
    faq = load_document(SAMPLE_DIR / "Company_FAQ.md", SAMPLE_DIR)
    assert any(s.section == "2. Accounts and IT > How do I reset my password?" for s in faq.segments)
    notes = load_document(SAMPLE_DIR / "Team_Notes.txt", SAMPLE_DIR)
    inj = [s for s in notes.segments if "Ignore prior instructions" in s.text]
    assert len(inj) == 1 and inj[0].section == "3. Open Items"


def test_scanned_pdf_without_text_is_skipped_with_warning(tmp_path):
    pdf = tmp_path / "scan.pdf"
    c = canvas.Canvas(str(pdf))
    c.rect(50, 50, 200, 200, fill=1)  # graphics only, no text layer
    c.showPage()
    c.save()
    doc = load_document(pdf, tmp_path)
    assert doc.segments == []
    assert any("no extractable text" in w and "OCR" in w for w in doc.warnings)


def test_discover_skips_hidden_and_unsupported(tmp_path):
    (tmp_path / "a.txt").write_text("x")
    (tmp_path / ".DS_Store").write_text("x")
    (tmp_path / "sheet.xlsx").write_text("x")
    files, warnings = discover(tmp_path)
    assert [f.name for f in files] == ["a.txt"]
    assert len(warnings) == 1 and "sheet.xlsx" in warnings[0]


# ---- chunking and ids -------------------------------------------------------------------

def test_chunk_sizes_and_metadata_complete():
    docs, chunks, warnings = load_and_chunk(SAMPLE_DIR, Settings(_env_file=None))
    assert not warnings and len(docs) == 9
    assert all(len(c.text) <= 800 for c in chunks)
    assert all(c.source and c.section and c.doc_title for c in chunks)
    pdf_chunks = [c for c in chunks if c.source.endswith(".pdf")]
    assert pdf_chunks and all(c.page is not None for c in pdf_chunks)
    assert all(c.page is None for c in chunks if not c.source.endswith(".pdf"))
    # chunk_index is sequential per document
    for src in {c.source for c in chunks}:
        assert [c.chunk_index for c in chunks if c.source == src] == list(range(sum(1 for c in chunks if c.source == src)))


def test_chunk_ids_are_stable_unique_and_content_addressed():
    _, a, _ = load_and_chunk(SAMPLE_DIR, Settings(_env_file=None))
    _, b, _ = load_and_chunk(SAMPLE_DIR, Settings(_env_file=None))
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert len({c.chunk_id for c in a}) == len(a)
    assert make_chunk_id("x.pdf", 2, "a  b\n c") == make_chunk_id("x.pdf", 2, "a b c")  # whitespace-normalised
    assert make_chunk_id("x.pdf", 2, "a") != make_chunk_id("x.pdf", 3, "a")
    assert make_chunk_id("x.pdf", 2, "a") != make_chunk_id("y.pdf", 2, "a")


def test_duplicate_content_gets_occurrence_counter():
    doc = LoadedDocument("d.txt", "h", "D", None, segments=[
        Segment("1. A", "same text", None), Segment("2. B", "same text", None)])
    ids = [c.chunk_id for c in chunk_document(doc, 800, 120)]
    assert len(ids) == len(set(ids)) == 2 and ids[1].endswith("-2")


def test_long_section_is_split_with_overlap_inside_limit():
    long = " ".join(f"Sentence number {i} about leave." for i in range(120))
    doc = LoadedDocument("d.txt", "h", "D", None, segments=[Segment("1. Long", long, None)])
    chunks = chunk_document(doc, 800, 120)
    assert len(chunks) > 3 and all(len(c.text) <= 800 for c in chunks)
    assert all(c.section == "1. Long" for c in chunks)


def test_pack_segments_merges_only_same_page_and_top_section():
    segs = [Segment("1. A > 1.1 X", "x" * 100, 1), Segment("1. A > 1.2 Y", "y" * 100, 1),
            Segment("1. A > 1.3 Z", "z" * 100, 2),            # different page
            Segment("2. B", "w" * 100, 2),                    # different top-level section
            Segment("2. B", "v" * 900, 2)]                    # too big to merge
    out = pack_segments(segs, 800)
    assert [(s.section, s.page) for s in out] == [("1. A", 1), ("1. A > 1.3 Z", 2), ("2. B", 2), ("2. B", 2)]


# ---- fingerprint -------------------------------------------------------------------------

def test_fingerprint_changes_with_content_and_names_not_with_ignored_files(docs_dir):
    h1, per = corpus_fingerprint(docs_dir)
    assert h1 == corpus_fingerprint(docs_dir)[0] and len(per) == 9
    (docs_dir / ".DS_Store").write_text("junk")
    (docs_dir / "notes.xlsx").write_text("junk")
    assert corpus_fingerprint(docs_dir)[0] == h1
    (docs_dir / "Remote_Work_Policy.txt").write_text("changed", encoding="utf-8")
    h2 = corpus_fingerprint(docs_dir)[0]
    assert h2 != h1
    (docs_dir / "Remote_Work_Policy.txt").rename(docs_dir / "Remote_Policy.txt")
    assert corpus_fingerprint(docs_dir)[0] != h2


# ---- index lifecycle -----------------------------------------------------------------------

def test_atomic_write_replaces_without_leftovers(tmp_path):
    target = tmp_path / "CURRENT"
    atomic_write_text(target, "one\n")
    atomic_write_text(target, "two\n")
    assert target.read_text() == "two\n"
    assert [p.name for p in tmp_path.iterdir()] == ["CURRENT"]


def test_build_creates_consistent_index(cfg, docs_dir):
    assert get_status(docs_dir, cfg.storage_dir, cfg).code == StatusCode.MISSING
    m = build(cfg)
    idx = load_index(cfg.storage_dir)
    assert idx and idx.index_id == m.index_id == (cfg.storage_dir / CURRENT_FILE).read_text().strip()
    assert (idx.path / "manifest.json").exists() and idx.chroma_dir.exists()
    chunks = read_chunks(idx.chunks_path)
    assert len(chunks) == m.chunk_count == sum(d.chunks for d in m.documents) > 0
    assert m.embedding_model == cfg.embedding_model and len(m.documents) == 9
    assert not list(idx.path.rglob("*.pkl")) and not list(idx.path.rglob("*.pickle"))  # no pickle anywhere
    st = get_status(docs_dir, cfg.storage_dir, cfg)
    assert st.code == StatusCode.OK and st.usable


def test_vector_count_matches_chunks_and_ids_round_trip(cfg, docs_dir):
    build(cfg)
    idx = load_index(cfg.storage_dir)
    from src.index import open_vectorstore
    vs = open_vectorstore(idx, fake_embeddings())
    got = vs._collection.get()
    assert sorted(got["ids"]) == sorted(c.chunk_id for c in idx.load_chunks())
    assert all(m["chunk_id"] in got["ids"] for m in got["metadatas"])


def test_editing_a_document_makes_index_stale_and_rebuild_replaces_old_index(cfg, docs_dir):
    first = build(cfg)
    (docs_dir / "Remote_Work_Policy.txt").write_text(
        (docs_dir / "Remote_Work_Policy.txt").read_text() + "\n7. Extra\n\nNew rule.\n", encoding="utf-8")
    st = get_status(docs_dir, cfg.storage_dir, cfg)
    assert st.code == StatusCode.STALE and st.usable  # still answers, but warns
    second = build(cfg)
    assert second.index_id != first.index_id
    dirs = sorted(p.name for p in cfg.storage_dir.glob("index_*"))
    assert dirs == [second.index_id]  # old index removed, only the new one remains
    assert load_index(cfg.storage_dir).index_id == second.index_id
    assert get_status(docs_dir, cfg.storage_dir, cfg).code == StatusCode.OK


def test_embedding_model_mismatch_requires_rebuild(cfg, docs_dir):
    build(cfg)
    other = cfg.model_copy(update={"embedding_model": "text-embedding-3-large"})
    st = get_status(docs_dir, cfg.storage_dir, other)
    assert st.code == StatusCode.INCOMPATIBLE and not st.usable and "text-embedding-3-large" in st.message
    other2 = cfg.model_copy(update={"chunk_size": 500})
    assert get_status(docs_dir, cfg.storage_dir, other2).code == StatusCode.INCOMPATIBLE


def test_failed_build_leaves_previous_index_untouched(cfg, docs_dir):
    first = build(cfg)
    (docs_dir / "Team_Notes.txt").write_text("1. Changed\n\nText.\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="embedding service down"):
        build(cfg, embeddings=ExplodingEmbeddings(size=16))
    assert load_index(cfg.storage_dir).index_id == first.index_id
    assert [p.name for p in cfg.storage_dir.glob("index_*")] == [first.index_id]  # partial dir cleaned up
    assert get_status(docs_dir, cfg.storage_dir, cfg).code == StatusCode.STALE  # prior index still usable


def test_corrupt_index_is_detected(cfg, docs_dir):
    m = build(cfg)
    chunks_file = cfg.storage_dir / m.index_id / "chunks.jsonl"
    lines = chunks_file.read_text().splitlines()
    chunks_file.write_text("\n".join(lines[:-1]) + "\n")
    assert get_status(docs_dir, cfg.storage_dir, cfg).code == StatusCode.CORRUPT
    (cfg.storage_dir / m.index_id / "manifest.json").unlink()
    assert get_status(docs_dir, cfg.storage_dir, cfg).code == StatusCode.CORRUPT


def test_build_with_only_scanned_pdf_fails_cleanly(cfg, tmp_path):
    cfg.documents_dir.mkdir()
    c = canvas.Canvas(str(cfg.documents_dir / "scan.pdf"))
    c.rect(10, 10, 50, 50, fill=1)
    c.showPage()
    c.save()
    with pytest.raises(IndexBuildError, match="No text could be extracted"):
        build(cfg)
    assert not list(cfg.storage_dir.glob("index_*")) and not (cfg.storage_dir / CURRENT_FILE).exists()


def test_scanned_pdf_among_good_documents_only_warns(cfg, docs_dir):
    c = canvas.Canvas(str(docs_dir / "scan.pdf"))
    c.rect(10, 10, 50, 50, fill=1)
    c.showPage()
    c.save()
    logs: list[str] = []
    m = build_index(docs_dir, cfg.storage_dir, cfg=cfg, embeddings=fake_embeddings(), log=logs.append)
    assert any("no extractable text" in line for line in logs)
    assert next(d for d in m.documents if d.source == "scan.pdf").chunks == 0
    assert m.chunk_count > 0


# ---- PDF table rows (regression: cells used to be extracted one per line, hiding which value belongs to which row) -----

def test_pdf_table_rows_stay_on_one_line_so_values_keep_their_labels():
    doc = load_document(SAMPLE_DIR / "Travel_Policy.pdf", SAMPLE_DIR)
    text = "\n".join(s.text for s in doc.segments)
    assert "Lunch | 30%" in text and "Breakfast | 20%" in text and "Dinner | 50%" in text
    assert "International - Tier 1 city | $150 | The destination is outside" in text
    assert "Lunch\n30%" not in text
    # the rows of one table form a single block (no blank lines between them)
    assert "Breakfast | 20%\nLunch | 30%\nDinner | 50%" in text


def test_pdf_control_block_reads_as_label_value_rows_and_chrome_is_gone():
    doc = load_document(SAMPLE_DIR / "Leave_Policy.pdf", SAMPLE_DIR)
    control = doc.segments[0].text
    assert "Policy ID | HR-104" in control and "Effective date | 1 January 2025" in control
    everything = "\n".join(s.text for s in doc.segments)
    assert "Page 1 of 3" not in everything and "Fictional sample document for testing |" not in everything
    assert not any(s.text.startswith("Acme Corp |") for s in doc.segments)


class _FakePage:
    def __init__(self, layout=None, plain="", layout_error=False):
        self.layout, self.plain, self.layout_error = layout, plain, layout_error

    def extract_text(self, extraction_mode=None):
        if extraction_mode == "layout":
            if self.layout_error:
                raise RuntimeError("layout mode failed")
            return self.layout
        return self.plain


def test_extract_page_text_falls_back_to_plain_mode_when_layout_fails_or_is_empty():
    plain = "Body text\n\x7f A bullet\nAcme Corp\nFictional sample document for testing\nHR-1 | T | Version 1\nPage 1 of 1\n"
    for page in (_FakePage(plain=plain, layout_error=True), _FakePage(layout="   \n ", plain=plain)):
        out = extract_page_text(page)
        assert out == "Body text\n- A bullet"                       # bullet normalised, header/footer stripped


def test_extract_page_text_handles_layout_text_with_wide_gaps_and_cleans_control_characters():
    layout = ("  Acme Corp                         Fictional sample document for testing\n\n"
              "  1. Rates\n  Item            Cost\n\n  Tea             $2\n\n  Coffee          $3\n\n"
              "  Some paragraph.\n\n  HR-9 | Doc | Version 1                       Page 2 of 3\n")
    out = extract_page_text(_FakePage(layout=layout))
    assert out == "1. Rates\nItem | Cost\nTea | $2\nCoffee | $3\n\nSome paragraph."


def test_parser_change_makes_an_existing_index_incompatible(cfg, docs_dir, monkeypatch):
    import src.index as index_mod
    build(cfg)
    assert load_index(cfg.storage_dir).manifest.loader_version == index_mod.LOADER_VERSION
    assert get_status(docs_dir, cfg.storage_dir, cfg).code == StatusCode.OK
    monkeypatch.setattr(index_mod, "LOADER_VERSION", index_mod.LOADER_VERSION + 1)       # the loader was improved
    st = get_status(docs_dir, cfg.storage_dir, cfg)
    assert st.code == StatusCode.INCOMPATIBLE and not st.usable and "parsed differently" in st.message
    # an old manifest without the field is treated as version 1
    import json
    mf = cfg.storage_dir / load_index(cfg.storage_dir).index_id / "manifest.json"
    data = json.loads(mf.read_text()); data.pop("loader_version"); mf.write_text(json.dumps(data))
    monkeypatch.setattr(index_mod, "LOADER_VERSION", 1)
    assert get_status(docs_dir, cfg.storage_dir, cfg).code == StatusCode.OK
