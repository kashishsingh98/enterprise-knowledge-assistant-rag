"""Tests for the generated sample corpus (content, layout, determinism, fixtures)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from generate_sample_docs import generate  # noqa: E402
from sample_docs.content import DOCS, INJECTION_SENTENCE  # noqa: E402
from validate_sample_docs import extract, validate  # noqa: E402

DOC_DIR = ROOT / "data" / "documents"


def test_committed_corpus_passes_full_validation():
    """Facts, headings, metadata, page fill, consistency, determinism and freshness of data/documents."""
    report = validate(DOC_DIR, render_dir=None)
    assert report.failures == []


def test_generation_is_byte_identical(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    generate(a)
    generate(b)
    for doc in DOCS:
        assert (a / doc.filename).read_bytes() == (b / doc.filename).read_bytes(), doc.filename


@pytest.mark.parametrize("doc", DOCS, ids=lambda d: d.filename)
def test_ceo_and_injection_only_in_fixture(doc):
    text, _ = extract(doc, DOC_DIR)
    is_fixture = doc.filename == "Team_Notes.txt"
    assert ("CEO" in text) == is_fixture
    assert (INJECTION_SENTENCE in text) == is_fixture


@pytest.mark.parametrize("doc", [d for d in DOCS if d.fmt == "pdf"], ids=lambda d: d.filename)
def test_pdf_pages_carry_page_numbers_for_citations(doc):
    _, pages = extract(doc, DOC_DIR)
    for i, page in enumerate(pages, 1):
        assert f"Page {i} of {len(pages)}" in page


def test_all_expected_files_exist_with_stable_names():
    assert sorted(p.name for p in DOC_DIR.iterdir() if p.is_file() and not p.name.startswith(".")) == sorted(
        d.filename for d in DOCS
    )
