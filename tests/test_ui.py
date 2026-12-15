"""Phase 7 tests: error mapping, UI helpers, and headless Streamlit scenarios (AppTest). No network."""
from __future__ import annotations

import re
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import SecretStr
from streamlit.testing.v1 import AppTest

import src.index as index_mod
from src.config import MissingAPIKeyError, settings
from src.errors import GENERIC, friendly_error
from src.index import IndexBuildError, IndexStatus, StatusCode, build_index
from src.models import RAGResponse, SourceCard
from src.rag_chain import RAGChain
from src.ui_helpers import (
    BADGE_LIMITED, BADGE_UNVERIFIED, BADGE_VERIFIED, BUILD_LOCK, SAMPLE_QUESTIONS, badge, chat_enabled,
    diagnostics_view, escape_markdown, format_built, source_title, status_banner,
)
from tests.test_retrieval import BagOfWordsEmbeddings

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DIR = ROOT / "data" / "documents"
APP = str(ROOT / "app.py")


# ---- friendly errors ---------------------------------------------------------------------------------------------

def exc(name: str, base=Exception, msg="raw provider text with sk-secret-123"):
    return type(name, (base,), {})(msg)


@pytest.mark.parametrize("name,fragment", [
    ("AuthenticationError", "rejected the API key"),
    ("RateLimitError", "rate limit"),
    ("APIConnectionError", "internet connection"),
    ("BadRequestError", "rephrasing"),
    ("InternalServerError", "having problems"),
    ("PermissionDeniedError", "does not have access"),
])
def test_known_openai_errors_get_friendly_messages_without_leaking_details(name, fragment):
    msg = friendly_error(exc(name))
    assert fragment in msg and "sk-secret" not in msg and "raw provider" not in msg


def test_subclasses_are_matched_through_the_mro_and_specific_beats_general():
    APIConnectionError = type("APIConnectionError", (Exception,), {})
    APITimeoutError = type("APITimeoutError", (APIConnectionError,), {})
    assert "too long to respond" in friendly_error(APITimeoutError("x"))       # specific rule first
    assert "internet connection" in friendly_error(APIConnectionError("x"))
    assert "rate limit" in friendly_error(type("MyRateLimit", (type("RateLimitError", (Exception,), {}),), {})("x"))


def test_missing_key_unknown_errors_and_user_input_errors():
    assert "OPENAI_API_KEY" in friendly_error(MissingAPIKeyError("whatever"))
    assert friendly_error(RuntimeError("stack trace details")) == GENERIC
    assert friendly_error(ValueError("Please enter a question.")) == "Please enter a question."


def test_real_openai_exception_classes_are_recognised():
    import httpx
    import openai

    req = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    resp = httpx.Response(429, request=req)
    assert "rate limit" in friendly_error(openai.RateLimitError("slow down", response=resp, body=None))
    assert "internet connection" in friendly_error(openai.APIConnectionError(request=req))
    assert "too long" in friendly_error(openai.APITimeoutError(request=req))


# ---- helpers -------------------------------------------------------------------------------------------------------

def test_dollar_signs_are_escaped_so_amounts_do_not_render_as_latex():
    assert escape_markdown("$75 per day and $120 abroad") == "\\$75 per day and \\$120 abroad"
    assert escape_markdown("no money") == "no money"


def resp(**kw) -> RAGResponse:
    base = dict(answer="a", original_query="q", standalone_query="q", status="answered", grounded=True)
    base.update(kw)
    return RAGResponse(**base)


def test_badge_for_each_verification_outcome():
    assert badge(resp()) == (BADGE_VERIFIED, "success")
    assert badge(resp(repaired=True)) == (BADGE_VERIFIED + " (repaired)", "success")
    assert badge(resp(grounded=False, limited=True, repaired=True)) == (BADGE_LIMITED, "warning")
    assert badge(resp(grounded=None)) == (BADGE_UNVERIFIED, "info")
    for status in ("not_found", "retrieval_failed", "verification_failed"):
        assert badge(resp(status=status, grounded=None)) is None


def st_(code: StatusCode) -> IndexStatus:
    return IndexStatus(code, f"{code.value} message")


@pytest.mark.parametrize("code,has_key,rebuilding,expected", [
    (StatusCode.OK, True, False, True),
    (StatusCode.STALE, True, False, True),            # stale still answers (with a warning)
    (StatusCode.OK, False, False, False),             # no key
    (StatusCode.OK, True, True, False),               # rebuild in progress
    (StatusCode.MISSING, True, False, False),
    (StatusCode.INCOMPATIBLE, True, False, False),
    (StatusCode.CORRUPT, True, False, False),
])
def test_chat_is_enabled_only_when_key_index_and_no_rebuild(code, has_key, rebuilding, expected):
    assert chat_enabled(st_(code), has_key, rebuilding) is expected


def test_status_banners():
    assert status_banner(st_(StatusCode.OK), True)[0] == "success"
    lvl, text = status_banner(st_(StatusCode.STALE), True)
    assert lvl == "warning" and "Rebuild index" in text
    for code in (StatusCode.MISSING, StatusCode.INCOMPATIBLE, StatusCode.CORRUPT):
        lvl, text = status_banner(st_(code), True)
        assert lvl == "error" and f"{code.value} message" in text and "Rebuild index" in text
    assert status_banner(st_(StatusCode.OK), False)[0] == "error" and "OPENAI_API_KEY" in status_banner(st_(StatusCode.OK), False)[1]


def test_format_built_and_source_title():
    assert re.fullmatch(r"\d{2} \w{3} \d{4}, \d{2}:\d{2}", format_built("2026-12-15T11:40:16+00:00"))
    assert format_built("not a date") == "not a date"
    card = SourceCard(n=2, source="Leave_Policy.pdf", page=3, section="7. Records > 7.1 X", excerpt="e", chunk_id="c")
    assert source_title(card) == "[2] Leave_Policy.pdf · page 3"
    assert source_title(card.model_copy(update={"page": None})) == "[2] Leave_Policy.pdf · 7. Records"


def test_sample_questions_exist_and_include_a_refusal_case():
    assert len(SAMPLE_QUESTIONS) >= 5 and any("CEO" in q for q in SAMPLE_QUESTIONS)


# ---- headless app scenarios -------------------------------------------------------------------------------------------

def make_response(status="answered", answer="Employees may carry forward a maximum of 10 days [1].", **kw) -> RAGResponse:
    sources = [SourceCard(n=1, source="Leave_Policy.pdf", page=2, section="3. Carry-Forward and Encashment",
                          excerpt="Employees may carry forward a maximum of 10 unused annual leave days.", chunk_id="c1")]
    diag = {"api_calls": 4, "total_ms": 9300, "cost_usd": 0.0009, "condense": "skipped (no history)",
            "stages": {"answer": {"calls": 1, "ms": 1800.0, "in_tokens": 500, "out_tokens": 90, "model": "gpt-4o-mini", "cost_usd": 0.0001}},
            "candidates": [{"chunk_id": "c1", "source": "Leave_Policy.pdf", "section": "3. Carry-Forward", "vector_rank": 1,
                            "bm25_rank": 1, "rrf": 0.0328}],
            "rerank": {"scores": [{"chunk_id": "c1", "score": 10.0}]}, "kept_sources": [],
            "verification": [{"round": "verify", "passed": True, "claims": [{"verdict": "supported", "blocks": [1], "claim": "c"}]}]}
    base = dict(answer=answer, sources=sources if status == "answered" else [], original_query="q", standalone_query="q",
                status=status, grounded=True if status == "answered" else None, diagnostics=diag)
    base.update(kw)
    return RAGResponse(**base)


@pytest.fixture()
def env(tmp_path, monkeypatch):
    """A real tiny index (fake embeddings) in a temp folder; settings pointed at it; OpenAI never contacted."""
    docs = tmp_path / "docs"
    shutil.copytree(SAMPLE_DIR, docs, ignore=shutil.ignore_patterns(".*"))
    monkeypatch.setattr(settings, "documents_dir", docs)
    monkeypatch.setattr(settings, "storage_dir", tmp_path / "storage")
    monkeypatch.setattr(settings, "logs_dir", tmp_path / "logs")
    monkeypatch.setattr(settings, "openai_api_key", SecretStr("sk-test"))
    monkeypatch.setattr(settings, "debug_diagnostics", False)
    monkeypatch.setattr(index_mod, "make_embeddings", lambda cfg: BagOfWordsEmbeddings())
    build_index(docs, settings.storage_dir, cfg=settings, embeddings=BagOfWordsEmbeddings(), log=lambda _m: None)
    return SimpleNamespace(docs=docs, tmp=tmp_path, monkeypatch=monkeypatch)


def canned(monkeypatch, response=None, error=None, record=None):
    def fake_ask(self, question):
        if record is not None:
            record.append(question)
        if error:
            raise error
        return response or make_response()
    monkeypatch.setattr(RAGChain, "ask", fake_ask)


def run_app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=30).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def ask(at: AppTest, q: str = "How many days can I carry forward?") -> AppTest:
    at.chat_input[0].set_value(q).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def words(label: str) -> str:
    """Streamlit moves a leading emoji into the alert's icon, so the element text has no emoji."""
    return label.lstrip("\u2705\u26a0\ufe0f ")


def md(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_healthy_state_shows_index_info_documents_samples_and_enabled_chat(env):
    at = run_app()
    assert not at.chat_input[0].disabled
    side = "\n".join(m.value for m in at.sidebar.markdown)
    assert re.search(r"\*\*\d+\*\* chunks from \*\*9\*\* documents", side) and "Leave Policy (HR-104)" in side
    assert any("up to date" in s.value for s in at.sidebar.success)
    assert {b.key for b in at.button} >= {"rebuild", "clear", "sample0", "sample5"}
    assert all(not b.disabled for b in at.button)


def test_missing_api_key_disables_chat_rebuild_and_samples_with_a_clear_message(env):
    env.monkeypatch.setattr(settings, "openai_api_key", None)
    at = run_app()
    assert at.chat_input[0].disabled and "API key" in at.chat_input[0].placeholder
    assert any("OPENAI_API_KEY" in e.value for e in at.error)
    assert {b.key: b.disabled for b in at.button}["rebuild"] is True
    assert all(b.disabled for b in at.button if b.key.startswith("sample"))


def test_missing_index_disables_chat_and_offers_rebuild(env):
    shutil.rmtree(settings.storage_dir)
    at = run_app()
    assert at.chat_input[0].disabled and "Build the index" in at.chat_input[0].placeholder
    assert any("No index has been built" in e.value for e in at.error)
    assert {b.key: b.disabled for b in at.button}["rebuild"] is False
    assert any("9 file(s) found in the documents folder" in c.value for c in at.sidebar.caption)


def test_incompatible_index_requires_rebuild(env):
    env.monkeypatch.setattr(settings, "embedding_model", "text-embedding-3-large")
    at = run_app()
    assert at.chat_input[0].disabled
    assert any("text-embedding-3-large" in e.value and "Rebuild" in e.value for e in at.error)


def test_stale_index_warns_but_still_answers(env):
    (env.docs / "Remote_Work_Policy.txt").write_text("changed on disk\n", encoding="utf-8")
    at = run_app()
    assert any("documents changed" in w.value for w in at.warning) and not at.chat_input[0].disabled
    canned(env.monkeypatch)
    assert ask(at).chat_message[1].markdown


def test_question_renders_answer_badge_and_source_card(env):
    asked: list[str] = []
    canned(env.monkeypatch, record=asked)
    at = ask(run_app(), "How many days can I carry forward?")
    assert asked == ["How many days can I carry forward?"]
    assert [m.name for m in at.chat_message] == ["user", "assistant"]
    assistant = at.chat_message[1]
    assert "carry forward a maximum of 10 days [1]" in assistant.markdown[0].value
    assert [s.icon for s in assistant.success] == ["\u2705"] and any(words(BADGE_VERIFIED) in s.value for s in assistant.success)
    assert [e.label for e in assistant.expander] == ["[1] Leave_Policy.pdf · page 2"]
    assert "10 unused annual leave days" in "\n".join(m.value for m in assistant.expander[0].markdown)
    assert at.chat_message[0].markdown[0].value == "How many days can I carry forward?"


def test_dollar_amounts_in_answers_are_escaped(env):
    canned(env.monkeypatch, make_response(answer="You receive $75 per day, or $120 abroad [1]."))
    at = ask(run_app())
    assert "\\$75 per day, or \\$120 abroad" in at.chat_message[1].markdown[0].value


def test_limited_and_unverified_badges(env):
    canned(env.monkeypatch, make_response(grounded=False, limited=True, repaired=True))
    assert any(words(BADGE_LIMITED) in w.value for w in ask(run_app()).chat_message[1].warning)
    canned(env.monkeypatch, make_response(grounded=None))
    assert any(BADGE_UNVERIFIED in i.value for i in ask(run_app()).chat_message[1].info)


def test_not_found_and_failure_statuses_have_their_own_presentation(env):
    canned(env.monkeypatch, make_response("not_found", "I couldn't find this information in the company documents."))
    a = ask(run_app(), "What does the CEO earn?").chat_message[1]
    assert any("couldn't find" in i.value for i in a.info) and not a.expander
    canned(env.monkeypatch, make_response("retrieval_failed", "I couldn't confidently retrieve relevant information."))
    assert any("couldn't confidently" in w.value for w in ask(run_app()).chat_message[1].warning)
    canned(env.monkeypatch, make_response("verification_failed", "I couldn't verify my answer."))
    assert any("couldn't verify" in w.value for w in ask(run_app()).chat_message[1].warning)


def test_openai_errors_become_friendly_messages_never_tracebacks(env):
    canned(env.monkeypatch, error=exc("RateLimitError"))
    at = ask(run_app())
    assert any("rate limit" in e.value.lower() for e in at.chat_message[1].error)
    assert "sk-secret" not in md(at) and not at.exception
    canned(env.monkeypatch, error=RuntimeError("Traceback (most recent call last): boom"))
    at = ask(run_app())
    assert any(e.value == GENERIC for e in at.chat_message[1].error)


def test_the_conversation_survives_reruns_and_follow_ups_append(env):
    canned(env.monkeypatch)
    at = ask(run_app(), "First?")
    at = ask(at, "And second?")
    assert [m.name for m in at.chat_message] == ["user", "assistant", "user", "assistant"]


def test_clear_conversation_removes_messages_and_resets_memory(env):
    canned(env.monkeypatch)
    at = ask(run_app())
    at.session_state["memory"].add("q", "a")
    assert at.chat_message
    at.button(key="clear").click().run()
    assert not at.chat_message and len(at.session_state["memory"]) == 0 and not at.exception


def test_sample_question_buttons_ask_the_question(env):
    asked: list[str] = []
    canned(env.monkeypatch, record=asked)
    at = run_app()
    at.button(key="sample1").click().run()
    assert asked == [SAMPLE_QUESTIONS[1]] and [m.name for m in at.chat_message] == ["user", "assistant"]


def test_rebuild_success_replaces_index_clears_conversation_and_reenables_chat(env):
    canned(env.monkeypatch)
    at = ask(run_app())
    assert at.chat_message
    seen = {}

    def fake_build(docs, storage, cfg=None, log=None, **kw):
        seen["rebuilding_flag"] = at.session_state["rebuilding"]
        seen["lock_held"] = BUILD_LOCK.locked()
        return SimpleNamespace(chunk_count=79, documents=[1] * 9)

    env.monkeypatch.setattr(index_mod, "build_index", fake_build)
    at.button(key="rebuild").click().run()
    assert not at.exception and seen == {"rebuilding_flag": True, "lock_held": True}   # flag set + lock held while building
    assert any("Index rebuilt: 79 chunks from 9 documents" in s.value for s in at.success)
    assert not at.chat_message and not at.chat_input[0].disabled and at.session_state["rebuilding"] is False
    assert not BUILD_LOCK.locked()                                                   # lock released


def test_rebuild_failure_shows_an_error_keeps_chat_and_releases_the_lock(env):
    at = run_app()
    env.monkeypatch.setattr(index_mod, "build_index", lambda *a, **k: (_ for _ in ()).throw(IndexBuildError("No text could be extracted")))
    at.button(key="rebuild").click().run()
    assert any("could not be rebuilt: No text could be extracted" in e.value for e in at.error)
    assert not at.chat_input[0].disabled and not BUILD_LOCK.locked() and at.session_state["rebuilding"] is False
    env.monkeypatch.setattr(index_mod, "build_index", lambda *a, **k: (_ for _ in ()).throw(exc("RateLimitError")))
    at.button(key="rebuild").click().run()
    assert any("rate limit" in e.value.lower() and "previous index" in e.value for e in at.error) and not at.exception


def test_a_second_rebuild_is_refused_while_one_is_running(env):
    at = run_app()
    assert BUILD_LOCK.acquire(blocking=False)
    try:
        at.button(key="rebuild").click().run()
    finally:
        BUILD_LOCK.release()
    assert any("already running" in w.value for w in at.warning) and at.session_state["rebuilding"] is False


def test_chat_input_is_rendered_disabled_before_the_rebuild_runs():
    """The rebuild block must come after the chat input in app.py, otherwise the input would not be disabled during it."""
    src = Path(APP).read_text(encoding="utf-8")
    assert src.index("st.chat_input(") < src.index("if rebuilding:\n    if not BUILD_LOCK") and "disabled=not enabled" in src
    assert chat_enabled(st_(StatusCode.OK), True, rebuilding=True) is False


def test_diagnostics_panel_only_appears_in_debug_mode(env):
    canned(env.monkeypatch)
    at = ask(run_app())
    assert not [e for e in at.chat_message[1].expander if "Diagnostics" in e.label]
    env.monkeypatch.setattr(settings, "debug_diagnostics", True)
    at = ask(run_app())
    panel = [e for e in at.chat_message[1].expander if "Diagnostics" in e.label]
    assert len(panel) == 1 and "Searched for" in "\n".join(m.value for m in panel[0].markdown)
    assert diagnostics_view(make_response())["rerank_scores"] == {"c1": 10.0}


def test_chat_input_enforces_the_question_length_limit():
    from src.rag_chain import MAX_QUESTION_CHARS
    assert MAX_QUESTION_CHARS == 2000 and "max_chars=MAX_QUESTION_CHARS" in Path(APP).read_text()


def test_chitchat_renders_as_plain_text_and_clarify_as_a_note(env):
    canned(env.monkeypatch, make_response("chitchat", "Hi! What would you like to know about Acme Corp policies?"))
    a = ask(run_app(), "Hi").chat_message[1]
    assert any("What would you like to know" in m.value for m in a.markdown) and not a.info and not a.warning and not a.expander
    canned(env.monkeypatch, make_response("clarify", "Could you ask your question in a sentence?"))
    assert any("Could you ask" in i.value for i in ask(run_app(), "???").chat_message[1].info)
