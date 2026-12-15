"""Intent routing tests: rules, pipeline integration, call budget, memory, logging. No network."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.config import Settings
from src.prompts import NOT_FOUND_MESSAGE
from src.rag_chain import RAGChain
from src.router import OUT_OF_SCOPE_MESSAGE, REPLIES, SCOPE_SYSTEM, classify_intent, normalise, parse_scope
from src.telemetry import QueryLogger, build_record
from tests.test_rag_chain import FakeChat, FakeReranker, FakeRetriever

CFG = Settings(_env_file=None, enable_groundedness_check=False)  # routing + scope check ON (the defaults)


# ---- rules -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,label,reply_key", [
    ("Hi", "greeting", "greeting"), ("hello!", "greeting", "greeting"), ("Hey there", "greeting", "greeting"),
    ("Good morning", "greeting", "greeting"),
    ("What's up?", "small_talk", "status"), ("whats up", "small_talk", "status"), ("What’s up", "small_talk", "status"),
    ("Hmm", "small_talk", "filler"), ("hmm...", "small_talk", "filler"), ("Hmmmm?", "small_talk", "filler"),
    ("Thanks", "small_talk", "thanks"), ("thank you so much!", "small_talk", "thanks"), ("ok thanks", "small_talk", "thanks"),
    ("Okay", "small_talk", "ack"), ("got it", "small_talk", "ack"),
    ("bye", "small_talk", "bye"), ("help", "small_talk", "help"), ("how are you?", "small_talk", "how_are_you"),
])
def test_small_talk_gets_the_canned_reply(text, label, reply_key):
    i = classify_intent(text, has_history=False)
    assert i.label == label and i.reply == REPLIES[reply_key]
    assert classify_intent(text, has_history=True).reply == REPLIES[reply_key]  # same with history


def test_spec_replies_are_exact():
    assert REPLIES["greeting"] == "Hi! What would you like to know about Acme Corp policies?"
    assert REPLIES["status"] == "I'm ready to help with company policies, benefits, travel, leave, IT, and other workplace questions."
    assert REPLIES["filler"] == "Take your time. You can ask me a follow-up or another company-policy question."
    assert REPLIES["thanks"].startswith("You're welcome!")


@pytest.mark.parametrize("text", [
    "What is the leave policy?", "Who won the World Cup?", "What about carry-forward?", "How do I reset my password",
    "What is the hi-tech equipment policy?", "Is there a hmm policy?", "Thanksgiving holiday dates?", "Help desk phone number?",
    "What is the help policy", "okay so how many sick days",
])
def test_real_questions_are_never_small_talk(text):
    assert classify_intent(text, has_history=True).label == "knowledge_question"
    assert classify_intent(text, has_history=False).label == "knowledge_question"


def test_follow_up_phrases_depend_on_history():
    no_hist = classify_intent("tell me more", has_history=False)
    assert no_hist.label == "unclear" and "anything to expand on" in no_hist.reply
    with_hist = classify_intent("Tell me more", has_history=True)
    assert with_hist.label == "knowledge_question" and with_hist.reply is None


@pytest.mark.parametrize("text", ["???", "...", "\U0001F600", "yes", "no", "idk"])
def test_unclear_input_asks_for_clarification(text):
    i = classify_intent(text, has_history=True)
    assert i.label == "unclear" and i.reply


def test_leading_pleasantry_is_stripped_but_the_question_is_kept():
    i = classify_intent("Hi, what is the leave policy?", has_history=False)
    assert i.label == "knowledge_question" and i.question == "what is the leave policy?"
    j = classify_intent("Thanks! What about carry-forward?", has_history=True)
    assert j.question == "What about carry-forward?"
    k = classify_intent("hello, thanks", has_history=False)   # two pleasantries: still small talk
    assert k.label == "small_talk"


def test_normalise_and_parse_scope():
    assert normalise("  What’s   UP?! ") == "what's up"
    assert parse_scope("GENERAL") == "general" and parse_scope("general.") == "general"
    assert parse_scope("COMPANY") == "company" and parse_scope("") == "company" and parse_scope("maybe") == "company"


# ---- integration ---------------------------------------------------------------------------------------------------

def make(chat, reranker=None, cfg=CFG, logger=None) -> RAGChain:
    return RAGChain(SimpleNamespace(index_id="idx"), cfg, retriever=FakeRetriever(), reranker=reranker or FakeReranker(),
                    chat_llm=chat, logger=logger)


def test_small_talk_costs_zero_api_calls_and_is_not_remembered():
    chat, rr = FakeChat(), FakeReranker()
    c = make(chat, rr)
    for text in ["Hi", "What's up?", "Hmm", "Thanks", "???"]:
        r = c.ask(text)
        assert r.status in ("chitchat", "clarify") and r.diagnostics["api_calls"] == 0 and r.sources == []
        assert r.standalone_query == text
    assert chat.calls == [] and rr.calls == [] and len(c.memory) == 0
    assert c.ask("Hi").answer == REPLIES["greeting"] and c.ask("???").status == "clarify"


def test_knowledge_question_runs_the_full_pipeline_unchanged():
    chat = FakeChat("Employees get 24 days [1].")
    r = make(chat).ask("What is the leave policy?")
    assert r.status == "answered" and r.diagnostics["intent"] == "knowledge_question"
    assert r.diagnostics["api_calls"] == 3 and "scope" not in r.diagnostics["calls"]  # no extra call on the normal path


def test_follow_up_uses_history_and_still_condenses():
    chat = FakeChat("Employees get 24 days [1].", "How many leave days can I carry forward?", "Up to 10 days [1].")
    c = make(chat)
    c.ask("What is the leave policy?")
    r = c.ask("What about carry-forward?")
    assert r.status == "answered" and r.standalone_query == "How many leave days can I carry forward?"
    assert r.diagnostics["calls"]["condense"] == 1


def test_tell_me_more_with_history_runs_rag_and_without_history_asks():
    c = make(FakeChat("Employees get 24 days [1].", "Tell me more about annual leave entitlement", "Part-time staff get pro rata [1]."))
    assert c.ask("tell me more").status == "clarify"
    c.ask("What is the leave policy?")
    r = c.ask("tell me more")
    assert r.status == "answered" and r.diagnostics["calls"]["condense"] == 1


def test_greeting_prefix_is_removed_before_the_pipeline():
    c = make(FakeChat("Employees get 24 days [1]."))
    r = c.ask("Hi, what is the leave policy?")
    assert r.status == "answered" and r.original_query == "what is the leave policy?"


def test_general_question_gets_the_scope_message_and_is_not_remembered():
    chat = FakeChat("GENERAL")
    c = make(chat, FakeReranker(status="no_relevant"))
    r = c.ask("Who won the World Cup?")
    assert r.status == "not_found" and r.answer == OUT_OF_SCOPE_MESSAGE and "limited to" in r.answer
    assert r.diagnostics["intent"] == "general_out_of_scope" and r.diagnostics["api_calls"] == 3
    assert r.diagnostics["calls"] == {"retrieve": 1, "rerank": 1, "scope": 1}
    assert chat.calls[0][0] == ("system", SCOPE_SYSTEM) and len(c.memory) == 0


def test_undocumented_company_question_stays_a_plain_not_found():
    c = make(FakeChat("COMPANY"), FakeReranker(status="no_relevant"))
    r = c.ask("What does the CEO earn?")
    assert r.status == "not_found" and r.answer == NOT_FOUND_MESSAGE and r.diagnostics["intent"] == "knowledge_question"
    assert len(c.memory) == 1


def test_scope_check_failure_falls_back_to_the_ordinary_not_found():
    c = make(FakeChat(RuntimeError("down")), FakeReranker(status="no_relevant"))
    r = c.ask("Who won the World Cup?")
    assert r.status == "not_found" and r.answer == NOT_FOUND_MESSAGE and "failed" in r.diagnostics["scope"]


def test_flags_turn_the_features_off():
    off = Settings(_env_file=None, enable_groundedness_check=False, enable_intent_routing=False, enable_scope_check=False)
    chat = FakeChat()
    r = make(chat, FakeReranker(status="no_relevant"), cfg=off).ask("Hi")   # goes through the pipeline, no canned reply
    assert r.status == "not_found" and r.answer == NOT_FOUND_MESSAGE and r.diagnostics["api_calls"] == 2


def test_chitchat_is_logged_without_text(tmp_path):
    log = QueryLogger(tmp_path)
    make(FakeChat(), logger=log).ask("Thanks")
    rec = build_record(make(FakeChat()).ask("Hi"), CFG, "idx")
    assert rec["status"] == "chitchat" and rec["intent"] == "greeting" and rec["api_calls"] == 0 and rec["cost_usd"] == 0
    line = (tmp_path / "queries.jsonl").read_text()
    assert '"intent":"small_talk"' in line and "Thanks" not in line


# ---- fixes from the QA pass ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("text", ["مرحبا، كم عدد أيام الإجازة السنوية؟", "休暇は年に何日ですか?", "छुट्टी कितने दिन की है?", "Wie viele Urlaubstage habe ich?"])
def test_non_english_questions_are_not_dismissed_as_unclear(text):
    assert classify_intent(text, has_history=False).label == "knowledge_question"


@pytest.mark.parametrize("text", ["lol", "haha", "nvm", "never mind", "no problem", "no worries", "namaste", "Hola", "np"])
def test_more_casual_fillers_get_the_zero_call_reply(text):
    i = classify_intent(text, has_history=False)
    assert i.reply and i.label in ("greeting", "small_talk")


def test_emoji_only_is_still_unclear():
    assert classify_intent("\U0001F44D", has_history=True).label == "unclear"


def test_trailing_not_found_token_is_stripped_and_a_plain_note_added():
    chat = FakeChat("Employees get 12 sick days [1].\n\nNOT_FOUND")
    r = make(chat).ask("What is the sick leave allowance? Also who will win the next World Cup?")
    assert r.status == "answered" and "NOT_FOUND" not in r.answer
    assert r.answer.startswith("Employees get 12 sick days [1].") and r.answer.endswith("the company documents.")


def test_not_found_alone_is_still_a_refusal_and_inline_word_is_untouched():
    r = make(FakeChat("NOT_FOUND"), FakeReranker()).ask("What does the CEO earn?")
    assert r.status == "not_found"
    assert RAGChain._split_sentinel("The NOT_FOUND state is documented [1].") == ("The NOT_FOUND state is documented [1].", False)


def test_user_text_is_shown_as_plain_text():
    from src.ui_helpers import escape_user_text
    out = escape_user_text("**bold** [x](http://a) ![i](http://b) <b>hi</b> $150 # h")
    assert "**" not in out.replace("\\*", "") and "\\[" in out and "\\!" in out and "\\<" in out and "\\$150" in out
