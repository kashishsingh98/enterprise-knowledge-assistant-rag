"""Phase 5 tests: groundedness verification, deterministic assessment, bounded repair. No network."""
from __future__ import annotations

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage
from pydantic import SecretStr

import src.grounding as grounding
from src.citations import check_citations
from src.config import Settings
from src.grounding import (
    GroundingVerifier, assess, auto_cite, compose_from_confirmed, effective_verdict, lexical_support,
)
from src.models import Candidate, Chunk, ClaimVerdict, ScoredCandidate, VerificationResult, VerifyOutput
from src.prompts import (
    INJECTION_RULE, NOT_FOUND_MESSAGE, VERIFICATION_FAILED_MESSAGE, VERIFY_SYSTEM,
)
from src.rag_chain import RAGChain
from tests.test_rag_chain import FakeChat, FakeReranker, FakeRetriever

CFG = Settings(_env_file=None, enable_groundedness_check=True, enable_scope_check=False)

BLOCK1 = ("Employees may carry forward a maximum of 10 unused annual leave days into the next calendar year. "
          "Any balance above 10 days is forfeited on 31 December. Carried-forward days must be used by 31 March.")
BLOCK2 = "Unused annual leave cannot be paid out while employment continues. Sick leave does not carry forward."


def kept_blocks() -> list[ScoredCandidate]:
    out = []
    for i, text in enumerate([BLOCK1, BLOCK2], 1):
        chunk = Chunk(chunk_id=f"c{i}", source="Leave_Policy.pdf", doc_title="Leave Policy", doc_id="HR-104",
                      section=f"{i}. Section", page=2, chunk_index=i, text=text)
        out.append(ScoredCandidate(candidate=Candidate(chunk=chunk, rrf_score=0.03, vector_rank=i, bm25_rank=i), score=10 - i))
    return out


def cv(claim: str, verdict: str = "supported", blocks: list[int] | None = None, reason: str = "") -> ClaimVerdict:
    return ClaimVerdict(claim=claim, verdict=verdict, supporting_blocks=[1] if blocks is None else blocks, reason=reason)


def vres(*claims: ClaimVerdict, status: str = "ok", attempts: int = 1) -> VerificationResult:
    return VerificationResult(status=status, claims=list(claims), attempts=attempts,
                              error="boom" if status == "failed" else None, input_tokens=100, output_tokens=20)


GOOD_ANSWER = "Employees may carry forward a maximum of 10 unused annual leave days [1]. Any balance above 10 days is forfeited on 31 December [1]."
GOOD_CLAIMS = (cv("Employees may carry forward a maximum of 10 unused annual leave days."),
               cv("Any balance above 10 days is forfeited on 31 December."))


# ---- lexical support ---------------------------------------------------------------------------

@pytest.mark.parametrize("claim,ok", [
    ("Employees may carry forward a maximum of 10 unused annual leave days.", True),
    ("Any balance above 10 days is forfeited on 31 December.", True),
    ("Employees may carry forward a maximum of 15 unused annual leave days.", False),      # number not in the passage
    ("Employees who carry forward leave also receive a $500 bonus.", False),               # invented number and detail
    ("Carried-forward days must be used by 31 March.", True),
])
def test_lexical_support_requires_numbers_and_content_words(claim, ok):
    assert lexical_support(claim, [BLOCK1])[0] is ok


def test_numbers_from_the_users_question_are_not_treated_as_invented():
    claim = "You may not accept a gift worth $80 from a vendor."
    passage = ["Employees may accept gifts worth up to $50 from one vendor in total each year. A gift worth more than $50 must be declined."]
    assert lexical_support(claim, passage)[0] is False                      # $80 appears nowhere
    assert lexical_support(claim, passage, question="Can I accept a gift worth $80 from a vendor?")[0] is True


def test_lexical_support_is_not_fooled_by_nothing_and_never_pretends_to_detect_contradictions():
    assert lexical_support("", [BLOCK1]) == (True, 1.0)
    # documented limit: a claim reusing the passage's own words passes the lexical check even if it is wrong
    assert lexical_support("Unused annual leave can be paid out while employment continues.", [BLOCK2])[0] is True


# ---- verdict strictness ---------------------------------------------------------------------------------

@pytest.mark.parametrize("claim,expected", [
    ("Here is what the policy says", "not_verifiable"),
    ("Employees get 24 days of leave", "unsupported"),                    # figures can never be 'not_verifiable'
    ("The company reimburses every single approved business expense without any exception for all of its staff", "unsupported"),  # long factual text
])
def test_not_verifiable_is_only_allowed_for_short_fact_free_framing(claim, expected):
    assert effective_verdict(cv(claim, "not_verifiable")) == expected


# ---- assess ----------------------------------------------------------------------------------------------------

def assess_for(answer, claims, blocks=None, question="q?"):
    kept = kept_blocks()
    check = check_citations(answer, len(kept))
    return assess(vres(*claims), answer, check, kept, question), check


def test_fully_supported_answer_passes_and_confirms_every_claim():
    a, _ = assess_for(GOOD_ANSWER, GOOD_CLAIMS)
    assert a.passed and len(a.confirmed) == 2 and a.problems == [] and a.uncovered == []


def test_an_unsupported_claim_fails_the_answer_and_is_listed_as_a_problem_but_others_stay_confirmed():
    answer = GOOD_ANSWER + " Unused leave can be encashed in cash at any time of year [1]."
    claims = GOOD_CLAIMS + (cv("Unused leave can be encashed in cash at any time of year.", "unsupported", [], "contradicted"),)
    a, _ = assess_for(answer, claims)
    assert not a.passed and [c.claim for c in a.bad_claims] == ["Unused leave can be encashed in cash at any time of year."]
    assert len(a.confirmed) == 2 and any("encashed" in p and "contradicted" in p for p in a.problems)


def test_partially_supported_also_fails():
    a, _ = assess_for(GOOD_ANSWER, (GOOD_CLAIMS[0], cv("Any balance above 10 days is forfeited on 31 December.", "partially_supported")))
    assert not a.passed and len(a.confirmed) == 1


def test_supported_verdict_is_downgraded_when_the_claim_has_details_the_passage_lacks():
    answer = "Employees who carry forward leave also receive a $500 bonus [1]."
    a, _ = assess_for(answer, (cv("Employees who carry forward leave also receive a $500 bonus."),))   # verifier wrongly says supported
    assert not a.passed and a.confirmed == [] and a.bad_claims[0].verdict == "partially_supported"
    assert "details not found" in a.bad_claims[0].reason


def test_verifier_cannot_pass_an_answer_by_skipping_sentences():
    answer = GOOD_ANSWER + " Managers must approve every carry-forward request within three weeks [1]."
    a, _ = assess_for(answer, GOOD_CLAIMS)                                  # verifier returned claims for 2 of 3 sentences
    assert not a.passed and a.uncovered == ["Managers must approve every carry-forward request within three weeks."]
    assert any("could not be verified" in p for p in a.problems)


def test_uncited_sentence_fails_even_if_the_verifier_says_supported():
    answer = "Employees may carry forward a maximum of 10 unused annual leave days. Any balance above 10 days is forfeited on 31 December [1]."
    a, check = assess_for(answer, GOOD_CLAIMS)
    assert check.uncited_sentences and not a.passed
    assert any("no valid citation" in p for p in a.problems)


def test_answer_without_any_valid_citation_or_without_claims_fails():
    a, _ = assess_for("Employees may carry forward a maximum of 10 unused annual leave days.", GOOD_CLAIMS[:1])
    assert not a.passed and any("no valid citation" in p.lower() for p in a.problems)
    a2, _ = assess_for(GOOD_ANSWER, ())
    assert not a2.passed


def test_claims_that_are_not_verbatim_in_the_answer_or_lack_valid_blocks_are_never_confirmed():
    answer = GOOD_ANSWER
    claims = (cv("Employees may carry forward a maximum of 10 unused annual leave days."),
              cv("Staff keep 10 spare vacation days from year to year."),                 # paraphrase: not quotable
              cv("Any balance above 10 days is forfeited on 31 December.", blocks=[9]))   # block 9 does not exist
    a, _ = assess_for(answer, claims)
    assert [c.claim for c in a.confirmed] == ["Employees may carry forward a maximum of 10 unused annual leave days."]


# ---- compose_from_confirmed -------------------------------------------------------------------------------------

def test_compose_uses_answer_order_dedupes_and_attaches_supporting_blocks():
    answer = "Second fact is here [2]. First fact is here [1]."
    confirmed = [cv("First fact is here.", blocks=[1]), cv("Second fact is here.", blocks=[2, 1]),
                 cv("First fact is here", blocks=[1])]
    assert compose_from_confirmed(confirmed, answer) == "- Second fact is here [1][2].\n- First fact is here [1]."
    assert compose_from_confirmed([], answer) == ""


# ---- verifier with a fake LLM ---------------------------------------------------------------------------------------

def vllm_reply(claims: list[ClaimVerdict], in_tok=100, out_tok=20):
    return {"raw": AIMessage(content="", usage_metadata={"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}),
            "parsed": VerifyOutput(claims=claims), "parsing_error": None}


def vllm_bad(in_tok=100, out_tok=5):
    return {"raw": AIMessage(content="x", usage_metadata={"input_tokens": in_tok, "output_tokens": out_tok, "total_tokens": in_tok + out_tok}),
            "parsed": None, "parsing_error": ValueError("bad json")}


class FakeStructuredLLM:
    def __init__(self, *script):
        self.script, self.calls = list(script), []

    def invoke(self, messages):
        self.calls.append(messages)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def verifier(llm) -> GroundingVerifier:
    return GroundingVerifier(llm=llm, cfg=CFG, sleep=lambda _s: None)


def test_verifier_returns_claims_and_token_usage():
    llm = FakeStructuredLLM(vllm_reply(list(GOOD_CLAIMS)))
    res = verifier(llm).verify("q?", GOOD_ANSWER, kept_blocks(), check_citations(GOOD_ANSWER, 2))
    assert res.status == "ok" and len(res.claims) == 2 and res.attempts == 1 and (res.input_tokens, res.output_tokens) == (100, 20)


def test_verifier_prompt_contains_all_blocks_valid_range_flags_answer_and_injection_rule():
    llm = FakeStructuredLLM(vllm_reply([]))
    answer = "Employees get ten days. Another unsupported sentence here [4]."
    verifier(llm).verify("What is X?", answer, kept_blocks(), check_citations(answer, 2))
    system, user = llm.calls[0][0][1], llm.calls[0][1][1]
    assert system == VERIFY_SYSTEM and INJECTION_RULE in system and "VERBATIM" in system
    assert "[1]\nSource: Leave_Policy.pdf" in user and "[2]\nSource: Leave_Policy.pdf" in user       # ALL context blocks
    assert BLOCK1 in user and BLOCK2 in user
    assert "valid citation numbers: 1 to 2" in user and "ANSWER to verify:\n" + answer in user
    assert "Sentence without a valid citation" in user and "Citation number 4 does not exist" in user


def test_verifier_retries_once_on_bad_output_and_counts_tokens_of_both_attempts():
    llm = FakeStructuredLLM(vllm_bad(), vllm_reply(list(GOOD_CLAIMS)))
    res = verifier(llm).verify("q?", GOOD_ANSWER, kept_blocks(), check_citations(GOOD_ANSWER, 2))
    assert res.status == "ok" and res.attempts == 2 and res.input_tokens == 200 and res.output_tokens == 25


def test_verifier_fails_after_one_retry_without_inventing_a_result():
    llm = FakeStructuredLLM(vllm_bad(), RuntimeError("503"))
    res = verifier(llm).verify("q?", GOOD_ANSWER, kept_blocks(), check_citations(GOOD_ANSWER, 2))
    assert res.status == "failed" and res.attempts == 2 and res.claims == [] and "RuntimeError" in res.error and len(llm.calls) == 2


def test_authentication_error_is_not_retried():
    class AuthenticationError(Exception):
        pass

    llm = FakeStructuredLLM(AuthenticationError("bad key"))
    res = verifier(llm).verify("q?", GOOD_ANSWER, kept_blocks(), check_citations(GOOD_ANSWER, 2))
    assert res.status == "failed" and res.attempts == 1


def test_verifier_model_setting_is_used_and_defaults_to_chat_model(monkeypatch):
    seen = []

    class Dummy:
        def with_structured_output(self, schema, include_raw):
            return "structured"

    monkeypatch.setattr(grounding, "make_chat_model", lambda cfg, **kw: seen.append(kw.get("model")) or Dummy())
    GroundingVerifier(cfg=Settings(_env_file=None, openai_api_key=SecretStr("k"), chat_model="mini")).llm
    GroundingVerifier(cfg=Settings(_env_file=None, openai_api_key=SecretStr("k"), chat_model="mini", verifier_model="big")).llm
    assert seen == ["mini", "big"]


# ---- chain: verification and the bounded repair ----------------------------------------------------------------------------

class FakeVerifier:
    """Scripted VerificationResults in call order; records what it was asked to verify."""

    def __init__(self, *results):
        self.results, self.answers = list(results), []

    def verify(self, question, answer, kept, check):
        self.answers.append(answer)
        return self.results.pop(0)


def vchain(chat, verifier_, reranker=None, cfg=CFG):
    return RAGChain(SimpleNamespace(index_id="idx"), cfg, retriever=FakeRetriever(),
                    reranker=reranker or FakeReranker(kept=kept_blocks()), chat_llm=chat, verifier=verifier_)


def test_answer_verified_first_time_is_grounded_with_four_calls():
    v = FakeVerifier(vres(*GOOD_CLAIMS))
    resp = vchain(FakeChat(GOOD_ANSWER), v).ask("How many days?")
    assert resp.status == "answered" and resp.grounded is True and resp.repaired is False and resp.limited is False
    assert resp.diagnostics["api_calls"] == 4                       # embed + rerank + answer + verify
    assert [s.n for s in resp.sources] == [1] and resp.diagnostics["verification"][0]["passed"] is True


def test_follow_up_verified_first_time_uses_five_calls():
    chat = FakeChat(GOOD_ANSWER, "Standalone?", GOOD_ANSWER)
    c = vchain(chat, FakeVerifier(vres(*GOOD_CLAIMS), vres(*GOOD_CLAIMS)))
    c.ask("First?")
    assert c.ask("Follow-up?").diagnostics["api_calls"] == 5


def test_failed_check_triggers_exactly_one_regeneration_with_feedback_then_passes():
    bad = "Employees may carry forward a maximum of 15 unused annual leave days [1]."
    chat = FakeChat(bad, GOOD_ANSWER)
    v = FakeVerifier(vres(cv("Employees may carry forward a maximum of 15 unused annual leave days.", "unsupported", [], "wrong number")),
                     vres(*GOOD_CLAIMS))
    resp = vchain(chat, v).ask("How many days?")
    assert resp.status == "answered" and resp.answer == GOOD_ANSWER and resp.grounded is True and resp.repaired is True
    assert resp.diagnostics["api_calls"] == 6                        # + regenerate + re-verify
    assert len(chat.calls) == 2 and v.answers == [bad, GOOD_ANSWER]
    regen = chat.calls[1][1][1]
    assert "Previous answer:\n" + bad in regen and "wrong number" in regen and "Problems found" in regen
    assert "[1]\nSource: Leave_Policy.pdf" in regen                  # regeneration sees the same context
    assert resp.diagnostics["repair_outcome"] == "regenerated answer verified"


def test_follow_up_with_repair_uses_seven_calls():
    bad = "Employees may carry forward a maximum of 15 unused annual leave days [1]."
    chat = FakeChat(GOOD_ANSWER, "Standalone?", bad, GOOD_ANSWER)
    v = FakeVerifier(vres(*GOOD_CLAIMS), vres(cv("Employees may carry forward a maximum of 15 unused annual leave days.", "unsupported", [])),
                     vres(*GOOD_CLAIMS))
    c = vchain(chat, v)
    c.ask("First?")
    assert c.ask("Follow-up?").diagnostics["api_calls"] == 7


def test_repair_failure_rebuilds_the_answer_from_confirmed_claims_only():
    first = GOOD_ANSWER + " Unused leave can be encashed in cash at any time of year [1]."
    second = ("Employees may carry forward a maximum of 10 unused annual leave days [1]. "
              "Unused leave can be encashed in cash at any time of year [1].")
    bad_claim = cv("Unused leave can be encashed in cash at any time of year.", "unsupported", [], "contradicts 3.2")
    v = FakeVerifier(vres(*GOOD_CLAIMS, bad_claim), vres(GOOD_CLAIMS[0], bad_claim))
    c = vchain(FakeChat(first, second), v)
    resp = c.ask("Can I carry forward or cash out leave?")
    assert resp.status == "answered" and resp.grounded is False and resp.repaired is True and resp.limited is True
    assert resp.answer == "- Employees may carry forward a maximum of 10 unused annual leave days [1]."
    assert "encashed" not in resp.answer                             # the unsupported claim is gone
    assert [s.n for s in resp.sources] == [1]
    assert resp.diagnostics["api_calls"] == 6 and len(v.answers) == 2    # never a third verification / second repair
    assert resp.diagnostics["repair_outcome"].startswith("rebuilt from 1 confirmed claim")
    assert c.memory.turns[-1].assistant == resp.answer               # memory stores what the user actually saw


def test_nothing_verifiable_left_gives_the_fixed_not_found_response():
    bad = "Employees receive a $500 bonus [1]."
    badclaim = cv("Employees receive a $500 bonus.", "unsupported", [])
    c = vchain(FakeChat(bad, bad), FakeVerifier(vres(badclaim), vres(badclaim)))
    resp = c.ask("Bonus?")
    assert resp.status == "not_found" and resp.answer == NOT_FOUND_MESSAGE and resp.sources == []
    assert resp.diagnostics["repair_outcome"] == "nothing verifiable left"
    assert c.memory.turns[-1].assistant == NOT_FOUND_MESSAGE


def test_regeneration_that_returns_not_found_ends_in_not_found_without_a_second_verification():
    badclaim = cv("Employees receive a $500 bonus.", "unsupported", [])
    v = FakeVerifier(vres(badclaim))
    resp = vchain(FakeChat("Employees receive a $500 bonus [1].", "NOT_FOUND"), v).ask("Bonus?")
    assert resp.status == "not_found" and len(v.answers) == 1 and resp.diagnostics["api_calls"] == 5


UNCITED_FIRST = ("Employees may carry forward a maximum of 10 unused annual leave days. "
                 "Any balance above 10 days is forfeited on 31 December [1].")


def test_missing_citation_on_a_verified_sentence_is_fixed_without_a_repair_call():
    """The model often cites only its last sentence. The verifier confirms the claims; code adds the citation."""
    chat = FakeChat(UNCITED_FIRST)
    v = FakeVerifier(vres(*GOOD_CLAIMS))
    resp = vchain(chat, v).ask("How many days?")
    assert resp.status == "answered" and resp.grounded is True and resp.repaired is False
    assert resp.answer == GOOD_ANSWER                                   # "...annual leave days [1]. Any balance ... [1]."
    assert len(chat.calls) == 1 and len(v.answers) == 1                 # no regeneration, no second verification
    assert resp.diagnostics["api_calls"] == 4 and resp.diagnostics["auto_cited"] == 1
    assert "added citations to 1 verified sentence" in resp.diagnostics["repair_outcome"]
    assert [s.n for s in resp.sources] == [1]


def test_auto_cite_is_not_used_when_a_claim_is_unsupported_so_a_real_repair_happens():
    bad = cv("Any balance above 10 days is forfeited on 31 December.", "unsupported", [], "no")
    chat = FakeChat(UNCITED_FIRST, GOOD_ANSWER)
    v = FakeVerifier(vres(GOOD_CLAIMS[0], bad), vres(*GOOD_CLAIMS))
    resp = vchain(chat, v).ask("How many days?")
    assert resp.repaired is True and len(chat.calls) == 2 and "auto_cited" not in resp.diagnostics
    assert "no valid citation" in chat.calls[1][1][1]


def test_auto_cite_is_not_used_when_the_verifier_names_no_supporting_block():
    unplaced = (cv("Employees may carry forward a maximum of 10 unused annual leave days.", blocks=[]), GOOD_CLAIMS[1])
    chat = FakeChat(UNCITED_FIRST, GOOD_ANSWER)
    resp = vchain(chat, FakeVerifier(vres(*unplaced), vres(*GOOD_CLAIMS))).ask("How many days?")
    assert resp.repaired is True and len(chat.calls) == 2


def test_a_citation_pointing_at_the_wrong_block_needs_a_real_repair():
    miscited = ("Employees may carry forward a maximum of 10 unused annual leave days [2]. "
                "Any balance above 10 days is forfeited on 31 December [1].")
    chat = FakeChat(miscited, GOOD_ANSWER)
    v = FakeVerifier(vres(*GOOD_CLAIMS), vres(*GOOD_CLAIMS))              # both claims are supported by block 1 only
    resp = vchain(chat, v).ask("How many days?")
    assert resp.repaired is True and resp.answer == GOOD_ANSWER
    assert "supported by passage(s) [1] but the sentence cites [2]" in chat.calls[1][1][1]


def test_assess_flags_miscited_claims_and_auto_cite_handles_only_pure_citation_gaps():
    answer = ("Employees may carry forward a maximum of 10 unused annual leave days [2]. "
              "Any balance above 10 days is forfeited on 31 December [1].")
    a, check = assess_for(answer, GOOD_CLAIMS)
    assert not a.passed and [c.claim for c in a.miscited] == ["Employees may carry forward a maximum of 10 unused annual leave days."]
    assert auto_cite(answer, check, a) is None                            # wrong cites are a content problem, not a gap

    gap = "Employees may carry forward a maximum of 10 unused annual leave days. Any balance above 10 days is forfeited on 31 December [1]."
    a, check = assess_for(gap, GOOD_CLAIMS)
    assert not a.passed and a.miscited == [] and check.uncited_sentences
    assert auto_cite(gap, check, a) == GOOD_ANSWER


def test_auto_cite_unions_blocks_for_compound_sentences_and_puts_the_citation_before_the_full_stop():
    from src.grounding import Assessment
    answer = "Leave carries forward up to 10 days and sick leave never carries forward. Notice is 60 days [1]."
    check = check_citations(answer, 2)
    assert check.uncited_sentences == ["Leave carries forward up to 10 days and sick leave never carries forward."]
    a = Assessment(passed=False, confirmed=[cv("Leave carries forward up to 10 days", blocks=[1]),
                                            cv("sick leave never carries forward", blocks=[2]), cv("Notice is 60 days.", blocks=[1])])
    assert auto_cite(answer, check, a) == ("Leave carries forward up to 10 days and sick leave never carries forward [1][2]. "
                                           "Notice is 60 days [1].")


def test_auto_cite_refuses_when_any_uncited_sentence_has_no_confirmed_claim():
    from src.grounding import Assessment
    answer = "First fact is stated right here. Second fact is stated right there. Third is cited [1]."
    check = check_citations(answer, 2)
    a = Assessment(passed=False, confirmed=[cv("First fact is stated right here.", blocks=[1])])      # nothing confirms sentence two
    assert len(check.uncited_sentences) == 2 and auto_cite(answer, check, a) is None


def test_auto_cite_returns_none_if_the_sentence_cannot_be_located_in_the_answer():
    a, check = assess_for("Employees may carry forward a maximum of 10 unused annual leave days. Any balance above 10 days is forfeited on 31 December [1].", GOOD_CLAIMS)
    assert auto_cite("completely different text", check, a) is None


def test_verifier_prompt_separates_support_from_citation_placement():
    assert "ALL the passages" in VERIFY_SYSTEM and "EVERY passage number" in VERIFY_SYSTEM
    assert "never mark a claim unsupported merely because it has no citation" in VERIFY_SYSTEM.replace("\n   ", " ")


def test_verifier_failure_fails_closed_and_nothing_is_remembered():
    chat = FakeChat(GOOD_ANSWER)
    c = vchain(chat, FakeVerifier(vres(status="failed", attempts=2)))
    resp = c.ask("How many days?")
    assert resp.status == "verification_failed" and resp.answer == VERIFICATION_FAILED_MESSAGE and resp.sources == []
    assert len(chat.calls) == 1 and len(c.memory) == 0               # no repair attempted, no unchecked answer shown
    assert resp.diagnostics["api_calls"] == 5                         # embed + rerank + answer + 2 verify attempts


def test_verifier_failure_during_reverify_also_fails_closed():
    bad = FakeVerifier(vres(cv("x y z w v.", "unsupported", [])), vres(status="failed", attempts=2))
    resp = vchain(FakeChat("Some claim here that fails [1].", "Another claim that is wrong [1]."), bad).ask("q?")
    assert resp.status == "verification_failed"


def test_groundedness_check_can_be_disabled():
    class Exploding:
        def verify(self, *a, **k):
            raise AssertionError("verifier must not be called")

    cfg = CFG.model_copy(update={"enable_groundedness_check": False})
    resp = vchain(FakeChat(GOOD_ANSWER), Exploding(), cfg=cfg).ask("q?")
    assert resp.status == "answered" and resp.grounded is None and resp.diagnostics["api_calls"] == 3


def test_invalid_citation_numbers_never_reach_the_verified_answer():
    chat = FakeChat("Employees may carry forward a maximum of 10 unused annual leave days [1][9]. Any balance above 10 days is forfeited on 31 December [1].")
    v = FakeVerifier(vres(*GOOD_CLAIMS))
    resp = vchain(chat, v).ask("q?")
    assert "[9]" not in resp.answer and "[9]" not in v.answers[0] and resp.grounded is True
