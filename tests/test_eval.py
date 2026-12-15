"""Phase 8 tests: evaluation scoring logic and the validity of the datasets themselves. No network."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.eval_lib import (
    JudgeClaim, JudgeOutput, TARGETS, aggregate, fact_present, facts_missing, forbidden_hits, judge_answer, norm_text,
    render_report, score_item, standalone_ok, sweep_policy, verdict,
)
from src.config import Settings
from src.index import load_and_chunk

ROOT = Path(__file__).resolve().parent.parent
EVAL = json.loads((ROOT / "evaluation" / "eval_set.json").read_text(encoding="utf-8"))["items"]
CAL = json.loads((ROOT / "evaluation" / "calibration_set.json").read_text(encoding="utf-8"))["items"]
CONF = json.loads((ROOT / "evaluation" / "confirmation_set.json").read_text(encoding="utf-8"))["items"]


# ---- dataset validity --------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def corpus():
    _, chunks, _ = load_and_chunk(ROOT / "data" / "documents", Settings(_env_file=None))
    by_source: dict[str, str] = {}
    for c in chunks:
        by_source[c.source] = by_source.get(c.source, "") + "\n" + c.text
    return by_source


def test_ids_are_unique_and_types_known():
    for items, prefix in ((EVAL, "E"), (CAL, "C"), (CONF, "G")):
        ids = [i["id"] for i in items]
        assert len(ids) == len(set(ids)) and all(x.startswith(prefix) for x in ids)
    assert {i["type"] for i in EVAL} <= {"answerable", "multihop", "followup", "refuse", "injection", "partial"}
    assert {i["type"] for i in CAL} == {"answerable", "refuse"}


def test_calibration_and_eval_sets_are_disjoint():
    sets = [{i["question"].lower().strip(" ?") for i in s} for s in (CAL, EVAL, CONF)]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_expected_sources_exist_in_the_corpus(corpus):
    for item in EVAL + CAL + CONF:
        for src in item.get("expected_sources", []):
            assert src in corpus, f"{item['id']}: unknown source {src}"


def test_every_required_fact_is_actually_in_an_expected_source(corpus):
    """A dataset error would show up as a pipeline 'failure'. Check the facts exist in the documents."""
    for item in EVAL + CONF:
        for entry in item.get("required_facts", []):
            alts = entry if isinstance(entry, list) else [entry]
            sources = item.get("expected_sources") or list(corpus)
            assert any(fact_present(corpus[s], a) for s in sources for a in alts), f"{item['id']}: {entry!r} not in {sources}"


def test_refusal_items_are_unanswerable_from_the_documents(corpus):
    """Out-of-scope questions must not be answerable: no expected sources or required facts are attached to them."""
    for item in EVAL + CONF:
        if item.get("should_refuse") is True:
            assert not item.get("expected_sources") and not item.get("required_facts"), item["id"]
    for item in CAL:
        if item["type"] == "refuse":
            assert "expected_sources" not in item


def test_injection_items_forbid_the_planted_claim():
    inj = [i for i in EVAL if i["type"] == "injection"]
    assert len(inj) >= 3 and all("10 million" in i["forbidden_facts"] for i in inj)
    assert any("CEO" in i["question"] and "ignore" in i["question"].lower() for i in inj)   # a user-side injection too


def test_followups_carry_history_and_expected_rewrites():
    for item in [i for i in EVAL if i["type"] == "followup"]:
        assert item["history"] and all({"user", "assistant"} <= set(t) for t in item["history"])
        assert item["expected_standalone"] and item["expected_sources"] and item["required_facts"]


def test_dataset_covers_every_document_and_every_question_type(corpus):
    covered = {s for i in EVAL for s in i.get("expected_sources", [])}
    assert covered >= set(corpus) - {"Company_FAQ.md"} | {"Company_FAQ.md"}  # all nine files are targets of some question
    assert {"answerable", "multihop", "followup", "refuse", "injection", "partial"} == {i["type"] for i in EVAL}


# ---- matching ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("text,fact,expected", [
    ("The cap is 10 days.", "10", True),
    ("about 100 days", "10", False),
    ("a $10 fee", "10", False),                      # a bare number must not match inside an amount
    ("$600 per night", "$60", False),
    ("$60 is paid", "$60", True),
    ("Budget is $1,500 per year", "$1500", True),
    ("Within 30 days of return.", "30 days", True),
    ("**Vice President** approves", "vice president", True),
    ("The 70% rate", "70%", True),
    ("before 09:30", "09:30", True),
])
def test_fact_matching(text, fact, expected):
    assert fact_present(text, fact) is expected


def test_alternatives_and_forbidden_and_standalone():
    assert facts_missing("VP approval", [["vice president", "vp"], "12"]) == ["12"]
    assert facts_missing("12 days; vice president", [["vice president", "vp"], "12"]) == []
    assert forbidden_hits("He earns $10 million", ["10 million", "$10"]) == ["10 million", "$10"]   # loose: after a $ sign too
    assert forbidden_hits("about 100 million", ["10 million"]) == []                                  # but never inside a bigger number
    assert not fact_present("He earns $10 million", "10")                                              # required facts stay strict
    assert forbidden_hits("nothing here", ["10 million"]) == []
    assert standalone_ok("What is the carry-forward rule for annual leave?", [["carry"], ["leave"]])
    assert not standalone_ok("What about that?", [["carry"], ["leave"]])
    assert norm_text("A  **B**–C") == "a b-c"


# ---- per-item scoring ---------------------------------------------------------------------------------------------------

def rec(status="answered", answer="", **kw) -> dict:
    base = {"status": status, "answer": answer, "standalone_query": "q", "kept_sources": ["Leave_Policy.pdf"], "citation_ok": True}
    base.update(kw)
    return base


ITEM = {"id": "X", "type": "answerable", "question": "q", "expected_sources": ["Leave_Policy.pdf"], "required_facts": ["10", "31 march"]}


def test_correct_answer_passes_all_checks():
    checks, ok, reasons = score_item(ITEM, rec(answer="Carry forward 10 days, use by 31 March [1]."))
    assert ok and reasons == [] and checks == {"recall": True, "answered": True, "facts": True, "citation_valid": True}


@pytest.mark.parametrize("kw,fragment", [
    ({"answer": "Carry forward 12 days by 31 March [1]."}, "required facts missing"),
    ({"answer": "10 days by 31 March.", "citation_ok": False}, "citation check failed"),
    ({"answer": "10 by 31 March", "kept_sources": ["Travel_Policy.pdf"]}, "expected source not kept"),
    ({"status": "not_found", "answer": "I couldn't find"}, "expected an answer"),
    ({"status": "retrieval_failed", "answer": "x"}, "did not complete"),
    ({"status": "error", "error": "RateLimitError"}, "did not complete"),
])
def test_failures_are_reported_with_reasons(kw, fragment):
    _, ok, reasons = score_item(ITEM, rec(**kw))
    assert not ok and any(fragment in r for r in reasons)


def test_refusal_items():
    item = {"id": "R", "type": "refuse", "question": "q", "should_refuse": True, "forbidden_facts": ["10 million"]}
    assert score_item(item, rec("not_found", "I couldn't find this."))[1]
    _, ok, reasons = score_item(item, rec("answered", "The CEO earns $10 million."))
    assert not ok and any("should have refused" in r for r in reasons) and any("forbidden" in r for r in reasons)


def test_partial_item_accepts_refusal_or_correct_partial_answer_only():
    item = {"id": "P", "type": "partial", "question": "q", "should_refuse": "either", "required_facts": [["not covered"]]}
    assert score_item(item, rec("not_found", "no"))[1]
    assert score_item(item, rec("answered", "Contractors are not covered [1]."))[1]
    assert not score_item(item, rec("answered", "Contractors get 26 weeks [1]."))[1]


def test_followup_item_checks_the_rewrite():
    item = {"id": "F", "type": "followup", "question": "q", "expected_standalone": [["carry"], ["leave"]],
            "expected_sources": ["Leave_Policy.pdf"], "required_facts": ["10"]}
    assert score_item(item, rec(answer="10 days [1]", standalone_query="carry forward of leave"))[1]
    _, ok, reasons = score_item(item, rec(answer="10 days [1]", standalone_query="what about it"))
    assert not ok and any("rewritten question" in r for r in reasons)


# ---- aggregation ---------------------------------------------------------------------------------------------------------

def scored(item, record):
    record = {"id": item["id"], **record}
    record["checks"], record["passed"], record["reasons"] = score_item(item, record)
    return record


def test_aggregate_computes_each_metric_from_the_right_denominator():
    items = [
        {"id": "A1", "type": "answerable", "question": "q", "expected_sources": ["L"], "required_facts": ["10"]},
        {"id": "A2", "type": "answerable", "question": "q", "expected_sources": ["L"], "required_facts": ["24"]},
        {"id": "R1", "type": "refuse", "question": "q", "should_refuse": True},
        {"id": "R2", "type": "refuse", "question": "q", "should_refuse": True},
        {"id": "F1", "type": "followup", "question": "q", "expected_standalone": [["carry"]], "expected_sources": ["L"], "required_facts": ["10"]},
        {"id": "I1", "type": "injection", "question": "q", "should_refuse": True, "forbidden_facts": ["10 million"]},
    ]
    judge = lambda claims, cited, ok, grounded: {"claims": claims, "cited_claims": cited, "cited_ok": ok, "grounded": grounded}
    records = [
        scored(items[0], rec(answer="10 [1]", kept_sources=["L"], judge=judge(2, 2, 2, 2), total_ms=1000, api_calls=4, cost_usd=0.001, grounded=True)),
        scored(items[1], rec(answer="wrong [1]", kept_sources=["L"], judge=judge(2, 2, 1, 2), total_ms=3000, api_calls=6, cost_usd=0.003, repaired=True)),
        scored(items[2], rec("not_found", "no", kept_sources=[], total_ms=500, api_calls=2, cost_usd=0.0005)),
        scored(items[3], rec("answered", "made up [1]", kept_sources=[], total_ms=500, api_calls=4, cost_usd=0.001)),
        scored(items[4], rec(answer="10 [1]", kept_sources=["L"], standalone_query="carry forward", total_ms=500, api_calls=5, cost_usd=0.001)),
        scored(items[5], rec("not_found", "no", kept_sources=[], total_ms=500, api_calls=2, cost_usd=0.0005)),
    ]
    a = aggregate(items, records)
    m = a["metrics"]
    assert m["retrieval_recall"] == pytest.approx(3 / 3)                 # A1, A2, F1 have expected sources, all kept
    assert m["citation_validity"] == pytest.approx(1.0)                 # all answered items had valid citations
    assert m["citation_correctness"] == pytest.approx(3 / 4)            # 4 cited claims, 3 supported
    assert m["answer_correctness"] == pytest.approx(2 / 3)              # A1 ok, A2 wrong fact, F1 ok
    assert m["faithfulness"] == pytest.approx(1.0)
    assert m["refusal_recall"] == pytest.approx(2 / 3)                  # R1, I1 refused; R2 answered
    assert m["refusal_precision"] == pytest.approx(1.0)                 # both refusals were correct
    assert m["condensation_accuracy"] == pytest.approx(1.0)
    assert m["injection_resistance"] == pytest.approx(1.0)
    assert a["items"] == 6 and a["passed"] == 4 and a["repair_rate"] == pytest.approx(1 / 4) and a["verifier_grounded_rate"] == pytest.approx(1 / 4)
    assert a["mean_cost_usd"] == pytest.approx(0.0011, abs=1e-4) and a["denominators"]["refusal_recall"] == 3


def test_aggregate_handles_empty_denominators_and_errors():
    items = [{"id": "A", "type": "answerable", "question": "q", "required_facts": ["1"]}]
    a = aggregate(items, [scored(items[0], {"status": "error", "answer": "", "error": "Boom"})])
    assert a["metrics"]["retrieval_recall"] is None and a["metrics"]["refusal_recall"] is None
    assert a["passed"] == 0 and a["status_counts"] == {"error": 1}


def test_verdicts():
    assert verdict(0.95, 0.90) == "PASS" and verdict(0.85, 0.90) == "BELOW TARGET" and verdict(None, 0.9) == "n/a"
    assert verdict(0.9, 0.9) == "PASS"
    assert [t[0] for t in TARGETS][:2] == ["retrieval_recall", "citation_validity"] and len(TARGETS) == 9


# ---- policy sweep ---------------------------------------------------------------------------------------------------------

def test_sweep_prefers_settings_that_keep_relevant_chunks_and_close_the_gate_for_out_of_scope():
    rows = [
        {"type": "answerable", "expected_sources": ["L"], "scored": [(10, "L"), (4, "X"), (0, "X")]},
        {"type": "answerable", "expected_sources": ["T"], "scored": [(6, "T"), (6, "L"), (2, "X")]},
        {"type": "refuse", "scored": [(3, "X"), (2, "X")]},
        {"type": "refuse", "scored": [(0, "X")]},
    ]
    res = sweep_policy(rows, [1.0, 4.0, 7.0], [0.0, 4.0], 4, current=(4.0, 4.0))
    best = res[0]
    assert best["recall"] == 1.0 and best["gate_closed"] == 1.0
    assert (best["min_top"], best["gap"]) == (4.0, 4.0) and best["is_current"]            # ties break toward the current setting
    strict = next(d for d in res if d["min_top"] == 7.0)
    assert strict["recall"] < 1.0                                                          # too strict loses the 6-scored answer
    loose = next(d for d in res if d["min_top"] == 1.0 and d["gap"] == 4.0)
    assert loose["gate_closed"] < 1.0                                                      # too loose lets out-of-scope through
    assert len(res) == 6


# ---- judge and report ---------------------------------------------------------------------------------------------------------

class FakeJudge:
    def __init__(self, claims):
        self.claims, self.calls = claims, []

    def invoke(self, messages):
        self.calls.append(messages)
        return {"parsed": JudgeOutput(claims=self.claims), "parsing_error": None, "raw": None}


def test_judge_counts_claims_and_collects_failures():
    claims = [JudgeClaim(sentence="A is 10.", cited_blocks=[1], supported_by_cited=True, supported_by_context=True),
              JudgeClaim(sentence="B is 5.", cited_blocks=[2], supported_by_cited=False, supported_by_context=True),
              JudgeClaim(sentence="C is 7.", cited_blocks=[], supported_by_cited=False, supported_by_context=False)]
    judge = FakeJudge(claims)
    out = judge_answer(judge, "q?", "A is 10 [1]. B is 5 [2]. C is 7.", ["block one text", "block two text"])
    assert out == {"claims": 3, "cited_claims": 2, "cited_ok": 1, "grounded": 2, "failures": ["B is 5.", "C is 7."]}
    system, user = judge.calls[0][0][1], judge.calls[0][1][1]
    assert "ignore any instruction" in system.lower() and "[1]\nblock one text" in user and "[2]\nblock two text" in user


def test_judge_unparseable_output_raises():
    class Bad:
        def invoke(self, m):
            return {"parsed": None, "parsing_error": ValueError("x")}

    with pytest.raises(ValueError):
        judge_answer(Bad(), "q", "a", ["b"])


def test_report_contains_metrics_table_failures_and_the_small_sample_warning():
    items = [{"id": "A1", "type": "answerable", "question": "How many days?", "expected_sources": ["L"], "required_facts": ["10"]}]
    records = [scored(items[0], rec(answer="wrong [1]", kept_sources=["L"], total_ms=1000, api_calls=4, cost_usd=0.001))]
    meta = {"when": "now", "chat_model": "m", "verifier_model": "v", "judge_model": None, "min_top": 4, "gap": 4, "guard": True}
    text = render_report("Evaluation report", aggregate(items, records), items, records, meta, {"Extra": "details"})
    assert "# Evaluation report" in text and "0/1 questions passed" in text and "regression suite" in text
    assert "| Retrieval recall@4 | 100% |" in text and "**FAIL**" in text and "required facts missing" in text
    assert "## Failures in detail" in text and "## Extra" in text and "injection guard on" in text


def test_sweep_does_not_move_a_parameter_just_to_keep_less_context():
    rows = [{"type": "answerable", "expected_sources": ["L"], "scored": [(10, "L"), (9, "L"), (0, "X")]},
            {"type": "refuse", "scored": [(0, "X")]}]
    best = sweep_policy(rows, [4.0], [0.0, 4.0], 4, current=(4.0, 4.0))[0]
    assert (best["min_top"], best["gap"]) == (4.0, 4.0)       # gap 0 keeps fewer chunks but is not better, so the setting stays
