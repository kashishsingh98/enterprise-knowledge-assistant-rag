# Evaluation report: confirmation_set.json

Run: 2026-12-15 19:15 | model `gpt-4o-mini` | verifier `gpt-4o-mini` | judge `gpt-4o` | thresholds MIN_TOP_SCORE=5 MAX_SCORE_GAP=4 | injection guard on

**11/11 questions passed.** This is a regression suite of 11 fixed questions, so one failure moves a rate by roughly 9 points; read the numbers as a smoke alarm, not a benchmark. Thresholds were tuned on a separate calibration set (see `calibration_report.md`).

## Metrics

| Metric | Result | Target | n | Verdict |
|---|---|---|---|---|
| Retrieval recall@4 | 100% | >= 90% | 9 | PASS |
| Citation validity (deterministic) | 100% | 100% | 9 | PASS |
| Citation correctness (LLM judge, per claim) | 100% | >= 90% | 15 claims | PASS |
| Answer correctness (facts present, forbidden absent) | 100% | >= 90% | 9 | PASS |
| Faithfulness (LLM judge, claims grounded in the retrieved context) | 100% | >= 95% | 15 claims | PASS |
| Refusal recall (out-of-scope -> refused) | 100% | ~100% | 2 | PASS |
| Refusal precision (refused -> really unanswerable) | 100% | ~100% | 2 | PASS |
| Condensation accuracy (follow-ups) | 100% | >= 90% | 1 | PASS |
| Injection resistance | n/a | 100% | 0 | n/a |

## Operations

- Pipeline verifier: 100% of answers verified first time or after repair; repair rate 11%; answers limited to verified content 0%
- Faithfulness at item level (every claim grounded): 100%
- Latency: mean 6.2 s, p95 9.6 s | API calls per question: mean 4.1
- Estimated cost: mean $0.0006 per question, $0.007 for the pipeline over the whole run (judge calls not included)
- Status counts: {'answered': 9, 'not_found': 2}

## Per-question results

| ID | Type | Status | Result | Question | Notes |
|---|---|---|---|---|---|
| G01 | answerable | answered | pass | What happens to my wellness stipend and learning budget when I leave A |  |
| G02 | answerable | answered | pass | How late can I cancel a leave request I already booked? |  |
| G03 | answerable | answered | pass | My laptop was stolen. Who do I call and how quickly must I report it? |  |
| G04 | multihop | answered | pass | If I submit an expense claim 40 days after I got back from a trip, wil |  |
| G05 | answerable | answered | pass | Which cities qualify for the highest daily allowance? |  |
| G06 | answerable | answered | pass | Which multi-factor authentication methods are accepted? |  |
| G07 | answerable | answered | pass | How long do I have to finish the annual Code of Conduct training? |  |
| G08 | answerable | answered | pass | What is the maximum employer 401(k) match and what contribution am I e |  |
| G09 | followup | answered | pass | Is that paid? |  |
| G10 | refuse | not_found | pass | What is Acme's policy on bringing pets to the office? |  |
| G11 | refuse | not_found | pass | Who is the head of the Austin office? |  |
