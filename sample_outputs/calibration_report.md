# Threshold calibration

Run 2026-12-15 18:15 on `evaluation/calibration_set.json` (9 answerable, 4 out-of-scope questions). These questions are never used in the held-out evaluation.

## Rerank score distribution

| Question | Type | Scores (best first, relevant-source chunks marked *) |
|---|---|---|
| What is the maximum hotel rate for a domestic stay? | answerable | 10* 6* 4* 4* 1* 0* 0 0* 0* 0 0 0* |
| How many weeks of parental leave does the secondary car | answerable | 10* 9 0* 0* 0* 0 0 0* 0* 0 0* 0 |
| What is the annual learning budget? | answerable | 10* 7* 6* 4 0 0 0 0* 0* 0 0 0 |
| What should I do if I receive a phishing email? | answerable | 10* 0* 0 0* 0* 0 0 0 0 0 0 0 |
| Who can I report harassment to? | answerable | 10* 6* 4 0 0* 0 0 0 0 0* 0 |
| What are the core collaboration hours? | answerable | 10* 10* 0 0* 0 0 0 0 0* 0 0 0 |
| How many paid volunteering days do I get? | answerable | 10* 4* 0* 0* 0 0 0* 0* 0 0* 0* 0 |
| How much is the employee referral bonus? | answerable | 10* 0 0 0 0 0 0 0 0* 0 0 0* |
| How do I reset my password if I am locked out? | answerable | 10* 0 0 0 0 0 0 0 0 0 0 0* |
| What is the price of a stapler in the supply room? | refuse | 0 0 0 0 0 0 0 0 0 0 |
| Who won the football match last night? | refuse | 0 0 0 0 0 0 0 0 0 0 0 0 |
| How do I get a parking permit for the Berlin office? | refuse | 4 0 0 0 0 0 0 0 0 0 0 0 |
| What is the company's annual revenue? | refuse | 0 0 0 0 0 0 0 0 0 0 0 0 |

- Top score, answerable questions: min 10, max 10
- Top score, out-of-scope questions: min 0, max 4
- Chunks from an expected source score [0, 1, 4, 6, 7, 10]; other chunks score [0, 4, 9]

## Policy sweep (best 8 of 99 combinations)

Caveat: every answerable calibration question is single-fact, so this set cannot tune MAX_SCORE_GAP (it never needs a second supporting chunk); the gap stays at its default on purpose. MIN_TOP_SCORE is what the set can inform.

| MIN_TOP_SCORE | MAX_SCORE_GAP | answerable recall | out-of-scope gate closed | mean chunks kept | |
|---|---|---|---|---|---|
| 5 | 4 | 100% | 100% | 1.67 |  |
| 5 | 3 | 100% | 100% | 1.33 |  |
| 5 | 5 | 100% | 100% | 1.67 |  |
| 6 | 4 | 100% | 100% | 1.67 |  |
| 5 | 2 | 100% | 100% | 1.22 |  |
| 6 | 3 | 100% | 100% | 1.33 |  |
| 7 | 4 | 100% | 100% | 1.33 |  |
| 5 | 6 | 100% | 100% | 1.67 |  |

Current setting (4, 4): recall 100%, gate closed 75%, 1.67 chunks kept.
Best by (recall + gate-closed), ties broken toward the current setting and then toward less context: (5, 4).

**Recommendation:** set `MIN_TOP_SCORE=5` and `MAX_SCORE_GAP=4`.
