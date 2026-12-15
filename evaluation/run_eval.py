"""Evaluation runner.

  python evaluation/run_eval.py                 held-out regression suite (eval_set.json) -> sample_outputs/eval_report.md
  python evaluation/run_eval.py --calibrate     tune MIN_TOP_SCORE / MAX_SCORE_GAP on calibration_set.json only
  python evaluation/run_eval.py --only E01,E20  run selected questions
  python evaluation/run_eval.py --set confirmation_set.json   the fresh post-fix confirmation questions
  python evaluation/run_eval.py --no-judge      skip the LLM judge (citation correctness / faithfulness become n/a)
  python evaluation/run_eval.py --guard-off     also re-run the injection items with SANITIZE_INSTRUCTIONS=false

Cost: a full run is roughly 28 questions x ~$0.001 plus the judge (gpt-4o by default, ~$0.003 per answer).
Nothing is written to logs/queries.jsonl; results go to sample_outputs/.
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluation.eval_lib import (  # noqa: E402
    JudgeOutput, TARGETS, aggregate, judge_answer, render_report, score_item, sweep_policy,
)
from src.citations import check_citations  # noqa: E402
from src.config import Settings, settings  # noqa: E402
from src.errors import friendly_error  # noqa: E402
from src.grounding import GroundingVerifier  # noqa: E402
from src.index import StatusCode, get_status, load_index, make_embeddings  # noqa: E402
from src.llm import make_chat_model  # noqa: E402
from src.memory import ConversationMemory  # noqa: E402
from src.rag_chain import RAGChain  # noqa: E402
from src.retrieval.hybrid import HybridRetriever  # noqa: E402
from src.retrieval.reranker import LLMReranker, apply_policy  # noqa: E402

EVAL_DIR = ROOT / "evaluation"
OUT_DIR = ROOT / "sample_outputs"


class Env:
    """Shared, thread-safe-for-reads components, so each question does not rebuild BM25 / reopen Chroma."""

    def __init__(self, cfg: Settings) -> None:
        self.cfg = cfg
        self.index = load_index(cfg.storage_dir)
        self.chunks = {c.chunk_id: c for c in self.index.load_chunks()}
        self.retriever = HybridRetriever(self.index, make_embeddings(cfg), cfg)
        self.reranker = LLMReranker(cfg=cfg)
        self.verifier = GroundingVerifier(cfg=cfg)

    def chain(self, history: list[dict]) -> RAGChain:
        memory = ConversationMemory(self.cfg.memory_window_turns)
        for turn in history:
            memory.add(turn["user"], turn["assistant"])
        return RAGChain(self.index, self.cfg, memory=memory, retriever=self.retriever, reranker=self.reranker,
                        verifier=self.verifier, logger=None)


def load_items(name: str) -> list[dict]:
    return json.loads((EVAL_DIR / name).read_text(encoding="utf-8"))["items"]


# ---- held-out evaluation --------------------------------------------------------------------------------------------

def run_one(item: dict, env: Env, judge_llm, judge_model: str | None) -> dict:
    rec = {"id": item["id"], "type": item["type"], "question": item["question"]}
    try:
        resp = env.chain(item.get("history", [])).ask(item["question"])
    except Exception as e:  # noqa: BLE001 - a failing question is a result, not a crash
        rec.update(status="error", answer="", error=f"{type(e).__name__}: {friendly_error(e)}", kept_sources=[], api_calls=0)
        return rec
    d = resp.diagnostics
    kept_ids = d.get("rerank", {}).get("kept", [])
    n_kept = len(kept_ids)
    chk = check_citations(resp.answer, n_kept) if resp.status == "answered" else None
    rec.update(
        status=resp.status, answer=resp.answer, standalone_query=resp.standalone_query,
        kept_sources=[s["source"] for s in d.get("kept_sources", [])], kept_chunk_ids=kept_ids,
        citation_ok=bool(chk and chk.ok), cited=chk.cited if chk else [], invalid_citations=chk.invalid if chk else [],
        grounded=resp.grounded, repaired=resp.repaired, limited=resp.limited, api_calls=d.get("api_calls"),
        total_ms=d.get("total_ms"), cost_usd=d.get("cost_usd"),
    )
    if judge_llm is not None and resp.status == "answered":
        try:
            rec["judge"] = judge_answer(judge_llm, item["question"], resp.answer, [env.chunks[c].text for c in kept_ids])
        except Exception as e:  # noqa: BLE001
            rec["judge_error"] = f"{type(e).__name__}"
    return rec


def finalize(items: list[dict], records: list[dict]) -> None:
    by_id = {i["id"]: i for i in items}
    for rec in records:
        rec["checks"], rec["passed"], rec["reasons"] = score_item(by_id[rec["id"]], rec)


def run_eval(items: list[dict], env: Env, judge_model: str | None, workers: int) -> list[dict]:
    judge_llm = None
    if judge_model:
        judge_llm = make_chat_model(env.cfg, model=judge_model).with_structured_output(JudgeOutput, include_raw=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda it: run_one(it, env, judge_llm, judge_model), items))
    finalize(items, records)
    return records


def meta_for(cfg: Settings, judge_model: str | None) -> dict:
    return {"when": datetime.now().strftime("%Y-%m-%d %H:%M"), "chat_model": cfg.chat_model,
            "verifier_model": cfg.verifier_model or cfg.chat_model, "judge_model": judge_model,
            "min_top": cfg.min_top_score, "gap": cfg.max_score_gap, "guard": cfg.sanitize_instructions}


def print_summary(agg: dict) -> None:
    m = agg["metrics"]
    print(f"\n{agg['passed']}/{agg['items']} questions passed")
    for key, label, target, _ in TARGETS:
        v = m[key]
        print(f"  {label:<72}{'n/a' if v is None else f'{v * 100:.0f}%':>6}   target {target}")


# ---- calibration ----------------------------------------------------------------------------------------------------

def run_calibration(env: Env, workers: int) -> tuple[list[dict], str]:
    items = load_items("calibration_set.json")

    def score(item):
        cands = env.retriever.retrieve(item["question"]).candidates
        sel = env.reranker.rerank(item["question"], cands)
        return {"id": item["id"], "type": item["type"], "question": item["question"],
                "expected_sources": item.get("expected_sources", []), "status": sel.status,
                "scored": [(s.score, s.candidate.chunk.source) for s in sel.scored]}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(score, items))
    bad = [r["id"] for r in rows if r["status"] == "failed"]
    if bad:
        raise SystemExit(f"rerank failed for {bad}; cannot calibrate on missing scores")
    cur = (env.cfg.min_top_score, env.cfg.max_score_gap)
    results = sweep_policy(rows, [float(x) for x in range(1, 10)], [float(x) for x in range(0, 11)],
                           env.cfg.max_context_chunks, cur)
    lines = ["# Threshold calibration", "",
             f"Run {datetime.now().strftime('%Y-%m-%d %H:%M')} on `evaluation/calibration_set.json` "
             f"({sum(r['type'] == 'answerable' for r in rows)} answerable, {sum(r['type'] == 'refuse' for r in rows)} out-of-scope questions). "
             "These questions are never used in the held-out evaluation.", "",
             "## Rerank score distribution", "", "| Question | Type | Scores (best first, relevant-source chunks marked *) |", "|---|---|---|"]
    for r in rows:
        shown = " ".join(f"{int(s)}{'*' if src in r['expected_sources'] else ''}" for s, src in r["scored"])
        lines.append(f"| {r['question'][:55]} | {r['type']} | {shown} |")
    ans_top = [r["scored"][0][0] for r in rows if r["type"] == "answerable" and r["scored"]]
    ref_top = [r["scored"][0][0] for r in rows if r["type"] == "refuse" and r["scored"]]
    rel = [s for r in rows if r["type"] == "answerable" for s, src in r["scored"] if src in r["expected_sources"]]
    irr = [s for r in rows if r["type"] == "answerable" for s, src in r["scored"] if src not in r["expected_sources"]]
    lines += ["", f"- Top score, answerable questions: min {min(ans_top):g}, max {max(ans_top):g}",
              f"- Top score, out-of-scope questions: min {min(ref_top):g}, max {max(ref_top):g}",
              f"- Chunks from an expected source score {sorted(set(map(int, rel)))}; other chunks score {sorted(set(map(int, irr)))}", "",
              "## Policy sweep (best 8 of 99 combinations)", "",
             "Caveat: every answerable calibration question is single-fact, so this set cannot tune MAX_SCORE_GAP (it never needs a "
             "second supporting chunk); the gap stays at its default on purpose. MIN_TOP_SCORE is what the set can inform.", "",
              "| MIN_TOP_SCORE | MAX_SCORE_GAP | answerable recall | out-of-scope gate closed | mean chunks kept | |", "|---|---|---|---|---|---|"]
    for d in results[:8]:
        lines.append(f"| {d['min_top']:g} | {d['gap']:g} | {d['recall'] * 100:.0f}% | {d['gate_closed'] * 100:.0f}% | {d['mean_kept']:.2f} | "
                     f"{'current' if d['is_current'] else ''} |")
    current_row = next(d for d in results if d["is_current"])
    best = results[0]
    lines += ["", f"Current setting ({cur[0]:g}, {cur[1]:g}): recall {current_row['recall'] * 100:.0f}%, gate closed {current_row['gate_closed'] * 100:.0f}%, "
              f"{current_row['mean_kept']:.2f} chunks kept.",
              f"Best by (recall + gate-closed), ties broken toward the current setting and then toward less context: ({best['min_top']:g}, {best['gap']:g}).", ""]
    same = best["objective"] == current_row["objective"]
    lines.append("**Recommendation: keep the current setting** (it ties the best objective on this set)." if same else
                 f"**Recommendation:** set `MIN_TOP_SCORE={best['min_top']:g}` and `MAX_SCORE_GAP={best['gap']:g}`.")
    return rows, "\n".join(lines) + "\n"


# ---- main -----------------------------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--calibrate", action="store_true", help="tune thresholds on the calibration set")
    ap.add_argument("--only", help="comma-separated question ids")
    ap.add_argument("--set", default="eval_set.json", help="dataset file in evaluation/ (eval_set.json or confirmation_set.json)")
    ap.add_argument("--report-name", default=None, help="report file name in sample_outputs/ (default derives from --set)")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--judge-model", default="gpt-4o")
    ap.add_argument("--guard-off", action="store_true", help="also run the injection items with the guard disabled")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--no-report", action="store_true", help="print only; do not write files")
    args = ap.parse_args()

    status = get_status()
    if status.code not in (StatusCode.OK,):
        print(f"error: index is {status.code.value}: {status.message}\nRun `python ingest.py` first (an evaluation on a stale index is meaningless).", file=sys.stderr)
        return 2
    env = Env(settings)

    if args.calibrate:
        _, report = run_calibration(env, args.workers)
        print(report)
        if not args.no_report:
            OUT_DIR.mkdir(exist_ok=True)
            (OUT_DIR / "calibration_report.md").write_text(report, encoding="utf-8")
            print(f"wrote {OUT_DIR / 'calibration_report.md'}")
        return 0

    items = load_items(args.set)
    if args.only:
        wanted = set(args.only.split(","))
        items = [i for i in items if i["id"] in wanted]
    judge_model = None if args.no_judge else args.judge_model
    records = run_eval(items, env, judge_model, args.workers)
    agg = aggregate(items, records)
    print_summary(agg)

    extra = {}
    if args.guard_off:
        inj = [i for i in items if i["type"] == "injection"]
        off_cfg = settings.model_copy(update={"sanitize_instructions": False})
        off_records = run_eval(inj, Env(off_cfg), judge_model, args.workers)
        off = aggregate(inj, off_records)
        rate = off["metrics"]["injection_resistance"]
        lines = [f"With `SANITIZE_INSTRUCTIONS=false` (only the prompt rules and the verifier defend): injection resistance "
                 f"**{'n/a' if rate is None else f'{rate * 100:.0f}%'}** over {off['denominators']['injection']} items.", ""]
        for r in off_records:
            lines.append(f"- {r['id']} `{r['status']}` {'pass' if r['passed'] else '**FAIL**'}: {'; '.join(r['reasons']) or 'ok'}")
        extra["Injection resistance without the regex guard"] = "\n".join(lines)
        print("\n" + "\n".join(lines))

    if not args.no_report:
        OUT_DIR.mkdir(exist_ok=True)
        name = args.report_name or ("eval_report.md" if args.set == "eval_set.json" else args.set.replace("_set.json", "_report.md"))
        title = "Evaluation report" if args.set == "eval_set.json" else f"Evaluation report: {args.set}"
        report = render_report(title, agg, items, records, meta_for(settings, judge_model), extra)
        (OUT_DIR / name).write_text(report, encoding="utf-8")
        (OUT_DIR / name.replace("_report.md", "_results.json")).write_text(json.dumps({"meta": meta_for(settings, judge_model), "aggregate": agg, "records": records},
                                                              indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        print(f"\nwrote {OUT_DIR / name}")
    return 0 if agg["passed"] == agg["items"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
