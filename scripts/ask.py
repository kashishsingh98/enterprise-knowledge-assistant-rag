"""Debug CLI that grows with each phase, so every pipeline stage can be tested before the UI exists.

  python scripts/ask.py --stage retrieve "How many days can I carry forward?"
  python scripts/ask.py --stage rerank   "How many days can I carry forward?"
  python scripts/ask.py --stage answer   "How many days can I carry forward?"
  python scripts/ask.py --chat

Stages implemented so far: retrieve (vector + BM25 + RRF), rerank (LLM scoring + grounding gate),
answer (full pipeline, one question) and --chat (interactive, with conversation memory).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import MissingAPIKeyError, settings  # noqa: E402
from src.errors import friendly_error  # noqa: E402
from src.index import StatusCode, get_status, load_index, make_embeddings  # noqa: E402
from src.prompts import NOT_FOUND_MESSAGE, RETRIEVAL_FAILED_MESSAGE  # noqa: E402

STAGES = ["retrieve", "rerank", "answer"]


def label(c) -> str:
    where = f"p.{c.page}" if c.page is not None else "   "
    return f"{c.source} {where}  {c.section[:48]}"


def print_retrieval(res, show_text: bool) -> None:
    by_id = {c.chunk.chunk_id: c.chunk for c in res.candidates}
    print(f"\nQuery: {res.query}")
    print(f"BM25 tokens: {res.query_tokens}")
    t = res.timings_ms
    print(f"Timings: embed {t['embed']:.0f} ms | vector {t['vector']:.1f} ms | bm25 {t['bm25']:.1f} ms")

    def lookup(cid):
        return by_id.get(cid) or ALL[cid]

    print(f"\n--- Vector top {len(res.vector_hits)} (cosine distance, lower = closer)")
    for i, (cid, d) in enumerate(res.vector_hits, 1):
        dist = f"{d:.3f}" if d is not None else "  -  "
        print(f"  V{i:<3}{dist}  {label(lookup(cid))}")
    print(f"\n--- BM25 top {len(res.bm25_hits)} (score, higher = better)")
    if not res.bm25_hits:
        print("  (no chunk shares a term with the query)")
    for i, (cid, s) in enumerate(res.bm25_hits, 1):
        print(f"  B{i:<3}{s:6.2f}  {label(lookup(cid))}")
    print(f"\n--- Fused candidates (RRF, k={settings.rrf_k}) -> {len(res.candidates)} sent to reranking")
    print(f"  {'#':<4}{'RRF':<8}{'vec':<6}{'bm25':<6}source")
    for i, c in enumerate(res.candidates, 1):
        v = f"V{c.vector_rank}" if c.vector_rank else "-"
        b = f"B{c.bm25_rank}" if c.bm25_rank else "-"
        both = " *" if c.vector_rank and c.bm25_rank else ""
        print(f"  {i:<4}{c.rrf_score:<8.4f}{v:<6}{b:<6}{label(c.chunk)}{both}")
        if show_text:
            print("        " + c.chunk.text[:300].replace("\n", " | "))
    print("\n  (* = found by both vector search and BM25)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("question", nargs="?", help="the question (omit with --chat)")
    ap.add_argument("--chat", action="store_true", help="interactive conversation with memory")
    ap.add_argument("--verbose", action="store_true", help="show the verifier's claim-by-claim verdicts")
    ap.add_argument("--force-bad-answer", metavar="TEXT",
                    help="TEST HOOK: make the FIRST answer the model gives be TEXT, to watch verification and repair react")
    ap.add_argument("--no-verify", action="store_true", help="skip the groundedness check")
    ap.add_argument("--no-log", action="store_true", help="do not write logs/queries.jsonl for this run")
    ap.add_argument("--stage", choices=STAGES, default="retrieve")
    ap.add_argument("--text", action="store_true", help="also print the start of each candidate's text")
    args = ap.parse_args()
    if not args.chat and not args.question:
        ap.error("give a question, or use --chat")

    st = get_status()
    if not st.usable:
        print(f"error: {st.message}", file=sys.stderr)
        return 2
    if st.code == StatusCode.STALE:
        print(f"warning: {st.message}", file=sys.stderr)
    try:
        embeddings = make_embeddings(settings)
    except MissingAPIKeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if args.chat or args.stage == "answer":
        return run_pipeline(args, embeddings)

    from src.retrieval.hybrid import HybridRetriever

    global ALL
    retriever = HybridRetriever(load_index(settings.storage_dir), embeddings, settings)
    ALL = retriever.by_id
    res = retriever.retrieve(args.question)
    print_retrieval(res, args.text)
    if args.stage == "rerank":
        from src.retrieval.reranker import LLMReranker

        print_rerank(LLMReranker(cfg=settings).rerank(args.question, res.candidates))
    return 0


ALL: dict = {}


BADGES = {True: "\u2705 Verified against sources", False: "\u26a0\ufe0f Limited to verified content"}


class ForceFirstAnswer:
    """Test hook: wraps the chat model so the first ANSWER call returns canned text (e.g. a hallucination)."""

    def __init__(self, llm, text: str) -> None:
        self.llm, self.text, self.used = llm, text, False

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        from src.prompts import ANSWER_SYSTEM
        if not self.used and messages[0][1] == ANSWER_SYSTEM:
            self.used = True
            return AIMessage(content=self.text)
        return self.llm.invoke(messages)


def print_response(resp, verbose: bool = False) -> None:
    print(f"\n{resp.answer}")
    if resp.sources:
        print("\nSources:")
        for c in resp.sources:
            where = f"page {c.page}, " if c.page is not None else ""
            print(f"  [{c.n}] {c.source} ({where}{c.section})")
            print(f"      \"{c.excerpt}\"")
    d = resp.diagnostics
    if resp.status == "answered" and resp.grounded is not None:
        print(f"\n  {BADGES[resp.grounded]}" + ("  (repaired)" if resp.repaired else ""))
    if verbose:
        for rnd in d.get("verification", []):
            print(f"\n  verifier [{rnd['round']}] passed={rnd['passed']} status={rnd['status']}")
            for c in rnd["claims"]:
                print(f"    {c['verdict']:<20} blocks={c['blocks']}  {c['claim'][:90]}")
            for u in rnd["uncovered"]:
                print(f"    UNCOVERED sentence: {u[:90]}")
        if d.get("repair_outcome"):
            print(f"  repair: {d['repair_outcome']}")
        print(f"\n  {'stage':<10}{'calls':>6}{'ms':>8}{'in tok':>8}{'out tok':>8}  model / est. cost")
        for name, st in d["stages"].items():
            cost = f"${st['cost_usd']:.5f}" if st["cost_usd"] is not None else "unpriced"
            print(f"  {name:<10}{st['calls']:>6}{st['ms']:>8.0f}{st['in_tokens']:>8}{st['out_tokens']:>8}  {st['model']}  {cost}")
    notes = [f"status={resp.status}", f"api_calls={d['api_calls']}", f"{d['total_ms'] / 1000:.1f}s",
             f"~${d['cost_usd']:.4f}"]
    if resp.standalone_query != resp.original_query:
        notes.insert(0, f"searched for: \"{resp.standalone_query}\"")
    elif d.get("condense", "").startswith(("failed", "rejected")):
        notes.append(f"condense {d['condense']}")
    cit = d.get("citations")
    if cit and (cit["invalid"] or cit["uncited_sentences"]):
        notes.append(f"citation issues: invalid={cit['invalid']} uncited={len(cit['uncited_sentences'])}")
    if d.get("rerank", {}).get("sanitized"):
        notes.append("injection guard removed text")
    print("\n  [" + " | ".join(notes) + "]")


def run_pipeline(args, embeddings) -> int:
    from src.rag_chain import RAGChain

    cfg = settings.model_copy(update={"enable_groundedness_check": False}) if args.no_verify else settings
    from src.telemetry import default_logger

    chain = RAGChain(load_index(settings.storage_dir), cfg, embeddings=embeddings,
                     logger=None if args.no_log else default_logger(settings))
    if args.force_bad_answer:
        chain._chat = ForceFirstAnswer(chain.chat, args.force_bad_answer)
        print(f"[test hook] the first answer will be forced to: {args.force_bad_answer!r}")
    if not args.chat:
        try:
            print_response(chain.ask(args.question), args.verbose)
        except Exception as e:  # noqa: BLE001
            print(f"error: {friendly_error(e)}", file=sys.stderr)
            return 1
        return 0
    print("Acme Knowledge Assistant (debug chat). Commands: /reset  /quit")
    while True:
        try:
            q = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q:
            continue
        if q in ("/quit", "/exit"):
            return 0
        if q == "/reset":
            chain.reset()
            print("(conversation cleared)")
            continue
        try:
            print_response(chain.ask(q), args.verbose)
        except ValueError as e:
            print(f"! {e}")
        except Exception as e:  # noqa: BLE001 - keep the session alive after API problems
            print(f"! error: {friendly_error(e)}")


def print_rerank(sel) -> None:
    kept_ids = {s.candidate.chunk.chunk_id for s in sel.kept}
    print(f"\n--- Rerank (LLM scores 0-10; keep if score >= top - {settings.max_score_gap:g}, "
          f"top must be >= {settings.min_top_score:g}, max {settings.max_context_chunks})")
    if sel.status == "failed":
        print(f"  RERANK FAILED after {sel.attempts} attempt(s): {sel.error}")
    for i, s in enumerate(sel.scored, 1):
        c = s.candidate
        mark = "KEEP" if c.chunk.chunk_id in kept_ids else "    "
        print(f"  {i:<3}{s.score:>4.0f}  {mark}  {label(c.chunk)}")
    if sel.sanitized:
        print(f"  (injection guard removed {len(sel.sanitized)} instruction-like sentence(s): {sel.sanitized})")
    if sel.unknown_ids:
        print(f"  (ignored unknown ids from the model: {sel.unknown_ids})")
    print(f"\nAPI: {sel.attempts} call(s), {sel.latency_ms:.0f} ms, tokens in/out {sel.input_tokens}/{sel.output_tokens}")
    verdict = {
        "ok": f"GATE: PASS - {len(sel.kept)} chunk(s) go to the answer step",
        "no_relevant": "GATE: CLOSED - nothing relevant enough. The assistant would answer:\n  " + NOT_FOUND_MESSAGE,
        "failed": "GATE: CLOSED (fail-closed) - the assistant would answer:\n  " + RETRIEVAL_FAILED_MESSAGE,
    }[sel.status]
    print(verdict)

if __name__ == "__main__":
    raise SystemExit(main())
