"""Observability: per-stage latency / calls / tokens / estimated cost, and a privacy-first JSONL query log.

One JSON line per question in logs/queries.jsonl. By default NOTHING the user typed and nothing the assistant wrote
is stored: only ids, ranks, scores, verdict counts, sizes, timings and token counts. Query and answer text are logged
only when LOG_QUERY_TEXT / LOG_ANSWER_TEXT are explicitly set to true. Logging can never break answering: write
failures are swallowed (with a single warning).

Costs are ESTIMATES from the price table below (USD per 1M tokens); check OpenAI's pricing page and edit the table.
Embedding tokens are estimated as characters / 4 because the embeddings API does not report usage through LangChain.
"""
from __future__ import annotations

import json
import os
import statistics
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.config import Settings, settings as default_settings

SCHEMA_VERSION = 1
STAGE_ORDER = ["condense", "retrieve", "rerank", "scope", "answer", "verify", "repair", "reverify"]

# (input, output) USD per 1M tokens. Longest matching model-name prefix wins, so dated ids are priced too.
PRICES_PER_M: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}


def estimate_cost(model: str, in_tokens: int, out_tokens: int) -> float | None:
    """Estimated USD, or None if the model is not in the price table."""
    for prefix in sorted(PRICES_PER_M, key=len, reverse=True):
        if model.startswith(prefix):
            p_in, p_out = PRICES_PER_M[prefix]
            return (in_tokens * p_in + out_tokens * p_out) / 1_000_000
    return None


def stage_models(cfg: Settings) -> dict[str, str]:
    verifier = cfg.verifier_model or cfg.chat_model
    return {"condense": cfg.chat_model, "retrieve": cfg.embedding_model, "rerank": cfg.chat_model, "scope": cfg.chat_model,
            "answer": cfg.chat_model, "verify": verifier, "repair": cfg.chat_model, "reverify": verifier}


def stage_breakdown(diag: dict, cfg: Settings) -> dict[str, dict]:
    """Per stage: latency, API calls, tokens in/out, model and estimated cost (None if the model is unpriced)."""
    models = stage_models(cfg)
    out: dict[str, dict] = {}
    for stage in STAGE_ORDER:
        ms = diag.get("timings_ms", {}).get(stage)
        calls = diag.get("calls", {}).get(stage, 0)
        if ms is None and not calls:
            continue
        if stage == "retrieve":
            in_tok, out_tok = int(diag.get("embed_chars", 0)) // 4, 0
        else:
            in_tok, out_tok = (int(x) for x in diag.get("tokens", {}).get(stage, (0, 0)))
        out[stage] = {"ms": round(ms or 0.0, 1), "calls": calls, "in_tokens": in_tok, "out_tokens": out_tok,
                      "model": models[stage], "cost_usd": estimate_cost(models[stage], in_tok, out_tok)}
    return out


def total_cost(stages: dict[str, dict]) -> tuple[float, list[str]]:
    """(sum of priced stages, models that had no price)."""
    unpriced = sorted({s["model"] for s in stages.values() if s["cost_usd"] is None})
    return sum(s["cost_usd"] or 0.0 for s in stages.values()), unpriced


def build_record(resp, cfg: Settings, index_id: str | None) -> dict:
    """The log line for one answered/refused question. Contains no text unless the privacy flags allow it."""
    d = resp.diagnostics
    stages = d.get("stages") or stage_breakdown(d, cfg)
    cost, unpriced = total_cost(stages)
    rerank = d.get("rerank", {})
    rec = {
        "schema": SCHEMA_VERSION,
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "query_id": uuid.uuid4().hex[:12],
        "index_id": index_id,
        "status": resp.status,
        "grounded": resp.grounded, "repaired": resp.repaired, "limited": resp.limited,
        "intent": d.get("intent"), "condense": d.get("condense"),
        "api_calls": d.get("api_calls"), "calls": d.get("calls", {}),
        "total_ms": round(d.get("total_ms", 0.0), 1),
        "cost_usd": round(cost, 6), "unpriced_models": unpriced,
        "stages": stages,
        "candidates": [{"id": c["chunk_id"], "v": c["vector_rank"], "b": c["bm25_rank"], "rrf": c["rrf"]}
                       for c in d.get("candidates", [])],
        "rerank": {"status": rerank.get("status"),
                   "scores": [{"id": s["chunk_id"], "score": s["score"]} for s in rerank.get("scores", [])],
                   "kept": rerank.get("kept", []), "sanitized_count": len(rerank.get("sanitized", [])),
                   "error_type": (rerank.get("error") or "").split(":")[0] or None},
        "kept_sources": [{"source": s["source"], "page": s["page"], "section": s["section"]} for s in d.get("kept_sources", [])],
        "citations": {"cited": d.get("citations", {}).get("cited", []), "invalid": d.get("citations", {}).get("invalid", []),
                      "uncited_count": len(d.get("citations", {}).get("uncited_sentences", []))},
        "verification": [{"round": v["round"], "status": v["status"], "passed": v["passed"],
                          "verdicts": _count_verdicts(v["claims"]), "uncovered_count": len(v["uncovered"])}
                         for v in d.get("verification", [])],
        "repair_outcome": d.get("repair_outcome"), "auto_cited": d.get("auto_cited", 0),
        "query_chars": len(resp.original_query), "answer_chars": len(resp.answer),
    }
    if cfg.log_query_text:
        rec["query"], rec["standalone_query"] = resp.original_query, resp.standalone_query
    if cfg.log_answer_text:
        rec["answer"] = resp.answer
    return rec


def build_error_record(exc: Exception, diag: dict, cfg: Settings, index_id: str | None, query_chars: int) -> dict:
    """Log line for a question that ended in an exception (e.g. an OpenAI outage). Only the exception CLASS is stored."""
    stages = stage_breakdown(diag, cfg)
    cost, unpriced = total_cost(stages)
    return {"schema": SCHEMA_VERSION, "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "query_id": uuid.uuid4().hex[:12], "index_id": index_id, "status": "error", "error_type": type(exc).__name__,
            "api_calls": diag.get("api_calls"), "calls": diag.get("calls", {}), "cost_usd": round(cost, 6),
            "unpriced_models": unpriced, "stages": stages, "query_chars": query_chars}


def _count_verdicts(claims: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for c in claims:
        counts[c["verdict"]] = counts.get(c["verdict"], 0) + 1
    return counts


class QueryLogger:
    """Append-only JSONL writer. Owner-only file permissions, simple size-based rotation, never raises."""

    def __init__(self, logs_dir: Path, max_bytes: int = 5_000_000) -> None:
        self.path = Path(logs_dir) / "queries.jsonl"
        self.max_bytes = max_bytes
        self._lock = threading.Lock()
        self._warned = False

    def write(self, record: dict) -> bool:
        line = json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n"
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                if self.path.exists() and self.path.stat().st_size > self.max_bytes:
                    os.replace(self.path, self.path.with_name("queries.1.jsonl"))  # keep one previous file
                fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
                with os.fdopen(fd, "a", encoding="utf-8") as f:
                    f.write(line)
            return True
        except Exception as e:  # noqa: BLE001 - logging must never break answering
            if not self._warned:
                self._warned = True
                print(f"warning: could not write the query log ({type(e).__name__}); continuing without it.", file=sys.stderr)
            return False


def default_logger(cfg: Settings | None = None) -> QueryLogger:
    cfg = cfg or default_settings
    return QueryLogger(cfg.logs_dir)


# ---- reading and summarising logs -----------------------------------------------------------------------------

def read_records(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue  # a half-written line must not break the summary
    return out


def _pct(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def summarize(records: list[dict]) -> dict:
    ok = [r for r in records if r.get("status") != "error"]
    by_status: dict[str, int] = {}
    for r in records:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    lat = [r["total_ms"] for r in ok]
    stage_ms: dict[str, list[float]] = {}
    stage_tokens: dict[str, list[int]] = {}
    for r in ok:
        for name, s in r.get("stages", {}).items():
            stage_ms.setdefault(name, []).append(s["ms"])
            stage_tokens.setdefault(name, []).append(s["in_tokens"] + s["out_tokens"])
    answered = [r for r in ok if r["status"] == "answered"]
    return {
        "questions": len(records), "by_status": by_status,
        "latency_ms": {"mean": statistics.fmean(lat) if lat else 0.0, "p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95)},
        "stage_mean_ms": {k: statistics.fmean(v) for k, v in stage_ms.items()},
        "stage_mean_tokens": {k: statistics.fmean(v) for k, v in stage_tokens.items()},
        "api_calls": {"mean": statistics.fmean([r["api_calls"] for r in ok]) if ok else 0.0,
                      "distribution": _distribution([r["api_calls"] for r in ok])},
        "cost_usd": {"total": sum(r.get("cost_usd", 0.0) for r in records),
                     "mean_per_question": statistics.fmean([r.get("cost_usd", 0.0) for r in records]) if records else 0.0},
        "repair_rate": (sum(1 for r in answered if r.get("repaired")) / len(answered)) if answered else 0.0,
        "limited_rate": (sum(1 for r in answered if r.get("limited")) / len(answered)) if answered else 0.0,
        "sanitized_rate": (sum(1 for r in ok if r.get("rerank", {}).get("sanitized_count")) / len(ok)) if ok else 0.0,
        "unpriced_models": sorted({m for r in records for m in r.get("unpriced_models", [])}),
    }


def _distribution(values: list[int]) -> dict[int, int]:
    out: dict[int, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return dict(sorted(out.items()))
