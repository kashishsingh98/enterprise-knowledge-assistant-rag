"""Pure helpers for the Streamlit app, kept separate so they can be unit-tested without a browser."""
from __future__ import annotations

import re
import threading
from datetime import datetime

from src.index import IndexStatus, StatusCode
from src.models import RAGResponse, SourceCard

# Process-wide, so two browser sessions cannot rebuild at once. It must live in an imported module: app.py is
# re-executed on every interaction, which would create a fresh lock each time.
BUILD_LOCK = threading.Lock()

BADGE_VERIFIED = "✅ Verified against sources"
BADGE_LIMITED = "⚠️ Limited to verified content"
BADGE_UNVERIFIED = "Verification is turned off"

SAMPLE_QUESTIONS = [
    "How many days of annual leave do I get?",
    "How many days can I carry forward?",
    "What is the per diem for a trip to Tokyo from India?",
    "How much does Acme match on my 401(k)?",
    "What should I do if I lose my laptop?",
    "What does the CEO earn?",
]


def escape_markdown(text: str) -> str:
    """Streamlit renders $...$ as LaTeX; escape dollar signs so amounts like $75 and $120 stay literal."""
    return text.replace("$", "\\$")


def escape_user_text(text: str) -> str:
    """The user's own message is shown as plain text: markdown (bold, links, images, headings) is neutralised."""
    out = re.sub(r"([\\`*_{}\[\]()#+!|<>~])", r"\\\1", text)
    return out.replace("$", "\\$")


def badge(resp: RAGResponse) -> tuple[str, str] | None:
    """(label, level) for an answered response, or None when there is nothing to show."""
    if resp.status != "answered":
        return None
    if resp.grounded is True:
        return BADGE_VERIFIED + (" (repaired)" if resp.repaired else ""), "success"
    if resp.limited:
        return BADGE_LIMITED, "warning"
    return BADGE_UNVERIFIED, "info"


def chat_enabled(status: IndexStatus | None, has_key: bool, rebuilding: bool) -> bool:
    """Chat needs an API key, a usable index (a stale one still works), and no rebuild in progress."""
    return bool(has_key and not rebuilding and status is not None and status.usable)


def status_banner(status: IndexStatus, has_key: bool) -> tuple[str, str]:
    """(level, text) for the main-page banner. Level is one of error / warning / success."""
    if not has_key:
        return "error", "OPENAI_API_KEY is not set. Copy .env.example to .env, add your key, and restart the app."
    if status.code == StatusCode.OK:
        return "success", "Index is up to date."
    if status.code == StatusCode.STALE:
        return "warning", ("The documents changed since the index was built. Answers still use the old index; "
                           "click **Rebuild index** to include the changes.")
    return "error", f"{status.message} Click **Rebuild index** in the sidebar."


def format_built(created_at: str) -> str:
    try:
        return datetime.fromisoformat(created_at).astimezone().strftime("%d %b %Y, %H:%M")
    except ValueError:
        return created_at


def source_title(card: SourceCard) -> str:
    loc = f"page {card.page}" if card.page is not None else card.section.split(" > ")[0]
    return f"[{card.n}] {card.source} · {loc}"


def diagnostics_view(resp: RAGResponse) -> dict:
    """Everything the debug panel shows, as plain data (the panel is only rendered when DEBUG_DIAGNOSTICS=true)."""
    d = resp.diagnostics
    return {
        "searched_for": resp.standalone_query, "condense": d.get("condense"), "api_calls": d.get("api_calls"),
        "total_s": round(d.get("total_ms", 0) / 1000, 1), "cost_usd": round(d.get("cost_usd", 0.0), 5),
        "stages": [{"stage": k, "calls": v["calls"], "ms": v["ms"], "tokens in/out": f"{v['in_tokens']}/{v['out_tokens']}",
                    "model": v["model"]} for k, v in d.get("stages", {}).items()],
        "candidates": d.get("candidates", []),
        "rerank_scores": {s["chunk_id"]: s["score"] for s in d.get("rerank", {}).get("scores", [])},
        "kept": d.get("kept_sources", []),
        "verification": d.get("verification", []), "repair_outcome": d.get("repair_outcome"),
    }
