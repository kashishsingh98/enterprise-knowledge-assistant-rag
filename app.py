"""Acme Corp Employee Knowledge Assistant - Streamlit UI.

Run:  streamlit run app.py

Design notes
- Components that hold no conversation (BM25 index, Chroma store, LLM clients) are cached per index id with
  st.cache_resource and shared; the conversation memory lives in st.session_state, one per browser session.
- "Rebuild index" sets a flag and reruns so the chat input renders DISABLED, then rebuilds synchronously under a
  spinner, clears the cache, resets the conversation (memory is bound to the index id) and reruns.
- Answers are escaped for Markdown ($ would otherwise start LaTeX). Errors are shown as friendly messages, never as
  tracebacks; technical details appear only when DEBUG_DIAGNOSTICS=true.
"""
from __future__ import annotations

import streamlit as st

from src import index as index_mod
from src.config import settings as cfg
from src.errors import friendly_error
from src.index import IndexBuildError, StatusCode, build_index, get_status
from src.ingestion.loaders import discover
from src.memory import ConversationMemory
from src.rag_chain import MAX_QUESTION_CHARS, RAGChain
from src.telemetry import default_logger
from src.ui_helpers import (
    BUILD_LOCK, SAMPLE_QUESTIONS, badge, chat_enabled, diagnostics_view, escape_markdown, escape_user_text, format_built,
    source_title, status_banner,
)

st.set_page_config(page_title="Acme Knowledge Assistant", page_icon="\U0001F4DA", layout="wide")

ss = st.session_state
ss.setdefault("messages", [])              # [{"role", "kind", "content", "response"}]
ss.setdefault("memory", ConversationMemory(cfg.memory_window_turns))
ss.setdefault("rebuilding", False)
ss.setdefault("notice", None)              # (level, text) shown once at the top
ss.setdefault("pending", None)             # a sample question waiting to be asked


# ---- cached, conversation-free components -----------------------------------------------------------------

@st.cache_resource(show_spinner="Loading the search index...")
def load_components(index_id: str) -> dict:
    from src.grounding import GroundingVerifier
    from src.retrieval.hybrid import HybridRetriever
    from src.retrieval.reranker import LLMReranker

    index = index_mod.load_index(cfg.storage_dir)
    embeddings = index_mod.make_embeddings(cfg)
    return {"index": index, "retriever": HybridRetriever(index, embeddings, cfg),
            "reranker": LLMReranker(cfg=cfg), "verifier": GroundingVerifier(cfg=cfg)}


def reset_conversation() -> None:
    ss.messages = []
    ss.memory.reset()


# ---- rendering ------------------------------------------------------------------------------------------------

def render_diagnostics(resp) -> None:
    v = diagnostics_view(resp)
    with st.expander("Diagnostics (debug mode)"):
        st.markdown(f"**Searched for:** {escape_markdown(v['searched_for'])}  \n"
                    f"**Condense:** {v['condense']} · **API calls:** {v['api_calls']} · {v['total_s']} s · ~${v['cost_usd']}")
        st.markdown("**Stages**")
        st.table(v["stages"])
        st.markdown("**Candidates** (rank in each retriever, fused score)")
        st.table([{"source": c["source"], "section": c["section"][:40], "vector": c["vector_rank"], "bm25": c["bm25_rank"],
                   "rrf": c["rrf"], "rerank": v["rerank_scores"].get(c["chunk_id"])} for c in v["candidates"]])
        for rnd in v["verification"]:
            st.markdown(f"**Verifier ({rnd['round']})** passed={rnd['passed']}")
            st.table([{"verdict": c["verdict"], "blocks": c["blocks"], "claim": c["claim"][:100]} for c in rnd["claims"]])
        if v["repair_outcome"]:
            st.markdown(f"**Repair:** {v['repair_outcome']}")


def render_message(msg: dict) -> None:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(escape_user_text(msg["content"]))
            return
        kind, text, resp = msg["kind"], escape_markdown(msg["content"]), msg.get("response")
        if kind == "answered":
            st.markdown(text)
            b = badge(resp)
            if b:
                {"success": st.success, "warning": st.warning, "info": st.info}[b[1]](b[0])
            if resp.sources:
                st.markdown("**Sources**")
                for card in resp.sources:
                    with st.expander(source_title(card)):
                        st.caption(escape_markdown(card.section))
                        st.markdown("> " + escape_markdown(card.excerpt))
        elif kind in ("not_found", "clarify"):
            st.info(text)
        elif kind == "chitchat":
            st.markdown(text)
        elif kind in ("retrieval_failed", "verification_failed", "error"):
            st.warning(text) if kind != "error" else st.error(text)
        if resp is not None and cfg.debug_diagnostics:
            render_diagnostics(resp)


# ---- state of the index and the key ---------------------------------------------------------------------------

status = get_status()
has_key = cfg.has_api_key
rebuilding = ss.rebuilding
enabled = chat_enabled(status, has_key, rebuilding)

# ---- sidebar --------------------------------------------------------------------------------------------------

with st.sidebar:
    st.header("\U0001F4DA Acme Knowledge Assistant")
    st.caption("Answers come only from the company documents below, with sources.")

    st.subheader("Index")
    if status.manifest:
        m = status.manifest
        st.markdown(f"**{m.chunk_count}** chunks from **{len(m.documents)}** documents  \n"
                    f"Built {format_built(m.created_at)}  \nEmbeddings: `{m.embedding_model}`")
    level, text = status_banner(status, has_key)
    {"error": st.error, "warning": st.warning, "success": st.success}[level](text)

    if st.button("\U0001F504 Rebuild index", key="rebuild", disabled=rebuilding or not has_key, use_container_width=True,
                 type="primary" if status.code not in (StatusCode.OK,) else "secondary"):
        ss.rebuilding = True
        st.rerun()
    if st.button("\U0001F5D1️ Clear conversation", key="clear", disabled=rebuilding, use_container_width=True):
        reset_conversation()
        st.rerun()

    st.subheader("Documents")
    if status.manifest:
        for d in status.manifest.documents:
            label = f"{d.doc_title} ({d.doc_id})" if d.doc_id else d.doc_title
            st.markdown(f"\U0001F4C4 **{label}**  \n<small>{d.source} · {d.chunks} chunks</small>", unsafe_allow_html=True)
    else:
        files, _ = discover(cfg.documents_dir) if cfg.documents_dir.exists() else ([], [])
        st.caption(f"{len(files)} file(s) found in the documents folder; build the index to search them.")

    st.subheader("Try asking")
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if st.button(q, key=f"sample{i}", disabled=not enabled, use_container_width=True):
            ss.pending = q
            st.rerun()

    st.caption("Settings: verification " + ("on" if cfg.enable_groundedness_check else "off") +
               " · injection guard " + ("on" if cfg.sanitize_instructions else "off"))

# ---- main page ------------------------------------------------------------------------------------------------

st.title("Employee Knowledge Assistant")
if ss.notice:
    {"success": st.success, "error": st.error, "warning": st.warning, "info": st.info}[ss.notice[0]](ss.notice[1])
    ss.notice = None
if not has_key:
    st.error("OPENAI_API_KEY is not set, so questions can't be answered. Copy `.env.example` to `.env`, add your key "
             "and restart the app.")
elif rebuilding:
    st.info("Rebuilding the index. Chat is paused until it finishes.")
elif status.code == StatusCode.STALE:
    st.warning(status_banner(status, has_key)[1])
elif not status.usable:
    st.error(status_banner(status, has_key)[1])

if not ss.messages and enabled:
    st.markdown("Ask a question about leave, travel and expenses, benefits, IT security, remote work or the code of "
                "conduct. Follow-up questions such as *\"What about carry-forward?\"* are understood.")

for msg in ss.messages:
    render_message(msg)

placeholder = ("Rebuilding the index..." if rebuilding else
               "Add your OpenAI API key to ask questions" if not has_key else
               "Build the index first (sidebar)" if not status.usable else "Ask a question about company policies")
typed = st.chat_input(placeholder, disabled=not enabled, max_chars=MAX_QUESTION_CHARS)
question = typed or (ss.pending if enabled else None)
ss.pending = None

if question and enabled:
    user_msg = {"role": "user", "content": question}
    render_message(user_msg)
    try:
        comp = load_components(status.manifest.index_id)
        chain = RAGChain(comp["index"], cfg, memory=ss.memory, retriever=comp["retriever"], reranker=comp["reranker"],
                         verifier=comp["verifier"], logger=default_logger(cfg))
        with st.chat_message("assistant"):
            with st.spinner("Searching the documents, checking the answer against its sources (about 10 seconds)..."):
                resp = chain.ask(question)
        reply = {"role": "assistant", "kind": resp.status, "content": resp.answer, "response": resp}
    except Exception as e:  # noqa: BLE001 - the UI must never show a traceback
        reply = {"role": "assistant", "kind": "error", "content": friendly_error(e), "response": None}
    ss.messages += [user_msg, reply]
    st.rerun()

# ---- rebuild (runs after the page, with the chat input already rendered as disabled) ---------------------------------

if rebuilding:
    if not BUILD_LOCK.acquire(blocking=False):
        ss.notice = ("warning", "Another rebuild is already running. Try again in a minute.")
        ss.rebuilding = False
        st.rerun()
    try:
        with st.spinner("Rebuilding the index: loading, chunking and embedding the documents (usually under a minute)..."):
            manifest = build_index(cfg.documents_dir, cfg.storage_dir, cfg=cfg, log=lambda _m: None)
        ss.notice = ("success", f"Index rebuilt: {manifest.chunk_count} chunks from {len(manifest.documents)} documents. "
                                "The conversation was cleared so old answers are never mixed with the new index.")
        st.cache_resource.clear()
        reset_conversation()
    except IndexBuildError as e:
        ss.notice = ("error", f"The index could not be rebuilt: {e}")
    except Exception as e:  # noqa: BLE001
        ss.notice = ("error", f"The index could not be rebuilt. {friendly_error(e)} The previous index, if any, is unchanged.")
    finally:
        BUILD_LOCK.release()
        ss.rebuilding = False
    st.rerun()
