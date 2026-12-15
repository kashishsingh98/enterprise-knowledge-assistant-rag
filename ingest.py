"""Build (or check) the search index.

  python ingest.py              build the index if missing/stale/incompatible (skips if up to date)
  python ingest.py --force      rebuild even if up to date
  python ingest.py --status     only report index status
  python ingest.py --dry-run    load + chunk and print statistics; makes NO API calls and writes nothing
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from src.config import MissingAPIKeyError, settings
from src.index import IndexBuildError, StatusCode, build_index, get_status, load_and_chunk


def print_stats(docs, chunks) -> None:
    by_src: dict[str, list] = {}
    for c in chunks:
        by_src.setdefault(c.source, []).append(c)
    print(f"\n{'Document':<28}{'ID':<10}{'Pages':>6}{'Sections':>10}{'Chunks':>8}{'Avg chars':>11}")
    print("-" * 73)
    for d in docs:
        cs = by_src.get(d.source, [])
        avg = sum(len(c.text) for c in cs) // len(cs) if cs else 0
        sections = len({c.section for c in cs})
        print(f"{d.source:<28}{(d.doc_id or '-'):<10}{(d.pages if d.pages else '-')!s:>6}{sections:>10}{len(cs):>8}{avg:>11}")
    total_chars = sum(len(c.embed_text()) for c in chunks)
    est_tokens = total_chars // 4
    print("-" * 73)
    print(f"{len(docs)} documents, {len(chunks)} chunks, ~{est_tokens:,} tokens to embed "
          f"(~${est_tokens / 1_000_000 * 0.02:.4f} with {settings.embedding_model})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=Path, default=settings.documents_dir, help="documents folder")
    ap.add_argument("--force", action="store_true", help="rebuild even if the index is up to date")
    ap.add_argument("--status", action="store_true", help="print index status and exit")
    ap.add_argument("--dry-run", action="store_true", help="load and chunk only; no API calls, nothing written")
    args = ap.parse_args()

    if args.status:
        st = get_status(args.docs)
        print(f"{st.code.value.upper()}: {st.message}")
        if st.manifest:
            m = st.manifest
            print(f"  index_id={m.index_id}  built={m.created_at}  chunks={m.chunk_count}  model={m.embedding_model}")
        return 0 if st.code == StatusCode.OK else 1

    if args.dry_run:
        docs, chunks, warnings = load_and_chunk(args.docs)
        for w in warnings:
            print(f"warning: {w}")
        print_stats(docs, chunks)
        return 0

    st = get_status(args.docs)
    if st.code == StatusCode.OK and not args.force:
        print(f"Index is up to date ({st.manifest.chunk_count} chunks, built {st.manifest.created_at}). Use --force to rebuild.")
        return 0
    print(f"Index status: {st.code.value} - {st.message}\nBuilding index from {args.docs} ...")
    try:
        manifest = build_index(args.docs)
    except MissingAPIKeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except IndexBuildError as e:
        print(f"error: {e}", file=sys.stderr)
        return 3
    except Exception as e:  # network / OpenAI errors: show something useful, not a stack trace
        name = type(e).__name__
        hint = {
            "AuthenticationError": "OpenAI rejected the API key. Check OPENAI_API_KEY in .env.",
            "RateLimitError": "OpenAI rate limit or quota reached. Wait a moment or check your billing.",
            "APIConnectionError": "Could not reach OpenAI. Check your internet connection.",
        }.get(name)
        if hint is None:
            raise
        print(f"error: {hint}\n  ({name}) The previous index, if any, is unchanged.", file=sys.stderr)
        return 4

    docs, chunks, _ = load_and_chunk(args.docs)
    print_stats(docs, chunks)
    print(f"\nIndex {manifest.index_id} is now active ({manifest.chunk_count} chunks) in {settings.storage_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
