"""CLI entrypoint to run the full indexing pipeline.

Usage:
    python -m scripts.index_docs                        # default focused subset
    python -m scripts.index_docs --prefix /docs/en/     # all English docs
    python -m scripts.index_docs --limit 5              # first 5 pages only
    python -m scripts.index_docs --force                # re-fetch ignoring cache

The default prefixes match the focused subset we agreed on for fast iteration.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time

from app.indexer import index_documents
from app.loader import fetch_sitemap, filter_urls, make_client

DEFAULT_PREFIXES = (
    "/docs/en/build-with-claude/",
    "/docs/en/agents-and-tools/",
)

# Path substrings the indexer always skips. The API reference pages are
# one-per-endpoint × SDK-language, which is ~1100 pages and ~60k chunks of
# enum-list / type-stub content that crowds out conceptual hits during
# retrieval. Excluded here at indexing time so they never enter the DB.
# (See app/retrieval.py for the equivalent filter at query time, which was
# the first attempt — HNSW + WHERE filter is pathological when the filter
# is highly selective AND correlated with the embedding distribution.)
DEFAULT_EXCLUDE_SUBSTRINGS = ("/docs/en/api/",)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Index Anthropic docs into pgvector.")
    parser.add_argument(
        "--prefix",
        action="append",
        default=None,
        help="URL path prefix to keep (repeatable). Defaults to the focused subset.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Index only the first N matching pages (useful for dev iteration).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass HTTP cache and re-fetch every page.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable DEBUG logging.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # Quiet down httpx — its INFO logging is noisy with one line per request.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    prefixes = tuple(args.prefix) if args.prefix else DEFAULT_PREFIXES

    with make_client() as client:
        entries = fetch_sitemap(client)
    matched = filter_urls(entries, prefixes)
    # Apply the always-on exclusion list (currently just /api/). We do this
    # after prefix filtering so a user who explicitly --prefix /docs/en/api/
    # can still target it if they want (only the default-exclude path is
    # subtractive, not absolute).
    before = len(matched)
    matched = [
        e for e in matched
        if not any(sub in e.url for sub in DEFAULT_EXCLUDE_SUBSTRINGS)
    ]
    if len(matched) < before:
        print(
            f"Excluded {before - len(matched)} pages matching "
            f"{DEFAULT_EXCLUDE_SUBSTRINGS} (see scripts/index_docs.py for why)."
        )

    if args.limit:
        matched = matched[: args.limit]
        print(f"Limited to first {args.limit} entries.")

    print(f"Indexing {len(matched)} pages...\n")

    started = time.time()
    totals = {"inserted": 0, "deleted": 0, "unchanged": 0, "pages": 0, "skipped": 0}

    for i, result in enumerate(index_documents(matched, force=args.force), start=1):
        totals["pages"] += 1
        totals["inserted"] += result.n_inserted
        totals["deleted"] += result.n_deleted
        totals["unchanged"] += result.n_unchanged
        if result.skipped_reason:
            totals["skipped"] += 1
            tag = f"SKIP ({result.skipped_reason})"
        else:
            tag = f"+{result.n_inserted:>3d} new  -{result.n_deleted:>3d} del  ={result.n_unchanged:>3d} same"
        # Truncate URL to keep output aligned.
        short_url = result.url.replace("https://platform.claude.com/docs/en/", ".../")
        print(f"  [{i:>3d}/{len(matched)}]  {tag}  {short_url}")

    elapsed = time.time() - started
    print()
    print("=" * 60)
    print(f"Done in {elapsed:.1f}s")
    print(f"  pages: {totals['pages']} ({totals['skipped']} skipped)")
    print(f"  chunks inserted/updated:  {totals['inserted']}")
    print(f"  chunks deleted:           {totals['deleted']}")
    print(f"  chunks unchanged (cache): {totals['unchanged']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
