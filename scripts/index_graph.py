"""Extract a bounded graph batch; dry-run by default, --write persists it."""
from __future__ import annotations

import argparse
import json
import logging
import time

from pydantic import ValidationError

from app.graph import EXTRACTOR_VERSION, extract_graph, make_extractor
from app.graph_store import init_schema, pending_chunks, store_extraction


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract source-backed knowledge-graph relationships.")
    parser.add_argument("--limit", type=int, default=3, help="Maximum chunks in this batch (1-100, default 3).")
    parser.add_argument("--source", help="Only chunk URLs containing this literal substring.")
    parser.add_argument("--chunk-index", type=int, action="append", help="Select a specific chunk index; repeat for several.")
    parser.add_argument("--write", action="store_true", help="Create graph tables and persist validated results.")
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 100:
        parser.error("--limit must be between 1 and 100")
    if args.chunk_index and any(index < 0 for index in args.chunk_index):
        parser.error("--chunk-index must be nonnegative")
    if args.write:
        init_schema()
    chunks = pending_chunks(limit=args.limit, source=args.source, skip_cached=args.write,
                            chunk_indices=args.chunk_index)
    if not chunks:
        print("No matching pending chunks.")
        return 0

    print(f"{'Writing' if args.write else 'Dry-run for'} {len(chunks)} chunks; extractor={EXTRACTOR_VERSION[:12]}")
    extractor = make_extractor()
    failed = 0
    for chunk in chunks:
        started = time.monotonic()
        try:
            extraction = extract_graph(chunk.text, extractor=extractor)
            if args.write:
                store_extraction(chunk, extraction)
            print(json.dumps({
                "source_url": chunk.source_url,
                "chunk_index": chunk.chunk_index,
                "elapsed_s": round(time.monotonic() - started, 2),
                "persisted": args.write,
                "review_status": "pending" if args.write and extraction.relationships else None,
                **extraction.model_dump(),
            }, ensure_ascii=False))
        except Exception as exc:
            failed += 1
            if isinstance(exc, ValidationError):
                reason = json.dumps(exc.errors(include_input=False, include_context=False, include_url=False))
            else:
                reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            logging.error("chunk %d graph extraction failed (%s)", chunk.id, reason)
    print(f"Completed: {len(chunks) - failed}; failed: {failed}")
    if args.write:
        print("New relationship evidence is pending review, not yet eligible for graph retrieval.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
