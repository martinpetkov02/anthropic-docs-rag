"""Review a small pending graph batch; decisions are previews unless --write."""
from __future__ import annotations

import argparse
import json
import logging

from app.graph_review import REVIEWER_ID, make_reviewer, review_relationships
from app.graph_store import graph_evidence, init_schema, pending_review_chunks, record_review


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Model-based support review of pending graph evidence.")
    parser.add_argument("--limit", type=int, default=3, help="Maximum source chunks (1-20, default 3).")
    parser.add_argument("--write", action="store_true", help="Persist decisions/reasons; uncertainty remains pending.")
    args = parser.parse_args(argv)
    if not 1 <= args.limit <= 20:
        parser.error("--limit must be between 1 and 20")
    if args.write:
        init_schema()
    chunks = pending_review_chunks(reviewer=REVIEWER_ID, limit=args.limit)
    if not chunks:
        print("No unreviewed pending evidence for this reviewer version.")
        return 0
    reviewer = make_reviewer()
    failures = 0
    for chunk in chunks:
        evidence = graph_evidence(review_status="pending", chunk_id=chunk.id, limit=100)
        try:
            review = review_relationships(chunk.text, evidence, reviewer=reviewer)
            for decision in review.decisions:
                row = evidence[decision.item - 1]
                if args.write:
                    status = {"accept": "accepted", "reject": "rejected", "uncertain": "pending"}[decision.decision]
                    record_review(chunk_id=chunk.id, relation_id=row["relation_id"], quote=row["quote"],
                                  status=status, reviewer=REVIEWER_ID, reason=decision.reason,
                                  qualification=decision.qualification, only_pending=True,
                                  content_hash=chunk.content_hash)
            print(json.dumps({"source_url": chunk.source_url, "chunk_index": chunk.chunk_index,
                              "persisted": args.write, **review.model_dump()}, ensure_ascii=False))
        except Exception as exc:
            failures += 1
            reason = str(exc) if type(exc) is ValueError else type(exc).__name__
            logging.error("chunk %d review failed (%s)", chunk.id, reason)
    print(f"Reviewed chunks: {len(chunks) - failures}; failures: {failures}. Model decisions are not human approval.")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
