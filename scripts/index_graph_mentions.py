"""Link a bounded, explicitly selected document subset into the source graph."""
from __future__ import annotations

import argparse
import json

from app.graph_mentions import index_mentions
from app.graph_store import init_schema


def main() -> None:
    parser = argparse.ArgumentParser(description="Index literal/topic source links; no LLM or embeddings.")
    parser.add_argument("--source", action="append", required=True, help="Literal source URL fragment; repeat for several pages.")
    parser.add_argument("--limit", type=int, default=1000, help="Maximum chunks (1-1000).")
    args = parser.parse_args()
    if not 1 <= args.limit <= 1000 or len(args.source) > 12 or any(not source.strip() for source in args.source):
        parser.error("provide 1-12 nonblank source fragments and a limit between 1 and 1000")
    init_schema()
    print(json.dumps(index_mentions(args.source,limit=args.limit),indent=2))


if __name__ == "__main__":
    main()
