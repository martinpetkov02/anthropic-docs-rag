"""Retrieval evaluation harness.

Given a list of (query, expected_url_substring) pairs, retrieves top-K
chunks for each query and computes:

  * hit-rate@K — was any chunk from an expected page in top-K?
  * MRR — if so, at what rank did it first appear?
  * mean cosine distance to top-1

Page-level labels (substrings against `source_url`) are robust to
chunking/embedding changes — only the page identity needs to stay stable.

Usage:
    python -m app.eval                           # uses the default eval set
    python -m app.eval --k 10                    # top-K depth
    python -m app.eval --output results.json     # persist for diffs

The output also includes per-query results so we can drill into failures.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from app.db import get_conn
from app.config import openai_key,settings
from app.indexer import EMBED_MODEL  # reuse the same model for symmetry

load_dotenv()
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class QueryCase:
    """One entry in the golden dataset."""

    query: str
    # URL substring(s) considered correct hits. We use substring matching
    # so we can write `/prompt-caching` instead of the full canonical URL.
    expected_url_substrings: tuple[str, ...]
    # Optional natural-language rationale for the human reviewing failures.
    note: str = ""


@dataclass
class QueryResult:
    query: str
    expected_url_substrings: tuple[str, ...]
    hit_rank: int | None  # 1-based rank where the first matching chunk appeared, or None
    top_dist: float | None
    top_url: str | None
    top_heading_path: list[str]
    top_k_urls: list[str]


def _make_embedder() -> OpenAI:
    return OpenAI(
        api_key=openai_key(),base_url=settings().openai_url,
        timeout=settings().provider_timeout_s,max_retries=0,
    )


def _embed(client: OpenAI, query: str) -> np.ndarray:
    resp = client.embeddings.create(
        model=EMBED_MODEL, input=[query], encoding_format="float"
    )
    return np.asarray(resp.data[0].embedding, dtype=np.float32)


def _retrieve(conn, q_emb: np.ndarray, k: int) -> list[tuple[str, list[str], float]]:
    """Return list of (source_url, heading_path, distance) for the top-K chunks."""
    rows = conn.execute(
        """
        SELECT source_url, heading_path, embedding <=> %s AS dist
        FROM chunks
        ORDER BY dist ASC
        LIMIT %s;
        """,
        (q_emb, k),
    ).fetchall()
    return rows


def _matches_expected(url: str, expected: tuple[str, ...]) -> bool:
    return any(sub in url for sub in expected)


def evaluate(cases: list[QueryCase], k: int = 10) -> dict:
    """Run the eval. Returns a dict suitable for JSON output."""
    if not cases or type(k) is not int or k < 1:
        raise ValueError("evaluation requires at least one case and a positive integer k")
    embedder = _make_embedder()
    per_query: list[QueryResult] = []
    hits_at = {n: 0 for n in sorted({1, 3, 5, 10, k}) if n <= k}
    rr_sum = 0.0  # for MRR
    top1_dists = []

    with get_conn() as conn:
        for case in cases:
            q_emb = _embed(embedder, case.query)
            results = _retrieve(conn, q_emb, k)

            top_url, top_path, top_dist = results[0] if results else (None, [], None)
            if top_dist is not None:
                top1_dists.append(float(top_dist))

            hit_rank: int | None = None
            for rank, (url, _path, _dist) in enumerate(results, start=1):
                if _matches_expected(url, case.expected_url_substrings):
                    hit_rank = rank
                    break

            if hit_rank is not None:
                rr_sum += 1.0 / hit_rank
                for n in hits_at:
                    if hit_rank <= n:
                        hits_at[n] += 1

            per_query.append(
                QueryResult(
                    query=case.query,
                    expected_url_substrings=case.expected_url_substrings,
                    hit_rank=hit_rank,
                    top_dist=float(top_dist) if top_dist is not None else None,
                    top_url=top_url,
                    top_heading_path=list(top_path) if top_path else [],
                    top_k_urls=[url for url, _, _ in results],
                )
            )

    n = len(cases)
    hit_rates = {f"@{n_}": round(c / n, 3) for n_, c in hits_at.items()}
    summary = {
        "n_queries": n,
        "k": k,
        "embed_model": EMBED_MODEL,
        "hit_rate_at": hit_rates,
        "recall_at": hit_rates,
        "metric_definitions": {
            "hit_rate_at": "fraction of queries with any expected page in top-K; not full document recall",
            "recall_at": "deprecated compatibility alias for hit_rate_at",
        },
        "mrr": round(rr_sum / n, 3),
        "mean_top1_distance": round(sum(top1_dists) / len(top1_dists), 4) if top1_dists else None,
    }
    return {"summary": summary, "results": [asdict(r) for r in per_query]}


def print_report(eval_out: dict) -> None:
    s = eval_out["summary"]
    print("=" * 64)
    print(f"Retrieval eval ({s['n_queries']} queries, K={s['k']}, model={s['embed_model']})")
    print("=" * 64)
    for k, v in s.get("hit_rate_at", s.get("recall_at", {})).items():
        print(f"  hit-rate{k}      {v:.3f}")
    print(f"  MRR             {s['mrr']:.3f}")
    distance = s["mean_top1_distance"]
    print(f"  mean top1 dist  {distance:.4f}" if distance is not None else "  mean top1 dist  n/a")
    print()
    print("Failures and weak retrievals:")
    any_failure = False
    for r in eval_out["results"]:
        # Show queries where the expected page wasn't in top-3.
        rank = r["hit_rank"]
        if rank is None or rank > 3:
            any_failure = True
            tag = "MISS" if rank is None else f"rank={rank}"
            print(f"  [{tag:8s}]  {r['query']}")
            print(f"    expected: {' | '.join(r['expected_url_substrings'])}")
            print(f"    top-1:    {r['top_url']}")
    if not any_failure:
        print("  (none — all queries hit within top-3)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the retrieval eval suite.")
    parser.add_argument("--k", type=int, default=10, help="top-K retrieval depth")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Write per-query results to this JSON file.",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    # Imported here to avoid pulling the dataset module unless --output isn't set.
    from app.eval_dataset import GOLDEN_QUERIES

    eval_out = evaluate(GOLDEN_QUERIES, k=args.k)
    print_report(eval_out)

    if args.output:
        args.output.write_text(json.dumps(eval_out, indent=2))
        print(f"\nWrote per-query results to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
