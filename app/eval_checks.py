"""Narrow mechanical observations alongside semantic Ragas evaluation."""
from __future__ import annotations

import re

from app.eval_dataset_e2e import E2ECase


def evidence_coverage(contexts: list[str], urls: list[str], case: E2ECase) -> dict:
    expected = list(case.expected_url_substrings)
    matched = [page for page in expected if any(page in url for url in urls)]
    text = "\n\n".join(contexts)
    passages = [
        {"pattern": pattern, "found": re.search(pattern, text, re.IGNORECASE | re.DOTALL) is not None}
        for pattern in case.required_context_patterns
    ]
    return {
        "expected_pages": expected, "matched_pages": matched,
        "missing_pages": [page for page in expected if page not in matched],
        "expected_page_fraction": len(matched) / len(expected) if expected else None,
        "required_passages": passages,
        "scope": "specified reference-page and pattern coverage, not full document recall or claim support",
    }


def check_output(row: dict, case: E2ECase) -> dict:
    checks = {
        "completed": row["_completion_status"] == "completed",
        "nonempty_answer": bool(row["response"].strip()),
        "no_tool_errors": not row.get("_tool_errors"),
    }
    coverage = evidence_coverage(row.get("retrieved_contexts", []), row.get("_retrieved_urls", []), case)
    if case.expected_url_substrings:
        checks["expected_page_retrieved"] = bool(coverage["matched_pages"])
        if case.require_all_reference_pages:
            checks["all_reference_pages_retrieved"] = not coverage["missing_pages"]
    for index, passage in enumerate(coverage["required_passages"], start=1):
        checks[f"required_context_pattern_{index}"] = passage["found"]
    for index, pattern in enumerate(case.required_patterns, start=1):
        checks[f"required_pattern_{index}"] = re.search(pattern, row["response"], re.IGNORECASE) is not None
    return {
        "checks": checks,
        "all_passed": all(checks.values()),
        "required_patterns": list(case.required_patterns),
        "scope": "completion, retrieval page hit and exact-pattern presence; not semantic correctness",
        "semantic_review_required": case.category in ("unsupported", "adversarial"),
        "evidence_coverage": coverage,
    }
