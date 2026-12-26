"""End-to-end RAG eval using ragas.

For each E2ECase in the dataset:
  1. Invoke the agent (app.agent.ask) to get an answer + the chunks it
     retrieved via search_docs along the way.
  2. Build a ragas-shaped row: (question, answer, contexts, ground_truth).
  3. After all rows are collected, hand to ragas.evaluate() with our
     chosen metrics + judge model.
  4. Print per-query and aggregate scores, save JSON.

Why a separate runner module from the agent and the dataset: the agent
doesn't know anything about evaluation, and the dataset doesn't know
anything about how the agent works. This is the seam.

Metrics:
  - faithfulness          → are answer claims grounded in retrieved chunks?
  - answer_relevancy      → does the answer address the question?
  - context_precision     → were retrieved chunks ranked well by relevance?
  - context_recall        → did retrieval find everything in the ground truth?

Judge: Sonnet 4.6 by default (cheaper for iteration). Opus 4.7 available
via --judge opus for a single "publish" run.
"""
from __future__ import annotations

import argparse
import logging
import os
from hashlib import sha256
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import Dataset
from dotenv import load_dotenv
from langchain_core.messages import AIMessage, ToolMessage
from ragas import evaluate
from app.metric_scoring import _make_judge_llm, _make_judge_embedder, JUDGE_MODELS, configured_metric

from app.agent import ask, final_answer,source_chunks
from app.eval_checks import check_output
from app.eval_dataset_critical import CRITICAL_CASES
from app.eval_dataset_graph import GRAPH_CASES
from app.eval_dataset_e2e import E2E_CASES, E2ECase
from app.experiments import (
    corpus_snapshot, experiment_metadata, fingerprint, graph_snapshot, load_capture,
    save_capture, scoring_inputs, write_json,
)
from app.config import settings
from app.retrieval import RetrievedChunk, format_chunks_for_prompt, warmup as warmup_retrieval

load_dotenv()
log = logging.getLogger(__name__)


# ---- Judge & embedder configuration ----------------------------------------

# Ragas needs an LLM (the judge) and an embedder (for answer_relevancy,
# which compares synthetic questions to the original question in embedding
# space). Both go through the LLM proxy.

# ---- Agent invocation: capture answer + retrieved contexts ----------------


def _extract_answer_and_contexts(final_state: dict) -> tuple[str, list[str]]:
    """Extract complete final text and exact evidence boundaries, keeping duplicates."""
    messages = final_state["messages"]
    from app.grounding import ANSWER_SLOT_VERSIONS
    if final_state.get('answer_quality_version') in ANSWER_SLOT_VERSIONS:
        return final_answer(final_state) or '',format_chunks_for_prompt([RetrievedChunk(**chunk) for chunk in source_chunks(final_state)])

    contexts: list[str] = []
    for msg in messages:
        if not isinstance(msg, ToolMessage) or msg.name != "search_docs" or msg.status != "success":
            continue
        if msg.artifact is not None:
            chunks = [RetrievedChunk(**chunk) for chunk in msg.artifact["chunks"]]
            contexts.extend(format_chunks_for_prompt(chunks))
        else:
            contexts.extend(_split_formatted_chunks(msg.content or ""))

    return final_answer(final_state) or "", contexts


def _extract_text(msg: AIMessage) -> str:
    """Pull the plain text content from an AIMessage (handles list-of-blocks)."""
    if isinstance(msg.content, str):
        return msg.content
    parts = []
    for block in msg.content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(block.get("text", ""))
    return "\n".join(parts)


def _split_formatted_chunks(formatted: str) -> list[str]:
    """Split a formatted tool result back into per-chunk strings.

    The format_for_prompt output looks like:
        [1] Title :: heading > path
            URL: ...
            <chunk text>

        [2] Title :: ...

    Splitting on a blank line followed by '[<n>] ' isn't reliable across
    chunks that themselves contain blank lines. Instead we split on
    lines that start with '[' followed by a digit, ']', and a space.
    """
    import re

    if not formatted or formatted.strip() == "(no results)":
        return []

    # Split markers: '[1] ', '[2] ', etc. at line start. We use a positive
    # lookahead so the split keeps the marker as the start of each piece.
    parts = re.split(r"(?m)^(?=\[\d+\]\s)", formatted)
    # Drop empty leading splits.
    return [p.strip() for p in parts if p.strip()]


# ---- Top-level evaluator ---------------------------------------------------


def collect_agent_outputs(cases: list[E2ECase], *, retrieval_mode: str = "vector") -> list[dict[str, Any]]:
    """Run the agent on every case, return ragas-shaped rows.

    Each row has keys ragas expects:
      - user_input       (the query)
      - response         (the agent's answer)
      - retrieved_contexts  (list of chunk strings)
      - reference        (the ground-truth reference answer)

    These names come from ragas 0.2+ SingleTurnSample schema.
    """
    if os.environ.get('RAG_EVAL_CAPTURE_RETRIEVAL')=='1' and settings().environment=='service':
        raise ValueError('query-vector capture is local-evaluation only')
    rows: list[dict[str, Any]] = []
    started = time.time()
    for i, case in enumerate(cases, start=1):
        t0 = time.time()
        error_type = None
        stop_reason = None
        failure_diagnostics = None
        failed_state = None
        error_status = None
        from app.runtime import CURRENT
        control = CURRENT.get()
        capture_control = control
        event_start=len(control.ledger.events) if control else 0
        stage_start=len(control.stages) if control else 0
        spent_start=control.ledger.spent_usd if control else 0
        try:
            if os.environ.get('RAG_EVAL_CAPTURE_RETRIEVAL')=='1' and control is None:
                from app.runtime import run_scope
                with run_scope() as capture_control:
                    final = ask(case.query, retrieval_mode=retrieval_mode)
            else:
                final = ask(case.query, retrieval_mode=retrieval_mode)
        except Exception as exc:
            error_type = type(exc).__name__
            error_status = getattr(exc,'status_code',None)
            log.error("agent case %d failed (%s)", i, error_type)
            from app.runtime import RunStopped
            if isinstance(exc,RunStopped):
                stop_reason = exc.reason
                failure_diagnostics = exc.diagnostics
                failed_state = exc.partial_state
            final = {**(failed_state or {'messages':[],'step_count':0}),
                     'completion_status':'incomplete' if stop_reason=='context_budget' else 'error'}
            if control and not final.get('runtime'):
                final['runtime']={'elapsed_s':time.time()-t0,'stages':list(control.stages[stage_start:]),
                    'public_rate_usd':control.ledger.spent_usd-spent_start,'usage':list(control.ledger.events[event_start:])}
        if error_type:
            answer, contexts = "", []
        else:
            answer, contexts = _extract_answer_and_contexts(final)
        rows.append(
            {
                "user_input": case.query,
                "response": answer,
                "retrieved_contexts": contexts,
                "reference": case.reference_answer,
                # Keep these around for our own reports; ragas ignores them.
                "_expected_facts": list(case.expected_facts),
                "_expected_url_substrings": list(case.expected_url_substrings),
                "_n_contexts": len(contexts),
                "_answer_chars": len(answer),
                "_elapsed_s": round(time.time() - t0, 2),
                "_completion_status": final["completion_status"],
                "_trace_id": final.get("trace_id"),
                "_step_count": final["step_count"],
                "_termination_reason": final.get("termination_reason"),
                "_search_count": final.get("search_count",0),
                "_searches": final.get('retrieval_queries') or [
                    {key:msg.artifact.get(key) for key in ("query","k","skipped","new_chunks")}
                    for msg in final["messages"] if isinstance(msg,ToolMessage) and msg.artifact is not None
                ],
                "_error_type": error_type,
                '_error_status_code':error_status,
                '_stop_reason':stop_reason,
                '_failure_diagnostics':failure_diagnostics,
                '_failed_state': ({**failed_state,'messages':[m.model_dump(mode='json') for m in failed_state['messages']]} if failed_state else None),
                '_raw_final_message': (final['messages'][-1].model_dump(mode='json') if final['messages'] and not error_type else None),
                '_runtime':final.get('runtime'),
                '_answer_outcome':final.get('answer_outcome'),
                '_answer_quality_version':final.get('answer_quality_version'),
                '_evidence_response':final.get('evidence_response'),
                '_quality_attempts':final.get('quality_attempts',[]),
                '_bundle_id':final.get('bundle',{}).get('id'),
                '_citation_changes':final.get('citation_changes',[]),
                '_requested_model':final.get('requested_model'),
                '_source_chunks':source_chunks(final),
                '_grounding_trace':final.get('grounding_trace',[]),
                '_request_inventory':final.get('request_inventory'),
                '_request_plan':final.get('request_plan'),
                '_source_renderer_revision':final.get('source_renderer_revision',1),
                '_coverage_complete':final.get('coverage_complete'),
                '_pipeline_trace':final.get('pipeline_trace',[]),
                '_pipeline_trace_truncated':final.get('pipeline_trace_truncated',False),
                "_retrieval_mode": retrieval_mode,
                "_case_id": case.case_id or fingerprint(case.query)[:12],
                "_category": case.category,
                "_retrieved_urls": list(dict.fromkeys(chunk['source_url'] for chunk in source_chunks(final))),
                "_tool_errors": [
                    {"name": msg.name, "message": msg.content}
                    for msg in final["messages"]
                    if isinstance(msg, ToolMessage) and msg.status == "error"
                ],
            }
        )
        rows[-1]["_checks"] = check_output(rows[-1], case)
        if os.environ.get('RAG_EVAL_CAPTURE_RETRIEVAL')=='1' and capture_control:
            queries={entry['query'] for entry in rows[-1]['_searches'] if entry.get('query')}
            rows[-1]['_query_embeddings']={sha256(key[-1].encode()).hexdigest():vector.tolist()
                for key,vector in capture_control.embeddings.items() if key[-1] in queries}
            rows[-1]['_query_embedding_capture_complete']=len(rows[-1]['_query_embeddings'])==len(queries)
        log.info(
            "[%d/%d] %s — %d contexts, %d-char answer, %.1fs",
            i, len(cases), case.query[:60], len(contexts), len(answer),
            time.time() - t0,
        )
    log.info("agent runs done in %.1fs total", time.time() - started)
    return rows


def run_ragas(rows: list[dict[str, Any]], judge_key: str) -> tuple[list[dict], Any]:
    """Pass the collected rows through ragas's evaluate().

    Strips internal columns before handing to ragas (they'd confuse it).
    """
    if not rows or any(row.get("_completion_status", "completed") != "completed" for row in rows):
        raise ValueError("judge scoring requires a nonempty set of completed agent outputs")
    ragas_rows = scoring_inputs(rows)
    ds = Dataset.from_list(ragas_rows)

    judge = _make_judge_llm(judge_key)
    embedder = _make_judge_embedder(judge_key)

    metrics = [configured_metric(name) for name in ('faithfulness','answer_relevancy','context_precision','context_recall')]
    log.info("running ragas evaluate() — judge=%s, metrics=%s",
             JUDGE_MODELS[judge_key], [m.name for m in metrics])

    result = evaluate(
        dataset=ds,
        metrics=metrics,
        llm=judge,
        embeddings=embedder,
        show_progress=True,
    )
    return result.to_pandas().to_dict(orient="records"), result


# ---- Report ----------------------------------------------------------------


def print_check_report(rows: list[dict]) -> None:
    checked = [row for row in rows if "_checks" in row]
    if not checked:
        return
    passed = sum(row["_checks"]["all_passed"] for row in checked)
    print(f"\nMechanical checks: {passed}/{len(checked)} cases passed (not a semantic quality verdict).")
    for row in checked:
        failed = [name for name, passed in row["_checks"]["checks"].items() if not passed]
        if failed:
            print(f"  {row['_case_id']}: {', '.join(failed)}")
        if row["_checks"]["semantic_review_required"]:
            print(f"  {row['_case_id']}: review refusal/factual correction and citation support manually.")


def print_report(rows: list[dict], ragas_records: list[dict], aggregates: dict) -> None:
    print("=" * 72)
    print(f"End-to-end RAG eval ({len(rows)} queries)")
    print("=" * 72)
    print("\nAggregate metrics:")
    for metric, value in aggregates.items():
        print(f"  {metric:24s} {value:.3f}")
    print("\nPer-query (faithfulness / relevancy / precision / recall):")
    for row, scores in zip(rows, ragas_records):
        f = scores.get("faithfulness", float("nan"))
        ar = scores.get("answer_relevancy", float("nan"))
        cp = scores.get("context_precision", float("nan"))
        cr = scores.get("context_recall", float("nan"))
        print(f"  [{f:.2f}/{ar:.2f}/{cp:.2f}/{cr:.2f}]  {row['user_input'][:60]}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the end-to-end RAG eval.")
    parser.add_argument(
        "--judge",
        choices=list(JUDGE_MODELS),
        default="sonnet",
        help="Judge model. sonnet is cheap (default for iteration), opus is high-fidelity.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Run only the first N cases (for fast iteration).",
    )
    parser.add_argument(
        "--output", "--out",
        type=Path,
        default=None,
        help="Write the full result (rows + metrics) to this JSON file.",
    )
    parser.add_argument("--outputs", type=Path, help="Save raw pre-judge outputs here (never overwritten).")
    parser.add_argument("--input", type=Path, help="Re-score a saved output capture without running retrieval/agent.")
    parser.add_argument("--capture-only", action="store_true", help="Generate and save outputs without judge calls.")
    parser.add_argument("--suite", choices=("standard", "critical", "graph", "all"), default=None,
                        help="Existing cases (default), critical, graph-comparison, or standard + critical.")
    parser.add_argument("--mode", choices=("vector", "graph", "hybrid"), default=None,
                        help="Retrieval path for generation; default vector.")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.input and (args.capture_only or args.outputs or args.limit is not None or args.suite or args.mode):
        parser.error("--input cannot be combined with generation options")
    if args.capture_only and args.output:
        parser.error("use --outputs, not --output, with --capture-only")

    capture_path = args.input or args.outputs
    if capture_path is None:
        if args.output:
            capture_path = args.output.with_name(args.output.stem + ".outputs.json")
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            capture_path = Path("eval_runs") / f"{stamp}.outputs.json"
    if args.output and args.output.resolve() == capture_path.resolve():
        parser.error("scored report and raw capture must use different paths")
    if args.output and args.output.exists():
        parser.error("scored report already exists; choose a new output path")
    if not args.input and capture_path.exists():
        parser.error("raw capture already exists; choose a new output path")

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("ragas").setLevel(logging.INFO if args.verbose else logging.WARNING)

    if args.input:
        capture = load_capture(args.input)
        rows = capture["rows"]
        print(f"Loaded {len(rows)} frozen outputs from {args.input}; no agent/retrieval calls.")
    else:
        suite = args.suite or "standard"
        cases = {"standard": E2E_CASES, "critical": CRITICAL_CASES,
                 "graph": GRAPH_CASES, "all": E2E_CASES + CRITICAL_CASES}[suite]
        if args.limit is not None:
            cases = cases[:args.limit]
        mode = args.mode or "vector"
        metadata = experiment_metadata(retrieval_mode=mode)
        metadata["suite"] = suite
        metadata["dataset_sha256"] = fingerprint([asdict(case) for case in cases])
        metadata["corpus_before"] = corpus_snapshot()
        if mode != "vector":
            metadata["graph_before"] = graph_snapshot()
        warmup_retrieval()
        print(f"Running agent on {len(cases)} cases...")
        rows = collect_agent_outputs(cases, retrieval_mode=mode)
        try:
            metadata["corpus_after"] = corpus_snapshot()
            metadata["corpus_changed"] = (
                metadata["corpus_before"]["sha256"] != metadata["corpus_after"]["sha256"]
            )
        except Exception as exc:
            metadata["corpus_after"] = None
            metadata["corpus_verification_error"] = type(exc).__name__
        if mode != "vector":
            try:
                metadata["graph_after"] = graph_snapshot()
                metadata["graph_changed"] = metadata["graph_before"]["sha256"] != metadata["graph_after"]["sha256"]
            except Exception as exc:
                metadata["graph_verification_error"] = type(exc).__name__
        capture = save_capture(capture_path, rows, metadata)
        print(f"Saved pre-judge outputs to {capture_path}")

    print_check_report(rows)
    if capture["metadata"].get("graph_changed") or capture["metadata"].get("graph_verification_error"):
        print("Graph changed or could not be verified; outputs retained, scoring skipped.")
        return 1
    if capture["metadata"].get("corpus_verification_error"):
        print("Could not verify the final corpus version; outputs retained, scoring skipped.")
        return 1
    if capture["metadata"].get("corpus_changed"):
        print("Corpus changed during collection; outputs retained, but this is not a fixed-corpus run.")
        return 1
    if any(row["_completion_status"] != "completed" for row in rows):
        print("Incomplete/failed agent outputs retained; judge scoring skipped.")
        return 1
    if args.capture_only:
        return 0

    print(f"\nScoring with judge={JUDGE_MODELS[args.judge]}...")
    ragas_records, ragas_result = run_ragas(rows, args.judge)
    if len(ragas_records) != len(rows):
        raise ValueError("judge result count does not match the captured output count")

    # Aggregate: mean across queries for each metric.
    metric_names = [m for m in ragas_records[0] if m not in ("user_input", "response", "retrieved_contexts", "reference")]
    aggregates = {}
    coverage = {}
    for m in metric_names:
        vals = [r[m] for r in ragas_records if isinstance(r.get(m), (int, float)) and not _is_nan(r[m])]
        aggregates[m] = sum(vals) / len(vals) if vals else float("nan")
        coverage[m] = {"valid": len(vals), "missing": len(rows) - len(vals)}

    print_report(rows, ragas_records, aggregates)
    missing_scores = sum(counts["missing"] for counts in coverage.values())
    if missing_scores:
        print("\nJudge scoring is incomplete; valid-score means are not a fully scored baseline.")
        for metric, counts in coverage.items():
            print(f"  {metric}: {counts['valid']}/{len(rows)} valid scores")

    if args.output:
        out = {
            "summary": {
                "n_queries": len(rows),
                "judge_model": JUDGE_MODELS[args.judge],
                "aggregates": {k: round(v, 4) for k, v in aggregates.items()},
                "inputs_sha256": capture["inputs_sha256"],
                "rows_sha256": capture["rows_sha256"],
                "capture_file": str(capture_path),
                "judge_config": {"max_tokens": 8192, "temperature": 0.0},
                "mechanical_checks": {
                    "n_checked": sum("_checks" in row for row in rows),
                    "n_passed": sum(row.get("_checks", {}).get("all_passed", False) for row in rows),
                    "semantic_verdict": "not established by mechanical checks",
                },
                "scored_at": datetime.now(timezone.utc).isoformat(),
                "metric_coverage": coverage,
                "scoring_complete": missing_scores == 0,
            },
            "experiment": capture["metadata"],
            "per_query": [
                {**row, **scores}
                for row, scores in zip(rows, ragas_records)
            ],
        }
        write_json(args.output, _null_nan(out))
        print(f"\nWrote full result to {args.output}")

    return 1 if missing_scores else 0


def _is_nan(x) -> bool:
    return isinstance(x, float) and x != x


def _null_nan(value):
    if isinstance(value, dict):
        return {key: _null_nan(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_null_nan(item) for item in value]
    return None if _is_nan(value) else value


if __name__ == "__main__":
    sys.exit(main())
