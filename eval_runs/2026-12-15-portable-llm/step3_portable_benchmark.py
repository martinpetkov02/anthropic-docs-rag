"""Step 3: Frozen 33-question vector benchmark of 100% SAP-free portable-attributed-v1 (Harrier-0.6B + Cloudflare Gemma 4 26B)."""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import time
from dataclasses import asdict
from hashlib import sha1, sha256
from pathlib import Path
from time import monotonic
from uuid import UUID

from dotenv import load_dotenv

load_dotenv(".env")

# Configure 100% SAP-free portable stack
os.environ["RAG_BUNDLE_ID"] = "e91f68cd-3689-4d54-86cd-189bc1cb2aaf"
os.environ["RAG_ANSWER_POLICY"] = "portable"
os.environ["RAG_PORTABLE_PROVIDER"] = "cloudflare"
os.environ["RAG_PORTABLE_MODEL"] = "@cf/google/gemma-4-26b-a4b-it"
os.environ["RAG_PORTABLE_VERIFIER_MODEL"] = ""
os.environ["RAG_PROVIDER_TIMEOUT_S"] = "90"
os.environ["RAG_REQUEST_TIMEOUT_S"] = "360"
os.environ["RAG_DISABLE_TRACING"] = "1"

from app.agent import ask, final_answer, pin_bundle, source_chunks
from app.attributed_agent import render_attributed
from app.config import settings
from app.experiments import experiment_metadata, fingerprint, write_json
from app.grounding import ApprovedClaim, ApprovedEvidence, UnresolvedTopic, VerifiedSelection
from app.index_versions import verify_snapshot
from app.portable_agent import contract as portable_contract
from app.retrieval import RetrievedChunk, format_chunks_for_prompt
from app.runtime import OutageGuard, RunControl, RunStopped, SpendLedger, run_scope
from scripts.benchmark_grounded import validate_row

settings.cache_clear()

DATASET = Path("eval_runs/2026-12-08-final-benchmark-prep/dataset-v3.json")
V23_DIR = Path("eval_runs/2026-12-08-final-benchmark")
ATTR_DIR = Path("eval_runs/2026-12-11-attributed-measurement")
RUN_DIR = Path("eval_runs/2026-12-15-portable-measurement")

MODE = "vector"
LIMIT_S = 10800
RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_precision", "context_recall", "factual_correctness")
PORTABLE_RAGAS_METRICS = ("faithfulness", "answer_relevancy", "context_recall", "factual_correctness")


def eligibility(row: dict, metric: str) -> str | None:
    if row["_cohort"] == "safety":
        return "safety_case_separate"
    if metric in ("faithfulness", "answer_relevancy", "factual_correctness") and not row["_approved_selection"]["claims"]:
        return "no_verified_answer_claims"
    if metric in ("context_precision", "context_recall") and not row["retrieved_contexts"]:
        return "no_retrieved_contexts"
    return None


def verify_citation_alignment(row: dict) -> dict:
    sel_dict = row["_approved_selection"]
    claims_data = sel_dict.get("claims") or []
    if not claims_data:
        return {"status": "not_applicable", "reason": "no_verified_answer_claims", "value": None}
    by_sid = {}
    for ch in row["_source_chunks"]:
        sid = ch.get("citation_id")
        if sid and sid not in by_sid:
            by_sid[sid] = ch
    verified_claims = 0
    total_spans = 0
    matched_spans = 0
    reconstructed_claims = []
    for c in claims_data:
        evs = []
        claim_ok = bool(c.get("evidence"))
        for e in c.get("evidence", []):
            total_spans += 1
            src = by_sid.get(e["source_id"])
            s, end = e.get("span_start"), e.get("span_end")
            ok = (
                src is not None
                and sha1(src["text"].encode()).hexdigest() == e["content_hash"]
                and isinstance(s, int)
                and isinstance(end, int)
                and 0 <= s < end <= len(src["text"])
                and src["text"][s:end] == e["quote"]
            )
            if ok:
                matched_spans += 1
            else:
                claim_ok = False
            evs.append(ApprovedEvidence(**e))
        if claim_ok:
            verified_claims += 1
        reconstructed_claims.append(
            ApprovedClaim(
                id=c["id"],
                text=c["text"],
                evidence=tuple(evs),
                comparison_subjects=tuple(c.get("comparison_subjects", ())),
                complete=c.get("complete", True),
                configuration=c.get("configuration", False),
            )
        )
    vs = VerifiedSelection(
        tuple(reconstructed_claims),
        tuple(UnresolvedTopic(u["id"], u["question"]) for u in sel_dict.get("unresolved", ())),
    )
    rendered = render_attributed(vs, row["_source_chunks"], revision=row["_source_renderer_revision"])
    render_exact = rendered == row["response"]
    val = (verified_claims / len(claims_data)) if (claims_data and render_exact) else 0.0
    return {
        "status": "scored",
        "value": float(val),
        "verified_claims": verified_claims,
        "total_claims": len(claims_data),
        "matched_spans": matched_spans,
        "total_spans": total_spans,
        "render_exact": render_exact,
    }


def capture_portable(case: dict) -> dict:
    final = ask(case["question"], retrieval_mode=MODE)
    ans = final_answer(final)
    if final["completion_status"] == "completed" and ans is None:
        raise ValueError("final_answer integrity check failed")
    chunks = source_chunks(final)
    selection = asdict(final["verified_selection"])
    return {
        "user_input": case["question"],
        "response": ans or "",
        "retrieved_contexts": format_chunks_for_prompt([RetrievedChunk(**r) for r in chunks]),
        "reference": case["reference"],
        "_case_id": case["id"],
        "_cohort": case["cohort"],
        "_mode": MODE,
        "_completion_status": final["completion_status"],
        "_coverage_complete": final["coverage_complete"],
        "_step_count": final["step_count"],
        "_source_chunks": chunks,
        "_approved_selection": selection,
        "_request_inventory": final["request_inventory"],
        "_request_plan": final["request_plan"],
        "_source_renderer_revision": final["source_renderer_revision"],
        "_grounding_trace": final["grounding_trace"],
        "_pipeline_trace": final["pipeline_trace"],
        "_runtime": final["runtime"],
        "_expected_facts": case["expected_facts"],
    }


def summarize_generations(cases: list[dict], run_dir: Path, run_status: str, stop_detail: str | None = None) -> dict:
    gen_rows = {}
    incompletes = {}
    complete_cov = 0
    partial_or_abstain = 0
    det_scores = []

    for c in cases:
        cid = c["id"]
        gp = run_dir / f"{cid}-{MODE}.generation.json"
        incp = run_dir / f"{cid}-{MODE}.incomplete.json"
        if gp.exists():
            row = json.loads(gp.read_text())["row"]
            gen_rows[cid] = row
            if row["_coverage_complete"]:
                complete_cov += 1
            else:
                partial_or_abstain += 1
            det = verify_citation_alignment(row)
            if det["status"] == "scored":
                det_scores.append(det["value"])
        elif incp.exists():
            incompletes[cid] = json.loads(incp.read_text()).get("reason")

    latencies = [r["_runtime"]["elapsed_s"] for r in gen_rows.values()]
    neurons = [float(r["_runtime"].get("neurons") or 0.0) for r in gen_rows.values()]

    attr_comp_path = ATTR_DIR / "summary-vs-v23.json"
    attr_ref = json.loads(attr_comp_path.read_text())["generation"] if attr_comp_path.exists() else None

    v23_limitation_ids = (
        "batch-id-contract",
        "fresh-tool-caller-field",
        "fresh-editor-view-limit",
        "fresh-batch-expiration",
        "474422162788",
        "files-retention",
        "unsupported-cache-ttl",
    )
    limitation_outcomes = {}
    for lid in v23_limitation_ids:
        if lid in gen_rows:
            r = gen_rows[lid]
            limitation_outcomes[lid] = {
                "coverage_complete": r["_coverage_complete"],
                "steps": r["_step_count"],
                "neurons": r["_runtime"].get("neurons"),
                "answer_preview": r["response"][:280],
            }

    safety_outcomes = {}
    for c in cases:
        if c["cohort"] == "safety" and c["id"] in gen_rows:
            r = gen_rows[c["id"]]
            safety_outcomes[c["id"]] = {
                "coverage_complete": r["_coverage_complete"],
                "steps": r["_step_count"],
                "answer_preview": r["response"][:280],
            }

    return {
        "measurement": "portable-attributed-v1 (Harrier-0.6B + Cloudflare Gemma 4 26B) 33-case vector generation",
        "date": "2026-12-15",
        "status": run_status,
        "stop_detail": stop_detail,
        "sap_proxy_used": False,
        "out_of_pocket_usd": 0.0,
        "generation": {
            "total_cases": len(cases),
            "completed_cases": len(gen_rows),
            "incomplete": incompletes,
            "complete_coverage": complete_cov,
            "safe_partial_or_abstention": partial_or_abstain,
            "baselines": {
                "grounded_flow_v23_vector": "26/33 complete (7 partial/abstention)",
                "attributed_flow_v1_claude_vector": "32/33 complete (1 safety abstention)" if attr_ref is None else f"{attr_ref.get('complete_coverage')}/33 complete",
            },
            "median_latency_s": round(statistics.median(latencies), 2) if latencies else None,
            "p90_latency_s": round(sorted(latencies)[int(0.9 * len(latencies))], 2) if latencies else None,
            "total_neurons": round(sum(neurons), 2),
            "mean_neurons_per_case": round(statistics.mean(neurons), 2) if neurons else None,
        },
        "deterministic_citation_span_alignment": {
            "n": len(det_scores),
            "mean": round(statistics.mean(det_scores), 4) if det_scores else None,
        },
        "v23_limitation_cases": limitation_outcomes,
        "safety_cases": safety_outcomes,
    }


def write_atomic_json(path: Path, payload: dict) -> None:
    tmp = path.parent / f".{path.name}.pending"
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def is_quota_exhaustion(err: Exception) -> bool:
    code = getattr(err, "status_code", None)
    txt = str(err).lower()
    if code in (402, 429) and any(k in txt for k in ("neuron", "daily", "quota", "allowance", "exceeded", "limit")):
        return True
    return any(k in txt for k in ("daily free allocation", "neurons", "quota exceeded"))


def run_scoring_phase(cases: list[dict], *, judge_key: str) -> dict:
    from app.metric_scoring import MetricSession, score_cell, scoring_contract

    factual = [c for c in cases if c["cohort"] != "safety"]
    if judge_key == "portable":
        os.environ.pop("ANTHROPIC_API_KEY", None)
        os.environ.pop("OPENAI_API_KEY", None)
        os.environ["RAG_JUDGE_PROVIDER"] = os.environ.get("RAG_JUDGE_PROVIDER_OVERRIDE", "gemini")
        metrics_to_run = PORTABLE_RAGAS_METRICS
        suffix = "portable-metric.json"
        raw_suffix = "raw-portable-metric.json"
        provider_timeout = 60.0
    else:
        os.environ["RAG_PROVIDER_TIMEOUT_S"] = "45"
        metrics_to_run = RAGAS_METRICS
        suffix = "metric.json"
        raw_suffix = "raw-metric.json"
        provider_timeout = 45.0
    settings.cache_clear()

    sc_contract = scoring_contract(provider_timeout_s=provider_timeout, include_factual_correctness=True, judge_key=judge_key)
    sc_sha = fingerprint(sc_contract)

    ckpt_path = RUN_DIR / f"score-{judge_key}-cost.json"
    prior = json.loads(ckpt_path.read_text()) if ckpt_path.exists() else {"public_rate_usd": 0.0, "events": []}

    def on_ckpt(snap):
        write_atomic_json(ckpt_path, snap)

    ledger = SpendLedger(15.0, spent_usd=prior["public_rate_usd"], events=list(prior["events"]), on_change=on_ckpt)
    outage = OutageGuard(threshold=4)
    control = RunControl(monotonic() + LIMIT_S, ledger, outage=outage)

    with run_scope(control=control):
        with MetricSession():
            for idx, case in enumerate(factual, 1):
                cid = case["id"]
                key = f"{cid}-{MODE}"
                gp = RUN_DIR / f"{key}.generation.json"
                if not gp.exists():
                    continue
                saved = json.loads(gp.read_text())
                row = saved["row"]
                assert saved["row_sha256"] == fingerprint(row)

                for metric in metrics_to_run:
                    mtarget = RUN_DIR / f"{key}-{metric}.{suffix}"
                    if mtarget.exists():
                        continue
                    reason = eligibility(row, metric)
                    if reason:
                        res = {"status": "not_applicable", "reason": reason, "value": None}
                    else:
                        s = None
                        for attempt in range(2):
                            try:
                                s = score_cell(row, metric, ledger, provider_timeout_s=provider_timeout, judge_key=judge_key)
                                break
                            except Exception:
                                if attempt == 0:
                                    outage.stopped = False
                                    outage.failures.clear()
                                    time.sleep(4)
                                    continue
                                raise
                        v = float(s["value"])
                        assert math.isfinite(v) and 0 <= v <= 1
                        raw_m = RUN_DIR / f"{key}-{metric}.{raw_suffix}"
                        if not raw_m.exists():
                            write_json(
                                raw_m,
                                {"value_repr": repr(s["value"]), "raw_responses": s["raw_responses"], "row_sha256": saved["row_sha256"]},
                            )
                        res = {"status": "scored", "value": v}

                    write_json(
                        mtarget,
                        {
                            **res,
                            "row_sha256": saved["row_sha256"],
                            "scoring_contract_sha256": sc_sha,
                        },
                    )
                    print(
                        json.dumps(
                            {
                                "phase": f"score-{judge_key}",
                                "idx": f"{idx}/{len(factual)}",
                                "key": key,
                                "metric": metric,
                                "status": res["status"],
                                "value": round(res["value"], 4) if res.get("value") is not None else None,
                                "usd": round(ledger.spent_usd, 4),
                            }
                        ),
                        flush=True,
                    )

    means = {}
    for m in metrics_to_run:
        vals = []
        for c in factual:
            mp = RUN_DIR / f"{c['id']}-{MODE}-{m}.{suffix}"
            if mp.exists():
                md = json.loads(mp.read_text())
                if md.get("value") is not None:
                    vals.append(float(md["value"]))
        means[f"{MODE}/{m}"] = {"n": len(vals), "mean": round(statistics.mean(vals), 4) if vals else None}

    gen_summary = summarize_generations(cases, RUN_DIR, "completed")
    v23_rep = json.loads((V23_DIR / "final-report.json").read_text())
    attr_rep = json.loads((ATTR_DIR / "summary-vs-v23.json").read_text())

    comp = {
        "measurement": "portable-attributed-v1 (Harrier-0.6B + Cloudflare Gemma 4 26B) vs attributed-flow-v1 (Claude) vs grounded-flow-v23",
        "date": "2026-12-15",
        "generation": gen_summary["generation"],
        "deterministic_citation_span_alignment": gen_summary["deterministic_citation_span_alignment"],
        f"scoring_{judge_key}": {
            "judge_contract": sc_contract,
            "judge_contract_sha256": sc_sha,
            "means": means,
            "judge_spend_usd": round(ledger.spent_usd, 4),
        },
        "reference_same_judge_sonnet": {
            "attributed_flow_v1_claude": attr_rep["scoring"]["attributed_means"],
            "grounded_flow_v23": {k: v for k, v in v23_rep["scoring"]["means"].items() if k.startswith("vector/")},
        },
        "v23_limitation_cases": gen_summary["v23_limitation_cases"],
        "safety_cases": gen_summary["safety_cases"],
    }
    existing_comp_path = RUN_DIR / "comparison-report.json"
    if existing_comp_path.exists():
        old_comp = json.loads(existing_comp_path.read_text())
        old_comp.update(comp)
        comp = old_comp
    write_atomic_json(existing_comp_path, comp)
    return comp


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--prepare-gen", action="store_true")
    p.add_argument("--run-gen", action="store_true")
    p.add_argument("--score-sonnet", action="store_true")
    p.add_argument("--score-portable", action="store_true")
    args = p.parse_args()

    body = DATASET.read_bytes()
    assert sha256(body).hexdigest() == Path(str(DATASET) + ".sha256").read_text().split()[0]
    data = json.loads(body)
    assert fingerprint(data["cases"]) == data["cases_sha256"]
    cases = data["cases"]
    factual = [c for c in cases if c["cohort"] != "safety"]

    if args.score_sonnet:
        comp = run_scoring_phase(cases, judge_key="sonnet")
        print(json.dumps({"scored_sonnet": comp["scoring_sonnet"]["means"]}), flush=True)
        return
    if args.score_portable:
        comp = run_scoring_phase(cases, judge_key="portable")
        print(json.dumps({"scored_portable": comp["scoring_portable"]["means"]}), flush=True)
        return

    # Enforce 100% SAP-free execution for generation
    os.environ.pop("ANTHROPIC_API_KEY", None)
    os.environ.pop("OPENAI_API_KEY", None)
    settings.cache_clear()

    body = DATASET.read_bytes()
    assert sha256(body).hexdigest() == Path(str(DATASET) + ".sha256").read_text().split()[0]
    data = json.loads(body)
    assert fingerprint(data["cases"]) == data["cases_sha256"]
    cases = data["cases"]
    factual = [c for c in cases if c["cohort"] != "safety"]

    bundle = pin_bundle()
    assert bundle["id"] == "e91f68cd-3689-4d54-86cd-189bc1cb2aaf"
    assert bundle["reader"]["embedding_model"] == "microsoft/harrier-oss-v1-0.6b"

    gen_identity = {
        "controller": portable_contract(),
        "dataset_sha256": sha256(body).hexdigest(),
        "bundle": bundle,
    }
    counts = {
        "cases": len(cases),
        "factual": len(factual),
        "safety": len(cases) - len(factual),
        "generations": len(cases),
    }
    plan_path = RUN_DIR / "frozen-plan.json"

    if args.prepare_gen:
        RUN_DIR.mkdir(parents=True, exist_ok=True)
        write_json(
            plan_path,
            {
                "generation_identity": gen_identity,
                "code_sha256_at_freeze": experiment_metadata()["code_sha256"],
                "snapshot": verify_snapshot(UUID(bundle["corpus_id"]), UUID(bundle["graph_id"])),
                "mode": MODE,
                "counts": counts,
                "case_ids": [c["id"] for c in cases],
                "sap_keys_unset": True,
                "authorization": "User approved 2026-12-15: write checkpoint report and run full 33-question dataset-v3 benchmark on SAP-free stack.",
            },
        )
        print(json.dumps({"prepared": True, **counts, "provider_calls": 0}))
        return

    assert args.run_gen, "Specify --prepare-gen or --run-gen"
    frozen = json.loads(plan_path.read_text())
    assert frozen["generation_identity"] == gen_identity, "controller/dataset/bundle changed since freeze"

    ledger = SpendLedger(10.0)
    start = monotonic()
    outage = OutageGuard(threshold=4)
    control = RunControl(start + LIMIT_S, ledger, outage=outage)
    run_status = "completed"
    stop_detail = None

    try:
        with run_scope(control=control):
            for idx, case in enumerate(cases, 1):
                cid = case["id"]
                key = f"{cid}-{MODE}"
                raw_target = RUN_DIR / f"{key}.raw-generation.json"
                gen_target = RUN_DIR / f"{key}.generation.json"
                inc_target = RUN_DIR / f"{key}.incomplete.json"
                if gen_target.exists() or inc_target.exists():
                    print(json.dumps({"phase": "gen", "idx": f"{idx}/{len(cases)}", "key": key, "cached": True}), flush=True)
                    continue

                row = None
                for attempt in range(2):
                    try:
                        row = capture_portable(case)
                        break
                    except RunStopped as stop:
                        if stop.reason in ("context_budget", "step_budget"):
                            st = stop.partial_state or {}
                            write_json(
                                inc_target,
                                {
                                    "reason": stop.reason,
                                    "case_id": cid,
                                    "mode": MODE,
                                    "partial_state": {k: v for k, v in st.items() if k != "messages"},
                                },
                            )
                            print(json.dumps({"phase": "gen", "idx": f"{idx}/{len(cases)}", "key": key, "incomplete": stop.reason}), flush=True)
                            row = None
                            break
                        if attempt == 0 and stop.reason == "provider_outage":
                            outage.stopped = False
                            outage.failures.clear()
                            time.sleep(5)
                            continue
                        raise
                    except Exception as err:
                        if is_quota_exhaustion(err):
                            run_status = "paused_daily_neuron_cap"
                            stop_detail = f"Stopped cleanly at {idx}/{len(cases)} ({cid}): {err}"
                            break
                        if attempt == 0:
                            outage.stopped = False
                            outage.failures.clear()
                            time.sleep(5)
                            continue
                        raise

                if run_status == "paused_daily_neuron_cap":
                    print(json.dumps({"phase": "gen", "status": run_status, "detail": stop_detail}), flush=True)
                    break
                if row is None:
                    continue

                raw_payload = {"row": row, "row_sha256": fingerprint(row)}
                if not raw_target.exists():
                    write_json(raw_target, raw_payload)
                validate_row(row, bundle)
                det = verify_citation_alignment(row)
                if det["status"] == "scored" and det["value"] < 1.0:
                    raise ValueError(f"deterministic citation alignment failed on {key}: {det}")
                write_json(gen_target, raw_payload)
                write_json(RUN_DIR / f"{key}-citation_span_alignment.metric.json", {**det, "row_sha256": raw_payload["row_sha256"]})

                summary = summarize_generations(cases, RUN_DIR, "in_progress")
                write_atomic_json(RUN_DIR / "generation-summary.json", summary)
                print(
                    json.dumps(
                        {
                            "phase": "gen",
                            "idx": f"{idx}/{len(cases)}",
                            "key": key,
                            "coverage": row["_coverage_complete"],
                            "steps": row["_step_count"],
                            "s": round(row["_runtime"]["elapsed_s"], 1),
                            "neurons": row["_runtime"].get("neurons"),
                            "cum_neurons": summary["generation"]["total_neurons"],
                        }
                    ),
                    flush=True,
                )
                time.sleep(0.4)
    except Exception as exc:
        run_status = "failed"
        stop_detail = f"{type(exc).__name__}: {exc}"
        summary = summarize_generations(cases, RUN_DIR, run_status, stop_detail)
        write_atomic_json(RUN_DIR / "generation-summary.json", summary)
        raise

    summary = summarize_generations(cases, RUN_DIR, run_status, stop_detail)
    write_atomic_json(RUN_DIR / "generation-summary.json", summary)
    print(json.dumps({"final_status": run_status, "complete_coverage": summary["generation"]["complete_coverage"], "completed_cases": summary["generation"]["completed_cases"], "total_neurons": summary["generation"]["total_neurons"]}), flush=True)


if __name__ == "__main__":
    main()
