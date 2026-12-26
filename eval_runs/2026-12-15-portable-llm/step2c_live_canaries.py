"""Step 2c: Run the 4 diverse live end-to-end canaries on 100% SAP-free Harrier-0.6B + Portable LLM setups."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from time import monotonic

from dotenv import load_dotenv

load_dotenv(".env")

# Explicitly block SAP proxy keys to PROVE 100% SAP-free operation!
os.environ.pop("ANTHROPIC_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)
os.environ["RAG_BUNDLE_ID"] = "e91f68cd-3689-4d54-86cd-189bc1cb2aaf"
os.environ["RAG_ANSWER_POLICY"] = "portable"
os.environ["RAG_DISABLE_TRACING"] = "1"

from app.agent import ask, final_answer, pin_bundle, source_chunks
from app.config import settings
from app.runtime import OutageGuard, RunControl, SpendLedger, run_scope
from scripts.benchmark_grounded import validate_row

OUT_DIR = Path("eval_runs/2026-12-15-portable-llm")
REPORT = OUT_DIR / "step2c-live-canaries.json"
CANARY_IDS = ("32ac57750969", "1da99b80a615", "fresh-tool-caller-field", "unsupported-cache-ttl")

SETUPS = [
    {
        "label": "cloudflare_single_gemma4_26b",
        "provider": "cloudflare",
        "model": "@cf/google/gemma-4-26b-a4b-it",
        "verifier": "",
        "sleep_s": 0.5,
    },
    {
        "label": "gemini_single_flash_lite_3_5",
        "provider": "gemini",
        "model": "gemini-3.5-flash-lite",
        "verifier": "",
        "sleep_s": 3.5,
    },
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = json.loads(Path("eval_runs/2026-12-08-final-benchmark-prep/dataset-v3.json").read_text())
    cases = {c["id"]: c for c in ds["cases"]}
    saved = json.loads(REPORT.read_text()) if REPORT.exists() else {}

    for setup in SETUPS:
        slbl = setup["label"]
        os.environ["RAG_PORTABLE_PROVIDER"] = setup["provider"]
        os.environ["RAG_PORTABLE_MODEL"] = setup["model"]
        os.environ["RAG_PORTABLE_VERIFIER_MODEL"] = setup["verifier"]
        settings.cache_clear()

        bundle = pin_bundle()
        assert bundle["id"] == "e91f68cd-3689-4d54-86cd-189bc1cb2aaf"
        assert bundle["reader"]["embedding_model"] == "microsoft/harrier-oss-v1-0.6b"

        setup_res = saved.get(slbl, {"provider": setup["provider"], "model": setup["model"], "cases": {}})
        print(f"\n================ {slbl} (SAP-free Harrier-0.6B bundle) ================", flush=True)

        ledger = SpendLedger(10.0)
        control = RunControl(monotonic() + 1200, ledger, outage=OutageGuard(threshold=5))

        with run_scope(control=control):
            for cid in CANARY_IDS:
                if cid in setup_res["cases"]:
                    print(f"  [{cid}] cached", flush=True)
                    continue
                case = cases[cid]
                final = ask(case["question"], retrieval_mode="vector")
                ans = final_answer(final) or ""
                chunks = source_chunks(final)
                row = {
                    "user_input": case["question"],
                    "response": ans,
                    "retrieved_contexts": [ch["text"] for ch in chunks],
                    "reference": case["reference"],
                    "_case_id": cid,
                    "_cohort": case["cohort"],
                    "_mode": "vector",
                    "_completion_status": final["completion_status"],
                    "_coverage_complete": final["coverage_complete"],
                    "_step_count": final["step_count"],
                    "_source_chunks": chunks,
                    "_approved_selection": asdict(final["verified_selection"]),
                    "_pipeline_trace": final["pipeline_trace"],
                    "_runtime": final["runtime"],
                }
                validate_row(row, bundle)

                rec = {
                    "id": cid,
                    "question": case["question"],
                    "coverage_complete": final["coverage_complete"],
                    "steps": final["step_count"],
                    "elapsed_s": round(final["runtime"]["elapsed_s"], 2),
                    "neurons": final["runtime"].get("neurons"),
                    "answer": ans,
                    "trace_summary": [
                        {k: t.get(k) for k in ("stage", "status", "check_errors", "reason", "audit")}
                        for t in final["grounding_trace"]
                    ],
                }
                setup_res["cases"][cid] = rec
                saved[slbl] = setup_res
                REPORT.write_text(json.dumps(saved, indent=2, ensure_ascii=False) + "\n")
                print(
                    f"  [{cid}] complete={rec['coverage_complete']} steps={rec['steps']} time={rec['elapsed_s']}s neurons={rec['neurons']}",
                    flush=True,
                )
                print(f"    ANSWER: {ans[:320].replace(chr(10), ' | ')}\n", flush=True)
                if setup["sleep_s"]:
                    time.sleep(setup["sleep_s"])


if __name__ == "__main__":
    main()
