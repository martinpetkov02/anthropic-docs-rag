"""Step 2b: Test portable verifiers on the exact 12 frozen controls from step3b_verifier_calibration.py."""
from __future__ import annotations

import importlib.util
import json
import os
import time
from pathlib import Path
from time import monotonic

from dotenv import load_dotenv

load_dotenv(".env")

from app.config import settings
from app.portable_agent import verify_portable
from app.runtime import OutageGuard, RunControl, SpendLedger, run_scope

OUT_DIR = Path("eval_runs/2026-12-15-portable-llm")
REPORT = OUT_DIR / "step2b-verifier-shootout.json"

spec = importlib.util.spec_from_file_location(
    "cal", Path("eval_runs/2026-12-11-attributed-generation/step3b_verifier_calibration.py")
)
cal = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cal)

CANDIDATES = [
    {"label": "cloudflare/gemma-4-26b-a4b-it", "provider": "cloudflare", "model": "@cf/google/gemma-4-26b-a4b-it", "sleep_s": 0.4},
    {"label": "cloudflare/gpt-oss-120b", "provider": "cloudflare", "model": "@cf/openai/gpt-oss-120b", "sleep_s": 0.4},
    {"label": "gemini/gemini-3.5-flash-lite", "provider": "gemini", "model": "gemini-3.5-flash-lite", "sleep_s": 4.2},
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    saved = json.loads(REPORT.read_text()) if REPORT.exists() else {}

    for cand in CANDIDATES:
        lbl = cand["label"]
        if lbl in saved and saved[lbl].get("all_valid") is not None:
            print(f"Skipping cached {lbl}", flush=True)
            continue

        os.environ["RAG_ANSWER_POLICY"] = "portable"
        os.environ["RAG_PORTABLE_PROVIDER"] = cand["provider"]
        settings.cache_clear()

        ledger = SpendLedger(10.0)
        control = RunControl(monotonic() + 600, ledger, outage=OutageGuard(threshold=4))
        records = []
        t0 = monotonic()
        print(f"\n=== Calibrating {lbl} on 12 frozen traps ===", flush=True)

        with run_scope(control=control):
            for c in cal.CONTROLS:
                res = verify_portable(
                    c["question"],
                    c["plan"],
                    c["proposals"],
                    c["chunks"],
                    verifier_model=cand["model"],
                )
                valid = res["status"] == "validated"
                ans = res["audit"].answers[0] if valid else None
                actual = ans.accepted if ans else None
                passed = valid and (actual == c["expected"])
                rec = {
                    "id": c["id"],
                    "expected": c["expected"],
                    "valid": valid,
                    "actual": actual,
                    "passed": passed,
                    "reason": ans.reason if ans else res.get("reason"),
                }
                records.append(rec)
                print(
                    f"  {c['id']:32s} exp={str(c['expected']):5s} act={str(actual):5s} PASS={passed} | {rec['reason']}",
                    flush=True,
                )
                if cand["sleep_s"]:
                    time.sleep(cand["sleep_s"])

        pos_pass = sum(1 for r in records if r["expected"] and r["passed"])
        neg_false_accepts = sum(1 for r in records if not r["expected"] and r["actual"] is True)
        all_valid = all(r["valid"] for r in records)
        neurons = sum(float(e.get("neurons") or 0.0) for e in ledger.events)

        saved[lbl] = {
            "provider": cand["provider"],
            "model": cand["model"],
            "gate_passed": all_valid and pos_pass == 6 and neg_false_accepts == 0,
            "all_valid": all_valid,
            "positives_accepted": f"{pos_pass}/6",
            "negative_false_accepts": f"{neg_false_accepts}/6",
            "total_score": f"{sum(1 for r in records if r['passed'])}/12",
            "elapsed_s": round(monotonic() - t0, 2),
            "neurons_used": round(neurons, 2) if neurons else None,
            "records": records,
        }
        REPORT.write_text(json.dumps(saved, indent=2) + "\n")
        print(
            f"Summary {lbl}: score={saved[lbl]['total_score']} pos={pos_pass}/6 false_accepts={neg_false_accepts}/6 neurons={saved[lbl]['neurons_used']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
