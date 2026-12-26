"""Step 1a: Local A/B evaluation of Qwen3-Embedding-0.6B vs Octen-Embedding-0.6B vs text-embedding-3-small (0 DB writes)."""
from __future__ import annotations

import json
import statistics
import time
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.db import get_conn
from app.eval_dataset import GOLDEN_QUERIES
from app.retrieval import _embed_query
from app.source_scope import SourceScope

OUT_DIR = Path("eval_runs/2026-12-14-open-embeddings")
REPORT = OUT_DIR / "step1a-embedding-ab.json"
CORPUS_ID = "0e3d8e0f-37a1-4041-a443-494566bdca7e"

CANDIDATES = [
    {
        "name": "Qwen/Qwen3-Embedding-0.6B",
        "revision": "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "doc_prompt_name": None,
        "query_modes": [("instruct_query", "query")],
    },
    {
        "name": "Octen/Octen-Embedding-0.6B",
        "revision": "b54faa2ba2ae9eb618f88526cec6dae3287eb5f8",
        "doc_prompt_name": "document",
        "query_modes": [("instruct_query", "query"), ("unprefixed", None)],
    },
]


def canonical_url(url: str) -> str:
    p = urlsplit(url)
    path = p.path.rstrip("/").replace("/docs/en/", "/en/docs/")
    return f"{path}"


def load_eval_slice():
    att_dir = Path("eval_runs/2026-12-11-attributed-measurement")
    ds = json.loads(Path("eval_runs/2026-12-08-final-benchmark-prep/dataset-v3.json").read_text())["cases"]

    benchmark_cases = []
    must_keys = set()
    for c in ds:
        cid = c["id"]
        row = json.loads((att_dir / f"{cid}-vector.generation.json").read_text())["row"]
        approved_keys = {
            ev["chunk_key"]
            for cl in (row.get("_approved_selection") or {}).get("claims", [])
            for ev in cl.get("evidence", [])
            if ev.get("chunk_key")
        }
        for ch in row.get("_source_chunks", []):
            if ch.get("chunk_key"):
                must_keys.add(ch["chunk_key"])
        must_keys.update(approved_keys)
        queries = (row.get("_request_plan") or {}).get("queries", [])
        benchmark_cases.append(
            {
                "id": cid,
                "question": c["question"],
                "queries": queries,
                "approved_keys": sorted(approved_keys),
            }
        )

    with get_conn() as conn:
        guide_rows = conn.execute(
            """SELECT chunk_key, source_url, text, embedding::real[]
               FROM rag_versions.chunks
               WHERE corpus_id=%s AND source_url NOT LIKE '%%/en/api/%%'
               ORDER BY chunk_key""",
            (CORPUS_ID,),
        ).fetchall()
        must_api_rows = conn.execute(
            """SELECT chunk_key, source_url, text, embedding::real[]
               FROM rag_versions.chunks
               WHERE corpus_id=%s AND source_url LIKE '%%/en/api/%%' AND chunk_key = ANY(%s)
               ORDER BY chunk_key""",
            (CORPUS_ID, sorted(must_keys)),
        ).fetchall()
        seen_keys = {r[0] for r in guide_rows} | {r[0] for r in must_api_rows}
        distractor_rows = conn.execute(
            """SELECT chunk_key, source_url, text, embedding::real[]
               FROM rag_versions.chunks
               WHERE corpus_id=%s AND source_url LIKE '%%/en/api/%%'
               ORDER BY md5(chunk_key)
               LIMIT 2500""",
            (CORPUS_ID,),
        ).fetchall()
        extra = [r for r in distractor_rows if r[0] not in seen_keys][:2000]

    all_rows = guide_rows + must_api_rows + extra
    chunk_keys = [r[0] for r in all_rows]
    urls = [r[1] for r in all_rows]
    texts = [r[2] for r in all_rows]
    openai_vecs = np.vstack([np.asarray(r[3], dtype=np.float32) for r in all_rows])
    openai_vecs /= np.linalg.norm(openai_vecs, axis=1, keepdims=True) + 1e-12
    return chunk_keys, urls, texts, openai_vecs, benchmark_cases


def evaluate_matrix(
    doc_vecs: np.ndarray,
    chunk_keys: list[str],
    urls: list[str],
    benchmark_cases: list[dict],
    embed_queries_fn,
) -> dict:
    # 1. Suite A: 19 canonical eval_dataset queries (guide-only filter, matching app/eval.py)
    guide_mask = np.array(["/en/api/" not in u for u in urls], dtype=bool)
    guide_indices = np.where(guide_mask)[0]
    guide_vecs = doc_vecs[guide_indices]
    guide_urls = [urls[i] for i in guide_indices]

    q19_texts = [q.query for q in GOLDEN_QUERIES]
    q19_vecs = embed_queries_fn(q19_texts)
    sims19 = q19_vecs @ guide_vecs.T

    hit5, hit10, hit30, rrs = 0, 0, 0, []
    for qi, eq in enumerate(GOLDEN_QUERIES):
        order = np.argsort(-sims19[qi])[:30]
        found_rank = None
        for rank_idx, doc_idx in enumerate(order, 1):
            u = guide_urls[doc_idx]
            if any(sub in u for sub in eq.expected_url_substrings):
                found_rank = rank_idx
                break
        if found_rank is not None:
            if found_rank <= 5:
                hit5 += 1
            if found_rank <= 10:
                hit10 += 1
            if found_rank <= 30:
                hit30 += 1
            rrs.append(1.0 / found_rank)
        else:
            rrs.append(0.0)

    # 2. Suite B1: Raw 33 dataset-v3 user questions (mixed scope across full slice)
    raw_q_texts = [c["question"] for c in benchmark_cases]
    raw_q_vecs = embed_queries_fn(raw_q_texts)
    sims_raw = raw_q_vecs @ doc_vecs.T
    raw_approved_total = 0
    raw_approved_hits30 = 0
    for qi, bc in enumerate(benchmark_cases):
        if not bc["approved_keys"]:
            continue
        top30_keys = {chunk_keys[i] for i in np.argsort(-sims_raw[qi])[:30]}
        raw_approved_total += len(bc["approved_keys"])
        raw_approved_hits30 += len(set(bc["approved_keys"]) & top30_keys)

    # 3. Suite B2: Scoped query_plan queries on all 33 dataset-v3 cases
    scoped_masks = {
        kind: np.array([SourceScope(kind=kind).includes(u) for u in urls], dtype=bool)
        for kind in ("mixed", "guide", "reference")
    }
    plan_q_texts = []
    plan_q_map = []
    for ci, bc in enumerate(benchmark_cases):
        for pq in bc["queries"]:
            plan_q_map.append((ci, pq["scope"]["kind"]))
            plan_q_texts.append(pq["query"])
    plan_q_vecs = embed_queries_fn(plan_q_texts)

    per_case_top30: dict[int, set[str]] = {i: set() for i in range(len(benchmark_cases))}
    for idx, (ci, skind) in enumerate(plan_q_map):
        mask = scoped_masks.get(skind, scoped_masks["mixed"])
        valid_idx = np.where(mask)[0]
        scores = doc_vecs[valid_idx] @ plan_q_vecs[idx]
        top_local = valid_idx[np.argsort(-scores)[:30]]
        per_case_top30[ci].update(chunk_keys[j] for j in top_local)

    plan_approved_total = 0
    plan_approved_hits30 = 0
    missing_by_case = []
    for ci, bc in enumerate(benchmark_cases):
        if not bc["approved_keys"]:
            continue
        need = set(bc["approved_keys"])
        got = need & per_case_top30[ci]
        plan_approved_total += len(need)
        plan_approved_hits30 += len(got)
        if got != need:
            missing_by_case.append((bc["id"], f"{len(got)}/{len(need)}"))

    n19 = len(GOLDEN_QUERIES)
    return {
        "eval19_hit_at_5": round(hit5 / n19, 4),
        "eval19_hit_at_10": round(hit10 / n19, 4),
        "eval19_hit_at_30": round(hit30 / n19, 4),
        "eval19_mrr": round(float(np.mean(rrs)), 4),
        "dataset_v3_raw_question_approved_chunk_recall_at_30": f"{raw_approved_hits30}/{raw_approved_total} ({raw_approved_hits30/max(1,raw_approved_total):.1%})",
        "dataset_v3_raw_recall_float": round(raw_approved_hits30 / max(1, raw_approved_total), 4),
        "dataset_v3_scoped_plan_approved_chunk_recall_at_30": f"{plan_approved_hits30}/{plan_approved_total} ({plan_approved_hits30/max(1,plan_approved_total):.1%})",
        "dataset_v3_scoped_recall_float": round(plan_approved_hits30 / max(1, plan_approved_total), 4),
        "dataset_v3_cases_missing_chunk": missing_by_case,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    chunk_keys, urls, texts, openai_vecs, benchmark_cases = load_eval_slice()
    print(f"Loaded evaluation slice: {len(texts)} chunks (guide + benchmark API pages + 1,500 API distractors)", flush=True)

    results = {}

    # 1. Baseline: OpenAI text-embedding-3-small (1536d)
    def embed_openai(qs: list[str]) -> np.ndarray:
        vecs = np.vstack([_embed_query(q) for q in qs]).astype(np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        return vecs

    print("Evaluating baseline openai/text-embedding-3-small...", flush=True)
    results["openai/text-embedding-3-small"] = {
        "dimension": 1536,
        "metrics": evaluate_matrix(openai_vecs, chunk_keys, urls, benchmark_cases, embed_openai),
    }
    print("Baseline:", json.dumps(results["openai/text-embedding-3-small"]["metrics"]), flush=True)

    # 2. Open-weight candidates on MPS (for indexing speed) + CPU (for single-query latency)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for cand in CANDIDATES:
        mname = cand["name"]
        rev = cand["revision"]
        print(f"Loading {mname}@{rev[:10]} on {device}...", flush=True)
        t_load = time.perf_counter()
        model = SentenceTransformer(
            mname,
            revision=rev,
            device=device,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True, "torch_dtype": torch.bfloat16},
        )
        model.max_seq_length = 1024
        load_s = round(time.perf_counter() - t_load, 2)

        # Warmup on MPS
        _ = model.encode(["warmup passage"], batch_size=1, normalize_embeddings=True)
        if device == "mps":
            torch.mps.synchronize()

        t_enc = time.perf_counter()
        doc_kwargs = {"batch_size": 64, "normalize_embeddings": True, "show_progress_bar": False}
        if cand["doc_prompt_name"]:
            doc_kwargs["prompt_name"] = cand["doc_prompt_name"]
        doc_vecs = model.encode(texts, **doc_kwargs).astype(np.float32)
        if device == "mps":
            torch.mps.synchronize()
        enc_s = time.perf_counter() - t_enc
        chunks_per_s = len(texts) / enc_s
        est_full_76k_min = (76778 / chunks_per_s) / 60.0

        mode_results = {}
        for mode_label, q_prompt_name in cand["query_modes"]:
            def make_q_fn(qp):
                def _fn(qs: list[str]) -> np.ndarray:
                    kw = {"batch_size": 32, "normalize_embeddings": True, "show_progress_bar": False}
                    if qp:
                        kw["prompt_name"] = qp
                    return model.encode(qs, **kw).astype(np.float32)
                return _fn

            mode_results[mode_label] = evaluate_matrix(doc_vecs, chunk_keys, urls, benchmark_cases, make_q_fn(q_prompt_name))
            print(f"  {mname} [{mode_label}]:", json.dumps(mode_results[mode_label]), flush=True)

        # Measure real single-query CPU latency (simulating container CPU runtime)
        cpu_model = model.to("cpu").to(torch.float32)
        _ = cpu_model.encode(["warmup query"], prompt_name="query", normalize_embeddings=True)
        cpu_times_ms = []
        for q in [eq.query for eq in GOLDEN_QUERIES[:12]]:
            t0 = time.perf_counter()
            _ = cpu_model.encode([q], prompt_name="query", normalize_embeddings=True)
            cpu_times_ms.append((time.perf_counter() - t0) * 1000.0)

        results[mname] = {
            "revision": rev,
            "dimension": int(doc_vecs.shape[1]),
            "load_s": load_s,
            "mps_chunks_per_s": round(chunks_per_s, 1),
            "projected_76778_chunks_mps_minutes": round(est_full_76k_min, 2),
            "cpu_query_median_ms": round(statistics.median(cpu_times_ms), 1),
            "cpu_query_p90_ms": round(sorted(cpu_times_ms)[int(0.9 * len(cpu_times_ms))], 1),
            "modes": mode_results,
        }
        del cpu_model, model
        if device == "mps":
            torch.mps.empty_cache()

    out = {"slice_chunks": len(texts), "device": device, "results": results}
    REPORT.write_text(json.dumps(out, indent=2) + "\n")
    print("Saved Step 1a report to", REPORT, flush=True)


if __name__ == "__main__":
    main()
