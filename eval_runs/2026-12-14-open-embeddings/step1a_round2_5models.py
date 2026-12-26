"""Step 1a Round 2: Evaluate all 5 additional candidates from embedding-models-rag-report-2026-12-14.md on the identical 9,654-chunk slice."""
from __future__ import annotations

import gc
import importlib.util
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from app.eval_dataset import GOLDEN_QUERIES

OUT_DIR = Path("eval_runs/2026-12-14-open-embeddings")
PREV_REPORT = OUT_DIR / "step1a-embedding-ab.json"
ALL_REPORT = OUT_DIR / "step1a-all8-models.json"

spec = importlib.util.spec_from_file_location("ab", OUT_DIR / "step1a_embedding_ab.py")
ab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ab)

ROUND2_CANDIDATES = [
    {
        "name": "MongoDB/voyage-4-nano",
        "revision": "587d8d6dcaec029a9779c2098d6af020e4a07c01",
        "trust_remote_code": True,
        "attn": "sdpa",
        "size_tier": "small",
        "doc_prompt_name": "document",
        "query_prompt_name": "query",
        "dims": [2048, 1024],
    },
    {
        "name": "microsoft/harrier-oss-v1-0.6b",
        "revision": "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee",
        "trust_remote_code": False,
        "attn": "eager",
        "size_tier": "small",
        "doc_prompt_name": None,
        "query_prompt_name": "web_search_query",
        "dims": [1024],
    },
    {
        "name": "nvidia/Nemotron-3-Embed-1B-BF16",
        "revision": "0cdc5d16d358570653f9cbc2cff1f15cdf47cbdb",
        "trust_remote_code": False,
        "attn": "sdpa",
        "size_tier": "medium",
        "doc_prompt_name": "document",
        "query_prompt_name": "query",
        "dims": [2048, 1024],
    },
    {
        "name": "Qwen/Qwen3-Embedding-4B",
        "revision": "5cf2132abc99cad020ac570b19d031efec650f2b",
        "trust_remote_code": False,
        "attn": "eager",
        "size_tier": "4b",
        "doc_prompt_name": None,
        "query_prompt_name": "query",
        "dims": [2560, 1536, 1024],
    },
    {
        "name": "Octen/Octen-Embedding-4B",
        "revision": "dcfdcdaf02e2f4fc26a22ee36936b2afcad8b208",
        "trust_remote_code": False,
        "attn": "eager",
        "size_tier": "4b",
        "doc_prompt_name": None,
        "query_prompt_name": "query",
        "dims": [2560],
    },
]


def l2_norm(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=-1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


def encode_adaptive(model: SentenceTransformer, texts: list[str], *, prompt_name: str | None, tier: str) -> np.ndarray:
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    bs_table = (64, 32, 16) if tier == "small" else (32, 16, 8) if tier == "medium" else (16, 8, 4)
    out_chunks = []
    idx = 0
    while idx < len(order):
        approx_tok = max(1, len(texts[order[idx]]) // 4)
        bs = bs_table[0] if approx_tok <= 96 else bs_table[1] if approx_tok <= 256 else bs_table[2]
        batch_indices = order[idx : idx + bs]
        batch_texts = [texts[i] for i in batch_indices]
        kw = {"batch_size": bs, "normalize_embeddings": True, "show_progress_bar": False}
        if prompt_name:
            kw["prompt_name"] = prompt_name
        vecs = model.encode(batch_texts, **kw).astype(np.float32)
        out_chunks.append(vecs)
        idx += len(batch_indices)
    sorted_mat = np.vstack(out_chunks)
    restored = np.empty_like(sorted_mat)
    for sorted_pos, orig_idx in enumerate(order):
        restored[orig_idx] = sorted_mat[sorted_pos]
    return restored


def main():
    chunk_keys, urls, texts, _, benchmark_cases = ab.load_eval_slice()
    prev = json.loads(PREV_REPORT.read_text()) if PREV_REPORT.exists() else {"slice_chunks": len(texts), "results": {}}
    combined = json.loads(ALL_REPORT.read_text()) if ALL_REPORT.exists() else prev

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    dtype = torch.float16 if device == "mps" else torch.float32

    for cand in ROUND2_CANDIDATES:
        mname = cand["name"]
        if mname in combined["results"] and combined["results"][mname].get("status") == "completed":
            print(f"Skipping already completed {mname}", flush=True)
            continue

        rev = cand["revision"]
        print(f"\n=== Evaluating {mname}@{rev[:10]} on {device} ===", flush=True)
        try:
            t_load = time.perf_counter()
            model = SentenceTransformer(
                mname,
                revision=rev,
                device=device,
                trust_remote_code=cand["trust_remote_code"],
                model_kwargs={
                    "use_safetensors": True,
                    "dtype": dtype,
                    "attn_implementation": cand["attn"],
                },
            )
            model.max_seq_length = 640
            load_s = round(time.perf_counter() - t_load, 2)

            _ = model.encode(["warmup"], batch_size=1, normalize_embeddings=True)
            if device == "mps":
                torch.mps.synchronize()

            t_enc = time.perf_counter()
            full_doc_vecs = encode_adaptive(
                model,
                texts,
                prompt_name=cand["doc_prompt_name"],
                tier=cand["size_tier"],
            )
            if device == "mps":
                torch.mps.synchronize()
            enc_s = time.perf_counter() - t_enc
            cps = len(texts) / enc_s
            print(f"  Encoded {len(texts)} chunks in {enc_s:.1f}s ({cps:.1f} chunks/s)", flush=True)

            dim_results = {}
            q_cache: dict[tuple[str, ...], np.ndarray] = {}

            def get_full_q_vecs(qs: list[str]) -> np.ndarray:
                key = tuple(qs)
                if key not in q_cache:
                    kw = {"batch_size": 16, "normalize_embeddings": True, "show_progress_bar": False}
                    if cand["query_prompt_name"]:
                        kw["prompt_name"] = cand["query_prompt_name"]
                    q_cache[key] = model.encode(qs, **kw).astype(np.float32)
                return q_cache[key]

            for d in cand["dims"]:
                d_doc = l2_norm(full_doc_vecs[:, :d])

                def q_fn(qs: list[str], dim=d) -> np.ndarray:
                    return l2_norm(get_full_q_vecs(qs)[:, :dim])

                dim_results[f"{d}d"] = ab.evaluate_matrix(d_doc, chunk_keys, urls, benchmark_cases, q_fn)
                print(f"  {mname} [{d}d]:", json.dumps(dim_results[f"{d}d"]), flush=True)

            # Measure single-query CPU latency (5 queries after 1 warmup)
            cpu_m = model.to("cpu").to(torch.float32)
            q_kw = {"normalize_embeddings": True, "show_progress_bar": False}
            if cand["query_prompt_name"]:
                q_kw["prompt_name"] = cand["query_prompt_name"]
            _ = cpu_m.encode(["warmup query"], **q_kw)
            cpu_ms = []
            for eq in GOLDEN_QUERIES[:6]:
                ts = time.perf_counter()
                _ = cpu_m.encode([eq.query], **q_kw)
                cpu_ms.append((time.perf_counter() - ts) * 1000.0)

            combined["results"][mname] = {
                "status": "completed",
                "revision": rev,
                "native_dimension": int(full_doc_vecs.shape[1]),
                "load_s": load_s,
                "mps_chunks_per_s": round(cps, 1),
                "projected_76k_mps_min": round((75965 / cps) / 60.0, 1),
                "cpu_query_median_ms": round(statistics.median(cpu_ms), 1),
                "by_dimension": dim_results,
            }
            del cpu_m, model, full_doc_vecs
        except Exception as exc:
            print(f"  ERROR on {mname}: {type(exc).__name__}: {exc}", flush=True)
            combined["results"][mname] = {
                "status": "error",
                "revision": rev,
                "error": f"{type(exc).__name__}: {str(exc)[:400]}",
            }
        finally:
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            ALL_REPORT.write_text(json.dumps(combined, indent=2) + "\n")

    print("\nSaved complete 8-model report to", ALL_REPORT, flush=True)


if __name__ == "__main__":
    main()
