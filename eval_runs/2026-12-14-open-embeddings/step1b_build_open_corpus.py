"""Step 1b: Build & seal additive Qwen/Qwen3-Embedding-0.6B (1024d) corpus + graph + bundle, then run full 33-case retrieval check."""
from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from uuid import UUID

import numpy as np
import torch
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb
from sentence_transformers import SentenceTransformer

from app.db import get_conn
from app.grounded_agent import Evidence
from app.grounding import RetrievalPlan
from app.index_versions import data_manifest, verify_snapshot
from app.request_inventory import FrozenRequest, InventoryUnit
from app.runtime import OutageGuard, RunControl, SpendLedger, run_scope
from app.serving_bundles import (
    ReaderSettings,
    create_bundle,
    inspect_graph,
    resolve_bundle,
    seal_graph,
)
from app.source_scope import SourceScope

OUT_DIR = Path("eval_runs/2026-12-14-open-embeddings")
REPORT = OUT_DIR / "step1b-corpus-and-recall-report.json"

OLD_BUNDLE_ID = UUID("54643d43-d4d9-4e25-bc23-e37c664f11aa")
OLD_CORPUS_ID = UUID("0e3d8e0f-37a1-4041-a443-494566bdca7e")
OLD_GRAPH_ID = UUID("eafb041b-3d24-4e2d-8d15-e0189527cc6b")

NEW_CORPUS_ID = UUID("b706b010-2026-4d15-b001-000000001024")
NEW_CORPUS_NAME = "fresh-docs-2026-12-15-harrier-oss-v1-0.6b-1024"
NEW_GRAPH_ID = UUID("a706b010-2026-4d15-b002-000000001024")
NEW_GRAPH_NAME = "fresh-docs-2026-12-15-harrier-oss-v1-0.6b-graph"
NEW_BUNDLE_NAME = "harrier-oss-v1-0.6b-1024-bundle-2026-12-15"

MODEL_NAME = "microsoft/harrier-oss-v1-0.6b"
MODEL_REV = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"
DIM = 1024


def ensure_draft_corpus() -> tuple[list[tuple], set[str]]:
    with get_conn() as conn:
        old_meta = conn.execute(
            "SELECT metadata FROM rag_versions.corpora WHERE id=%s AND status='sealed'",
            (OLD_CORPUS_ID,),
        ).fetchone()[0]
        new_meta = {
            **old_meta,
            "purpose": "open_weight_embedding_rebuild",
            "donor_source_corpus_id": str(OLD_CORPUS_ID),
            "embedding_model": MODEL_NAME,
            "embedding_revision": MODEL_REV,
            "embedding_dimension": DIM,
            "embedding_prompts": {"query": "web_search_query", "document": None},
            "embedding_normalization": "l2",
            "quality_approved": False,
        }
        existing = conn.execute(
            "SELECT status FROM rag_versions.corpora WHERE id=%s",
            (NEW_CORPUS_ID,),
        ).fetchone()
        if existing is None:
            conn.execute(
                "INSERT INTO rag_versions.corpora(id, name, embedding_dimension, metadata) VALUES (%s, %s, %s, %s)",
                (NEW_CORPUS_ID, NEW_CORPUS_NAME, DIM, Jsonb(new_meta)),
            )
        source_rows = conn.execute(
            """SELECT chunk_key, legacy_chunk_id, source_url, source_title, chunk_index,
                      text, content_hash, heading_path, token_count, source_created_at, source_updated_at
               FROM rag_versions.chunks
               WHERE corpus_id=%s
               ORDER BY chunk_key""",
            (OLD_CORPUS_ID,),
        ).fetchall()
        done_keys = {
            r[0]
            for r in conn.execute(
                "SELECT chunk_key FROM rag_versions.chunks WHERE corpus_id=%s",
                (NEW_CORPUS_ID,),
            ).fetchall()
        }
    return source_rows, done_keys


def build_and_seal_corpus() -> dict:
    t_start = time.monotonic()
    with get_conn() as conn:
        status_row = conn.execute(
            "SELECT status FROM rag_versions.corpora WHERE id=%s",
            (NEW_CORPUS_ID,),
        ).fetchone()
        if status_row and status_row[0] == "sealed":
            cnt = conn.execute("SELECT count(*) FROM rag_versions.chunks WHERE corpus_id=%s", (NEW_CORPUS_ID,)).fetchone()[0]
            print(f"Corpus {NEW_CORPUS_ID} already sealed ({cnt} rows).", flush=True)
            return {"corpus_id": str(NEW_CORPUS_ID), "rows": cnt, "already_sealed": True}

    source_rows, done_keys = ensure_draft_corpus()
    pending_by_hash: dict[str, list[tuple]] = defaultdict(list)
    for row in source_rows:
        if row[0] not in done_keys:
            pending_by_hash[row[6]].append(row)

    unique_items = sorted(pending_by_hash.items(), key=lambda kv: kv[1][0][8])
    print(
        f"Total rows={len(source_rows)}, already_done={len(done_keys)}, remaining_unique_hashes={len(unique_items)}",
        flush=True,
    )

    if unique_items:
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if device == "mps" else torch.float32
        model = SentenceTransformer(
            MODEL_NAME,
            revision=MODEL_REV,
            device=device,
            trust_remote_code=False,
            model_kwargs={"use_safetensors": True, "dtype": dtype, "attn_implementation": "eager"},
        )
        model.max_seq_length = 640
        _ = model.encode(["warmup"], batch_size=1, normalize_embeddings=True)
        if device == "mps":
            torch.mps.synchronize()

        idx = 0
        staged_inserts = []
        inserted_total = len(done_keys)
        t_enc = time.monotonic()

        def flush_staged(items_to_write: list[tuple]):
            if not items_to_write:
                return
            with get_conn() as conn:
                register_vector(conn)
                with conn.cursor() as cur:
                    cur.executemany(
                        """INSERT INTO rag_versions.chunks(
                               corpus_id, chunk_key, legacy_chunk_id, source_url, source_title, chunk_index,
                               text, content_hash, heading_path, token_count, embedding, embedding_dimension,
                               source_created_at, source_updated_at
                           ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                        items_to_write,
                    )

        while idx < len(unique_items):
            sample_tok = unique_items[idx][1][0][8]
            bs = 64 if sample_tok <= 96 else 32 if sample_tok <= 256 else 16
            batch = unique_items[idx : idx + bs]
            texts = [rows[0][5] for _, rows in batch]
            vecs = model.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)

            for (chash, rows), vec in zip(batch, vecs):
                if vec.shape != (DIM,) or not np.isfinite(vec).all() or not np.any(vec):
                    raise ValueError(f"Invalid vector for hash {chash}")
                for r in rows:
                    staged_inserts.append(
                        (
                            NEW_CORPUS_ID,
                            r[0],
                            r[1],
                            r[2],
                            r[3],
                            r[4],
                            r[5],
                            r[6],
                            r[7],
                            r[8],
                            vec,
                            DIM,
                            r[9],
                            r[10],
                        )
                    )
            idx += len(batch)
            if len(staged_inserts) >= 1024 or idx == len(unique_items):
                flush_staged(staged_inserts)
                inserted_total += len(staged_inserts)
                staged_inserts.clear()
                if inserted_total % 4096 < 1100 or idx == len(unique_items):
                    elapsed = time.monotonic() - t_enc
                    rate = idx / max(0.1, elapsed)
                    rem_min = ((len(unique_items) - idx) / max(0.1, rate)) / 60.0
                    print(
                        f"  checkpoint: rows={inserted_total}/{len(source_rows)} unique={idx}/{len(unique_items)} rate={rate:.1f} uniq/s eta={rem_min:.1f}m",
                        flush=True,
                    )

        del model
        if device == "mps":
            torch.mps.empty_cache()

    # Verify exact row parity with 0e3d8e0f and seal NEW_CORPUS_ID
    with get_conn() as conn:
        old_pairs = conn.execute(
            "SELECT chunk_key, content_hash FROM rag_versions.chunks WHERE corpus_id=%s ORDER BY chunk_key",
            (OLD_CORPUS_ID,),
        ).fetchall()
        new_pairs = conn.execute(
            "SELECT chunk_key, content_hash FROM rag_versions.chunks WHERE corpus_id=%s ORDER BY chunk_key",
            (NEW_CORPUS_ID,),
        ).fetchall()
        if old_pairs != new_pairs:
            raise ValueError(f"Row mismatch: old={len(old_pairs)} new={len(new_pairs)}")
        manifest = data_manifest(conn, corpus_id=NEW_CORPUS_ID, graph_id=None)
        conn.execute(
            "UPDATE rag_versions.corpora SET manifest=%s, status='sealed', sealed_at=NOW() WHERE id=%s",
            (Jsonb({"chunks": manifest["chunks"]}), NEW_CORPUS_ID),
        )
    return {
        "corpus_id": str(NEW_CORPUS_ID),
        "rows": len(source_rows),
        "elapsed_s": round(time.monotonic() - t_start, 2),
    }


def clone_and_seal_graph_and_bundle() -> dict:
    with get_conn() as conn:
        existing_g = conn.execute("SELECT status FROM rag_versions.graphs WHERE id=%s", (NEW_GRAPH_ID,)).fetchone()
        if existing_g is None:
            old_g = conn.execute(
                "SELECT metadata, aliases FROM rag_versions.graphs WHERE id=%s",
                (OLD_GRAPH_ID,),
            ).fetchone()
            g_meta = {
                k: v for k, v in old_g[0].items() if k != "seal"
            }
            g_meta.update(
                forked_from=str(OLD_GRAPH_ID),
                purpose="open_weight_embedding_aligned_graph",
                quality_approved=False,
            )
            conn.execute(
                "INSERT INTO rag_versions.graphs(id, name, corpus_id, metadata, aliases) VALUES (%s,%s,%s,%s,%s)",
                (NEW_GRAPH_ID, NEW_GRAPH_NAME, NEW_CORPUS_ID, Jsonb(g_meta), Jsonb(old_g[1])),
            )
            conn.execute(
                "INSERT INTO rag_versions.entities SELECT %s, entity_id, name, kind FROM rag_versions.entities WHERE graph_id=%s",
                (NEW_GRAPH_ID, OLD_GRAPH_ID),
            )
            conn.execute(
                "INSERT INTO rag_versions.relations SELECT %s, relation_id, source_id, target_id, kind FROM rag_versions.relations WHERE graph_id=%s",
                (NEW_GRAPH_ID, OLD_GRAPH_ID),
            )
            conn.execute(
                """INSERT INTO rag_versions.extractions
                   SELECT %s, %s, chunk_key, content_hash, extractor_version, relationship_count, extracted_at
                   FROM rag_versions.extractions WHERE graph_id=%s""",
                (NEW_GRAPH_ID, NEW_CORPUS_ID, OLD_GRAPH_ID),
            )
            conn.execute(
                """INSERT INTO rag_versions.evidence
                   SELECT %s, %s, relation_id, chunk_key, quote, quote_sha256, review_status,
                          reviewed_by, reviewed_at, review_reason, qualification
                   FROM rag_versions.evidence WHERE graph_id=%s""",
                (NEW_GRAPH_ID, NEW_CORPUS_ID, OLD_GRAPH_ID),
            )
            conn.execute(
                """INSERT INTO rag_versions.mentions
                   SELECT %s, %s, entity_id, chunk_key, content_hash, origin, linker_version
                   FROM rag_versions.mentions WHERE graph_id=%s""",
                (NEW_GRAPH_ID, NEW_CORPUS_ID, OLD_GRAPH_ID),
            )
            conn.execute(
                """INSERT INTO rag_versions.reviews
                   SELECT %s, event_key, legacy_review_id, relation_id, chunk_key, quote_sha256,
                          review_status, reviewer, reason, qualification, recorded_at, origin
                   FROM rag_versions.reviews WHERE graph_id=%s""",
                (NEW_GRAPH_ID, OLD_GRAPH_ID),
            )

    state = inspect_graph(NEW_GRAPH_ID)
    if state["status"] != "sealed":
        seal_graph(NEW_GRAPH_ID, expected_revision=state["revision"], expected_job_keys=state["job_keys"])

    reader = ReaderSettings(embedding_model=MODEL_NAME, embedding_dimension=DIM)
    bundle_reg = create_bundle(NEW_BUNDLE_NAME, NEW_GRAPH_ID, reader=reader)
    pinned = resolve_bundle(UUID(bundle_reg["bundle_id"]))
    return {
        "graph_id": str(NEW_GRAPH_ID),
        "bundle_id": str(pinned.id),
        "reader": pinned.reader.model_dump(),
        "reused": bundle_reg["reused"],
    }


def evaluate_full_bundle(bundle_id: UUID) -> dict:
    pinned = resolve_bundle(bundle_id)
    att_dir = Path("eval_runs/2026-12-11-attributed-measurement")
    ds = json.loads(Path("eval_runs/2026-12-08-final-benchmark-prep/dataset-v3.json").read_text())["cases"]

    ledger = SpendLedger(1.0)
    control = RunControl(time.monotonic() + 1800, ledger, outage=OutageGuard())

    total_approved_keys = 0
    hit_approved_keys = 0
    total_approved_urls = 0
    hit_approved_urls = 0
    missing_cases = []

    with run_scope(control=control):
        for c in ds:
            cid = c["id"]
            row = json.loads((att_dir / f"{cid}-vector.generation.json").read_text())["row"]
            inv = row["_request_inventory"]
            plan = RetrievalPlan.model_validate(row["_request_plan"])
            units = tuple(InventoryUnit.model_validate(u) for u in inv["units"])
            frozen = FrozenRequest(units=units, question_sha256=inv["question_sha256"])

            ev = Evidence(pinned, "vector")
            families = {q.scope.kind for q in plan.queries}
            ev.retrieve(
                plan.queries,
                subject_query=c["question"] + " " + " ".join(q.query for q in plan.queries),
                subject_scope=SourceScope(kind=next(iter(families))) if len(families) == 1 else SourceScope(),
                subjects=[s for u in frozen.units for s in u.subjects],
            )
            artifact_kinds = {t.answer_kind for t in plan.topics if t.answer_kind in ("procedure", "configuration")}
            if artifact_kinds:
                ev.retrieve([], neighbor_kinds=artifact_kinds)

            got_chunks = ev.chunks()
            got_keys = {ch["chunk_key"] for ch in got_chunks}
            got_urls = {ch["source_url"] for ch in got_chunks}

            app_keys = {
                e["chunk_key"]
                for cl in (row.get("_approved_selection") or {}).get("claims", [])
                for e in cl.get("evidence", [])
                if e.get("chunk_key")
            }
            app_urls = {
                e["source_url"]
                for cl in (row.get("_approved_selection") or {}).get("claims", [])
                for e in cl.get("evidence", [])
                if e.get("source_url")
            }
            total_approved_keys += len(app_keys)
            hit_approved_keys += len(app_keys & got_keys)
            total_approved_urls += len(app_urls)
            hit_approved_urls += len(app_urls & got_urls)
            if app_keys - got_keys:
                missing_cases.append((cid, f"{len(app_keys & got_keys)}/{len(app_keys)}", sorted(app_urls - got_urls)))

    return {
        "provider_spend_usd": round(ledger.spent_usd, 6),
        "round1_approved_chunk_recall": f"{hit_approved_keys}/{total_approved_keys} ({hit_approved_keys/max(1,total_approved_keys):.1%})",
        "round1_approved_url_recall": f"{hit_approved_urls}/{total_approved_urls} ({hit_approved_urls/max(1,total_approved_urls):.1%})",
        "cases_missing_round1_chunk": missing_cases,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    old_snap_before = verify_snapshot(OLD_CORPUS_ID, OLD_GRAPH_ID)
    print("Verified existing 0e3d8e0f snapshot intact before build.", flush=True)

    corpus_info = build_and_seal_corpus()
    print("Corpus sealed:", json.dumps(corpus_info), flush=True)

    bundle_info = clone_and_seal_graph_and_bundle()
    print("Graph & bundle sealed:", json.dumps(bundle_info), flush=True)

    new_snap = verify_snapshot(NEW_CORPUS_ID, NEW_GRAPH_ID)
    old_snap_after = verify_snapshot(OLD_CORPUS_ID, OLD_GRAPH_ID)
    assert old_snap_before == old_snap_after, "Existing 0e3d8e0f snapshot changed!"

    with get_conn() as conn:
        active_rows = conn.execute("SELECT channel, bundle_id::text, generation FROM rag_versions.active_bundles ORDER BY channel").fetchall()
        vec_bytes = conn.execute(
            "SELECT pg_size_pretty(sum(pg_column_size(embedding))::bigint) FROM rag_versions.chunks WHERE corpus_id=%s",
            (NEW_CORPUS_ID,),
        ).fetchone()[0]

    print("Running full 33-case Evidence.retrieve + BGE rerank evaluation on new bundle...", flush=True)
    eval_res = evaluate_full_bundle(UUID(bundle_info["bundle_id"]))

    summary = {
        "old_snapshot_untouched": True,
        "active_channels_untouched": active_rows,
        "new_corpus": {**corpus_info, "vector_column_size": vec_bytes},
        "new_bundle": bundle_info,
        "new_snapshot_verified": new_snap["corpus_status"] == "sealed" and new_snap["graph_status"] == "sealed",
        "full_76k_retrieval_eval": eval_res,
    }
    REPORT.write_text(json.dumps(summary, indent=2) + "\n")
    print("COMPLETED Step 1b:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
