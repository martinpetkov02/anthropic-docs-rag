"""Configuration fingerprints and immutable pre-judge output files."""
from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SCORING_FIELDS = ("user_input", "response", "retrieved_contexts", "reference")


def fingerprint(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def package_version(name: str) -> str | None:
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def corpus_snapshot() -> dict:
    from app.db import get_conn

    digest = sha256()
    count = 0
    with get_conn() as conn:
        for row in conn.execute(
            """
            SELECT source_url, source_title, chunk_index, text, content_hash,
                   heading_path, token_count, embedding::text
            FROM chunks ORDER BY source_url, chunk_index
            """
        ):
            digest.update(fingerprint(row).encode("ascii"))
            count += 1
        extension = conn.execute(
            "SELECT extversion FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
        postgres_version = conn.info.server_version
    return {
        "sha256": digest.hexdigest(),
        "n_chunks": count,
        "postgres_version": postgres_version,
        "pgvector_extension": extension[0] if extension else None,
        "scope": "ordered chunk metadata, text and vectors; not an exported corpus",
    }


def graph_snapshot() -> dict:
    from app.db import get_conn
    from app.graph import READABLE_EXTRACTOR_VERSIONS, valid_relation_roles
    from app.graph_retrieval import ALIAS_VERSION
    from app.graph_mentions import LINKER_VERSION

    with get_conn() as conn:
        rows = conn.execute("""SELECT r.id,s.name,s.kind,r.kind,t.name,t.kind,
            c.id,c.content_hash,e.quote,e.qualification,x.extractor_version
            FROM graph_relations r JOIN graph_entities s ON s.id=r.source_id
            JOIN graph_entities t ON t.id=r.target_id
            JOIN graph_relation_evidence e ON e.relation_id=r.id
            JOIN graph_extractions x ON x.chunk_id=e.chunk_id
            JOIN chunks c ON c.id=x.chunk_id AND c.content_hash=x.content_hash
            WHERE e.review_status='accepted' AND x.extractor_version=ANY(%s)
            ORDER BY r.id,c.id,e.quote_sha256""", (list(READABLE_EXTRACTOR_VERSIONS),)).fetchall()
        mentions = conn.execute("""SELECT m.entity_id,n.name,n.kind,m.chunk_id,m.content_hash,m.origin
            FROM graph_entity_mentions m JOIN graph_entities n ON n.id=m.entity_id
            JOIN chunks c ON c.id=m.chunk_id AND c.content_hash=m.content_hash
            WHERE m.linker_version=%s ORDER BY m.entity_id,m.chunk_id,m.origin""", (LINKER_VERSION,)).fetchall()
    rows = [row for row in rows if valid_relation_roles(row[3], row[2], row[5])]
    return {"sha256": fingerprint({"evidence": rows, "mentions": mentions, "aliases": ALIAS_VERSION}),
            "n_evidence": len(rows), "alias_version": ALIAS_VERSION,
            "n_mentions": len(mentions), "linker_version": LINKER_VERSION,
            "readable_extractor_versions": list(READABLE_EXTRACTOR_VERSIONS)}


def experiment_metadata(*, retrieval_mode: str = "vector") -> dict:
    from app.config import settings
    from app.evidence_budget import VERSION as evidence_version,reserve_chars
    from app.grounded_agent import contract as grounded_contract
    from app.agent import (
        DEFAULT_MAX_STEPS, DEFAULT_RETRIEVAL_K, MODEL_MAX_TOKENS,
        MODEL_NAME, PROMPT_SHA256, SYSTEM_PROMPT, MAX_SEARCHES,
    )
    from app.indexer import EMBED_MODEL
    from app.retrieval import (
        DEFAULT_CANDIDATE_N, DEFAULT_EXCLUDE_PATH_SUBSTRINGS, RERANKER_MODEL,
    )

    extra_json = [
        ROOT / "app" / "graph_aliases.json",
        ROOT / "app" / "source_conflicts.json",
        ROOT / "app" / "supplemental_sources.json",
    ]
    files = sorted(
        p for p in [*ROOT.glob("app/**/*.py"), *ROOT.glob("app/prompts/*.md"), *ROOT.glob("scripts/*.py"), *extra_json] if p.exists()
    )
    source_hashes = {
        str(path.relative_to(ROOT)): sha256(path.read_bytes()).hexdigest() for path in files
    }
    packages = (
        "langchain-anthropic", "langchain-openai", "langchain-core",
        "anthropic", "openai", "ragas", "langfuse", "pydantic",
        "sentence-transformers", "psycopg", "pgvector",
    )
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "packages": {name: package_version(name) for name in packages},
        "code_sha256": fingerprint(source_hashes),
        "source_hashes": source_hashes,
        "lock_sha256": sha256((ROOT / "uv.lock").read_bytes()).hexdigest(),
        "prompt": {"name": "grounded-controller", "sha256": PROMPT_SHA256, "text": SYSTEM_PROMPT},
        "agent": {
            'answer_policy':settings().answer_policy,
            'policy_contract':grounded_contract() if settings().answer_policy=='grounded' else None,
            "model": MODEL_NAME,
            "max_tokens": MODEL_MAX_TOKENS,
            "temperature": 0,
            "max_steps": DEFAULT_MAX_STEPS,
            "tool_schema": None,
            "termination_policy": {"max_searches": MAX_SEARCHES,"max_model_calls":6,
                                   "shared_repairs":1,"no_evidence_action":"explicit_unknown"},
            'evidence_budget':{'version':evidence_version,'context_chars':settings().max_context_chars,
                               'reserved_chars':reserve_chars(settings().max_context_chars),'whole_chunks_only':True,
                               'tool_preambles':'not projected into model input'},
        },
        "retrieval": {
            "mode": retrieval_mode,
            "configured_embedding_model": EMBED_MODEL,
            "reranker_model": RERANKER_MODEL,
            "candidate_n": DEFAULT_CANDIDATE_N,
            "default_k": DEFAULT_RETRIEVAL_K,
            'experimental_lexical':settings().experimental_lexical,
            'supplemental_source_catalog':None,
            'lexical_scope':'local pinned-corpus vector-mode candidate only; graph/hybrid unchanged',
            "exclude_path_substrings": list(DEFAULT_EXCLUDE_PATH_SUBSTRINGS),
        },
    }


def scoring_inputs(rows: list[dict]) -> list[dict]:
    return [{name: row[name] for name in SCORING_FIELDS} for row in rows]


def write_json(path: Path, payload: dict) -> None:
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        output.write(text + "\n")


def save_capture(path: Path, rows: list[dict], metadata: dict) -> dict:
    capture = {
        "schema_version": 1,
        "metadata": metadata,
        "inputs_sha256": fingerprint(scoring_inputs(rows)),
        "rows_sha256": fingerprint(rows),
        "rows": rows,
    }
    write_json(path, capture)
    return capture


def load_capture(path: Path) -> dict:
    capture = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(capture, dict) or capture.get("schema_version") != 1:
        raise ValueError("unsupported output capture schema")
    rows = capture.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("capture must contain at least one output row")
    for row in rows:
        if not isinstance(row, dict) or any(name not in row for name in SCORING_FIELDS):
            raise ValueError("capture row is missing scoring fields")
        if any(not isinstance(row[name], str) for name in ("user_input", "response", "reference")):
            raise ValueError("question, answer and reference must be strings")
        contexts = row["retrieved_contexts"]
        if not isinstance(contexts, list) or any(not isinstance(text, str) for text in contexts):
            raise ValueError("retrieved contexts must be a list of strings")
        if row.get("_completion_status") not in ("completed", "incomplete", "error"):
            raise ValueError("capture row must have an explicit completion status")
    if capture.get("inputs_sha256") != fingerprint(scoring_inputs(rows)):
        raise ValueError("capture scoring inputs do not match their fingerprint")
    if capture.get("rows_sha256") != fingerprint(rows):
        raise ValueError("capture rows do not match their fingerprint")
    if not isinstance(capture.get("metadata"), dict):
        raise ValueError("capture metadata must be an object")
    return capture
