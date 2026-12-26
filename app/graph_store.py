"""Knowledge-graph tables alongside the existing chunks/pgvector table."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256

from app.db import get_conn
from app.graph import (
    EXTRACTOR_VERSION, READABLE_EXTRACTOR_VERSIONS, GraphExtraction, entity_id, normalized_name,
    prose_from_chunk, relationship_id, validate_evidence, valid_relation_roles,
)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS graph_entities (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('concept','api','model','parameter','value','service'))
);
CREATE TABLE IF NOT EXISTS graph_relations (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL REFERENCES graph_entities(id),
    target_id TEXT NOT NULL REFERENCES graph_entities(id),
    kind TEXT NOT NULL CHECK (kind IN
        ('uses','supports','requires','has_parameter','default_value','returns','limits','alternative_to',
         'invalidates','eligible_for','is_estimate','configures')),
    CHECK (source_id <> target_id),
    UNIQUE (source_id, kind, target_id)
);
CREATE TABLE IF NOT EXISTS graph_extractions (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    extractor_version TEXT NOT NULL,
    relationship_count INTEGER NOT NULL CHECK (relationship_count >= 0),
    extracted_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE TABLE IF NOT EXISTS graph_relation_evidence (
    relation_id TEXT NOT NULL REFERENCES graph_relations(id) ON DELETE CASCADE,
    chunk_id INTEGER NOT NULL REFERENCES graph_extractions(chunk_id) ON DELETE CASCADE,
    quote TEXT NOT NULL CHECK (length(quote) BETWEEN 10 AND 600),
    quote_sha256 TEXT NOT NULL,
    review_status TEXT NOT NULL DEFAULT 'pending' CHECK (review_status IN ('pending','accepted','rejected')),
    reviewed_by TEXT,
    reviewed_at TIMESTAMPTZ,
    review_reason TEXT NOT NULL DEFAULT '',
    qualification TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (relation_id, chunk_id, quote_sha256)
);
ALTER TABLE graph_relation_evidence ADD COLUMN IF NOT EXISTS
    review_status TEXT NOT NULL DEFAULT 'pending' CHECK (review_status IN ('pending','accepted','rejected'));
ALTER TABLE graph_relation_evidence ADD COLUMN IF NOT EXISTS reviewed_by TEXT;
ALTER TABLE graph_relation_evidence ADD COLUMN IF NOT EXISTS reviewed_at TIMESTAMPTZ;
ALTER TABLE graph_relation_evidence ADD COLUMN IF NOT EXISTS review_reason TEXT NOT NULL DEFAULT '';
ALTER TABLE graph_relation_evidence ADD COLUMN IF NOT EXISTS qualification TEXT NOT NULL DEFAULT '';
CREATE TABLE IF NOT EXISTS graph_review_history (
    id BIGSERIAL PRIMARY KEY,
    relation_id TEXT NOT NULL,
    chunk_id INTEGER NOT NULL,
    quote_sha256 TEXT NOT NULL,
    review_status TEXT NOT NULL CHECK (review_status IN ('pending','accepted','rejected')),
    reviewer TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    qualification TEXT NOT NULL DEFAULT '',
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    origin TEXT NOT NULL DEFAULT 'review',
    FOREIGN KEY (relation_id, chunk_id, quote_sha256)
        REFERENCES graph_relation_evidence(relation_id, chunk_id, quote_sha256) ON DELETE CASCADE
);
INSERT INTO graph_review_history
    (relation_id, chunk_id, quote_sha256, review_status, reviewer, reason, qualification, recorded_at, origin)
SELECT e.relation_id, e.chunk_id, e.quote_sha256, e.review_status, e.reviewed_by,
       e.review_reason, e.qualification, COALESCE(e.reviewed_at, NOW()), 'initial_snapshot'
FROM graph_relation_evidence e WHERE e.reviewed_by IS NOT NULL AND NOT EXISTS (
    SELECT 1 FROM graph_review_history h WHERE h.relation_id = e.relation_id
    AND h.chunk_id = e.chunk_id AND h.quote_sha256 = e.quote_sha256
);
CREATE INDEX IF NOT EXISTS graph_relations_source_idx ON graph_relations(source_id);
CREATE INDEX IF NOT EXISTS graph_relations_target_idx ON graph_relations(target_id);
CREATE INDEX IF NOT EXISTS graph_evidence_chunk_idx ON graph_relation_evidence(chunk_id);
CREATE TABLE IF NOT EXISTS graph_entity_mentions (
    entity_id TEXT NOT NULL REFERENCES graph_entities(id),
    chunk_id INTEGER NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('literal','topic')),
    linker_version TEXT NOT NULL,
    PRIMARY KEY (entity_id, chunk_id, origin)
);
CREATE INDEX IF NOT EXISTS graph_mentions_chunk_idx ON graph_entity_mentions(chunk_id);
"""


@dataclass(frozen=True)
class GraphChunk:
    id: int
    source_url: str
    chunk_index: int
    text: str
    content_hash: str


def init_schema() -> None:
    with get_conn() as conn:
        conn.execute(SCHEMA_SQL)
        constraint = conn.execute("""SELECT pg_get_constraintdef(oid) FROM pg_constraint
            WHERE conrelid = 'graph_relations'::regclass AND conname = 'graph_relations_kind_check'""").fetchone()
        if constraint and "invalidates" not in constraint[0]:
            if not all(name in constraint[0] for name in ("uses", "supports", "returns", "alternative_to")):
                raise ValueError("unexpected graph relation constraint; manual migration required")
            conn.execute("ALTER TABLE graph_relations DROP CONSTRAINT graph_relations_kind_check")
            conn.execute("""ALTER TABLE graph_relations ADD CONSTRAINT graph_relations_kind_check
                CHECK (kind IN ('uses','supports','requires','has_parameter','default_value','returns',
                'limits','alternative_to','invalidates','eligible_for','is_estimate','configures'))""")


def pending_chunks(*, limit: int = 3, source: str | None = None, skip_cached: bool = True,
                   chunk_indices: list[int] | None = None) -> list[GraphChunk]:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("graph batch limit must be between 1 and 100")
    params: list = []
    clauses = []
    if chunk_indices is not None:
        if not chunk_indices or len(chunk_indices) > 100 or any(type(n) is not int or n < 0 for n in chunk_indices):
            raise ValueError("chunk indices must contain 1-100 nonnegative integers")
        clauses.append("c.chunk_index = ANY(%s)")
        params.append(chunk_indices)
    if source is not None:
        clauses.append("strpos(c.source_url, %s) > 0")
        params.append(source)
    if skip_cached:
        clauses.append("""NOT EXISTS (
            SELECT 1 FROM graph_extractions e
            WHERE e.chunk_id = c.id AND e.content_hash = c.content_hash
            AND e.extractor_version = %s
        )""")
        params.append(EXTRACTOR_VERSION)
    where = "WHERE " + " AND ".join(clauses) if clauses else ""
    params.append(limit)
    with get_conn() as conn:
        rows = conn.execute(
            f"""SELECT c.id, c.source_url, c.chunk_index, c.text, c.content_hash
            FROM chunks c {where} ORDER BY c.source_url, c.chunk_index LIMIT %s""",
            params,
        ).fetchall()
    return [GraphChunk(*row) for row in rows]


def store_extraction(chunk: GraphChunk, extraction: GraphExtraction) -> None:
    validate_evidence(extraction, chunk.text)
    validate_evidence(extraction, prose_from_chunk(chunk.text))
    with get_conn() as conn:
        current = conn.execute(
            "SELECT content_hash, text FROM chunks WHERE id = %s FOR UPDATE", (chunk.id,),
        ).fetchone()
        if current is None or current != (chunk.content_hash, chunk.text):
            raise ValueError("source chunk changed or disappeared during graph extraction")
        cached = conn.execute(
            """SELECT 1 FROM graph_extractions WHERE chunk_id = %s
            AND content_hash = %s AND extractor_version = %s""",
            (chunk.id, chunk.content_hash, EXTRACTOR_VERSION),
        ).fetchone()
        if cached:
            return
        conn.execute("DELETE FROM graph_relation_evidence WHERE chunk_id = %s", (chunk.id,))
        conn.execute(
            """INSERT INTO graph_extractions (chunk_id, content_hash, extractor_version, relationship_count)
            VALUES (%s, %s, %s, %s) ON CONFLICT (chunk_id) DO UPDATE SET
            content_hash = EXCLUDED.content_hash, extractor_version = EXCLUDED.extractor_version,
            relationship_count = EXCLUDED.relationship_count, extracted_at = NOW()""",
            (chunk.id, chunk.content_hash, EXTRACTOR_VERSION, len(extraction.relationships)),
        )
        for relationship in extraction.relationships:
            for entity in (relationship.source, relationship.target):
                conn.execute(
                    "INSERT INTO graph_entities (id, name, kind) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                    (entity_id(entity), normalized_name(entity.name), entity.kind),
                )
            relation_id = relationship_id(relationship)
            conn.execute(
                """INSERT INTO graph_relations (id, source_id, target_id, kind)
                VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                (relation_id, entity_id(relationship.source), entity_id(relationship.target), relationship.kind),
            )
            conn.execute(
                """INSERT INTO graph_relation_evidence (relation_id, chunk_id, quote, quote_sha256)
                VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING""",
                (relation_id, chunk.id, relationship.evidence_quote,
                 sha256(relationship.evidence_quote.encode("utf-8")).hexdigest()),
            )


def graph_evidence(*, limit: int = 20, review_status: str = "accepted", chunk_id: int | None = None) -> list[dict]:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("evidence limit must be between 1 and 100")
    if review_status not in ("pending", "accepted", "rejected"):
        raise ValueError("unknown graph evidence review status")
    clause = " AND c.id = %s" if chunk_id is not None else ""
    params = [list(READABLE_EXTRACTOR_VERSIONS), review_status]
    if chunk_id is not None:
        params.append(chunk_id)
    params.append(limit)
    with get_conn() as conn:
        rows = conn.execute(
            f"""SELECT r.id, s.name, r.kind, t.name, c.id, c.source_url, c.chunk_index, e.quote,
                   s.kind, t.kind, e.qualification, e.review_reason, e.reviewed_by
            FROM graph_relations r
            JOIN graph_entities s ON s.id = r.source_id
            JOIN graph_entities t ON t.id = r.target_id
            JOIN graph_relation_evidence e ON e.relation_id = r.id
            JOIN graph_extractions x ON x.chunk_id = e.chunk_id
            JOIN chunks c ON c.id = x.chunk_id AND c.content_hash = x.content_hash
            WHERE x.extractor_version = ANY(%s) AND e.review_status = %s {clause}
            ORDER BY c.source_url, c.chunk_index, r.id, e.quote_sha256 LIMIT %s""",
            params,
        ).fetchall()
    keys = ("relation_id", "source", "kind", "target", "chunk_id", "source_url", "chunk_index", "quote",
            "source_kind", "target_kind", "qualification", "review_reason", "reviewed_by")
    items = [dict(zip(keys, row, strict=True)) for row in rows]
    if review_status == "accepted":
        items = [item for item in items if valid_relation_roles(
            item["kind"], item["source_kind"], item["target_kind"]
        )]
    return items


def review_evidence(*, chunk_id: int, relation_id: str, quote: str, accepted: bool, reviewer: str) -> None:
    if type(accepted) is not bool or not reviewer.strip():
        raise ValueError("review requires a boolean decision and reviewer label")
    record_review(chunk_id=chunk_id, relation_id=relation_id, quote=quote,
                  status="accepted" if accepted else "rejected", reviewer=reviewer)


def record_review(*, chunk_id: int, relation_id: str, quote: str, status: str,
                  reviewer: str, reason: str = "", qualification: str = "",
                  only_pending: bool = False, content_hash: str | None = None) -> None:
    if status not in ("pending", "accepted", "rejected") or not reviewer.strip():
        raise ValueError("review requires a valid status and reviewer label")
    with get_conn() as conn:
        if status == "accepted":
            roles = conn.execute("""SELECT r.kind, s.kind, t.kind FROM graph_relations r
                JOIN graph_entities s ON s.id=r.source_id JOIN graph_entities t ON t.id=r.target_id
                WHERE r.id=%s""", (relation_id,)).fetchone()
            if roles is None or not valid_relation_roles(*roles):
                raise ValueError("cannot accept a relationship with invalid entity roles")
        result = conn.execute(
            """UPDATE graph_relation_evidence e
            SET review_status = %s, reviewed_by = %s, reviewed_at = NOW(),
                review_reason = %s, qualification = %s
            FROM graph_extractions x JOIN chunks c ON c.id = x.chunk_id
            WHERE e.chunk_id = x.chunk_id AND c.content_hash = x.content_hash
            AND x.extractor_version = ANY(%s) AND e.chunk_id = %s AND e.relation_id = %s
            AND e.quote_sha256 = %s AND (NOT %s OR e.review_status = 'pending')
            AND (%s::text IS NULL OR c.content_hash = %s)
            RETURNING e.relation_id, e.chunk_id, e.quote_sha256, e.review_status,
                      e.reviewed_by, e.review_reason, e.qualification""",
            (status, reviewer, reason, qualification, list(READABLE_EXTRACTOR_VERSIONS),
             chunk_id, relation_id, sha256(quote.encode("utf-8")).hexdigest(), only_pending,
             content_hash, content_hash),
        ).fetchone()
        if result is None:
            raise ValueError("graph evidence is missing, stale or from a different extractor version")
        conn.execute(
            """INSERT INTO graph_review_history
            (relation_id, chunk_id, quote_sha256, review_status, reviewer, reason, qualification)
            VALUES (%s, %s, %s, %s, %s, %s, %s)""", result,
        )


def pending_review_chunks(*, reviewer: str, limit: int = 3) -> list[GraphChunk]:
    if type(limit) is not int or not 1 <= limit <= 20:
        raise ValueError("review batch limit must be between 1 and 20 chunks")
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT c.id, c.source_url, c.chunk_index, c.text, c.content_hash
            FROM chunks c WHERE EXISTS (
                SELECT 1 FROM graph_extractions x JOIN graph_relation_evidence e ON e.chunk_id = x.chunk_id
                WHERE x.chunk_id = c.id AND x.content_hash = c.content_hash
                AND x.extractor_version = ANY(%s) AND e.review_status = 'pending'
                AND e.reviewed_by IS DISTINCT FROM %s
            ) ORDER BY c.source_url, c.chunk_index LIMIT %s""",
            (list(READABLE_EXTRACTOR_VERSIONS), reviewer, limit),
        ).fetchall()
    return [GraphChunk(*row) for row in rows]
