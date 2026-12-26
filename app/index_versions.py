"""Additive, verified legacy snapshots; not a serving-index cutover."""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from app.db import get_conn
from app.experiments import experiment_metadata, fingerprint


SCHEMA_PATH = Path(__file__).parent / "sql" / "versioned_indexes.sql"
SCHEMA_SQL = SCHEMA_PATH.read_text(encoding="utf-8")
SCHEMA_SHA256 = sha256(SCHEMA_SQL.encode()).hexdigest()
PRIOR_SCHEMA_SHA256 = "9750f6d9d81485352f0b17224b81fcbafb54fe459ac72959ddcf8f070e76ca6f"
_INDEX_MIGRATION_SQL = """
CREATE INDEX IF NOT EXISTS chunks_embedding_1024_hnsw_idx
    ON rag_versions.chunks USING hnsw ((embedding::vector(1024)) vector_cosine_ops)
    WHERE embedding_dimension = 1024;
CREATE INDEX IF NOT EXISTS relations_graph_source_idx
    ON rag_versions.relations (graph_id, source_id);
CREATE INDEX IF NOT EXISTS relations_graph_target_idx
    ON rag_versions.relations (graph_id, target_id);
CREATE INDEX IF NOT EXISTS evidence_graph_chunk_idx
    ON rag_versions.evidence (graph_id, chunk_key);
CREATE INDEX IF NOT EXISTS evidence_graph_review_status_idx
    ON rag_versions.evidence (graph_id, review_status);
CREATE INDEX IF NOT EXISTS mentions_graph_chunk_idx
    ON rag_versions.mentions (graph_id, chunk_key);
"""

SOURCE_QUERIES = {
    "chunks": """SELECT id,source_url,source_title,chunk_index,text,content_hash,heading_path,
        token_count,embedding::text,vector_dims(embedding),created_at,updated_at FROM public.chunks ORDER BY id""",
    "entities": "SELECT id,name,kind FROM public.graph_entities ORDER BY id",
    "relations": "SELECT id,source_id,target_id,kind FROM public.graph_relations ORDER BY id",
    "extractions": """SELECT chunk_id,content_hash,extractor_version,relationship_count,extracted_at
        FROM public.graph_extractions ORDER BY chunk_id""",
    "evidence": """SELECT relation_id,chunk_id,quote,quote_sha256,review_status,reviewed_by,
        reviewed_at,review_reason,qualification FROM public.graph_relation_evidence
        ORDER BY relation_id,chunk_id,quote_sha256""",
    "mentions": """SELECT entity_id,chunk_id,content_hash,origin,linker_version
        FROM public.graph_entity_mentions ORDER BY entity_id,chunk_id,origin""",
    "reviews": """SELECT id,relation_id,chunk_id,quote_sha256,review_status,reviewer,reason,
        qualification,recorded_at,origin FROM public.graph_review_history ORDER BY id""",
}
TARGET_QUERIES = {
    "chunks": """SELECT legacy_chunk_id,source_url,source_title,chunk_index,text,content_hash,heading_path,
        token_count,embedding::text,embedding_dimension,source_created_at,source_updated_at
        FROM rag_versions.chunks WHERE corpus_id=%s ORDER BY legacy_chunk_id NULLS LAST,chunk_key""",
    "entities": "SELECT entity_id,name,kind FROM rag_versions.entities WHERE graph_id=%s ORDER BY entity_id",
    "relations": """SELECT relation_id,source_id,target_id,kind FROM rag_versions.relations
        WHERE graph_id=%s ORDER BY relation_id""",
    "extractions": """SELECT c.legacy_chunk_id,e.content_hash,e.extractor_version,e.relationship_count,e.extracted_at
        FROM rag_versions.extractions e JOIN rag_versions.chunks c
        ON c.corpus_id=e.corpus_id AND c.chunk_key=e.chunk_key WHERE e.graph_id=%s ORDER BY c.legacy_chunk_id""",
    "evidence": """SELECT e.relation_id,c.legacy_chunk_id,e.quote,e.quote_sha256,e.review_status,e.reviewed_by,
        e.reviewed_at,e.review_reason,e.qualification FROM rag_versions.evidence e JOIN rag_versions.chunks c
        ON c.corpus_id=e.corpus_id AND c.chunk_key=e.chunk_key WHERE e.graph_id=%s
        ORDER BY e.relation_id,c.legacy_chunk_id,e.quote_sha256""",
    "mentions": """SELECT m.entity_id,c.legacy_chunk_id,m.content_hash,m.origin,m.linker_version
        FROM rag_versions.mentions m JOIN rag_versions.chunks c
        ON c.corpus_id=m.corpus_id AND c.chunk_key=m.chunk_key WHERE m.graph_id=%s
        ORDER BY m.entity_id,c.legacy_chunk_id,m.origin""",
    "reviews": """SELECT h.legacy_review_id,h.relation_id,c.legacy_chunk_id,h.quote_sha256,h.review_status,
        h.reviewer,h.reason,h.qualification,h.recorded_at,h.origin,h.event_key FROM rag_versions.reviews h
        JOIN rag_versions.evidence e ON e.graph_id=h.graph_id AND e.relation_id=h.relation_id
        AND e.chunk_key=h.chunk_key AND e.quote_sha256=h.quote_sha256
        JOIN rag_versions.chunks c ON c.corpus_id=e.corpus_id AND c.chunk_key=e.chunk_key
        WHERE h.graph_id=%s ORDER BY h.legacy_review_id NULLS LAST,h.event_key""",
}


def _canonical(value):
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    return value


def data_manifest(conn, *, corpus_id: UUID | None = None, graph_id: UUID | None = None) -> dict:
    result = {}
    queries = SOURCE_QUERIES if corpus_id is None else TARGET_QUERIES
    for name, query in queries.items():
        params = () if corpus_id is None else (corpus_id if name == "chunks" else graph_id,)
        digest, count = sha256(), 0
        options={} if conn.autocommit else {'name':'manifest_'+uuid4().hex}
        with conn.cursor(**options) as cursor:
            if options:cursor.itersize=256
            cursor.execute(query,params)
            for row in cursor:
                if corpus_id is not None and name=='reviews':
                    identity=row[0] if row[0] is not None else 'event:'+row[-1]
                    row=(identity,*row[1:-1])
                digest.update(fingerprint(_canonical(row)).encode("ascii"))
                count += 1
        result[name] = {"count": count, "sha256": digest.hexdigest()}
    return result


def init_schema() -> None:
    with get_conn(statement_timeout_ms=0) as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('rag_versions/schema'))")
        exists = conn.execute("SELECT to_regnamespace('rag_versions')").fetchone()[0]
        if exists is not None:
            marker = conn.execute("SELECT to_regclass('rag_versions.schema_meta')").fetchone()[0]
            if marker is None:
                raise ValueError("unfamiliar rag_versions schema; no automatic overwrite")
            value = conn.execute("SELECT value FROM rag_versions.schema_meta WHERE key='ddl_sha256'").fetchone()
            if value is not None and value[0] == SCHEMA_SHA256:
                return
            if value is not None and value[0] == PRIOR_SCHEMA_SHA256:
                conn.execute(_INDEX_MIGRATION_SQL)
                conn.execute("UPDATE rag_versions.schema_meta SET value=%s WHERE key='ddl_sha256'", (SCHEMA_SHA256,))
                return
            raise ValueError("version-store schema differs; explicit migration required")
        conn.execute(SCHEMA_SQL)
        conn.execute("INSERT INTO rag_versions.schema_meta(key,value) VALUES ('ddl_sha256',%s)", (SCHEMA_SHA256,))


def _check_legacy_sources(conn) -> int:
    dimensions = conn.execute("SELECT DISTINCT vector_dims(embedding) FROM public.chunks").fetchall()
    if len(dimensions) != 1:
        raise ValueError("legacy corpus must be nonempty and use one embedding dimension")
    for table, key in (("graph_extractions", "chunk_id"), ("graph_entity_mentions", "chunk_id")):
        stale = conn.execute(f"""SELECT COUNT(*) FROM public.{table} x LEFT JOIN public.chunks c ON c.id=x.{key}
            WHERE c.id IS NULL OR c.content_hash<>x.content_hash""").fetchone()[0]
        if stale:
            raise ValueError(f"{table} has stale/orphan sources; archive explicitly before importing")
    missing_quotes = conn.execute("""SELECT COUNT(*) FROM public.graph_relation_evidence e
        JOIN public.chunks c ON c.id=e.chunk_id WHERE strpos(c.text,e.quote)=0""").fetchone()[0]
    if missing_quotes:
        raise ValueError("legacy evidence quotes no longer match source text")
    for quote, recorded_hash in conn.execute("SELECT quote,quote_sha256 FROM public.graph_relation_evidence"):
        if sha256(quote.encode("utf-8")).hexdigest() != recorded_hash:
            raise ValueError("legacy evidence quote hash is inconsistent")
    return dimensions[0][0]


def _copy_legacy(conn, corpus_id: UUID, graph_id: UUID) -> None:
    conn.execute("""INSERT INTO rag_versions.chunks
        (corpus_id,chunk_key,legacy_chunk_id,source_url,source_title,chunk_index,text,content_hash,
         heading_path,token_count,embedding,embedding_dimension,source_created_at,source_updated_at)
        SELECT %s,'legacy:'||id::text,id,source_url,source_title,chunk_index,text,content_hash,
        heading_path,token_count,embedding,vector_dims(embedding),created_at,updated_at FROM public.chunks""", (corpus_id,))
    conn.execute("""INSERT INTO rag_versions.entities SELECT %s,id,name,kind FROM public.graph_entities""", (graph_id,))
    conn.execute("""INSERT INTO rag_versions.relations SELECT %s,id,source_id,target_id,kind FROM public.graph_relations""", (graph_id,))
    conn.execute("""INSERT INTO rag_versions.extractions
        SELECT %s,%s,c.chunk_key,x.content_hash,x.extractor_version,x.relationship_count,x.extracted_at
        FROM public.graph_extractions x JOIN rag_versions.chunks c
        ON c.corpus_id=%s AND c.legacy_chunk_id=x.chunk_id""", (graph_id,corpus_id,corpus_id))
    conn.execute("""INSERT INTO rag_versions.evidence
        SELECT %s,%s,e.relation_id,c.chunk_key,e.quote,e.quote_sha256,e.review_status,
        e.reviewed_by,e.reviewed_at,e.review_reason,e.qualification FROM public.graph_relation_evidence e
        JOIN rag_versions.chunks c ON c.corpus_id=%s AND c.legacy_chunk_id=e.chunk_id""", (graph_id,corpus_id,corpus_id))
    conn.execute("""INSERT INTO rag_versions.mentions
        SELECT %s,%s,m.entity_id,c.chunk_key,m.content_hash,m.origin,m.linker_version
        FROM public.graph_entity_mentions m JOIN rag_versions.chunks c
        ON c.corpus_id=%s AND c.legacy_chunk_id=m.chunk_id""", (graph_id,corpus_id,corpus_id))
    conn.execute("""INSERT INTO rag_versions.reviews
        SELECT %s,'legacy:'||h.id::text,h.id,h.relation_id,c.chunk_key,h.quote_sha256,h.review_status,
        h.reviewer,h.reason,h.qualification,h.recorded_at,h.origin FROM public.graph_review_history h
        JOIN rag_versions.chunks c ON c.corpus_id=%s AND c.legacy_chunk_id=h.chunk_id""", (graph_id,corpus_id))


def verify_snapshot(corpus_id: UUID, graph_id: UUID, *, conn=None) -> dict:
    if conn is None:
        with get_conn() as connection:
            return verify_snapshot(corpus_id, graph_id, conn=connection)
    row = conn.execute("""SELECT g.corpus_id,c.manifest,g.manifest,c.status,g.status,
        g.aliases,c.embedding_dimension,c.metadata,g.metadata
        FROM rag_versions.graphs g JOIN rag_versions.corpora c ON c.id=g.corpus_id
        WHERE g.id=%s AND c.id=%s""", (graph_id,corpus_id)).fetchone()
    if row is None:
        raise ValueError("corpus/graph snapshot pair does not exist")
    if row[3] != "sealed" or row[4] != "sealed":
        raise ValueError("snapshot verification requires sealed corpus and graph versions")
    actual = data_manifest(conn, corpus_id=corpus_id, graph_id=graph_id)
    if row[1] != {"chunks": actual["chunks"]} or row[2] != actual:
        raise ValueError("snapshot data differs from its recorded manifest")
    return {"corpus_id":str(corpus_id),"graph_id":str(graph_id),"manifest":actual,
            "corpus_status":row[3],"graph_status":row[4],"serving_cutover":False,
            "aliases_sha256":fingerprint(row[5]),"embedding_dimension":row[6],
            "corpus_metadata_sha256":fingerprint(row[7]),"graph_metadata_sha256":fingerprint(row[8]),
            "quality_approved":row[8].get("quality_approved",False)}


def snapshot_legacy(name: str) -> dict:
    name = name.strip()
    if not name.strip() or len(name) > 120:
        raise ValueError("snapshot name must contain 1-120 characters")
    from app.graph_retrieval import ALIASES

    aliases = [alias.model_dump() for alias in ALIASES]
    tooling = experiment_metadata()
    init_schema()
    with get_conn() as conn:
        conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        conn.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", ("rag_versions/snapshot/"+name,))
        dimension = _check_legacy_sources(conn)
        source = data_manifest(conn)
        existing = conn.execute("SELECT id,corpus_id,status,aliases FROM rag_versions.graphs WHERE name=%s", (name,)).fetchone()
        if existing:
            if existing[2] != "sealed" or existing[3] != aliases:
                raise ValueError("snapshot label is already used by different/draft configuration")
            result = verify_snapshot(existing[1], existing[0], conn=conn)
            if result["manifest"] != source:
                raise ValueError("legacy data changed; use a new snapshot label")
            return {**result,"name":name,"reused":True}
        if conn.execute("SELECT 1 FROM rag_versions.corpora WHERE name=%s", (name,)).fetchone():
            raise ValueError("snapshot label is already used by a corpus")
        corpus_id, graph_id = uuid4(), uuid4()
        metadata = {"purpose":"legacy_baseline_snapshot","schema_version":1,"quality_approved":False,
                    "chunk_key_scheme":"version-qualified legacy integer ID",
                    "embedding_model":tooling["retrieval"]["configured_embedding_model"],
                    "embedding_provider_revision":"not recorded; stored vectors are preserved",
                    "tooling":tooling,"ddl_sha256":SCHEMA_SHA256}
        metadata["source_extractor_versions"] = [row[0] for row in conn.execute(
            "SELECT DISTINCT extractor_version FROM public.graph_extractions ORDER BY extractor_version"
        ).fetchall()]
        conn.execute("""INSERT INTO rag_versions.corpora(id,name,embedding_dimension,metadata)
            VALUES (%s,%s,%s,%s)""", (corpus_id,name,dimension,Jsonb(metadata)))
        conn.execute("""INSERT INTO rag_versions.graphs(id,name,corpus_id,metadata,aliases)
            VALUES (%s,%s,%s,%s,%s)""", (graph_id,name,corpus_id,Jsonb(metadata),Jsonb(aliases)))
        stored = conn.execute("SELECT metadata,aliases FROM rag_versions.graphs WHERE id=%s",(graph_id,)).fetchone()
        if stored != (metadata,aliases):
            raise ValueError("snapshot recipe/alias roundtrip verification failed")
        _copy_legacy(conn,corpus_id,graph_id)
        copied = data_manifest(conn,corpus_id=corpus_id,graph_id=graph_id)
        if copied != source:
            raise ValueError("legacy snapshot copy failed count/content verification")
        conn.execute("UPDATE rag_versions.corpora SET manifest=%s,status='sealed',sealed_at=NOW() WHERE id=%s",
                     (Jsonb({"chunks":source["chunks"]}),corpus_id))
        conn.execute("UPDATE rag_versions.graphs SET manifest=%s,status='sealed',sealed_at=NOW() WHERE id=%s",
                     (Jsonb(source),graph_id))
        result = verify_snapshot(corpus_id,graph_id,conn=conn)
        return {**result,"name":name,"reused":False}
