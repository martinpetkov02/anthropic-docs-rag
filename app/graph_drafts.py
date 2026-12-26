"""Draft/fork creation beside sealed graphs; no active-index changes."""
from __future__ import annotations

from uuid import UUID,uuid4
from hashlib import sha256
from pathlib import Path

from psycopg.types.json import Jsonb

from app.db import get_conn
from app.experiments import experiment_metadata,fingerprint
from app.graph import EXTRACTOR_VERSION
from app.graph_mentions import LINKER_VERSION
from app.graph_review import REVIEW_VERSION
from app.index_versions import data_manifest,init_schema,verify_snapshot


def write_recipes() -> dict:
    ddl=(Path(__file__).parent/'sql'/'versioned_jobs.sql').read_bytes()
    return {'extract':EXTRACTOR_VERSION,'link':LINKER_VERSION,'review':REVIEW_VERSION,
            'writer_protocol':fingerprint({'version':1,'job_ddl_sha256':sha256(ddl).hexdigest()})}


def require_draft(conn,graph_id: UUID) -> tuple:
    row=conn.execute('''SELECT g.corpus_id,g.metadata,g.aliases,c.status
        FROM rag_versions.graphs g JOIN rag_versions.corpora c ON c.id=g.corpus_id
        WHERE g.id=%s AND g.status='draft' FOR UPDATE OF g''',(graph_id,)).fetchone()
    if row is None or row[3]!='sealed':
        raise ValueError('writes require a graph draft pinned to a sealed corpus')
    if row[1].get('write_recipes')!=write_recipes():
        raise ValueError('draft write recipe differs from current tooling; use an explicit compatible draft')
    return row


def create_draft(name: str,corpus_id: UUID,*,fork_from: UUID | None=None) -> dict:
    name=name.strip()
    if not name or len(name)>120:
        raise ValueError('draft name must contain 1-120 characters')
    from app.graph_retrieval import ALIASES

    tooling=experiment_metadata()
    init_schema()
    with get_conn() as conn:
        conn.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ')
        conn.execute('SELECT pg_advisory_xact_lock(hashtext(%s))',('rag_versions/draft/'+name,))
        corpus=conn.execute('SELECT status FROM rag_versions.corpora WHERE id=%s',(corpus_id,)).fetchone()
        if corpus is None or corpus[0]!='sealed':
            raise ValueError('draft corpus must exist and be sealed')
        aliases=[alias.model_dump() for alias in ALIASES]
        if fork_from:
            verify_snapshot(corpus_id,fork_from,conn=conn)
            aliases=conn.execute('SELECT aliases FROM rag_versions.graphs WHERE id=%s',(fork_from,)).fetchone()[0]
        recipes=write_recipes()
        lineage=str(fork_from) if fork_from else None
        existing=conn.execute('SELECT id,status,corpus_id,metadata,aliases FROM rag_versions.graphs WHERE name=%s',(name,)).fetchone()
        if existing:
            if (existing[1]!='draft' or existing[2]!=corpus_id or existing[3].get('forked_from')!=lineage
                or existing[3].get('write_recipes')!=recipes or existing[4]!=aliases):
                raise ValueError('draft label already belongs to a different version/configuration')
            return {'graph_id':str(existing[0]),'corpus_id':str(corpus_id),'forked_from':lineage,
                    'reused':True,'status':'draft','serving_cutover':False}
        graph_id=uuid4()
        metadata={'purpose':'graph_draft','schema_version':1,'quality_approved':False,
                  'forked_from':lineage,'write_recipes':recipes,'tooling':tooling,
                  'alias_sha256':fingerprint(aliases)}
        conn.execute('INSERT INTO rag_versions.graphs(id,name,corpus_id,metadata,aliases) VALUES(%s,%s,%s,%s,%s)',
                     (graph_id,name,corpus_id,Jsonb(metadata),Jsonb(aliases)))
        if fork_from:
            copies={
                'entities':'entity_id,name,kind',
                'relations':'relation_id,source_id,target_id,kind',
                'extractions':'corpus_id,chunk_key,content_hash,extractor_version,relationship_count,extracted_at',
                'evidence':'corpus_id,relation_id,chunk_key,quote,quote_sha256,review_status,reviewed_by,reviewed_at,review_reason,qualification',
                'mentions':'corpus_id,entity_id,chunk_key,content_hash,origin,linker_version',
                'reviews':'event_key,legacy_review_id,relation_id,chunk_key,quote_sha256,review_status,reviewer,reason,qualification,recorded_at,origin',
            }
            for table,columns in copies.items():
                conn.execute(f'INSERT INTO rag_versions.{table}(graph_id,{columns}) SELECT %s,{columns} FROM rag_versions.{table} WHERE graph_id=%s',
                             (graph_id,fork_from))
            source=data_manifest(conn,corpus_id=corpus_id,graph_id=fork_from)
            copied=data_manifest(conn,corpus_id=corpus_id,graph_id=graph_id)
            if source!=copied:
                raise ValueError('fork differs from its sealed source')
        return {'graph_id':str(graph_id),'corpus_id':str(corpus_id),'forked_from':lineage,
                'status':'draft','reused':False,'serving_cutover':False}
