"""Validated graph sealing and pinned bundles; no legacy-reader cutover."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from threading import Lock
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict

from app.db import get_conn
from app.experiments import fingerprint
from app.graph import Entity, READABLE_EXTRACTOR_VERSIONS, entity_id, relationship_id, Relationship, valid_relation_roles
from app.graph_drafts import require_draft
from app.graph_jobs import init_jobs_schema
from app.graph_mentions import LINKER_VERSION, contains_name
from app.index_versions import data_manifest, verify_snapshot


BUNDLE_SQL = (Path(__file__).parent / 'sql' / 'serving_bundles.sql').read_text(encoding='utf-8')
BUNDLE_SHA256 = sha256(BUNDLE_SQL.encode()).hexdigest()
PRIOR_BUNDLE_SHA256 = '998929a344cc96eae97d20d535dfd95d53852bd255c627c78b6b0f4b95f3bf2d'
_BUNDLE_INDEX_MIGRATION_SQL = (
    "CREATE INDEX IF NOT EXISTS bundle_events_channel_bundle_idx "
    "ON rag_versions.bundle_events (channel, bundle_id);"
)
_BUNDLE_CACHE: dict[UUID, PinnedBundle] = {}
_BUNDLE_CACHE_LOCK = Lock()


SUPPORTED_EMBEDDERS: dict[str, dict] = {
    'text-embedding-3-small': {'dimensions': (1536,), 'provider': 'openai'},
    'microsoft/harrier-oss-v1-0.6b': {
        'dimensions': (1024,),
        'provider': 'sentence_transformers',
        'revision': 'f9b9dc8d367d443f2479d27aa5d8d2850c0774ee',
        'query_prompt_name': 'web_search_query',
        'doc_prompt_name': None,
    },
}


class ReaderSettings(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)

    storage_schema: str = 'rag_versions/v1'
    algorithm_revision: int = 1
    embedding_model: str = 'text-embedding-3-small'
    embedding_dimension: int = 1536
    reranker_model: str = 'BAAI/bge-reranker-v2-m3'
    candidate_n: int = 30
    max_seeds: int = 8
    max_hops: int = 2
    max_edges: int = 64
    max_linked_candidates: int = 1000
    rrf_constant: int = 60
    exclude_path_substrings: tuple[str, ...] = ()


def is_supported_reader(reader: ReaderSettings) -> bool:
    spec = SUPPORTED_EMBEDDERS.get(reader.embedding_model)
    if not spec or reader.embedding_dimension not in spec['dimensions']:
        return False
    baseline = ReaderSettings(
        embedding_model=reader.embedding_model,
        embedding_dimension=reader.embedding_dimension,
    )
    return reader == baseline


class PinnedBundle(BaseModel):
    model_config = ConfigDict(extra='forbid', frozen=True)

    id: UUID
    corpus_id: UUID
    graph_id: UUID
    specification_sha256: str
    alias_sha256: str
    aliases_json: str
    review_revision: str
    read_set_sha256: str
    reader: ReaderSettings
    channel: str | None = None
    generation: int | None = None


def init_bundle_schema() -> None:
    init_jobs_schema()
    with get_conn() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('rag_versions/bundle-schema'))")
        marker = conn.execute("SELECT value FROM rag_versions.schema_meta WHERE key='bundle_ddl_sha256'").fetchone()
        exists = conn.execute("SELECT to_regclass('rag_versions.serving_bundles')").fetchone()[0]
        if marker or exists:
            if marker is not None and exists is not None and marker[0] == BUNDLE_SHA256:
                return
            if marker is not None and exists is not None and marker[0] == PRIOR_BUNDLE_SHA256:
                conn.execute(_BUNDLE_INDEX_MIGRATION_SQL)
                conn.execute("UPDATE rag_versions.schema_meta SET value=%s WHERE key='bundle_ddl_sha256'", (BUNDLE_SHA256,))
                return
            raise ValueError('unrecognized bundle schema; explicit migration required')
        conn.execute(BUNDLE_SQL)
        conn.execute("INSERT INTO rag_versions.schema_meta VALUES('bundle_ddl_sha256',%s)", (BUNDLE_SHA256,))


def _json_value(value):
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_value(item) for key, item in value.items()}
    return value


def _record_rows(conn, table: str, identity: UUID):
    if table == 'chunks':
        query = """SELECT chunk_key,legacy_chunk_id,source_url,source_title,chunk_index,text,content_hash,
            heading_path,token_count,embedding::text,embedding_dimension,source_created_at,source_updated_at
            FROM rag_versions.chunks WHERE corpus_id=%s ORDER BY chunk_key"""
    else:
        columns = {
            'entities': 'entity_id,name,kind',
            'relations': 'relation_id,source_id,target_id,kind',
            'extractions': 'corpus_id,chunk_key,content_hash,extractor_version,relationship_count,extracted_at',
            'evidence': 'corpus_id,relation_id,chunk_key,quote,quote_sha256,review_status,reviewed_by,reviewed_at,review_reason,qualification',
            'mentions': 'corpus_id,entity_id,chunk_key,content_hash,origin,linker_version',
            'reviews': 'event_key,legacy_review_id,relation_id,chunk_key,quote_sha256,review_status,reviewer,reason,qualification,recorded_at,origin',
            'jobs': 'job_key,corpus_id,chunk_key,content_hash,kind,recipe,input_sha256,input_data,state,attempts,max_attempts,lease_token,lease_owner,lease_until,output,error_kind,history,created_at',
        }[table]
        order = {'evidence':'relation_id,chunk_key,quote_sha256', 'mentions':'entity_id,chunk_key,origin',
                 'extractions':'chunk_key'}.get(table, '1')
        query = f'SELECT {columns} FROM rag_versions.{table} WHERE graph_id=%s ORDER BY {order}'
    options={} if conn.autocommit else {'name':'bundle_records_'+uuid4().hex}
    with conn.cursor(**options) as cursor:
        if options:cursor.itersize=256
        cursor.execute(query,(identity,))
        for row in cursor:yield _json_value(row)


def _records(conn, table: str, identity: UUID) -> list:
    return list(_record_rows(conn,table,identity))


def _source_manifest(conn, corpus_id: UUID):
    digest=sha256();digest.update(b'[');count=0;sources={}
    for row in _record_rows(conn,'chunks',corpus_id):
        if count:digest.update(b', ')
        digest.update(json.dumps(row,sort_keys=True,ensure_ascii=False,allow_nan=False).encode())
        count+=1
        sources[row[0]]={index:row[index] for index in (3,5,6,7)}
    digest.update(b']')
    return sources,{'count':count,'sha256':digest.hexdigest()}


def _state(conn, graph_id: UUID) -> dict:
    row = conn.execute('''SELECT g.corpus_id,g.status,g.metadata,g.aliases,c.status,c.metadata,
        c.embedding_dimension,c.manifest FROM rag_versions.graphs g
        JOIN rag_versions.corpora c ON c.id=g.corpus_id WHERE g.id=%s''', (graph_id,)).fetchone()
    if row is None or row[4] != 'sealed':
        raise ValueError('graph must pin an existing sealed corpus')
    corpus_id, status, metadata, aliases, _, corpus_metadata, dimension, corpus_manifest = row
    manifest = data_manifest(conn, corpus_id=corpus_id, graph_id=graph_id)
    if corpus_manifest != {'chunks': manifest['chunks']}:
        raise ValueError('corpus differs from its sealed manifest')
    from app.graph_retrieval import EntityAliases

    parsed_aliases = [EntityAliases.model_validate(item) for item in aliases]
    if [item.model_dump() for item in parsed_aliases] != aliases:
        raise ValueError('alias snapshot is not canonical')
    sources,chunk_manifest=_source_manifest(conn,corpus_id)
    collections = {table: _records(conn, table, graph_id)
                   for table in ('entities','relations','extractions','evidence','mentions','reviews','jobs')}
    entities = {}
    for identity, name, kind in collections['entities']:
        entity = Entity(name=name, kind=kind)
        if entity_id(entity) != identity:
            raise ValueError('entity identity does not match its typed name')
        entities[identity] = entity
    for relation_id, source, target, kind in collections['relations']:
        relation = Relationship(source=entities[source], target=entities[target], kind=kind,
                                evidence_quote='Identity validation only')
        if relationship_id(relation) != relation_id:
            raise ValueError('relation identity does not match its typed endpoints')
    relations = {relation[0]: relation for relation in collections['relations']}
    for evidence in collections['evidence']:
        _, relation_id, key, quote, quote_hash, review_status, *_ = evidence
        if quote not in sources[key][5] or sha256(quote.encode()).hexdigest() != quote_hash:
            raise ValueError('evidence quote/hash differs from its frozen source')
        relation = relations[relation_id]
        if review_status == 'accepted' and not valid_relation_roles(
            relation[3], entities[relation[1]].kind, entities[relation[2]].kind
        ):
            raise ValueError('accepted evidence has invalid relation roles')
    for _, identity, key, content_hash, origin, _ in collections['mentions']:
        source = sources[key]
        entity = entities[identity]
        body = '\n'.join(line for line in source[5].splitlines() if not line.startswith(('[Page:','[Section:')))
        topic = source[3] or (source[7][0] if source[7] else '')
        if content_hash != source[6] or entity.kind == 'value':
            raise ValueError('source link has wrong content hash or entity role')
        if origin == 'literal' and not contains_name(body, entity):
            raise ValueError('literal link is absent from frozen source body')
        if origin == 'topic' and (entity.kind != 'concept' or not topic or entity_id(Entity(name=topic,kind='concept')) != identity or not contains_name(source[5], entity)):
            raise ValueError('topic link differs from frozen source metadata')
    qualified = {table: {'count': len(records), 'sha256': fingerprint(records)}
                  for table, records in collections.items()}
    qualified['chunks']=chunk_manifest
    effective = {'evidence': [record for record in collections['evidence'] if record[5] == 'accepted'],
                 'mentions': collections['mentions']}
    review_revision = fingerprint({'evidence': collections['evidence'], 'history': collections['reviews']})
    revision = fingerprint({'qualified': qualified, 'aliases': aliases, 'review_revision': review_revision,
                            'metadata': {key:value for key,value in metadata.items() if key != 'seal'}})
    return {'corpus_id': str(corpus_id), 'graph_id': str(graph_id), 'status': status,
            'manifest': manifest, 'qualified_manifest': qualified, 'revision': revision,
            'review_revision': review_revision, 'read_set_sha256': fingerprint(effective),
            'alias_sha256': fingerprint(aliases), 'aliases': aliases, 'metadata': metadata,
            'corpus_metadata': corpus_metadata, 'embedding_dimension': dimension,
            'job_keys': [record[0] for record in collections['jobs']],
            'incomplete_jobs': [record[0] for record in collections['jobs'] if record[8] != 'completed'],
            'extractor_versions': sorted({record[3] for record in collections['extractions']}),
            'linker_versions': sorted({record[5] for record in collections['mentions']}),
            'quality_approved': metadata.get('quality_approved') is True}


def inspect_graph(graph_id: UUID) -> dict:
    with get_conn() as conn:
        conn.execute('SELECT id FROM rag_versions.graphs WHERE id=%s FOR UPDATE', (graph_id,))
        return _state(conn, graph_id)


def seal_graph(graph_id: UUID, *, expected_revision: str, expected_job_keys: list[str]) -> dict:
    with get_conn() as conn:
        require_draft(conn, graph_id)
        state = _state(conn, graph_id)
        if state['revision'] != expected_revision:
            raise ValueError('draft changed since inspection; inspect before sealing again')
        if len(expected_job_keys) != len(set(expected_job_keys)) or sorted(expected_job_keys) != state['job_keys']:
            raise ValueError('intended job manifest does not match draft jobs')
        if state['incomplete_jobs']:
            raise ValueError('all intended jobs must be completed before sealing')
        seal = {key: state[key] for key in ('revision','qualified_manifest','review_revision','read_set_sha256','alias_sha256','job_keys')}
        seal['validation_version'] = 1
        metadata = {**state['metadata'], 'seal': seal, 'quality_approved': False}
        conn.execute("""UPDATE rag_versions.graphs SET status='sealed',sealed_at=NOW(),metadata=%s,manifest=%s
            WHERE id=%s""", (Jsonb(metadata),Jsonb(state['manifest']),graph_id))
        verify_snapshot(UUID(state['corpus_id']),graph_id,conn=conn)
        return {'graph_id':str(graph_id), 'status':'sealed', 'seal':seal, 'quality_approved':False,
                'serving_cutover':False}


def _specification(conn, graph_id: UUID, reader: ReaderSettings) -> dict:
    if not is_supported_reader(reader):
        raise ValueError('reader settings are not supported by this implementation')
    state = _state(conn, graph_id)
    if state['status'] != 'sealed':
        raise ValueError('bundle requires a sealed graph')
    verify_snapshot(UUID(state['corpus_id']),graph_id,conn=conn)
    if state['incomplete_jobs']:
        raise ValueError('sealed graph contains incomplete jobs')
    if state['extractor_versions'] and not set(state['extractor_versions']) <= set(READABLE_EXTRACTOR_VERSIONS):
        raise ValueError('unsupported extractor recipe; explicit reader migration required')
    if not set(state['linker_versions']) <= {LINKER_VERSION}:
        raise ValueError('unsupported source-link recipe')
    seal = state['metadata'].get('seal')
    if seal and seal.get('validation_version') != 1:
        raise ValueError('unsupported graph seal validation version')
    if seal and any(seal.get(key) != state[key] for key in ('revision','qualified_manifest','review_revision','read_set_sha256','alias_sha256','job_keys')):
        raise ValueError('sealed graph differs from its validation receipt')
    if not seal and state['metadata'].get('purpose') != 'legacy_baseline_snapshot':
        raise ValueError('sealed graph lacks a supported validation receipt')
    if state['embedding_dimension'] != reader.embedding_dimension or state['corpus_metadata'].get('embedding_model') != reader.embedding_model:
        raise ValueError('corpus embedding namespace is incompatible with reader')
    return {'version':1, 'corpus_id':state['corpus_id'], 'graph_id':str(graph_id),
            'reader':reader.model_dump(mode='json'), 'aliases':state['aliases'], 'legacy_manifest':state['manifest'],
            'alias_sha256':state['alias_sha256'], 'review_revision':state['review_revision'],
            'read_set_sha256':state['read_set_sha256'], 'qualified_manifest':state['qualified_manifest'],
            'corpus_metadata_sha256':fingerprint(state['corpus_metadata']),
            'graph_metadata_sha256':fingerprint(state['metadata']),
            'extractor_versions':state['extractor_versions'], 'linker_versions':state['linker_versions'],
            'quality_approved':state['quality_approved']}


def create_bundle(name: str, graph_id: UUID, *, reader: ReaderSettings | None = None) -> dict:
    name = name.strip()
    if not name or len(name) > 120:
        raise ValueError('bundle name must contain 1-120 characters')
    init_bundle_schema()
    with get_conn() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('rag_versions/bundles'))")
        specification = _specification(conn,graph_id,reader or ReaderSettings())
        digest = fingerprint(specification)
        existing = conn.execute('SELECT id,name,specification_sha256 FROM rag_versions.serving_bundles WHERE name=%s OR specification_sha256=%s', (name,digest)).fetchall()
        if existing:
            if len(existing) != 1 or existing[0][1:] != (name,digest):
                raise ValueError('bundle name or specification already belongs to a different registration')
            return {'bundle_id':str(existing[0][0]), 'reused':True, 'serving_cutover':False}
        identity = uuid4()
        conn.execute('INSERT INTO rag_versions.serving_bundles(id,name,corpus_id,graph_id,specification,specification_sha256) VALUES(%s,%s,%s,%s,%s,%s)',
                     (identity,name,UUID(specification['corpus_id']),graph_id,Jsonb(specification),digest))
        return {'bundle_id':str(identity), 'reused':False, 'serving_cutover':False}


def _resolve(conn, bundle_id: UUID) -> PinnedBundle:
    import json

    row = conn.execute('SELECT corpus_id,graph_id,specification,specification_sha256 FROM rag_versions.serving_bundles WHERE id=%s',(bundle_id,)).fetchone()
    if row is None:
        raise ValueError('bundle does not exist')
    corpus_id, graph_id, specification, digest = row
    reader = ReaderSettings.model_validate_json(json.dumps(specification['reader']))
    registry = conn.execute('''SELECT g.status,c.status,g.aliases,g.metadata,c.metadata,c.embedding_dimension,
        g.manifest,c.manifest FROM rag_versions.graphs g JOIN rag_versions.corpora c ON c.id=g.corpus_id
        WHERE g.id=%s AND c.id=%s''',(graph_id,corpus_id)).fetchone()
    if (fingerprint(specification) != digest or not is_supported_reader(reader) or registry is None
        or specification['corpus_id'] != str(corpus_id) or specification['graph_id'] != str(graph_id)):
        raise ValueError('bundle specification differs from its compatible sealed snapshots')
    if (registry[0:2] != ('sealed','sealed') or registry[2] != specification['aliases']
        or fingerprint(registry[3]) != specification['graph_metadata_sha256']
        or fingerprint(registry[4]) != specification['corpus_metadata_sha256']
        or registry[5] != reader.embedding_dimension or registry[4].get('embedding_model') != reader.embedding_model
        or registry[6] != specification['legacy_manifest'] or registry[7] != {'chunks':specification['legacy_manifest']['chunks']}
        or not set(specification['extractor_versions']) <= set(READABLE_EXTRACTOR_VERSIONS)
        or not set(specification['linker_versions']) <= {LINKER_VERSION}
        or fingerprint(specification['aliases']) != specification['alias_sha256']):
        raise ValueError('bundle registry or reader compatibility changed')
    seal = registry[3].get('seal')
    if (seal and seal.get('validation_version') != 1) or (not seal and registry[3].get('purpose') != 'legacy_baseline_snapshot'):
        raise ValueError('bundle requires a supported graph seal or verified legacy baseline')
    if (specification['quality_approved'] != (registry[3].get('quality_approved') is True)
        or (seal and any(seal.get(key) != specification[key] for key in ('qualified_manifest','review_revision','read_set_sha256','alias_sha256')))):
        raise ValueError('bundle review revision or approval differs from sealed registry')
    return PinnedBundle(id=bundle_id,corpus_id=corpus_id,graph_id=graph_id,specification_sha256=digest,
                        alias_sha256=specification['alias_sha256'],aliases_json=json.dumps(specification['aliases'],sort_keys=True),
                        review_revision=specification['review_revision'],read_set_sha256=specification['read_set_sha256'],reader=reader)


@lru_cache(maxsize=8)
def _parse_aliases_json(aliases_json: str) -> tuple:
    from app.graph_retrieval import EntityAliases
    return tuple(EntityAliases.model_validate(row) for row in json.loads(aliases_json))


def parsed_aliases(bundle: PinnedBundle) -> tuple:
    return _parse_aliases_json(bundle.aliases_json)


def resolve_bundle(bundle_id: UUID) -> PinnedBundle:
    with _BUNDLE_CACHE_LOCK:
        cached = _BUNDLE_CACHE.get(bundle_id)
    if cached is not None:
        return cached
    with get_conn() as conn:
        pinned = _resolve(conn, bundle_id)
    with _BUNDLE_CACHE_LOCK:
        _BUNDLE_CACHE[bundle_id] = pinned
    return pinned


def _channel(channel: str) -> None:
    if channel not in ('experiment','serving'):
        raise ValueError('unknown bundle channel')


def resolve_active_bundle(*, channel: str = 'serving') -> PinnedBundle:
    _channel(channel)
    with get_conn() as conn:
        row = conn.execute(
            '''SELECT a.bundle_id, a.generation, b.specification->>'quality_approved'
               FROM rag_versions.active_bundles a
               JOIN rag_versions.serving_bundles b ON b.id = a.bundle_id
               WHERE a.channel = %s''',
            (channel,),
        ).fetchone()
        if row is None:
            raise ValueError('no active bundle; explicit activation is required')
        bundle_id, generation, approved = row
        if channel == 'serving' and approved != 'true':
            raise ValueError('unapproved active serving bundle')
        with _BUNDLE_CACHE_LOCK:
            pinned = _BUNDLE_CACHE.get(bundle_id)
        if pinned is None:
            pinned = _resolve(conn, bundle_id)
            with _BUNDLE_CACHE_LOCK:
                _BUNDLE_CACHE[bundle_id] = pinned
        return pinned.model_copy(update={'channel': channel, 'generation': generation})


def activate_bundle(bundle_id: UUID, *, expected_generation: int, reason: str,
                    channel: str = 'serving', rollback: bool = False) -> PinnedBundle:
    _channel(channel)
    if type(expected_generation) is not int or expected_generation < 0 or not isinstance(reason,str) or not 1 <= len(reason.strip()) <= 400:
        raise ValueError('activation requires a generation and a bounded reason')
    with get_conn() as conn:
        conn.execute('SELECT pg_advisory_xact_lock(hashtext(%s))', ('rag_versions/active/'+channel,))
        row = conn.execute('SELECT bundle_id,generation FROM rag_versions.active_bundles WHERE channel=%s FOR UPDATE',(channel,)).fetchone()
        previous, generation = row if row else (None,0)
        if generation != expected_generation:
            raise ValueError('active generation changed; resolve again before switching')
        pinned = _resolve(conn,bundle_id)
        specification = conn.execute('SELECT specification FROM rag_versions.serving_bundles WHERE id=%s',(bundle_id,)).fetchone()[0]
        if specification != _specification(conn,pinned.graph_id,pinned.reader):
            raise ValueError('bundle failed data validation before activation')
        approved = conn.execute('SELECT specification->>\'quality_approved\' FROM rag_versions.serving_bundles WHERE id=%s',(bundle_id,)).fetchone()[0]
        if channel == 'serving' and approved != 'true':
            raise ValueError('unapproved bundle cannot activate on the serving channel')
        if rollback and (previous is None or conn.execute('SELECT 1 FROM rag_versions.bundle_events WHERE channel=%s AND bundle_id=%s',(channel,bundle_id)).fetchone() is None):
            raise ValueError('rollback target was never active on this channel')
        if previous == bundle_id:
            return pinned.model_copy(update={'channel':channel,'generation':generation})
        conn.execute('''INSERT INTO rag_versions.active_bundles(channel,bundle_id,generation) VALUES(%s,%s,%s)
            ON CONFLICT(channel) DO UPDATE SET bundle_id=EXCLUDED.bundle_id,generation=EXCLUDED.generation''', (channel,bundle_id,generation+1))
        conn.execute('INSERT INTO rag_versions.bundle_events(id,channel,generation,previous_bundle_id,bundle_id,kind,reason) VALUES(%s,%s,%s,%s,%s,%s,%s)',
                     (uuid4(),channel,generation+1,previous,bundle_id,'rollback' if rollback else 'activate',reason.strip()))
        return pinned.model_copy(update={'channel':channel,'generation':generation+1})
