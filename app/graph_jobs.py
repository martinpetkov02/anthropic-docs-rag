"""Fenced draft jobs and version-qualified graph writes; no model worker loop."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path
from uuid import UUID,uuid4

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.db import get_conn
from app.experiments import fingerprint
from app.graph import Entity,GraphExtraction,entity_id,normalized_name,prose_from_chunk,validate_evidence,valid_relation_roles
from app.graph_drafts import require_draft
from app.graph_mentions import contains_name
from app.index_versions import init_schema


JOBS_SQL=(Path(__file__).parent/'sql'/'versioned_jobs.sql').read_text(encoding='utf-8')
JOBS_SHA256=sha256(JOBS_SQL.encode()).hexdigest()


def init_jobs_schema() -> None:
    init_schema()
    with get_conn() as conn:
        conn.execute("SELECT pg_advisory_xact_lock(hashtext('rag_versions/jobs-schema'))")
        marker=conn.execute("SELECT value FROM rag_versions.schema_meta WHERE key='jobs_ddl_sha256'").fetchone()
        exists=conn.execute("SELECT to_regclass('rag_versions.jobs')").fetchone()[0]
        if marker or exists:
            if marker is None or exists is None or marker[0]!=JOBS_SHA256:
                raise ValueError('unrecognized job schema; explicit migration required')
            return
        conn.execute(JOBS_SQL)
        conn.execute("INSERT INTO rag_versions.schema_meta VALUES('jobs_ddl_sha256',%s)",(JOBS_SHA256,))


def _chunk(conn,corpus_id: UUID,key: str) -> dict:
    with conn.cursor(row_factory=dict_row) as cursor:
        row=cursor.execute('SELECT * FROM rag_versions.chunks WHERE corpus_id=%s AND chunk_key=%s',(corpus_id,key)).fetchone()
    if row is None:
        raise ValueError('chunk does not belong to the draft corpus')
    return row


def _review_input(conn,graph_id: UUID,key: str) -> list[dict]:
    rows=conn.execute('''SELECT e.relation_id,e.quote_sha256,e.quote,r.kind,s.name,s.kind,t.name,t.kind,
        e.review_reason,e.qualification,e.reviewed_by,(e.reviewed_at AT TIME ZONE 'UTC')::text
        FROM rag_versions.evidence e JOIN rag_versions.relations r ON r.graph_id=e.graph_id AND r.relation_id=e.relation_id
        JOIN rag_versions.entities s ON s.graph_id=r.graph_id AND s.entity_id=r.source_id
        JOIN rag_versions.entities t ON t.graph_id=r.graph_id AND t.entity_id=r.target_id
        WHERE e.graph_id=%s AND e.chunk_key=%s AND e.review_status='pending'
        ORDER BY e.relation_id,e.quote_sha256''',(graph_id,key)).fetchall()
    fields=('relation_id','quote_sha256','quote','kind','source','source_kind','target','target_kind',
            'review_reason','qualification','reviewed_by','reviewed_at_utc')
    return [dict(zip(fields,row,strict=True)) for row in rows]


def enqueue_job(graph_id: UUID,key: str,kind: str,*,max_attempts: int=3) -> dict:
    if kind not in ('extract','link','review') or type(max_attempts) is not int or not 1<=max_attempts<=5:
        raise ValueError('invalid job kind or attempt budget')
    init_jobs_schema()
    with get_conn() as conn:
        corpus_id,metadata,_,_=require_draft(conn,graph_id)
        chunk=_chunk(conn,corpus_id,key)
        payload={}
        if kind=='review':
            payload['evidence']=_review_input(conn,graph_id,key)
            if not payload['evidence']:
                raise ValueError('chunk has no pending evidence to review')
        elif kind=='link':
            payload['entities']=[dict(zip(('name','kind'),row,strict=True)) for row in conn.execute(
                'SELECT name,kind FROM rag_versions.entities WHERE graph_id=%s ORDER BY entity_id',(graph_id,)).fetchall() if row[1]!='value']
        recipe=metadata['write_recipes'][kind]
        input_hash=fingerprint({'content_hash':chunk['content_hash'],'recipe':recipe,'input':payload})
        job_key=fingerprint({'chunk':key,'kind':kind,'recipe':recipe,'input':input_hash})
        conn.execute('''INSERT INTO rag_versions.jobs
            (graph_id,job_key,corpus_id,chunk_key,content_hash,kind,recipe,input_sha256,input_data,max_attempts)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING''',
            (graph_id,job_key,corpus_id,key,chunk['content_hash'],kind,recipe,input_hash,Jsonb(payload),max_attempts))
        with conn.cursor(row_factory=dict_row) as cursor:
            row=cursor.execute('SELECT * FROM rag_versions.jobs WHERE graph_id=%s AND job_key=%s',(graph_id,job_key)).fetchone()
        if row['max_attempts']!=max_attempts:
            raise ValueError('job already exists with a different attempt budget')
        return row


def claim_job(graph_id: UUID,worker: str,*,lease_seconds: int=300) -> dict | None:
    if not worker.strip() or type(lease_seconds) is not int or not 1<=lease_seconds<=3600:
        raise ValueError('worker/lease must be valid')
    with get_conn() as conn:
        require_draft(conn,graph_id)
        conn.execute("""UPDATE rag_versions.jobs SET state='failed',error_kind='lease_expired',
            lease_token=NULL,lease_owner=NULL,lease_until=NULL,
            history=history || jsonb_build_array(jsonb_build_object('event','attempts_exhausted','at',clock_timestamp()))
            WHERE graph_id=%s AND state='running' AND lease_until<=clock_timestamp() AND attempts>=max_attempts""",(graph_id,))
        with conn.cursor(row_factory=dict_row) as cursor:
            return cursor.execute('''WITH selected AS (
                SELECT job_key FROM rag_versions.jobs WHERE graph_id=%s AND attempts<max_attempts
                AND (state='queued' OR (state='running' AND lease_until<=clock_timestamp()))
                ORDER BY created_at,job_key LIMIT 1 FOR UPDATE SKIP LOCKED
            ) UPDATE rag_versions.jobs j SET state='running',attempts=attempts+1,
                lease_token=%s,lease_owner=%s,lease_until=clock_timestamp()+%s*interval '1 second',error_kind=NULL,
                history=history || jsonb_build_array(jsonb_build_object('event','claimed','at',clock_timestamp(),'worker',%s::text,'attempt',attempts+1))
                FROM selected WHERE j.graph_id=%s AND j.job_key=selected.job_key RETURNING j.*''',
                (graph_id,uuid4(),worker,lease_seconds,worker,graph_id)).fetchone()


def _entity(conn,graph_id: UUID,entity: Entity) -> str:
    identity=entity_id(entity)
    conn.execute('INSERT INTO rag_versions.entities VALUES(%s,%s,%s,%s) ON CONFLICT DO NOTHING',
                 (graph_id,identity,normalized_name(entity.name),entity.kind))
    return identity


def _apply_extraction(conn,job: dict,chunk: dict,result: dict) -> None:
    extraction=GraphExtraction.model_validate(result)
    validate_evidence(extraction,chunk['text'])
    validate_evidence(extraction,prose_from_chunk(chunk['text']))
    existing=conn.execute('SELECT extractor_version FROM rag_versions.extractions WHERE graph_id=%s AND chunk_key=%s',
                          (job['graph_id'],job['chunk_key'])).fetchone()
    if existing:
        raise ValueError('extraction already exists; use a clean draft instead of replacing reviewed evidence')
    conn.execute('INSERT INTO rag_versions.extractions VALUES(%s,%s,%s,%s,%s,%s,NOW())',
                 (job['graph_id'],job['corpus_id'],job['chunk_key'],job['content_hash'],job['recipe'],len(extraction.relationships)))
    for relation in extraction.relationships:
        source=_entity(conn,job['graph_id'],relation.source)
        target=_entity(conn,job['graph_id'],relation.target)
        identity=fingerprint({'source':source,'kind':relation.kind,'target':target})
        conn.execute('INSERT INTO rag_versions.relations VALUES(%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING',
                     (job['graph_id'],identity,source,target,relation.kind))
        conn.execute('''INSERT INTO rag_versions.evidence
            (graph_id,corpus_id,relation_id,chunk_key,quote,quote_sha256,review_status,review_reason,qualification)
            VALUES(%s,%s,%s,%s,%s,%s,'pending','','') ON CONFLICT DO NOTHING''',
            (job['graph_id'],job['corpus_id'],identity,job['chunk_key'],relation.evidence_quote,sha256(relation.evidence_quote.encode()).hexdigest()))


def _apply_links(conn,job: dict,chunk: dict,result: dict) -> None:
    links=result.get('links')
    if not isinstance(links,list) or len(links)>1000:
        raise ValueError('link result must be a bounded list')
    body='\n'.join(line for line in chunk['text'].splitlines() if not line.startswith(('[Page:','[Section:')))
    catalog={entity_id(Entity.model_validate(row)) for row in job['input_data']['entities']}
    for link in links:
        entity=Entity.model_validate({key:link[key] for key in ('name','kind')})
        origin=link['origin']
        if entity.kind=='value' or origin not in ('literal','topic'):
            raise ValueError('invalid source-link role')
        if origin=='topic':
            topic=chunk['source_title'] or (chunk['heading_path'][0] if chunk['heading_path'] else None)
            if entity.kind!='concept' or normalized_name(entity.name)!=normalized_name(topic or '') or not contains_name(chunk['text'],entity):
                raise ValueError('topic does not match source metadata')
        elif entity_id(entity) not in catalog or not contains_name(body,entity):
            raise ValueError('literal name is absent from the captured catalog/source body')
        identity=_entity(conn,job['graph_id'],entity)
        conn.execute('INSERT INTO rag_versions.mentions VALUES(%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING',
                     (job['graph_id'],job['corpus_id'],identity,job['chunk_key'],job['content_hash'],origin,job['recipe']))


def _apply_reviews(conn,job: dict,result: dict) -> None:
    current=_review_input(conn,job['graph_id'],job['chunk_key'])
    if current!=job['input_data']['evidence']:
        raise ValueError('review evidence changed since enqueue; enqueue a new review job')
    decisions=result.get('decisions')
    if not isinstance(decisions,list) or len(decisions)!=len(current):
        raise ValueError('review must cover every captured evidence item')
    expected={(row['relation_id'],row['quote_sha256']):row for row in current}
    seen=set()
    for item in decisions:
        key=(item['relation_id'],item['quote_sha256'])
        if key not in expected or key in seen or item['status'] not in ('accepted','rejected','pending'):
            raise ValueError('review contains duplicate/unknown items or invalid status')
        if not isinstance(item.get('reason'),str) or not item['reason'].strip() or len(item['reason'])>400:
            raise ValueError('review reason must contain 1-400 characters')
        qualification=item.get('qualification','')
        if not isinstance(qualification,str) or len(qualification)>400:
            raise ValueError('review qualification must be a bounded string')
        row=expected[key]
        if item['status']=='accepted' and not valid_relation_roles(row['kind'],row['source_kind'],row['target_kind']):
            raise ValueError('cannot approve invalid entity roles')
        seen.add(key)
        reviewer='job-review/'+job['recipe']
        conn.execute('''UPDATE rag_versions.evidence SET review_status=%s,reviewed_by=%s,reviewed_at=NOW(),review_reason=%s,qualification=%s
            WHERE graph_id=%s AND chunk_key=%s AND relation_id=%s AND quote_sha256=%s''',
            (item['status'],reviewer,item['reason'],qualification,job['graph_id'],job['chunk_key'],*key))
        event=fingerprint({'job':job['job_key'],'relation':key})
        conn.execute('''INSERT INTO rag_versions.reviews
            (graph_id,event_key,relation_id,chunk_key,quote_sha256,review_status,reviewer,reason,qualification,recorded_at,origin)
            VALUES(%s,%s,%s,%s,%s,%s,%s,%s,%s,NOW(),'versioned_job')''',
            (job['graph_id'],event,key[0],job['chunk_key'],key[1],item['status'],reviewer,item['reason'],qualification))


def _leased_job(conn,graph_id: UUID,key: str,token: UUID) -> dict:
    with conn.cursor(row_factory=dict_row) as cursor:
        row=cursor.execute('''SELECT *,lease_until>clock_timestamp() AS lease_valid FROM rag_versions.jobs
            WHERE graph_id=%s AND job_key=%s FOR UPDATE''',(graph_id,key)).fetchone()
    if row is None or row['lease_token']!=token:
        raise ValueError('job lease is missing or superseded')
    if row['state']=='completed':
        return row
    if row['state']!='running' or not row['lease_valid']:
        raise ValueError('job is not running under a valid lease')
    return row


def finish_job(graph_id: UUID,key: str,token: UUID,result: dict) -> None:
    with get_conn() as conn:
        _,metadata,_,_=require_draft(conn,graph_id)
        job=_leased_job(conn,graph_id,key,token)
        if job['state']=='completed':
            if job['output']!=result:
                raise ValueError('completed job cannot be replaced by different output')
            return
        if metadata['write_recipes'][job['kind']]!=job['recipe']:
            raise ValueError('job recipe no longer matches draft')
        chunk=_chunk(conn,job['corpus_id'],job['chunk_key'])
        expected_input=fingerprint({'content_hash':chunk['content_hash'],'recipe':job['recipe'],'input':job['input_data']})
        if expected_input!=job['input_sha256']:
            raise ValueError('job input differs from its recorded fingerprint')
        if job['kind']=='extract':
            _apply_extraction(conn,job,chunk,result)
        elif job['kind']=='link':
            _apply_links(conn,job,chunk,result)
        else:
            _apply_reviews(conn,job,result)
        completed=conn.execute("""UPDATE rag_versions.jobs SET state='completed',output=%s,
            history=history || jsonb_build_array(jsonb_build_object('event','completed','at',clock_timestamp()))
            WHERE graph_id=%s AND job_key=%s AND state='running' AND lease_token=%s
            AND lease_until>clock_timestamp() RETURNING job_key""",(Jsonb(result),graph_id,key,token)).fetchone()
        if completed is None:
            raise ValueError('job lease expired during output application; output rolled back')


def fail_job(graph_id: UUID,key: str,token: UUID,error_kind: str) -> None:
    if not error_kind.strip() or len(error_kind)>120:
        raise ValueError('record a short error category, not raw secret-bearing exception text')
    with get_conn() as conn:
        require_draft(conn,graph_id)
        job=_leased_job(conn,graph_id,key,token)
        if job['state']=='completed':
            raise ValueError('completed job cannot be failed')
        conn.execute("""UPDATE rag_versions.jobs SET state='failed',error_kind=%s,
            history=history || jsonb_build_array(jsonb_build_object('event','failed','at',clock_timestamp(),'kind',%s::text))
            WHERE graph_id=%s AND job_key=%s""",(error_kind,error_kind,graph_id,key))


def retry_job(graph_id: UUID,key: str) -> None:
    with get_conn() as conn:
        require_draft(conn,graph_id)
        result=conn.execute("""UPDATE rag_versions.jobs SET state='queued',lease_token=NULL,lease_owner=NULL,lease_until=NULL,
            history=history || jsonb_build_array(jsonb_build_object('event','retry_requested','at',clock_timestamp()))
            WHERE graph_id=%s AND job_key=%s AND state='failed' AND attempts<max_attempts RETURNING job_key""",(graph_id,key)).fetchone()
        if result is None:
            raise ValueError('job is not failed or has exhausted its attempt budget')
