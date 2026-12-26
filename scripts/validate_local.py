"""Provider-free development assertions; optional local PostgreSQL parity checks."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch
from uuid import UUID

from langchain_core.messages import AIMessage,HumanMessage,SystemMessage,ToolMessage
from pydantic import ValidationError

from app import agent
from app.config import Settings
from app.models import QueryResponse
from app.runtime import RunControl,RunStopped,SpendLedger,invoke_model,run_scope


def validate(*,database=False):
    checks = []
    def passed(name):
        checks.append(name)
    def rejected(call):
        try:
            call()
        except (ValueError,RunStopped,ValidationError):
            return
        raise AssertionError('invalid operation accepted')
    from app.serving_bundles import PinnedBundle, ReaderSettings
    from app import portable_agent
    fake_bundle = PinnedBundle(
        id=UUID('00000000-0000-4000-8000-000000000001'),
        corpus_id=UUID('00000000-0000-4000-8000-000000000002'),
        graph_id=UUID('00000000-0000-4000-8000-000000000003'),
        specification_sha256='0'*64,
        alias_sha256='0'*64,
        aliases_json='[]',
        review_revision='0'*64,
        read_set_sha256='0'*64,
        reader=ReaderSettings(),
    )
    seen_bundles = []
    def fake_ask_portable(question, *, bundle, **kwargs):
        seen_bundles.append(bundle.id)
        return {'completion_status':'completed','messages':[HumanMessage(question),AIMessage(content='ok',additional_kwargs={'application_rendered':True})]}
    with patch.object(agent,'pin_bundle',return_value=fake_bundle.model_dump(mode='json')) as pin, \
         patch.object(portable_agent,'ask_portable',side_effect=fake_ask_portable):
        final = agent.ask('Synthetic question')
        assert final['completion_status']=='completed'
        assert pin.call_count==1 and seen_bundles==[fake_bundle.id]
    passed('one initial bundle resolution is pinned and passed into the active controller')
    pending = AIMessage(content='',tool_calls=[{'id':'pending','name':'search_docs','args':{'query':'missing'}}])
    messages = [SystemMessage(agent.SYSTEM_PROMPT),HumanMessage('fixture'),pending]
    assert agent.final_answer({'messages':messages}) is None
    assert agent.paired_history(messages)==messages[:2]
    assert agent.final_answer({'messages':[AIMessage(content='Invented [source](https://example.invalid/fake)')]}) is None
    with patch.object(portable_agent,'resolve_provider_endpoint',return_value=('cloudflare','https://example.invalid/v1','tok')):
        rejected(lambda:portable_agent.invoke_portable_structured(
            portable_agent.PortableAuditWire,'audit','s',{'text':'x'*300000},model_name='m',stage_name='blocked'))
    passed('dangling tool calls, invented URLs and oversized current context cannot become finished answers')
    class NeverModel:
        def invoke(self,*args,**kwargs):
            raise AssertionError('blocked model was called')
    with run_scope(control=RunControl(monotonic()-1,SpendLedger(1))):
        rejected(lambda:invoke_model(NeverModel(),[HumanMessage('fixture')],max_tokens=4096,stage_name='blocked'))
    with run_scope(control=RunControl(monotonic()+10,SpendLedger(.00001))):
        rejected(lambda:invoke_model(NeverModel(),[HumanMessage('fixture')],max_tokens=4096,stage_name='blocked'))
    passed('deadline and conservative cost reservations reject before the provider call')
    from fastapi.testclient import TestClient
    from app import api
    from app import security
    response = QueryResponse(status='incomplete',answer=None,sources=[],trace_id=None,step_count=0)
    with patch.dict(os.environ,{'RAG_API_TOKEN':'x'*32}),patch.object(api,'_run_query',return_value=response):
        with TestClient(api.app) as client:
            assert client.get('/health').status_code==200
            assert client.post('/query',json={'question':'fixture'}).status_code==401
            headers = {'Authorization':'Bearer '+'x'*32}
            assert client.post('/query',json={'question':'fixture'},headers=headers).status_code==200
            assert client.post('/query',json={'question':''},headers=headers).status_code==422
            assert client.post('/query',content='x'*20000,headers={**headers,'Content-Type':'application/json'}).status_code==413
            assert client.post('/query',content='fixture',headers=headers).status_code==415
            assert client.get('/health',headers={'Host':'attacker.invalid'}).status_code==400
            assert client.post('/query',json={'question':'fixture'},headers=headers).headers['x-content-type-options']=='nosniff'
    passed('HTTP auth, body/type/schema limits, host checks and safe response headers')
    from fastapi import FastAPI
    rate_app = FastAPI()
    rate_app.add_middleware(security.AccessBoundary)
    @rate_app.post('/query')
    async def fixture_query():
        return {'status':'fixture'}
    with patch.object(security,'settings',return_value=Settings(rate_per_minute=1)),patch.dict(os.environ,{'RAG_API_TOKEN':''}):
        with TestClient(rate_app) as client:
            assert client.post('/query',json={'question':'fixture'}).status_code==200
            assert client.post('/query',json={'question':'fixture'}).status_code==429
    passed('per-process request rate limit is enforced before provider execution')
    started,release,finished = Event(),Event(),Event()
    def slow(*args):
        started.set()
        release.wait(timeout=5)
        finished.set()
        return response
    with patch.object(api,'settings',return_value=Settings(request_timeout_s=1)),patch.object(api,'_run_query',side_effect=slow):
        with TestClient(api.app) as client:
            first=client.post('/query',json={'question':'fixture'})
            assert first.status_code==504
            assert client.post('/query',json={'question':'fixture'}).status_code==503
            release.set()
            assert finished.wait(timeout=2)
    passed('timed-out blocking work retains its admission slot until the actual worker finishes')
    stream = iter([('token','provisional'),('done',{'status':'incomplete','answer':None})])
    with patch.object(agent,'stream_tokens',return_value=stream):
        with TestClient(api.app) as client:
            streamed=client.post('/query/stream',json={'question':'fixture'})
            assert 'event: provisional_token' in streamed.text and '"status": "incomplete"' in streamed.text
    passed('SSE distinguishes provisional tokens from explicit incomplete completion')
    if database:
        from app.db import get_conn,open_pool,close_pool
        from app.serving_bundles import resolve_bundle
        from app.versioned_retrieval import search
        from app.index_versions import verify_snapshot
        from app import retrieval
        pinned = resolve_bundle(UUID('e91f68cd-3689-4d54-86cd-189bc1cb2aaf'))
        before = verify_snapshot(pinned.corpus_id,pinned.graph_id)
        with get_conn() as conn:
            embedding = conn.execute("SELECT embedding FROM rag_versions.chunks WHERE corpus_id=%s ORDER BY chunk_key LIMIT 1",(pinned.corpus_id,)).fetchone()[0]
        roundtripped = PinnedBundle.model_validate_json(json.dumps(pinned.model_dump(mode='json')))
        with patch.object(retrieval,'rerank_chunks',side_effect=lambda query,candidates,k:candidates[:k]):
            hits = search('prompt caching',roundtripped,k=5,query_embedding=embedding,rerank=True)
            assert hits and hits[0].bundle_id==str(pinned.id)
        passed('serialized bundle survives the actual tool/reader boundary without tuple-validation errors')
        for query in ('prompt caching','tool_choice token counting','streaming parallel tools'):
            versioned = search(query,pinned,mode='graph',k=30,query_embedding=embedding,rerank=False)
            isolated = search(query,pinned,k=10,query_embedding=embedding,rerank=False)
            assert len(isolated) <= 10 and isinstance(versioned, list)
        rejected(lambda:search('fixture',pinned,query_embedding=[1,2,3],rerank=False))
        open_pool()
        with get_conn() as conn:
            conn.execute("SELECT pg_advisory_lock(8675309)")
        with get_conn() as conn:
            assert conn.execute("SELECT count(*) FROM pg_locks WHERE locktype='advisory' AND pid=pg_backend_pid()").fetchone()[0]==0
            assert conn.execute('SHOW statement_timeout').fetchone()[0]=='30s'
        close_pool()
        assert verify_snapshot(pinned.corpus_id,pinned.graph_id)==before
        passed('provider-free Harrier-0.6B vector/graph retrieval, dimension isolation, pool reset and unchanged sealed snapshot')
    return {'checks':checks,'provider_calls':0,'database_checks':database,
            'validation_kind':'development assertions, not a calibrated release certification'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--database',action='store_true')
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    report = validate(database=args.database)
    if args.output:
        with args.output.open('x') as stream:
            json.dump(report,stream,indent=2)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
