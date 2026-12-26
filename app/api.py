"""Bounded HTTP/SSE boundary; synchronous agent work stays off the event loop."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from contextvars import copy_context
from hashlib import sha256
from pathlib import Path
from threading import Event,Lock,Thread
from time import monotonic

from fastapi import APIRouter,FastAPI,Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse,JSONResponse,StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from app.models import ErrorResponse, HealthResponse, QueryRequest, QueryResponse, RetrievalMode
from app.config import settings
from app.runtime import RunControl,RunStopped,SpendLedger,run_scope
from app.security import AccessBoundary


log = logging.getLogger(__name__)
_slot_lock = Lock()
_in_flight = 0
_slot_waiters: deque[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = deque()
_executor = None
_executor_lock = Lock()
_admissions = deque()
_admission_lock = Lock()


async def _acquire_slot(max_slots: int, wait_s: float) -> bool:
    global _in_flight
    with _slot_lock:
        if _in_flight < max_slots:
            _in_flight += 1
            return True
        if wait_s <= 0:
            return False
        loop = asyncio.get_running_loop()
        ev = asyncio.Event()
        waiter = (loop, ev)
        _slot_waiters.append(waiter)
    deadline = monotonic() + wait_s
    try:
        while True:
            remaining = deadline - monotonic()
            if remaining <= 0:
                return False
            try:
                await asyncio.wait_for(ev.wait(), timeout=remaining)
            except asyncio.TimeoutError:
                return False
            with _slot_lock:
                if _in_flight < max_slots:
                    _in_flight += 1
                    return True
                ev.clear()
    finally:
        with _slot_lock:
            try:
                _slot_waiters.remove(waiter)
            except ValueError:
                pass


def _release_slot() -> None:
    global _in_flight
    with _slot_lock:
        _in_flight = max(0, _in_flight - 1)
        waiters = list(_slot_waiters)
    for loop, ev in waiters:
        try:
            loop.call_soon_threadsafe(ev.set)
        except RuntimeError:
            pass


_warmup_started = False
_warmup_lock = Lock()


def _maybe_start_warmup() -> None:
    global _warmup_started
    if (
        not os.environ.get('DATABASE_URL')
        or os.environ.get('RAG_SKIP_WARMUP') == '1'
        or os.environ.get('PYTEST_CURRENT_TEST')
    ):
        return
    with _warmup_lock:
        if _warmup_started:
            return
        _warmup_started = True
    def _bg():
        try:
            from app.retrieval import warmup
            warmup()
        except Exception as exc:
            log.warning('startup warmup failed (%s)', type(exc).__name__)
    Thread(target=_bg, name='rag-warmup', daemon=True).start()


@asynccontextmanager
async def lifespan(app):
    from app.db import open_pool,close_pool
    if os.environ.get('DATABASE_URL'):
        open_pool()
        _maybe_start_warmup()
    try:
        yield
    finally:
        with _admission_lock:
            for _,control,done in _admissions:
                if not done.is_set():
                    control.cancelled.set()
        global _executor
        with _executor_lock:
            executor,_executor = _executor,None
        if executor:
            executor.shutdown(wait=False,cancel_futures=True)
        try:
            from app.portable_agent import close_clients as close_portable_clients
            close_portable_clients()
        except Exception:
            pass
        try:
            from app.attributed_agent import close_clients as close_attributed_clients
            close_attributed_clients()
        except Exception:
            pass
        try:
            from app.tracing import flush as flush_tracing
            flush_tracing()
        except Exception:
            pass
        close_pool()


app = FastAPI(title="Anthropic Docs RAG",version="0.2.0",lifespan=lifespan,
              docs_url='/docs' if settings().environment == 'local' else None,
              openapi_url='/openapi.json' if settings().environment == 'local' else None,
              redoc_url=None)
app.add_middleware(TrustedHostMiddleware,allowed_hosts=list(settings().allowed_hosts))
if settings().cors_origins:
    app.add_middleware(CORSMiddleware,allow_origins=list(settings().cors_origins),
                       allow_methods=['POST','GET'],allow_headers=['Authorization','Content-Type'])
app.add_middleware(AccessBoundary)


router = APIRouter()


def _run_query(question: str, retrieval_mode: RetrievalMode = "vector", conversation: list[dict] | None = None) -> QueryResponse:
    from app.agent import ask, build_query_response
    from app.tracing import span

    with span("http.query", metadata={"retrieval_mode": retrieval_mode}) as root:
        final = ask(question, retrieval_mode=retrieval_mode, conversation=conversation or None)
        if root.trace_id and not final.get("trace_id"):
            final["trace_id"] = root.trace_id
        return build_query_response(final)


@router.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    return HealthResponse()


@router.get('/ready')
async def ready():
    def check():
        from app.db import get_conn
        from app.config import openai_key
        from app.agent import active_contract,pin_bundle,quality_version
        if settings().answer_policy == 'portable':
            from app.portable_agent import resolve_provider_endpoint
            resolve_provider_endpoint()
        elif not os.environ.get('ANTHROPIC_API_KEY'):
            raise ValueError('provider_not_configured')
        with get_conn() as conn:
            conn.execute('SELECT 1')
        bundle = pin_bundle()
        if (bundle or {}).get('reader', {}).get('embedding_model', 'text-embedding-3-small') == 'text-embedding-3-small':
            openai_key()
        cur = active_contract()
        cur_json = json.dumps(cur,sort_keys=True,ensure_ascii=False)
        return {'prompt_sha256':sha256(cur_json.encode()).hexdigest(),'prompt_version':cur['version'],
                'answer_quality_version':quality_version(),
                'bundle_id':bundle['id'] if bundle else None,
                'corpus_id':bundle['corpus_id'] if bundle else None,
                'graph_id':bundle['graph_id'] if bundle else None,
                'request_budget_usd':settings().request_budget_usd,
                'bundle_specification_sha256':bundle['specification_sha256'] if bundle else None}
    try:
        identity = await asyncio.to_thread(check)
        return {'status':'ready','provider_connectivity':'not_probed',**identity}
    except Exception:
        return JSONResponse(status_code=503,content={'status':'not_ready'})


@router.get('/metrics')
async def metrics():
    from app.metrics import summary
    return summary()


@router.get('/benchmark-summary')
async def benchmark_summary():
    from app.benchmark_catalog import BENCHMARK_SUMMARY
    return BENCHMARK_SUMMARY


async def _submit(work):
    global _executor
    config = settings()
    if not await _acquire_slot(config.concurrent_queries, config.admission_wait_s):
        raise RunStopped('busy')
    now = monotonic()
    control = RunControl(now+config.request_timeout_s,SpendLedger(config.request_budget_usd))
    done = Event()
    with _admission_lock:
        retained = [item for item in _admissions if item[0] >= now-60 or not item[2].is_set()]
        _admissions.clear()
        _admissions.extend(retained)
        if config.answer_policy != 'portable':
            total = sum(item.ledger.spent_usd if finished.is_set() else config.request_budget_usd
                        for _,item,finished in _admissions)
            if total+config.request_budget_usd > config.minute_budget_usd:
                _release_slot()
                raise RunStopped('cost_rate_limited')
        _admissions.append((now,control,done))
    def worker():
        success = False
        started_at = monotonic()
        try:
            with run_scope(control=control):
                result = work()
                success = True
                return result
        finally:
            try:
                from app.metrics import record
                record(control,success,elapsed_s=monotonic()-started_at)
            except Exception as error:
                log.warning('query metrics failed (%s)',type(error).__name__)
            finally:
                control.embeddings.clear()
                control.rerank_scores.clear()
                done.set()
                _release_slot()
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=config.concurrent_queries,thread_name_prefix='rag-query')
        future = asyncio.get_running_loop().run_in_executor(_executor,copy_context().run,worker)
    return future,control


async def _wait(future,control,request):
    while not future.done():
        if monotonic() >= control.deadline:
            control.cancelled.set()
            raise RunStopped('deadline')
        if await request.is_disconnected():
            control.cancelled.set()
            raise RunStopped('cancelled')
        await asyncio.wait({future},timeout=.1)
    return future.result()


def _error(error):
    if getattr(error,'status_code',None) == 429:
        return JSONResponse(status_code=429,content=ErrorResponse(code='provider_rate_limit',message='Provider rate limit or daily free quota reached. Try again after reset or switch RAG_PORTABLE_PROVIDER.').model_dump())
    code = str(error) if isinstance(error,RunStopped) else 'query_failed'
    status = {'busy':503,'deadline':504,'cancelled':499,'cost_budget':429,'cost_rate_limited':429,'context_budget':422}.get(code,500)
    return JSONResponse(status_code=status,content=ErrorResponse(code=code,message='The query could not be completed.').model_dump())


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={500: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
async def query(body: QueryRequest, request: Request) -> QueryResponse | JSONResponse:
    conv = [turn.model_dump() for turn in body.conversation]
    try:
        future,control = await _submit(lambda:_run_query(body.question,body.retrieval_mode,conv) if conv else _run_query(body.question,body.retrieval_mode))
        return await _wait(future,control,request)
    except Exception as error:
        log.warning('query failed (%s)',type(error).__name__)
        return _error(error)


@router.post('/query/stream')
async def query_stream(body: QueryRequest,request: Request):
    loop = asyncio.get_running_loop()
    queue = asyncio.Queue(maxsize=64)
    conv = [turn.model_dump() for turn in body.conversation]
    def producer():
        from app.agent import stream_tokens
        from app.tracing import span
        kwargs = {'retrieval_mode': body.retrieval_mode}
        if conv:
            kwargs['conversation'] = conv
        with span("http.query.stream", metadata={"retrieval_mode": body.retrieval_mode}) as root:
            for kind,payload in stream_tokens(body.question,**kwargs):
                from app.runtime import check_run
                check_run()
                if kind == 'done' and root.trace_id and isinstance(payload, dict) and not payload.get('trace_id'):
                    payload = {**payload, 'trace_id': root.trace_id}
                task = asyncio.run_coroutine_threadsafe(queue.put((kind,payload)),loop)
                put_deadline = monotonic() + 5.0
                while True:
                    check_run()
                    remaining = put_deadline - monotonic()
                    if remaining <= 0:
                        task.cancel()
                        raise RunStopped('slow_consumer')
                    try:
                        task.result(timeout=min(0.2, remaining))
                        break
                    except TimeoutError:
                        continue
                    except Exception:
                        task.cancel()
                        raise RunStopped('slow_consumer')
    try:
        future,control = await _submit(producer)
    except Exception as error:
        return _error(error)
    async def events():
        try:
            while not future.done() or not queue.empty():
                if monotonic() >= control.deadline:
                    raise RunStopped('deadline')
                if await request.is_disconnected():
                    raise RunStopped('cancelled')
                try:
                    kind,payload = await asyncio.wait_for(queue.get(),timeout=.2)
                except asyncio.TimeoutError:
                    continue
                event = 'provisional_token' if kind == 'token' else kind
                yield f'event: {event}\ndata: {json.dumps(payload,ensure_ascii=False)}\n\n'
            future.result()
        except Exception as error:
            err_code = 'provider_rate_limit' if getattr(error,'status_code',None) == 429 else (str(error) if isinstance(error,RunStopped) else 'query_failed')
            yield 'event: error\ndata: '+json.dumps({'code':err_code})+'\n\n'
        finally:
            control.cancelled.set()
    return StreamingResponse(events(),media_type='text/event-stream',headers={'X-Accel-Buffering':'no'})


app.include_router(router)
app.include_router(router, prefix='/api')

_FRONTEND_DIST = Path(__file__).resolve().parent.parent / 'frontend' / 'dist'
if (_FRONTEND_DIST / 'index.html').is_file():
    if (_FRONTEND_DIST / 'assets').is_dir():
        app.mount('/assets', StaticFiles(directory=_FRONTEND_DIST / 'assets'), name='frontend-assets')

    @app.api_route('/', methods=['GET', 'HEAD'], include_in_schema=False)
    @app.api_route('/index.html', methods=['GET', 'HEAD'], include_in_schema=False)
    async def serve_spa_index():
        return FileResponse(_FRONTEND_DIST / 'index.html')

    if (_FRONTEND_DIST / 'favicon.svg').is_file():
        @app.api_route('/favicon.svg', methods=['GET', 'HEAD'], include_in_schema=False)
        async def serve_spa_favicon():
            return FileResponse(_FRONTEND_DIST / 'favicon.svg')
