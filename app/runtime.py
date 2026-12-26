"""Cooperative deadlines, bounded spend and content-free stage observations."""
from __future__ import annotations

import json
import re
from hashlib import sha256
from urllib.parse import urlsplit
from contextlib import contextmanager,nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Event, Lock
from time import monotonic
from typing import Callable

from app.config import settings


class RunStopped(RuntimeError):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason
        self.partial_state = None
        self.diagnostics = {}


def provider_error_details(error) -> dict:
    current=error;seen=set()
    for _ in range(6):
        if current is None or id(current) in seen:break
        seen.add(id(current))
        if hasattr(current,'status_code'):
            result={'kind':type(current).__name__,'status_code':current.status_code}
            response=getattr(current,'response',None)
            if response is not None:
                identifier=response.headers.get('request-id') or response.headers.get('x-request-id')
                if identifier and re.fullmatch(r'[A-Za-z0-9_.:-]{1,200}',identifier):result['request_id']=identifier
            request=getattr(current,'request',None)
            if request:
                url=urlsplit(str(request.url));result.update(host=url.hostname,path=url.path)
            body=getattr(current,'body',None)
            if body is not None:
                text=json.dumps(body,default=str);result['error_body_sha256']=sha256(text.encode()).hexdigest()
                obj=body.get('error',body) if isinstance(body,dict) else {}
                if isinstance(obj,dict):
                    for key in ('code','type'):
                        value=obj.get(key)
                        if isinstance(value,str) and re.fullmatch(r'[A-Za-z_.-]{1,80}',value):result['error_'+key]=value
                patterns={'proxy_read':'PROXY_READ|read.*error','invalid_stream':'invalid.*stream',
                    'deployment_missing':'deployment.*not.*found','model_missing':'model.*not.*found|model.*not.*exist',
                    'rate_limit':'rate.limit|too many requests','timeout':'timed.out|timeout',
                    'context_limit':'context.length|too many tokens','invalid_request':'invalid.request|validation'}
                result['signals']=[key for key,pattern in patterns.items() if re.search(pattern,text,re.I)]
            return result
        current=current.__cause__ or current.__context__
    return {'kind':type(error).__name__}


@dataclass
class OutageGuard:
    threshold: int = 2
    failures: dict = field(default_factory=dict)
    stopped: bool = False
    last_error: dict | None = None
    lock: Lock = field(default_factory=Lock)

    def check(self):
        if self.stopped:
            raise RunStopped('provider_outage')

    def success(self,provider):
        with self.lock:
            self.failures[provider] = 0

    def failure(self,provider,error):
        kind = type(error).__name__
        status = getattr(error,'status_code',None)
        fatal = kind in ('APIConnectionError','APITimeoutError','ConnectError','ConnectTimeout','TimeoutError','AuthenticationError','PermissionDeniedError','RateLimitError','NotFoundError')
        transient = kind == 'InternalServerError' or (isinstance(status,int) and status>=500)
        if not fatal and not transient:
            return
        with self.lock:
            self.failures[provider] = self.failures.get(provider,0)+1
            self.last_error = {**provider_error_details(error),'provider':provider,'kind':kind,'status_code':status}
            self.stopped = fatal or self.failures[provider]>=self.threshold
        self.check()


@dataclass(frozen=True)
class ModelRates:
    model: str
    input: float
    output: float
    cache_read: float
    cache_five: float
    cache_hour: float


SONNET_RATES=ModelRates('claude-sonnet-4-6',3,15,.3,3.75,6)
OPUS_RATES=ModelRates('claude-opus-4-8',5,25,.5,6.25,10)


@dataclass
class SpendLedger:
    limit_usd: float
    spent_usd: float = 0
    events: list[dict] = field(default_factory=list)
    lock: Lock = field(default_factory=Lock)
    on_change: Callable | None = field(default=None,repr=False)
    notification_lock: Lock = field(default_factory=Lock,repr=False)

    def notify(self):
        if self.on_change:
            with self.notification_lock:
                with self.lock:
                    snapshot = {'limit_usd':self.limit_usd,'public_rate_usd':self.spent_usd,'events':list(self.events),
                        'unattributed_reservations_usd':max(0,self.spent_usd-sum(e['public_rate_usd'] for e in self.events))}
                self.on_change(snapshot)

    def reserve(self, amount: float) -> None:
        with self.lock:
            if self.spent_usd + amount > self.limit_usd:
                raise RunStopped('cost_budget')
            self.spent_usd += amount
        try:
            self.notify()
        except Exception:
            with self.lock:self.spent_usd-=amount
            try:self.notify()
            except Exception:pass
            raise

    def settle(self, reserved: float, usage: dict | None, stage: str, *, rates: ModelRates = SONNET_RATES) -> None:
        actual = reserved
        if usage and 'input_tokens' in usage and 'output_tokens' in usage:
            details = usage.get('input_token_details') or {}
            cached = details.get('cache_read',0)
            created = details.get('cache_creation',0)
            five = details.get('ephemeral_5m_input_tokens',0)
            hour = details.get('ephemeral_1h_input_tokens',0)
            remaining = max(0,created-five-hour)
            actual = ((usage['input_tokens']-cached-created)*rates.input + cached*rates.cache_read + five*rates.cache_five
                      + (hour+remaining)*rates.cache_hour + usage['output_tokens']*rates.output)/1_000_000
        with self.lock:
            self.spent_usd += actual-reserved
            self.events.append({'stage':stage,'usage':usage,'public_rate_usd':actual,
                                'estimated':not bool(usage),'billing_verified':False,'model_rate_card':rates.model})
        self.notify()


@dataclass
class RunControl:
    deadline: float
    ledger: SpendLedger
    cancelled: Event = field(default_factory=Event)
    stages: list[dict] = field(default_factory=list)
    embeddings: dict = field(default_factory=dict)
    rerank_scores: dict = field(default_factory=dict)
    outage: OutageGuard | None = None
    pipeline_events: list[dict] = field(default_factory=list)
    pipeline_dropped: int = 0
    stage_listener: Callable[[dict], None] | None = field(default=None, repr=False)


CURRENT: ContextVar[RunControl | None] = ContextVar('rag_run',default=None)


def observe_pipeline(stage_name: str, **details):
    control=CURRENT.get()
    if control and len(control.pipeline_events)<256:
        if isinstance(details.get('candidates'),list):
            details={**details,'candidate_count':len(details['candidates']),
                     'candidates_truncated':len(details['candidates'])>128,'candidates':details['candidates'][:128]}
        control.pipeline_events.append({'stage':stage_name,**details})
    elif control:
        control.pipeline_dropped+=1


def candidate_observations(chunks):
    return [{'chunk_key':chunk.chunk_key or sha256(f'{chunk.source_url}\n{chunk.chunk_index}'.encode()).hexdigest(),
             'content_hash':chunk.content_hash or sha256(chunk.text.encode()).hexdigest(),
             'distance':float(chunk.distance),'rerank_score':float(chunk.rerank_score) if chunk.rerank_score is not None else None}
            for chunk in chunks]


def check_run() -> None:
    control = CURRENT.get()
    if control:
        if control.outage:
            control.outage.check()
        if control.cancelled.is_set():
            raise RunStopped('cancelled')
        if monotonic() >= control.deadline:
            raise RunStopped('deadline')


@contextmanager
def run_scope(*, control: RunControl | None = None):
    inherited = CURRENT.get()
    if inherited and control is None:
        yield inherited
        return
    config = settings()
    value = control or RunControl(monotonic()+config.request_timeout_s,SpendLedger(config.request_budget_usd))
    token = CURRENT.set(value)
    try:
        from langsmith import tracing_context
        with (nullcontext() if config.trace_content else tracing_context(enabled=False)):
            yield value
    finally:
        CURRENT.reset(token)


@contextmanager
def stage(name: str):
    check_run()
    control = CURRENT.get()
    if control and control.stage_listener:
        try:
            control.stage_listener({'stage':name,'phase':'started'})
        except Exception:
            pass
    started = monotonic()
    success = False
    try:
        yield
        success = True
    finally:
        control = CURRENT.get()
        if control:
            entry = {'stage':name,'elapsed_s':monotonic()-started,'success':success}
            control.stages.append(entry)
            if control.stage_listener:
                try:
                    control.stage_listener({**entry,'phase':'completed'})
                except Exception:
                    pass


def invoke_model(model, messages, *, max_tokens: int, stage_name: str, config=None,rates: ModelRates = SONNET_RATES):
    check_run()
    control = CURRENT.get()
    visible = [{key:value for key,value in message.model_dump(mode='json').items()
                if key in ('type','content','name','tool_calls','tool_call_id')}
               for message in messages]
    encoded = json.dumps(visible,ensure_ascii=False).encode()
    observe_pipeline('model_input',operation=stage_name,messages_sha256=sha256(encoded).hexdigest(),
        system_sha256=[sha256(str(message.content).encode()).hexdigest() for message in messages if getattr(message,'type',None)=='system'],
        evidence=[{'chunk_key':chunk.get('chunk_key'),'content_hash':chunk.get('content_hash'),
                   'source_id':chunk.get('citation_id'),'present_in_content':isinstance(message.content,str) and chunk['text'] in message.content}
                  for message in messages if getattr(message,'type',None)=='tool' and getattr(message,'artifact',None)
                  for chunk in message.artifact.get('chunks',[])],content_chars=sum(len(str(message.content)) for message in messages))
    input_rate = max(rates.input,rates.cache_five,rates.cache_hour) if settings().prompt_cache else rates.input
    reserved = (len(encoded)+16384)*input_rate/1_000_000 + max_tokens*rates.output/1_000_000
    if control:
        control.ledger.reserve(reserved)
    try:
        with stage(stage_name):
            result = model.invoke(messages,config=config)
    except Exception as error:
        if control:
            control.ledger.settle(reserved,None,stage_name,rates=rates)
            if control.outage:
                control.outage.failure('model',error)
        raise
    raw = result.get('raw') if isinstance(result,dict) else result
    usage = getattr(raw,'usage_metadata',None)
    if control:
        control.ledger.settle(reserved,usage,stage_name,rates=rates)
        if control.outage:
            control.outage.success('model')
    check_run()
    return result


from langchain_core.callbacks import BaseCallbackHandler


def _embedding_amount(kwargs):
    return (len(json.dumps(kwargs.get('input',[]),ensure_ascii=False).encode())+32)*.02/1_000_000


class EmbeddingMeter:
    def __init__(self,client,ledger, *, stage_name='ragas_embedding'):
        self.client,self.ledger = client,ledger
        self.stage_name=stage_name

    def settle(self,amount,response=None):
        tokens = getattr(getattr(response,'usage',None),'total_tokens',None)
        actual = tokens*.02/1_000_000 if tokens is not None else amount
        with self.ledger.lock:
            self.ledger.spent_usd += actual-amount
            self.ledger.events.append({'stage':self.stage_name,'tokens':tokens,'public_rate_usd':actual,'estimated':tokens is None})
        self.ledger.notify()

    def create(self,**kwargs):
        check_run()
        amount = _embedding_amount(kwargs)
        self.ledger.reserve(amount)
        try:
            result = self.client.create(**kwargs)
        except Exception as error:
            self.settle(amount)
            control = CURRENT.get()
            if control and control.outage:
                control.outage.failure('embedding',error)
            raise
        self.settle(amount,result)
        control = CURRENT.get()
        if control and control.outage:
            control.outage.success('embedding')
        return result


class AsyncEmbeddingMeter(EmbeddingMeter):
    async def create(self,**kwargs):
        check_run()
        amount = _embedding_amount(kwargs)
        self.ledger.reserve(amount)
        try:
            result = await self.client.create(**kwargs)
        except Exception as error:
            self.settle(amount)
            control = CURRENT.get()
            if control and control.outage:
                control.outage.failure('embedding',error)
            raise
        self.settle(amount,result)
        control = CURRENT.get()
        if control and control.outage:
            control.outage.success('embedding')
        return result


class BudgetCallback(BaseCallbackHandler):
    raise_error = True

    def __init__(self,ledger: SpendLedger,max_tokens: int,*,rates: ModelRates = SONNET_RATES):
        self.ledger = ledger
        self.max_tokens = max_tokens
        self.rates = rates
        self.reservations = {}
        self.lock = Lock()
        self.control = CURRENT.get()

    def on_chat_model_start(self,serialized,messages,*,run_id,**kwargs):
        if self.control:
            if self.control.cancelled.is_set() or monotonic()>=self.control.deadline:
                raise RunStopped('deadline_or_cancelled')
            if self.control.outage:
                self.control.outage.check()
        size = len(json.dumps([[m.model_dump(mode='json') for m in group] for group in messages],ensure_ascii=False).encode())
        input_rate = max(self.rates.input, self.rates.cache_five, self.rates.cache_hour) if settings().prompt_cache else self.rates.input
        amount = (size+16384)*input_rate/1_000_000+self.max_tokens*self.rates.output/1_000_000
        self.ledger.reserve(amount)
        with self.lock:
            self.reservations[run_id] = amount

    def on_llm_end(self,response,*,run_id,**kwargs):
        with self.lock:
            amount = self.reservations.pop(run_id,0)
        usage = getattr(response.generations[0][0].message,'usage_metadata',None)
        self.ledger.settle(amount,usage,'ragas_judge',rates=self.rates)
        if self.control and self.control.outage:
            self.control.outage.success('model')

    def on_llm_error(self,error,*,run_id,**kwargs):
        with self.lock:
            amount = self.reservations.pop(run_id,0)
        if amount:
            self.ledger.settle(amount,None,'ragas_judge_error',rates=self.rates)
        if self.control and self.control.outage:
            self.control.outage.failure('model',error)
