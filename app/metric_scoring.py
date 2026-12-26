"""Checkpointable Ragas cells with shared cost accounting and runtime fingerprints."""
import copy
import json
import asyncio
import os
from contextvars import ContextVar,copy_context
from importlib.metadata import version

from datasets import Dataset
from ragas import aevaluate
from ragas.run_config import RunConfig

from langchain_core.callbacks import BaseCallbackHandler
from app.runtime import BudgetCallback,CURRENT,OPUS_RATES,SONNET_RATES,check_run,provider_error_details
from app.runtime import EmbeddingMeter,AsyncEmbeddingMeter,_embedding_amount
from app.experiments import fingerprint,scoring_inputs
from langchain_anthropic import ChatAnthropic
from langchain_openai import OpenAIEmbeddings
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.metrics import faithfulness,answer_relevancy,context_precision,context_recall
from ragas.metrics._factual_correctness import FactualCorrectness
from app.config import settings,openai_key
from app.indexer import EMBED_MODEL

JUDGE_MODELS={'sonnet':'claude-sonnet-4-6','opus':'claude-opus-4-7','portable':'portable-openai-compat'}


def _make_judge_llm(model_key, *, streaming=False,provider_timeout_s=None,evaluation_gate=None):
    if model_key == 'portable':
        from app.portable_judge import (
            JsonSafeJudge,
            SerializedPortableEvaluationModel,
            resolve_portable_judge_config,
        )
        jcfg = resolve_portable_judge_config()
        extra_kwargs = {}
        if jcfg['provider'] == 'cloudflare' and 'gemma-4' in jcfg['model']:
            extra_kwargs['frequency_penalty'] = 0.15
            extra_kwargs['extra_body'] = {'chat_template_kwargs': {'enable_thinking': False}}
        llm = SerializedPortableEvaluationModel(
            model=jcfg['model'],
            api_key=jcfg['api_key'],
            base_url=jcfg['base_url'],
            max_tokens=4096,
            temperature=0.0,
            timeout=provider_timeout_s or settings().provider_timeout_s,
            max_retries=0,
            streaming=streaming,
            **extra_kwargs,
        )
        llm._min_interval_s = jcfg['min_interval_s']
        if evaluation_gate is not None:
            llm._evaluation_gate = evaluation_gate
        return JsonSafeJudge(llm, cache=None, bypass_n=True, allow_fence_strip=True)

    from app.portable_judge import SerializedEvaluationModel,JsonSafeJudge
    cls=SerializedEvaluationModel if evaluation_gate is not None else ChatAnthropic
    llm=cls(model=JUDGE_MODELS[model_key],api_key=os.environ['ANTHROPIC_API_KEY'],base_url=settings().anthropic_url,
            max_tokens=8192,temperature=0.0,timeout=provider_timeout_s or settings().provider_timeout_s,
            max_retries=0,streaming=streaming)
    if evaluation_gate is not None:llm._evaluation_gate=evaluation_gate
    return JsonSafeJudge(llm,cache=None)


def _make_judge_embedder(model_key: str = 'sonnet'):
    if model_key == 'portable':
        from app.portable_judge import LocalHarrierJudgeEmbeddings
        return LangchainEmbeddingsWrapper(LocalHarrierJudgeEmbeddings())
    emb=OpenAIEmbeddings(model=EMBED_MODEL,api_key=openai_key(),base_url=settings().openai_url,
                         request_timeout=settings().provider_timeout_s,max_retries=0,
                         check_embedding_ctx_length=False,model_kwargs={'encoding_format':'float'})
    return LangchainEmbeddingsWrapper(emb)


FACTUAL_CORRECTNESS = FactualCorrectness()
METRICS = {metric.name:metric for metric in (faithfulness,answer_relevancy,context_precision,context_recall)}
ALL_METRICS = {**METRICS, FACTUAL_CORRECTNESS.name: FACTUAL_CORRECTNESS}
ACTIVE_SESSION = ContextVar('ragas_metric_session',default=None)


def configured_metric(name,*,precision_policy=None):
    from app.precision_policy import configure,resolve
    policy=resolve(precision_policy);metric=copy.deepcopy(ALL_METRICS[name])
    return configure(metric,policy) if name=='context_precision' else metric


class MetricSession:
    """Own one loop for all cells and close cached transports before that loop."""

    def __init__(self):
        self.runner = asyncio.Runner()
        self.clients = {}
        self.gate = None

    def __enter__(self):
        self.token = ACTIVE_SESSION.set(self)
        return self

    def track(self,client):
        transport = getattr(client,'_client',client)
        self.clients[id(transport)] = client

    def run(self,coroutine):
        return self.runner.run(coroutine,context=copy_context())

    async def close_clients(self):
        for client in self.clients.values():
            await client.close()

    def __exit__(self,*exc):
        try:
            self.run(self.close_clients())
        finally:
            self.runner.close()
            ACTIVE_SESSION.reset(self.token)
            # Evaluation owns these cached clients; do not leave a closed client cached.
            try:
                from langchain_anthropic._client_utils import _get_default_async_httpx_client
                _get_default_async_httpx_client.cache_clear()
            except ImportError:
                pass


class MetricFailure(RuntimeError):
    def __init__(self,error,responses):
        super().__init__(type(error).__name__)
        self.responses = responses
        self.error_kind=type(error).__name__
        self.diagnostics=provider_error_details(error)


def cell_timeout_s(row, metric_name):
    return min(600,max(180,60+12*len(row['retrieved_contexts']))) if metric_name=='context_precision' else 180


def contracts_compatible(old,new):
    return {k:v for k,v in old.items() if k not in ('version','execution')} == {k:v for k,v in new.items() if k not in ('version','execution')}


class MetricBudgetCallback(BudgetCallback):
    def __init__(self,ledger,*,rates=SONNET_RATES):
        super().__init__(ledger,8192,rates=rates)
        self.responses = []

    def on_llm_end(self,response,*,run_id,**kwargs):
        self.responses.extend(generation.message.model_dump(mode='json') for group in response.generations for generation in group)
        super().on_llm_end(response,run_id=run_id,**kwargs)


class PortableMetricBudgetCallback(BaseCallbackHandler):
    raise_error = True

    def __init__(self, ledger, model_card: str):
        self.ledger = ledger
        self.model_card = model_card
        self.responses = []
        self.control = CURRENT.get()

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        check_run()

    def on_llm_end(self, response, *, run_id, **kwargs):
        self.responses.extend(
            generation.message.model_dump(mode='json')
            for group in response.generations
            for generation in group
        )
        msg = response.generations[0][0].message
        usage = getattr(msg, 'usage_metadata', None)
        with self.ledger.lock:
            self.ledger.events.append(
                {
                    'stage': 'ragas_judge_portable',
                    'usage': usage,
                    'public_rate_usd': 0.0,
                    'estimated': False,
                    'model_rate_card': self.model_card,
                }
            )
        self.ledger.notify()
        if self.control and self.control.outage:
            self.control.outage.success('model')

    def on_llm_error(self, error, *, run_id, **kwargs):
        if self.control and self.control.outage:
            self.control.outage.failure('model', error)


def scoring_contract(*, streaming: bool = False, provider_timeout_s: float = 45,precision_policy=None,include_factual_correctness: bool = False,judge_key: str = 'sonnet'):
    from app.precision_policy import resolve
    policy=resolve(precision_policy)
    active_metrics = ALL_METRICS if include_factual_correctness else METRICS
    prompts = {}
    for name in active_metrics:
        metric=configured_metric(name,precision_policy=policy)
        prompts[name] = {}
        for key,value in vars(metric).items():
            if hasattr(value,'instruction') and hasattr(value,'output_model'):
                prompts[name][key] = {'instruction':value.instruction,
                    'output_schema':value.output_model.model_json_schema(),
                    'examples':[(a.model_dump(),b.model_dump()) for a,b in value.examples]}
    if judge_key == 'portable':
        from app.portable_judge import resolve_portable_judge_config
        jcfg = resolve_portable_judge_config()
        contract={'version':5,'execution':{'cell_timeout':'max(provider_timeout+30,precision:min(600,max(180,60+12*n_contexts));others:180)',
                                       'outer_control_margin_s':30,'judge_http_concurrency':1,
                                       'temperature_policy':'base model0; Ragas generation uses0.01 for n1 and0.3 for n>1; bypass_n=True'},
                'ragas':version('ragas'),'metrics':list(active_metrics),'prompt_config_sha256':fingerprint(prompts),
                'judge_provider':jcfg['provider'],'judge_model':jcfg['model'],'judge_embedder':'microsoft/harrier-oss-v1-0.6b',
                'max_tokens':4096,'temperature':0,'sdk_retries':0,'judge_retries':2,'run_retries':0,'max_workers':1,
                'json_repair':'markdown fence strip and invalid apostrophe escape',
                'transport':{'streaming':streaming,'provider_timeout_s':provider_timeout_s},
                'packages':{name:version(name) for name in ('langchain-openai','langchain-core','openai')}}
        if policy!='legacy':contract.update(context_precision_policy={'name':policy,'definition':'At least one substantive required fact/step in the correct namespace; not complete-answer support per chunk.'})
        if include_factual_correctness:contract.update(deterministic_citation_check='exact_char_location_slice_and_sha1_verified')
        return contract
    contract={'version':3,'execution':{'cell_timeout':'max(provider_timeout+30,precision:min(600,max(180,60+12*n_contexts));others:180)',
                                   'outer_control_margin_s':30,'judge_http_concurrency':1,
                                   'temperature_policy':'base model0; Ragas generation uses0.01 for n1 and0.3 for n>1'},
            'ragas':version('ragas'),'metrics':list(active_metrics),'prompt_config_sha256':fingerprint(prompts),
            'judge_model':JUDGE_MODELS[judge_key],'max_tokens':8192,'temperature':0,
            'sdk_retries':0,'run_retries':0,'max_workers':1,'json_repair':'invalid apostrophe escape only',
            'transport':{'streaming':streaming,'provider_timeout_s':provider_timeout_s},
             'packages':{name:version(name) for name in ('langchain-anthropic','langchain-openai','langchain-core','anthropic','openai')}}
    if policy!='legacy':contract.update(version=4,context_precision_policy={'name':policy,'definition':'At least one substantive required fact/step in the correct namespace; not complete-answer support per chunk.'})
    if include_factual_correctness:contract.update(version=5,deterministic_citation_check='exact_char_location_slice_and_sha1_verified')
    return contract


async def score_cell_async(row,metric_name,ledger, *, streaming: bool = False, provider_timeout_s: float | None = None,precision_policy=None,judge_key: str = 'sonnet'):
    session = ACTIVE_SESSION.get()
    if session and session.gate is None:session.gate=asyncio.Semaphore(1)
    judge = _make_judge_llm(judge_key,streaming=streaming,provider_timeout_s=provider_timeout_s,
                          evaluation_gate=session.gate if session else None)
    if judge_key == 'portable':
        from app.portable_judge import resolve_portable_judge_config
        jcfg = resolve_portable_judge_config()
        callback = PortableMetricBudgetCallback(ledger, f"{jcfg['provider']}:{jcfg['model']}")
    else:
        callback = MetricBudgetCallback(ledger, rates=OPUS_RATES if judge_key == 'opus' else SONNET_RATES)
    judge.langchain_llm.callbacks = [callback]
    embeddings = _make_judge_embedder(judge_key)
    if session:
        if hasattr(judge.langchain_llm, '_async_client') and judge.langchain_llm._async_client is not None:
            session.track(judge.langchain_llm._async_client)
        elif hasattr(judge.langchain_llm, 'async_client') and getattr(judge.langchain_llm.async_client, '_client', None) is not None:
            session.track(judge.langchain_llm.async_client._client)
        if hasattr(embeddings.embeddings, 'async_client') and getattr(embeddings.embeddings.async_client, '_client', None) is not None:
            session.track(embeddings.embeddings.async_client._client)
    if judge_key != 'portable':
        embeddings.embeddings.client = EmbeddingMeter(embeddings.embeddings.client,ledger)
        embeddings.embeddings.async_client = AsyncEmbeddingMeter(embeddings.embeddings.async_client,ledger)
    metric = configured_metric(metric_name,precision_policy=precision_policy)
    timeout=max(cell_timeout_s(row,metric_name),(provider_timeout_s or 45)+30)
    try:
        result = await aevaluate(Dataset.from_list(scoring_inputs([row])),metrics=[metric],llm=judge,embeddings=embeddings,
                           run_config=RunConfig(timeout=timeout,max_retries=0,max_workers=1),show_progress=False,raise_exceptions=True)
    except Exception as error:
        raise MetricFailure(error,callback.responses) from error
    records = result.to_pandas().to_dict(orient='records')
    if len(records)!=1:
        raise ValueError('metric returned wrong row count')
    row_rec = records[0]
    val = row_rec[metric_name] if metric_name in row_rec else row_rec[f"{metric_name}(mode={getattr(metric, 'mode', None)})"]
    return {'value':val,'raw_responses':callback.responses,'cell_timeout_s':timeout}


def score_cell(row,metric_name,ledger, *, streaming: bool = False, provider_timeout_s: float | None = None,precision_policy=None,judge_key: str = 'sonnet'):
    coroutine = score_cell_async(row,metric_name,ledger,streaming=streaming,provider_timeout_s=provider_timeout_s,precision_policy=precision_policy,judge_key=judge_key)
    session = ACTIVE_SESSION.get()
    if session:
        return session.run(coroutine)
    with MetricSession() as session:
        return session.run(coroutine)
