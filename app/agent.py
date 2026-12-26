"""Public entrypoints for the single grounded controller; no legacy answering fallback."""
from __future__ import annotations

import json
import os
from hashlib import sha256
from typing import Any
from uuid import UUID

from langchain_core.messages import AIMessage,HumanMessage,ToolMessage

from app.config import settings,GENERATOR_MODEL
from app.grounding import ANSWER_SLOT_VERSIONS,VerifiedSelection
from app.grounded_agent import ask_grounded,contract
from app.models import RetrievalMode
from app.runtime import RunStopped,run_scope
from app.serving_bundles import PinnedBundle,resolve_bundle,resolve_active_bundle


AgentState = dict[str,Any]
MODEL_NAME = GENERATOR_MODEL
DEFAULT_MAX_STEPS = 6
MODEL_MAX_TOKENS = 4096
MAX_SEARCHES = 6
DEFAULT_RETRIEVAL_K = settings().retrieval_k
def active_contract() -> dict:
    pol = settings().answer_policy
    if pol == 'portable':
        from app.portable_agent import contract as portable_contract
        return portable_contract()
    if pol == 'attributed':
        from app.attributed_agent import contract as attributed_contract
        return attributed_contract()
    return contract()


PROMPT_VERSION = active_contract()['version']
SYSTEM_PROMPT = json.dumps(active_contract(),sort_keys=True,ensure_ascii=False)
PROMPT_SHA256 = sha256(SYSTEM_PROMPT.encode()).hexdigest()


def pin_bundle(bundle_id: UUID | None = None) -> dict:
    configured=os.environ.get('RAG_BUNDLE_ID')
    channel=os.environ.get('RAG_INDEX_CHANNEL')
    if settings().environment=='service':
        if bundle_id or channel not in (None,'serving'):
            raise ValueError('service mode requires an approved serving-channel or operator-pinned bundle')
        # An operator-pinned RAG_BUNDLE_ID represents explicit deployment approval; sealed
        # graphs carry immutable quality_approved=False under DB triggers.
        if configured:
            return resolve_bundle(UUID(configured)).model_dump(mode='json')
        return resolve_active_bundle(channel='serving').model_dump(mode='json')
    if bundle_id or configured:
        return resolve_bundle(bundle_id or UUID(configured)).model_dump(mode='json')
    return resolve_active_bundle(channel=channel or 'experiment').model_dump(mode='json')


def source_chunks(state: AgentState) -> list[dict]:
    if state.get('answer_quality_version') in ANSWER_SLOT_VERSIONS:
        return state.get('evidence_chunks',[])
    return [chunk for message in state.get('messages',[])[state.get('evidence_start',0):]
            if isinstance(message,ToolMessage) and message.name=='search_docs'
            and message.status=='success' and message.artifact
            for chunk in message.artifact.get('chunks',[])]


def original_question(state: AgentState) -> str:
    return state.get('question') or next((message.content for message in reversed(state.get('messages',[]))
        if isinstance(message,HumanMessage) and isinstance(message.content,str)), '')


def quality_version():
    return active_contract()['version']


def final_answer(state: AgentState) -> str | None:
    messages=state.get('messages',[])
    if not messages:return None
    last=messages[-1]
    if (not isinstance(last,AIMessage) or last.tool_calls or last.invalid_tool_calls
        or last.response_metadata.get('stop_reason') not in (None,'end_turn','stop_sequence','refusal')):
        return None
    text=last.content if isinstance(last.content,str) else '\n'.join(
        block.get('text','') for block in last.content if isinstance(block,dict) and block.get('type')=='text')
    version=state.get('answer_quality_version');selection=state.get('verified_selection')
    if not text.strip() or version not in ANSWER_SLOT_VERSIONS or not isinstance(selection,VerifiedSelection):return None
    if version in ('attributed-flow-v1','portable-attributed-v1'):
        if selection.claims:
            from app.request_inventory import FrozenRequest
            if state.get('request_plan_validated') is not True:return None
            frozen=state.get('frozen_request')
            if not isinstance(frozen,FrozenRequest) or state.get('request_inventory')!=frozen.manifest():return None
            if frozen.question_sha256!=sha256(state.get('question','').encode()).hexdigest():return None
            if (state.get('request_plan') or {}).get('topics')!=[topic.model_dump() for topic in frozen.topics()]:return None
        try:
            from app.attributed_agent import render_attributed
            checked=render_attributed(selection,source_chunks(state),revision=state.get('source_renderer_revision',1))
        except ValueError:
            return None
        return checked if checked==text else None
    if selection.claims and version in ('grounded-flow-v5','grounded-flow-v6','grounded-flow-v7','grounded-flow-v8','grounded-flow-v9','grounded-flow-v10','grounded-flow-v11','grounded-flow-v12','grounded-flow-v13','grounded-flow-v14','grounded-flow-v15','grounded-flow-v16','grounded-flow-v17','grounded-flow-v18','grounded-flow-v19','grounded-flow-v20','grounded-flow-v21','grounded-flow-v22','grounded-flow-v23'):
        if state.get('request_plan_validated') is not True:return None
    if selection.claims and version in ('grounded-flow-v9','grounded-flow-v10','grounded-flow-v11','grounded-flow-v12','grounded-flow-v13','grounded-flow-v14','grounded-flow-v15','grounded-flow-v16','grounded-flow-v17','grounded-flow-v18','grounded-flow-v19','grounded-flow-v20','grounded-flow-v21','grounded-flow-v22','grounded-flow-v23'):
        from app.request_inventory import FrozenRequest
        frozen=state.get('frozen_request')
        if not isinstance(frozen,FrozenRequest) or state.get('request_inventory')!=frozen.manifest():return None
        if frozen.question_sha256!=sha256(state.get('question','').encode()).hexdigest():return None
        if (state.get('request_plan') or {}).get('topics')!=[topic.model_dump() for topic in frozen.topics()]:return None
        if version in ('grounded-flow-v12','grounded-flow-v13','grounded-flow-v14','grounded-flow-v15','grounded-flow-v16','grounded-flow-v17','grounded-flow-v18','grounded-flow-v19','grounded-flow-v20','grounded-flow-v21','grounded-flow-v22','grounded-flow-v23'):
            procedures={topic.id for topic in frozen.topics() if topic.answer_kind in ('procedure','configuration')}
            if any(bool(claim.procedure_parts)!=(claim.id in procedures) for claim in selection.claims):return None
            if version in ('grounded-flow-v14','grounded-flow-v15','grounded-flow-v16','grounded-flow-v17','grounded-flow-v18','grounded-flow-v19','grounded-flow-v20','grounded-flow-v21','grounded-flow-v22','grounded-flow-v23'):
                configurations={topic.id for topic in frozen.topics() if topic.answer_kind=='configuration'}
                if any(claim.configuration!=(claim.id in configurations) for claim in selection.claims):return None
    try:
        if version in ('grounded-flow-v10','grounded-flow-v11','grounded-flow-v12','grounded-flow-v13','grounded-flow-v14','grounded-flow-v15','grounded-flow-v16','grounded-flow-v17','grounded-flow-v18','grounded-flow-v19','grounded-flow-v20','grounded-flow-v21','grounded-flow-v22','grounded-flow-v23'):
            from app.source_selection import render_selection
            if version in ('grounded-flow-v15','grounded-flow-v16','grounded-flow-v17','grounded-flow-v18','grounded-flow-v19','grounded-flow-v20','grounded-flow-v21','grounded-flow-v22','grounded-flow-v23') and selection.claims:
                from app.grounding import RetrievalPlan
                from app.source_selection import SelectionDraft,retain_approved,bind_evidence
                plan=RetrievalPlan.model_validate(state['request_plan'])
                empty=SelectionDraft(answers=[{'topic_id':topic.id} for topic in plan.topics])
                bind_evidence(plan,retain_approved(empty,selection,plan),source_chunks(state),scoped_comparisons=version in ('grounded-flow-v21','grounded-flow-v22','grounded-flow-v23'))
            checked=render_selection(selection,source_chunks(state),revision=state.get('source_renderer_revision',1))
        else:
            from app.grounding import render_selection
            checked=render_selection(selection,source_chunks(state))
    except ValueError:return None
    return checked if checked==text else None


def paired_history(messages):
    from app.evidence_budget import message_chars
    result=[]
    for index,message in enumerate(messages):
        if message.additional_kwargs.get('quality_rejected'):continue
        if isinstance(message,AIMessage) and message.tool_calls:
            replies=set()
            for response in messages[index+1:]:
                if not isinstance(response,ToolMessage):break
                replies.add(response.tool_call_id)
            if not {call['id'] for call in message.tool_calls}<=replies:break
        result.append(message)
    while len(result)>1 and sum(message_chars(message) for message in result)>settings().max_context_chars:
        next_turn=next((index for index,message in enumerate(result[1:],1) if isinstance(message,HumanMessage)),None)
        if next_turn is None:break
        result=result[next_turn:]
    if sum(message_chars(message) for message in result)>settings().max_context_chars:raise RunStopped('context_budget')
    return result


def ask(question: str, *, max_steps: int = DEFAULT_MAX_STEPS,retrieval_mode: RetrievalMode = 'vector',
        bundle_id: UUID | None = None,conversation=None) -> AgentState:
    if type(max_steps) is not int or not 1<=max_steps<=6:raise ValueError('max_steps must be an integer between 1 and 6')
    if retrieval_mode not in ('vector','graph','hybrid'):raise ValueError('unknown retrieval mode')
    pinned=PinnedBundle.model_validate_json(json.dumps(pin_bundle(bundle_id)))
    if settings().answer_policy == 'portable':
        from app.portable_agent import ask_portable
        return ask_portable(question,bundle=pinned,max_steps=max_steps,retrieval_mode=retrieval_mode,conversation=conversation)
    if settings().answer_policy == 'attributed':
        from app.attributed_agent import ask_attributed
        return ask_attributed(question,bundle=pinned,max_steps=max_steps,retrieval_mode=retrieval_mode,conversation=conversation)
    return ask_grounded(question,bundle=pinned,max_steps=max_steps,retrieval_mode=retrieval_mode,conversation=conversation)


def build_query_response(final: AgentState):
    from app.citations import citation_id
    from app.models import QueryResponse, Source, StageTiming, VerifiedCitation

    chunks = source_chunks(final)
    sources: dict[tuple[str, int], Source] = {}
    by_sid: dict[str, dict] = {}
    for chunk in chunks:
        sid = chunk.get('citation_id') or citation_id(chunk)
        if sid not in by_sid:
            by_sid[sid] = chunk
        key = (chunk['source_url'], chunk['chunk_index'])
        if key not in sources:
            sources[key] = Source(
                url=chunk['source_url'],
                title=chunk['source_title'],
                heading_path=list(chunk['heading_path']),
                chunk_index=chunk['chunk_index'],
                **{name: chunk.get(name) for name in ('corpus_id', 'graph_id', 'chunk_key', 'content_hash')},
                retrieval_paths=list(chunk.get('retrieval_paths', ())),
                citation_id=sid,
            )

    verified_cits: list[VerifiedCitation] = []
    sel = final.get('verified_selection')
    if isinstance(sel, VerifiedSelection):
        seen_cits: set[tuple[str, str, int | None, int | None]] = set()
        for claim in sel.claims:
            for ev in claim.evidence:
                ck = (claim.id, ev.source_id, ev.span_start, ev.span_end)
                if ck in seen_cits:
                    continue
                seen_cits.add(ck)
                src_chunk = by_sid.get(ev.source_id, {})
                verified_cits.append(
                    VerifiedCitation(
                        topic_id=claim.id,
                        source_id=ev.source_id,
                        url=ev.source_url,
                        title=src_chunk.get('source_title'),
                        heading_path=list(src_chunk.get('heading_path') or ()),
                        quote=ev.quote,
                        chunk_key=ev.chunk_key,
                        content_hash=ev.content_hash,
                        span_start=ev.span_start,
                        span_end=ev.span_end,
                    )
                )

    rt = final.get('runtime') or {}
    usage_events = rt.get('usage') or ()
    total_in = sum(int((e.get('usage') or {}).get('input_tokens') or 0) for e in usage_events if isinstance(e, dict))
    total_out = sum(int((e.get('usage') or {}).get('output_tokens') or 0) for e in usage_events if isinstance(e, dict))
    neurons = rt.get('neurons')
    if neurons is None:
        n_sum = sum(float(e.get('neurons') or 0.0) for e in usage_events if isinstance(e, dict) and e.get('neurons') is not None)
        neurons = round(n_sum, 2) if n_sum else None
    stages = [
        StageTiming(stage=s['stage'], elapsed_s=float(s['elapsed_s']), success=bool(s.get('success', True)))
        for s in rt.get('stages', ())
        if isinstance(s, dict) and 'stage' in s and 'elapsed_s' in s
    ]
    return QueryResponse(
        status=final['completion_status'],
        answer=final_answer(final),
        sources=list(sources.values()),
        trace_id=final.get('trace_id'),
        step_count=final['step_count'],
        retrieval_mode=final.get('retrieval_mode', 'vector'),
        termination_reason=final.get('termination_reason'),
        bundle_id=(final.get('bundle') or {}).get('id'),
        elapsed_s=rt.get('elapsed_s'),
        public_rate_usd=rt.get('public_rate_usd'),
        neurons=neurons,
        input_tokens=total_in or None,
        output_tokens=total_out or None,
        citation_corrections=len(final.get('citation_changes', [])),
        answer_outcome=final.get('answer_outcome'),
        answer_quality_version=final.get('answer_quality_version'),
        coverage_complete=final.get('coverage_complete'),
        repair_used=bool(final.get('repair_used', False)),
        verified_citations=verified_cits,
        stages=stages,
    )


def stream_tokens(question: str, *, retrieval_mode: RetrievalMode = 'vector',bundle_id: UUID | None = None,conversation=None):
    from contextvars import copy_context
    from queue import Empty, SimpleQueue
    from threading import Thread
    from app.runtime import check_run

    with run_scope() as control:
        events_q: SimpleQueue = SimpleQueue()
        prev_listener = control.stage_listener
        control.stage_listener = lambda ev: events_q.put(('stage', ev))

        def run_worker():
            try:
                res = ask(question, retrieval_mode=retrieval_mode, bundle_id=bundle_id, conversation=conversation)
                events_q.put(('_done', res))
            except BaseException as exc:
                events_q.put(('_err', exc))

        worker = Thread(target=copy_context().run, args=(run_worker,), daemon=True)
        worker.start()
        final = None
        try:
            while True:
                check_run()
                try:
                    kind, payload = events_q.get(timeout=0.15)
                except Empty:
                    if not worker.is_alive() and events_q.empty():
                        break
                    continue
                if kind == '_done':
                    final = payload
                    break
                if kind == '_err':
                    raise payload
                yield kind, payload
        finally:
            control.stage_listener = prev_listener
            if final is None:
                control.cancelled.set()
            worker.join()

        if final is not None:
            resp = build_query_response(final)
            if resp.answer is not None:
                yield 'token', resp.answer
            yield 'done', resp.model_dump(mode='json')


def stream_answer(question: str, *, retrieval_mode: RetrievalMode = 'vector',bundle_id: UUID | None = None):
    with run_scope():yield {'quality':ask(question,retrieval_mode=retrieval_mode,bundle_id=bundle_id)}
