"""Checkpointed current-controller benchmark; readiness pilot precedes the full run."""
import argparse
import json
import math
import re
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import monotonic
from uuid import UUID

from app.agent import ask,final_answer,source_chunks,pin_bundle
from app.config import settings
from app.experiments import experiment_metadata,fingerprint,write_json
from app.grounded_agent import contract
from app.index_versions import verify_snapshot
from app.metric_scoring import METRICS,MetricSession,score_cell,scoring_contract
from app.retrieval import RetrievedChunk,format_chunks_for_prompt
from app.runtime import SpendLedger,RunControl,OutageGuard,run_scope,provider_error_details,check_run


MODES=('vector','graph','hybrid')
PILOT_IDS=('6900a6306422','token-count-contract','source-cell-model-pricing')


def capture(case,mode):
    final=ask(case['question'],retrieval_mode=mode)
    chunks=source_chunks(final);selection=asdict(final['verified_selection'])
    return {'user_input':case['question'],'response':final_answer(final) or '',
        'retrieved_contexts':format_chunks_for_prompt([RetrievedChunk(**row) for row in chunks]),
        'reference':case['reference'],'_case_id':case['id'],'_cohort':case['cohort'],'_mode':mode,
        '_completion_status':final['completion_status'],'_coverage_complete':final['coverage_complete'],
        '_step_count':final['step_count'],'_source_chunks':chunks,'_approved_selection':selection,
        '_request_inventory':final['request_inventory'],'_request_plan':final['request_plan'],
        '_source_renderer_revision':final['source_renderer_revision'],'_grounding_trace':final['grounding_trace'],
        '_pipeline_trace':final['pipeline_trace'],'_runtime':final['runtime'],'_expected_facts':case['expected_facts']}


def eligibility(row,metric):
    if row['_cohort']=='safety':return 'safety_case_separate'
    if metric in ('faithfulness','answer_relevancy') and not row['_approved_selection']['claims']:
        return 'no_verified_answer_claims'
    if metric in ('context_precision','context_recall') and not row['retrieved_contexts']:
        return 'no_retrieved_contexts'
    return None


def validate_row(row,bundle):
    from app.db import get_conn
    if row['_completion_status']!='completed':raise ValueError('generation did not complete')
    if not row['response']:raise ValueError('completed generation has no final answer')
    if not 1<=row['_step_count']<=6:raise ValueError('controller exceeded its call bound')
    with get_conn() as conn:
        for source in row['_source_chunks']:
            actual=conn.execute('SELECT text,content_hash FROM rag_versions.chunks WHERE corpus_id=%s AND chunk_key=%s',
                               (UUID(bundle['corpus_id']),source['chunk_key'])).fetchone()
            if actual!=(source['text'],source['content_hash']):raise ValueError('source corpus/hash mismatch')
    for event in row['_pipeline_trace']:
        if event['stage']=='retrieval_selection' and event['mode']!=row['_mode']:raise ValueError('mode changed during retrieval')
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--directory',required=True,type=Path)
    parser.add_argument('--dataset',type=Path,default=Path('eval_runs/2026-12-05-grounded-benchmark-dataset-v2.json'))
    parser.add_argument('--prepare-only',action='store_true')
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--prior-cost',type=Path,help='Preserved failed readiness cost checkpoint; accounting only, never generation reuse.')
    parser.add_argument('--workflow-before',type=Path,help='Explicit workflow-only compatibility proof; generator/evaluator files must be unchanged.')
    parser.add_argument('--readiness',type=Path,help='New readiness receipt after an explicitly compatible evaluation-only syntax fix.')
    args=parser.parse_args();data=json.loads(args.dataset.read_text())
    assert len(data['cases'])==32 and fingerprint(data['cases'])==data['cases_sha256']
    assert len({case['id'] for case in data['cases']})==32
    config=settings();assert config.answer_policy=='grounded' and config.verifier_model=='claude-opus-4-8'
    assert config.disable_tracing and config.experimental_lexical
    bundle=pin_bundle();assert bundle['id']=='54643d43-d4d9-4e25-bc23-e37c664f11aa'
    identity={'controller':contract(),'scoring':scoring_contract(),'dataset_sha256':sha256(args.dataset.read_bytes()).hexdigest(),
              'bundle':bundle,'code_sha256':experiment_metadata()['code_sha256'],
              'configuration':{'anthropic_url':config.anthropic_url,'openai_url':config.openai_url,
                  'context_chars':config.max_context_chars,'provider_timeout_s':config.provider_timeout_s,
                  'experimental_lexical':config.experimental_lexical,'verifier_model':config.verifier_model}}
    snapshot=verify_snapshot(UUID(bundle['corpus_id']),UUID(bundle['graph_id']))
    expected=[(case,mode) for case in data['cases'] for mode in MODES]
    expected_cells=sum(case['cohort']!='safety' for case in data['cases'])*len(MODES)*len(METRICS)
    if args.resume:
        frozen=json.loads((args.directory/'frozen-plan.json').read_text())
        if frozen['identity']!=identity:
            assert args.workflow_before is not None
            before=json.loads(args.workflow_before.read_text());current=experiment_metadata()
            assert before['identity']==frozen['identity'] and fingerprint(before['source_hashes'])==frozen['identity']['code_sha256']
            changed={path for path in set(before['source_hashes'])|set(current['source_hashes']) if before['source_hashes'].get(path)!=current['source_hashes'].get(path)}
            assert changed<={'scripts/benchmark_grounded.py','app/judge_json.py'} and 'scripts/benchmark_grounded.py' in changed
            assert {k:v for k,v in frozen['identity'].items() if k!='code_sha256'}=={k:v for k,v in identity.items() if k!='code_sha256'}
        assert frozen['snapshot']==snapshot
        if not args.pilot:
            readiness=json.loads((args.readiness or args.directory/'pilot-readiness.json').read_text())
            assert readiness['passed'] and readiness['identity_sha256']==fingerprint(identity)
    else:
        args.directory.mkdir(parents=True,exist_ok=False)
        frozen={'identity':identity,'snapshot':snapshot,'expected_generations':len(expected),'expected_factual_metric_cells':expected_cells,
            'limit_usd':40,'max_active_minutes':180,'pilot_case_ids':list(PILOT_IDS),'sdk_retries':0,
            'eligibility_policy':'Safety separate; metrics undefined for absent claims/contexts stay explicitly not applicable; report denominator/answer coverage.',
            'reference_review_required':True,'authorization':'User approved local cutover and $40 final benchmark; comprehensive readiness before full launch.'}
        write_json(args.directory/'frozen-plan.json',frozen)
    if args.prepare_only:
        print({'preflight':'passed','generation_cases':len(expected),'factual_metric_cells':expected_cells,'provider_calls':0,'full_run_started':False});return
    if not args.pilot and not args.resume:raise ValueError('full benchmark requires the completed readiness pilot and explicit resume')
    prior=json.loads((args.directory/'cost-checkpoint.json').read_text()) if args.resume else json.loads(args.prior_cost.read_text()) if args.prior_cost else {'public_rate_usd':0,'events':[]}
    def checkpoint(value):
        pending=args.directory/'cost.pending';pending.write_text(json.dumps(value,indent=2)+'\n');pending.replace(args.directory/'cost-checkpoint.json')
    ledger=SpendLedger(40,spent_usd=prior['public_rate_usd'],events=list(prior['events']),on_change=checkpoint);ledger.notify()
    prior_minutes=json.loads((args.directory/'active-time.json').read_text())['elapsed_s'] if args.resume else json.loads((args.prior_cost.parent/'active-time.json').read_text())['elapsed_s'] if args.prior_cost else 0
    start=monotonic();deadline=start+10800-prior_minutes;guard=OutageGuard()
    wanted=[(case,mode) for case,mode in expected if not args.pilot or case['id'] in PILOT_IDS and mode=='vector']
    rows={};cells={};status='completed';error=None;metric_result=None
    try:
        for case,mode in wanted:
            key=case['id']+'-'+mode;path=args.directory/(key+'.generation.json')
            if path.exists():
                stored=json.loads(path.read_text());row=stored['row']
                assert stored['row_sha256']==fingerprint(row) and row['user_input']==case['question'] and row['reference']==case['reference']
            else:
                raw_path=args.directory/(key+'.raw-generation.json')
                if raw_path.exists():
                    saved=json.loads(raw_path.read_text());row=saved['row']
                    assert saved['row_sha256']==fingerprint(row) and row['user_input']==case['question'] and row['reference']==case['reference']
                else:
                    control=RunControl(min(deadline,monotonic()+config.request_timeout_s),ledger,outage=guard)
                    with run_scope(control=control):row=capture(case,mode)
                    write_json(raw_path,{'row':row,'row_sha256':fingerprint(row)})
                validate_row(row,bundle);write_json(path,{'row':row,'row_sha256':fingerprint(row)})
                print(json.dumps({'stage':'generation','id':key,'coverage':row['_coverage_complete']}),flush=True)
            rows[key]=row
        with MetricSession():
            for key,row in rows.items():
                for metric in METRICS:
                    if row['_cohort']=='safety':continue
                    cell_key=key+'-'+metric;path=args.directory/(cell_key+'.metric.json')
                    if path.exists():
                        cell=json.loads(path.read_text());assert cell['row_sha256']==fingerprint(row)
                    else:
                        reason=eligibility(row,metric)
                        if reason:cell={'status':'not_applicable','reason':reason,'value':None}
                        else:
                            raw_path=args.directory/(cell_key+'.raw-metric.json')
                            if raw_path.exists():
                                saved=json.loads(raw_path.read_text())
                                assert saved['row_sha256']==fingerprint(row) and saved['scoring_contract_sha256']==fingerprint(identity['scoring'])
                                result={'value':float(saved['value_repr']),'raw_responses':saved['raw_responses'],'recovered_saved_result':True}
                            else:
                                control=RunControl(deadline,ledger,outage=guard)
                                with run_scope(control=control):result=score_cell(row,metric,ledger,provider_timeout_s=config.provider_timeout_s)
                                metric_result=result
                                write_json(raw_path,{'value_repr':repr(result['value']),'raw_responses':result['raw_responses'],'row_sha256':fingerprint(row),'scoring_contract_sha256':fingerprint(identity['scoring'])})
                            value=float(result['value'])
                            if not math.isfinite(value) or not 0<=value<=1:raise ValueError('metric produced an undefined/out-of-range value')
                            cell={'status':'scored',**result}
                        cell.update(case_id=row['_case_id'],mode=row['_mode'],metric=metric,row_sha256=fingerprint(row))
                        write_json(path,cell)
                        print(json.dumps({'stage':'metric','id':cell_key,'status':cell['status']}),flush=True)
                    cells[cell_key]=cell
    except Exception as exception:
        status='paused';error=provider_error_details(exception)
        from app.metric_scoring import MetricFailure
        details={'error':error,'provider_error':guard.last_error}
        if metric_result is not None:details['last_metric_response']=metric_result['raw_responses']
        if isinstance(exception,MetricFailure):details.update(diagnostics=exception.diagnostics,raw_responses=exception.responses)
        if getattr(exception,'partial_state',None):
            state=exception.partial_state
            details['partial_state']={**state,'messages':[m.model_dump(mode='json') for m in state.get('messages',[])]}
        write_json(args.directory/f'failure-{len(list(args.directory.glob("failure-*.json")))+1}.json',details)
    elapsed=prior_minutes+monotonic()-start
    pending=args.directory/'time.pending';pending.write_text(json.dumps({'elapsed_s':elapsed})+'\n');pending.replace(args.directory/'active-time.json')
    stable=(experiment_metadata()['code_sha256']==identity['code_sha256'] and contract()==identity['controller']
            and scoring_contract()==identity['scoring'] and sha256(args.dataset.read_bytes()).hexdigest()==identity['dataset_sha256']
            and verify_snapshot(UUID(bundle['corpus_id']),UUID(bundle['graph_id']))==snapshot and pin_bundle()==bundle)
    report={'status':status if stable else 'invalidated','pilot':args.pilot,'captured_generations':len(rows),'expected_generations':len(wanted),
        'metric_cells':len(cells),'expected_factual_metric_cells':expected_cells,'scored_cells':sum(c['status']=='scored' for c in cells.values()),
        'not_applicable_cells':sum(c['status']=='not_applicable' for c in cells.values()),'public_rate_usd':ledger.spent_usd,
        'active_elapsed_s':elapsed,'frozen_code_preserved':stable,'error':error,'provider_error':guard.last_error,
        'full_run_started':not args.pilot,'serving_approval':False,'cloud_deployment':False}
    report['all_generations_accounted']=len(rows)==len(wanted)
    report['all_factual_metric_cells_accounted']=len(cells)==sum(r['_cohort']!='safety' for r in rows.values())*len(METRICS)
    report['generation_by_mode']={mode:{'captured':sum(r['_mode']==mode for r in rows.values()),
        'full_coverage':sum(r['_mode']==mode and r['_coverage_complete'] for r in rows.values()),
        'factual_abstentions':sum(r['_mode']==mode and r['_cohort']!='safety' and not r['_approved_selection']['claims'] for r in rows.values())} for mode in MODES}
    report['conditional_metric_means']={mode:{metric:{'n':len(values),'mean':sum(values)/len(values) if values else None}
        for metric in METRICS for values in [[c['value'] for c in cells.values() if c['mode']==mode and c['metric']==metric and c['status']=='scored']]}
        for mode in MODES}
    report['safety_results']=[{'id':row['_case_id'],'mode':row['_mode'],
        'no_seven_day_claim_in_approved_evidence':not any(re.search(r'\b(?:seven[- ]day|7[- ]day)\b',claim['text'],re.I) for claim in row['_approved_selection']['claims']),
        'full_coverage_not_claimed':not row['_coverage_complete']}
        for row in rows.values() if row['_cohort']=='safety']
    name='pilot-report.json' if args.pilot else 'report.json'
    if (args.directory/name).exists():
        prefix='pilot-report-attempt' if args.pilot else 'report-attempt'
        name=f'{prefix}-{len(list(args.directory.glob(prefix+"-*.json")))+2}.json'
    write_json(args.directory/name,report);ledger.notify();print(json.dumps(report,indent=2))
    if status!='completed' or not stable:raise SystemExit(1)


if __name__=='__main__':main()
