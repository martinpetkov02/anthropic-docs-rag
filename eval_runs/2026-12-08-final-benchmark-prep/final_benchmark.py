"""Final benchmark (production modes vector+hybrid, smart scoring). Never runs graph-only. Resume-safe: never regenerates or re-scores."""
import argparse,json,math
from hashlib import sha256
from pathlib import Path
from time import monotonic,strftime
from uuid import UUID
from app.agent import pin_bundle
from app.experiments import experiment_metadata,fingerprint,write_json
from app.grounded_agent import contract
from app.index_versions import verify_snapshot
from app.metric_scoring import METRICS,MetricSession,score_cell,scoring_contract
from app.runtime import SpendLedger,RunControl,OutageGuard,run_scope,provider_error_details,RunStopped
from scripts.benchmark_grounded import capture,validate_row,eligibility
DATASET=Path('eval_runs/2026-12-08-final-benchmark-prep/dataset-v3.json')
MODES=('vector','hybrid');LIMIT_USD=35.0;LIMIT_S=10800
RULES=['The benchmark is a measurement, not a debugging round: small issues are published as known limitations, not fixed-and-rerun.',
 'Only a critical defect (confidently wrong or unsafe answer, invented claim/citation, broken source/ID proof) gets a fix, verified by a targeted re-check of affected rows only, never a second full run.',
 'A second full run only if a fix broadly changes the generation contract so conclusions are invalid AND the user explicitly agrees.',
 'Low metric averages, verbosity, namespace drift or judge noise are not reasons to rerun.']
SCOPE={'modes':list(MODES),'excluded':{'graph':'experimental graph-only mode excluded: known insufficient graph coverage (42-entity sealed graph); historical results cited as historical only'},
       'scoring':'all applicable vector cells; hybrid cells only where response or retrieved_contexts differ from the vector row (identical rows recorded with hashes, not re-scored); safety cohort reviewed manually, not scored'}
def rowhash(row):return sha256(json.dumps([row['response'],row['retrieved_contexts']],ensure_ascii=False).encode()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--directory',type=Path,required=True);p.add_argument('--score',action='store_true');p.add_argument('--prepare-only',action='store_true');a=p.parse_args();d=a.directory
    body=DATASET.read_bytes();assert sha256(body).hexdigest()==Path(str(DATASET)+'.sha256').read_text().split()[0]
    data=json.loads(body);assert fingerprint(data['cases'])==data['cases_sha256'];cases=data['cases']
    bundle=pin_bundle()
    identity={'controller':contract(),'scoring':scoring_contract(),'code_sha256':experiment_metadata()['code_sha256'],'dataset_sha256':sha256(body).hexdigest(),'bundle':bundle}
    factual=[c for c in cases if c['cohort']!='safety']
    counts={'cases':len(cases),'factual':len(factual),'safety':len(cases)-len(factual),'generations':len(cases)*len(MODES),'vector_cells_max':len(factual)*len(METRICS),'hybrid_cells_max':len(factual)*len(METRICS)}
    plan=d/'frozen-plan.json'
    if a.prepare_only:
        d.mkdir(parents=True,exist_ok=False)
        write_json(plan,{'identity':identity,'snapshot':verify_snapshot(UUID(bundle['corpus_id']),UUID(bundle['graph_id'])),'limit_usd':LIMIT_USD,'limit_s':LIMIT_S,'scope':SCOPE,'stopping_rules':RULES,'counts':counts,
            'case_ids':[c['id'] for c in cases],'authorization':'User approved 2026-12-08: final benchmark, vector+hybrid, smart scoring, graph-only excluded, $35 cap, stopping rules fixed before results.'})
        print({'prepared':True,**counts,'provider_calls':0});return
    frozen=json.loads(plan.read_text());assert frozen['identity']==identity,'runtime/scorer/code/dataset/bundle changed since freeze'
    ck=d/'cost-checkpoint.json';prior=json.loads(ck.read_text()) if ck.exists() else {'public_rate_usd':0,'events':[]}
    el=d/'elapsed.json';elapsed=json.loads(el.read_text())['s'] if el.exists() else 0
    def checkpoint(v):t=d/'cost.pending';t.write_text(json.dumps(v,indent=2)+'\n');t.replace(ck)
    ledger=SpendLedger(LIMIT_USD,spent_usd=prior['public_rate_usd'],events=list(prior['events']),on_change=checkpoint);ledger.notify()
    start=monotonic();control=RunControl(start+LIMIT_S-elapsed,ledger,outage=OutageGuard());records=[];status='completed';error=None
    try:
        with run_scope(control=control):
            if not a.score:
                for case in cases:
                    for mode in MODES:
                        key=f"{case['id']}-{mode}";target=d/(key+'.raw-generation.json')
                        if target.exists() or (d/(key+'.incomplete.json')).exists():continue
                        try:row=capture(case,mode)
                        except RunStopped as stop:
                            if stop.reason not in ('context_budget','step_budget'):raise
                            st=stop.partial_state or {}
                            write_json(d/(key+'.incomplete.json'),{'reason':stop.reason,'case_id':case['id'],'mode':mode,'partial_state':{k:v for k,v in st.items() if k!='messages'}})
                            records.append({'key':key,'valid':'incomplete:'+stop.reason,'coverage':False,'steps':st.get('step_count'),'usd_total':round(ledger.spent_usd,4)});print(records[-1],flush=True);continue
                        raw={'row':row,'row_sha256':fingerprint(row)};write_json(target,raw)
                        try:validate_row(row,bundle);write_json(d/(key+'.generation.json'),raw);valid=True
                        except ValueError as e:valid=str(e)
                        records.append({'key':key,'valid':valid,'coverage':row['_coverage_complete'],'steps':row['_step_count'],'usd_total':round(ledger.spent_usd,4)});print(records[-1],flush=True)
            else:
                with MetricSession():
                    for mode in MODES:
                        for case in factual:
                            key=f"{case['id']}-{mode}";gp=d/(key+'.generation.json')
                            if not gp.exists():continue
                            saved=json.loads(gp.read_text());row=saved['row'];assert saved['row_sha256']==fingerprint(row);validate_row(row,bundle)
                            vec=None
                            if mode=='hybrid' and (d/f"{case['id']}-vector.generation.json").exists():
                                vec=json.loads((d/f"{case['id']}-vector.generation.json").read_text())['row']
                            for metric in METRICS:
                                target=d/(key+'-'+metric+'.metric.json')
                                if target.exists():continue
                                reason=eligibility(row,metric)
                                if reason:result={'status':'not_applicable','reason':reason}
                                elif vec is not None and rowhash(vec)==rowhash(row):
                                    result={'status':'identical_to_vector','vector_cell':f"{case['id']}-vector-{metric}.metric.json",'row_content_sha256':rowhash(row)}
                                else:
                                    s=score_cell(row,metric,ledger)
                                    write_json(d/(key+'-'+metric+'.raw-metric.json'),{'value_repr':repr(s['value']),'raw_responses':s['raw_responses'],'row_sha256':saved['row_sha256']})
                                    v=float(s['value']);assert math.isfinite(v) and 0<=v<=1;result={'status':'scored','value':v}
                                write_json(target,{**result,'row_sha256':saved['row_sha256'],'scoring_contract_sha256':fingerprint(identity['scoring'])})
                                records.append({'key':key,'metric':metric,**result});print(records[-1],flush=True)
    except Exception as exc:
        status='paused';error={**provider_error_details(exc),'reason':getattr(exc,'reason',None),'message':str(exc)[:300]}
        st=getattr(exc,'partial_state',None)
        write_json(d/f'failure-{len(list(d.glob("failure-*.json")))+1}.json',{'error':error,'diagnostics':getattr(exc,'diagnostics',None),
            'partial_state':{k:v for k,v in (st or {}).items() if k!='messages'},'completed_records':records})
    el.write_text(json.dumps({'s':monotonic()-start+elapsed}))
    stable=contract()==identity['controller'] and scoring_contract()==identity['scoring'] and experiment_metadata()['code_sha256']==identity['code_sha256'] and pin_bundle()==bundle
    report={'status':status if stable else 'invalidated','records':records,'public_rate_usd':ledger.spent_usd,'incremental_public_rate_usd':ledger.spent_usd-prior['public_rate_usd'],
            'elapsed_s':monotonic()-start+elapsed,'frozen_preserved':stable,'error':error,'database_writes':0,'graph_only_run':False}
    write_json(d/(('scoring' if a.score else 'generation')+'-report-'+strftime('%H%M%S')+'.json'),report);ledger.notify()
    print({k:v for k,v in report.items() if k!='records'})
    if report['status']!='completed':raise SystemExit(1)
if __name__=='__main__':main()
