"""Development-only: dump generated answers beside references for manual review; no provider calls."""
import json,sys,glob,hashlib
from pathlib import Path
d=Path(sys.argv[1]);data=json.load(open('eval_runs/2026-12-08-final-benchmark-prep/dataset-v3.json'));cases={c['id']:c for c in data['cases']}
ids=sys.argv[2:] or list(cases)
def h(r):return hashlib.sha256(json.dumps([r['response'],r['retrieved_contexts']],ensure_ascii=False).encode()).hexdigest()[:10]
for cid in ids:
    c=cases[cid];rows={}
    for m in ('vector','hybrid'):
        p=d/f'{cid}-{m}.raw-generation.json'
        if p.exists():rows[m]=json.load(open(p))['row']
    if not rows:continue
    same=len(rows)==2 and h(rows['vector'])==h(rows['hybrid'])
    print('='*100);print(f"{cid} [{c['cohort']}] Q: {c['question']}");print('REF:',c['reference']);print('EXP:',c['expected_facts'],'| POLICY:',c.get('acceptance_policy',[]))
    for m,r in rows.items():
        if m=='hybrid' and same:print('-- hybrid: IDENTICAL to vector (answer+contexts)');continue
        print(f"-- {m}: coverage={r['_coverage_complete']} steps={r['_step_count']} claims={len(r['_approved_selection']['claims'])} unresolved={[u['question'][:70] for u in r['_approved_selection']['unresolved']]}")
        print(r['response'][:1400])
