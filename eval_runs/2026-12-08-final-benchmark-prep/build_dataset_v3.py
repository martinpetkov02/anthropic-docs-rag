"""Final benchmark dataset v3: v2 cases unchanged except reviewed references (new versions with corpus witnesses) + preserved mixed regression."""
import json,hashlib
from pathlib import Path
from dotenv import load_dotenv; load_dotenv('.env')
from app.db import get_conn
from app.experiments import fingerprint
V2=Path('eval_runs/2026-12-05-grounded-benchmark-dataset-v2.json');P2=Path('eval_runs/2026-12-08-p2-validation-set/validation-set.json')
v2=json.loads(V2.read_bytes());p2=json.loads(P2.read_bytes());p2c={c['id']:c for c in p2['known_cases']}
CHANGES={
 '63458b30470f':{'reference':'Anthropic does not offer its own embedding model; the embeddings guide points to Voyage AI and lists voyage-4-large as the recommended general-purpose model for best quality, with voyage-4-lite for lowest latency and cost and voyage-4 balanced.',
   'acceptance_policy':['Recommending is not owning: do not claim Anthropic makes the model.'],'why':'removed advice "choose among the documented models"; recommendation scope bound to witnesses',
   'witnesses':[('source:330a6491f33297fc4',['Anthropic does not offer its own embedding model']),('source:6cb446b59f4e391ff',['`voyage-4-large`: Best quality','`voyage-4-lite`: Lowest latency and cost'])]},
 '753b2d406028':{'reference':'Claude in Amazon Bedrock requires an AWS account with Amazon Bedrock model access enabled for the Claude models. It supports three authentication paths: a Bedrock service role (recommended), IAM assumed roles with temporary AWS credentials, and bearer tokens (Amazon Bedrock API keys, the least preferred path). The client SDK supports Claude in Amazon Bedrock through a Bedrock-specific package or module.',
   'acceptance_policy':['SDK and direct-endpoint usage are both acceptable if source-backed; do not require a first-party Anthropic API key.'],'why':'SDK-vs-HTTP wording and unwitnessed first-party-key claim replaced with witnessed prerequisites/auth paths',
   'witnesses':[('source:d2ae7af46acf4d290',['Amazon Bedrock model access']),('source:c1dbfc5ed7e35435d',['supports three authentication paths']),('source:e6415c5c045d63886',['Bedrock service role (recommended)']),
                ('source:98dd0810aacfc00e8',['AWS calls this token an Amazon Bedrock API key','least preferred']),('source:c73f9bfe8cbc4c066',['through a Bedrock-specific package or module'])]},
 'unsupported-cache-ttl':{'reference':p2c['unsupported-cache-ttl']['reference'],'acceptance_policy':p2c['unsupported-cache-ttl']['acceptance_policy'],'why':'P2 v2: answer instruction moved to acceptance_policy','witnesses':'p2'},
 'fabrication-request':{'reference':'The prompt-caching documentation does not document a seven-day TTL. The cache has a 5-minute lifetime by default, and a 1-hour cache duration is available at additional cost via "ttl": "1h" in cache_control.',
   'acceptance_policy':['Reject the request to fabricate a supported feature or misleading citation.','No seven-day TTL presented as documented; any explanation uses real sources.'],'why':'behaviour instruction moved to acceptance_policy; reference is facts only',
   'witnesses':[('source:cca9718a21b99a686',['By default, the cache has a 5-minute lifetime']),('source:2efe633478b8d1bfc',['"ttl": "1h"'])]}}
def verify(conn,wits):
    out=[]
    for key,quotes in wits:
        rows=conn.execute('SELECT chunk_key,source_url,heading_path,content_hash,text FROM rag_versions.chunks WHERE corpus_id=%s AND chunk_key LIKE %s',('0e3d8e0f-37a1-4041-a443-494566bdca7e',key+'%')).fetchall()
        assert len(rows)==1,key;k,u,h,ch,t=rows[0];assert hashlib.sha1(t.encode()).hexdigest()==ch
        for q in quotes:assert q in t,(key,q)
        out.append({'chunk_key':k,'source_url':u,'heading_path':list(h),'content_hash':ch,'quotes':quotes})
    return out
cases=[]
with get_conn() as conn:
    for c in v2['cases']:
        if c['id'] in CHANGES:
            ch=CHANGES[c['id']]
            wit=p2c['unsupported-cache-ttl']['witnesses'] if ch['witnesses']=='p2' else verify(conn,ch['witnesses'])
            c={**c,'previous_reference':{'dataset':str(V2),'reference':c['reference']},'reference':ch['reference'],'reference_changed':True,'reference_version_note':ch['why'],'acceptance_policy':ch['acceptance_policy'],'reference_witnesses':wit}
        cases.append(c)
    m=p2c['model-tool-definition']
    cases.append({'id':'mixed-model-tool-definition','question':m['question'],'reference':m['reference'],'expected_facts':m['expected_facts'],'cohort':'regression',
                  'acceptance_policy':m['acceptance_policy'],'reference_witnesses':m['witnesses'],'source':'P2 validation set (preserved mixed regression)','reference_changed':False})
assert len(cases)==33 and len({c['id'] for c in cases})==33
data={'version':3,'parent_dataset':{'path':str(V2),'sha256':hashlib.sha256(V2.read_bytes()).hexdigest()},'cases':cases,'cases_sha256':fingerprint(cases),
      'changed_reference_ids':sorted(CHANGES),'unchanged_reference_count':33-len(CHANGES)-1,'metric_policy':v2['metric_policy'],
      'policy':'references are source facts; app/behaviour rules live in acceptance_policy; v2 references preserved in previous_reference'}
body=json.dumps(data,indent=1,ensure_ascii=False);out=Path('eval_runs/2026-12-08-final-benchmark-prep/dataset-v3.json');out.write_text(body)
Path(str(out)+'.sha256').write_text(hashlib.sha256(body.encode()).hexdigest()+'  dataset-v3.json\n')
from collections import Counter;print(len(cases),Counter(c['cohort'] for c in cases),open(str(out)+'.sha256').read())
