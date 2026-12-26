"""Source-bound code, protocol actions and instruction groups; never generated steps."""
import json
import re

from app.markdown_blocks import blocks


_ENDPOINT=re.compile(r'^\s*(?:\*\*)?(GET|POST|PUT|PATCH|DELETE|HEAD|OPTIONS)(?:\*\*)?\s+`?(/[^\s`]+)`?\s*$',re.I)
_ORDERED=re.compile(r'^([ \t]*)(\d+)[.)][ \t]+',re.M)
_FIELD=re.compile(r'^[ \t]*("(?:[^"\\]|\\.)+")[ \t]*:[ \t]*')


def _trim(text,start,end):
    raw=text[start:end]
    return start+len(raw)-len(raw.lstrip()),end-(len(raw)-len(raw.rstrip()))


def _entry(identity,source_id,kind,text,spans,**metadata):
    return {'excerpt_id':identity,'source_id':source_id,'kind':kind,'text':text,'spans':tuple(spans),**metadata}


def _section_role(source,info):
    heading=' '.join(source.get('heading_path',())[-2:]).lower()
    if re.search(r'\b(response|output|returns)\b',info,re.I) or re.search(r'\b(response|returns)\b',heading):return 'response'
    if re.search(r'\b(install|installation|prerequisites|environment)\b|before you (?:start|begin)',heading):return 'preparation'
    if re.search(r'\b(authenticate|authentication|authorization|credentials|configuration)\b',heading):return 'configuration'
    return None


def _operational(language,body):
    if language=='cli':
        first=next((line.strip() for line in body.splitlines() if line.strip() and not line.lstrip().startswith('#')),'')
        return bool(re.match(r'^[\w./-]+[ \t]+[\w./-]',first) and not re.match(r'^\w+[ \t]*:',first))
    if language in ('curl','bash','sh','shell','powershell'):
        return bool(re.search(r'^\s*(?:curl|wget|http)\s+https?://',body,re.M))
    return bool(re.search(r'\b\w+(?:\.\w+){2,}\s*\(',body) or re.search(r'\.(?:get|post|put|patch|delete|request)\s*\(',body))


def _scalar(value):
    return value is None or isinstance(value,(str,int,float,bool)) or isinstance(value,list) and all(_scalar(item) and not isinstance(item,list) for item in value)


def _code_fields(source_id,source,base,block,offset):
    text=source['text'];lines=block.text.splitlines(keepends=True)
    opening=(offset,offset+len(lines[0].rstrip('\r\n')))
    closing_start=offset+sum(map(len,lines[:-1]));closing=(closing_start,closing_start+len(lines[-1].rstrip('\r\n')))
    position=offset+len(lines[0]);comments=[];result={};number=0;identifier_number=0
    for line in lines[1:-1]:
        marker=_FIELD.match(line)
        if line.lstrip().startswith(('//','#')):
            comments.append((position,position+len(line.rstrip('\r\n'))))
        elif marker:
            try:
                name=json.loads(marker.group(1))
            except json.JSONDecodeError:
                comments=[]
                position+=len(line)
                continue
            identifier_number+=1;identity=f'{base}:ID{identifier_number}'
            name_start=position+marker.start(1);name_end=position+marker.end(1)
            identifier_type='field' if _section_role(source,lines[0])=='response' else 'parameter'
            result[identity]=_entry(identity,source_id,'identifier_fragment',text[name_start:name_end],[(name_start,name_end)],identifier_type=identifier_type,identifier_name=name)
            try:value,_=json.JSONDecoder().raw_decode(line[marker.end():].lstrip())
            except ValueError:value=object()
            if _scalar(value):
                start=comments[0][0] if comments else position
                left,right=_trim(text,start,position+len(line.rstrip('\r\n')))
                number+=1;identity=f'{base}:CF{number}'
                rendered=text[opening[0]:opening[1]]+'\n'+text[left:right]+'\n'+text[closing[0]:closing[1]]
                result[identity]=_entry(identity,source_id,'code_fragment',rendered,[opening,(left,right),closing],lookup_eligible=True,identifier_type=identifier_type,identifier_name=name)
            comments=[]
        else:comments=[]
        position+=len(line)
    return result


def augment_candidates(sources,candidates):
    result={}
    for identity,entry in candidates.items():
        if entry['kind']=='prose' and _ENDPOINT.fullmatch(entry['text']):entry['procedure_role']='execution'
    for source_id,source in sources.items():
        text=source['text'];offset=0
        for number,block in enumerate(blocks(text),1):
            if block.kind=='code' and block.closed:
                start,end=_trim(text,offset,offset+len(block.text))
                base=next((key for key,value in candidates.items() if value['source_id']==source_id and value['kind']=='code' and value['spans']==((start,end),)),None)
                if base:
                    lines=block.text.splitlines(keepends=True)
                    info=re.sub(r'^\s*[`~]+','',lines[0]).strip();language=info.split()[0].lower() if info else ''
                    body=''.join(lines[1:-1]);role=_section_role(source,info)
                    try:value=json.loads(body);single=isinstance(value,dict) and len(value)==1 and all(_scalar(item) for item in value.values())
                    except ValueError:single=False
                    entry=candidates[base];entry['lookup_eligible']=single
                    if single:entry.update(identifier_type='field' if role=='response' else 'parameter',identifier_name=next(iter(value)))
                    entry['code_language']=language
                    if role in ('preparation','configuration'):entry['procedure_role']=role
                    elif role!='response' and _operational('cli' if re.search(r'\bCLI\b',info,re.I) else language,body):entry['procedure_role']='execution'
                    elif role!='response' and language in ('json','yaml','yml'):entry['procedure_role']='configuration'
                    result.update(_code_fields(source_id,source,base,block,offset))
            elif block.kind=='prose':
                for paragraph_number,paragraph in enumerate(re.finditer(r'\S.*?(?=\n\s*\n|\Z)',block.text,re.S),1):
                    raw=paragraph.group();markers=list(_ORDERED.finditer(raw))
                    if _section_role(source,'')=='preparation' and len(re.findall(r'^[ \t]*[-*+]\s+',raw,re.M))>1:
                        a,b=_trim(text,offset+paragraph.start(),offset+paragraph.end())
                        key=f'{source_id}:PREP:{number}:{paragraph_number}'
                        result[key]=_entry(key,source_id,'instruction_list',text[a:b],[(a,b)],procedure_role='preparation',lookup_eligible=False)
                    if not markers:continue
                    paragraph_start=offset+paragraph.start();paragraph_end=offset+paragraph.end()
                    leading=text[text.rfind('\n',0,paragraph_start)+1:paragraph_start]
                    base_indent=len(leading) if not leading.strip() else 0
                    levels=[len(marker.group(1))+(base_indent if marker.start()==0 else 0) for marker in markers];level=min(levels)
                    roots=[marker for marker,indent in zip(markers,levels) if indent==level]
                    for value in candidates.values():
                        if value['source_id']==source_id and value['kind']=='prose' and any(a<paragraph_end and b>paragraph_start for a,b in value['spans']):
                            value['selectable']=False
                    for index,marker in enumerate(roots):
                        a=paragraph_start+marker.end();b=paragraph_start+(roots[index+1].start() if index+1<len(roots) else len(raw))
                        a,b=_trim(text,a,b);key=f'{source_id}:ORDER:{number}:{paragraph_number}:{index+1}'
                        result[key]=_entry(key,source_id,'prose',text[a:b],[(a,b)])
                    if len(roots)>1 and [int(marker.group(2)) for marker in roots]==list(range(int(roots[0].group(2)),int(roots[0].group(2))+len(roots))):
                        a,b=_trim(text,paragraph_start+roots[0].start(),paragraph_end);key=f'{source_id}:STEPS:{number}:{paragraph_number}'
                        role=_section_role(source,'') or 'configuration'
                        if re.search(r'\b(?:GET|POST|PUT|PATCH|DELETE)\s+`?/',raw,re.I) or re.search(r'`[^`]+\([^`]*\)`',raw):role='execution'
                        result[key]=_entry(key,source_id,'instruction_list',text[a:b],[(a,b)],procedure_role=role,lookup_eligible=False)
            offset+=len(block.text)
    candidates.update(result)
    return candidates


def procedure_bundles(sources,candidates,max_chars=6000,include_configuration=False):
    bundles={}
    for execution in candidates.values():
        if execution.get('procedure_role')!='execution':continue
        source=sources[execution['source_id']];language=execution.get('code_language','')
        compatible={}
        for role in ('preparation','configuration'):
            options=[]
            for entry in candidates.values():
                other=sources[entry['source_id']]
                if entry.get('procedure_role')!=role or other['source_url']!=source['source_url']:continue
                other_language=entry.get('code_language','')
                if role=='preparation' and entry['kind']=='code':
                    install=re.search(r'\b(pip|npm|dotnet|composer|bundle|gem|go)\s+(?:install|add|get)\b',entry['text'])
                    targets={'pip':('python',),'npm':('javascript','typescript'),'dotnet':('csharp',),'composer':('php',),'bundle':('ruby',),'gem':('ruby',),'go':('go',)}
                    if install and language not in targets[install.group(1)]:continue
                elif other_language and other_language not in ('json','yaml','yml','bash','sh','shell') and other_language!=language:continue
                options.append((abs(other.get('chunk_index',0)-source.get('chunk_index',0)),len(entry['text']),entry))
            compatible[role]=min(options,key=lambda item:item[:2])[2] if options else None
        for preparation,configuration in ((None,None),(compatible['preparation'],None),(None,compatible['configuration']),(compatible['preparation'],compatible['configuration'])):
            parts=[entry for entry in (preparation,configuration,execution) if entry is not None]
            if len('\n\n'.join(entry['text'] for entry in parts))>max_chars:continue
            ids={'preparation_id':preparation['excerpt_id'] if preparation else None,'configuration_id':configuration['excerpt_id'] if configuration else None,'execution_id':execution['excerpt_id']}
            if any(bundle['parts']==ids for bundle in bundles.values()):continue
            key=f'PB{len(bundles)+1}'
            bundles[key]={'bundle_id':key,'source_url':source['source_url'],'code_language':language,'parts':ids,'outcome':'operation'}
    if include_configuration:
        for entry in candidates.values():
            if entry['kind']!='code' or entry.get('procedure_role')!='configuration':continue
            if len(entry['text'])>max_chars:continue
            key=f'PB{len(bundles)+1}'
            bundles[key]={'bundle_id':key,'source_url':sources[entry['source_id']]['source_url'],'code_language':entry.get('code_language',''),
                'parts':{'preparation_id':None,'configuration_id':entry['excerpt_id'],'execution_id':None},'outcome':'configuration'}
    return bundles
