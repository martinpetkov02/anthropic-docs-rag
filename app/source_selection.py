"""Source-only answer selection; table context and rendered words are application-owned."""
import re
import textwrap
from hashlib import sha1
from enum import Enum
from typing import Annotated,Literal,Union

from pydantic import Field,create_model

from app.citations import render
from app.grounding import (ContractModel, ComparisonComponent, ApprovedEvidence, ApprovedComponent,
                           ApprovedSourceSelection, ApprovedClaim, VerifiedSelection, UnresolvedTopic,
                           ApprovedProcedurePart, _sources, source_excerpts, component_text, comparison_body)
from app.markdown_blocks import blocks


class ProcedureSelection(ContractModel):
    preparation_id: str | None = None
    configuration_id: str | None = None
    execution_id: Annotated[str,Field(min_length=1)] | None = None


class SelectionSlot(ContractModel):
    topic_id: str
    excerpt_ids: tuple[Annotated[str, Field(min_length=1)], ...] = Field(default=(), max_length=2)
    components: tuple[ComparisonComponent, ...] = Field(default=(), max_length=8)
    procedure: ProcedureSelection | None = Field(default=None,exclude_if=lambda value:value is None)


class SelectionDraft(ContractModel):
    answers: tuple[SelectionSlot, ...] = Field(min_length=1, max_length=8)


class SelectionChoice(ContractModel):
    topic_id: str
    primary_excerpt_id: Annotated[str,Field(min_length=1)] | None = None
    qualifier_excerpt_id: Annotated[str,Field(min_length=1)] | None = None
    components: tuple[ComparisonComponent,...] = Field(default=(),max_length=8)
    procedure_bundle_id: str | None = None


class SelectionProposal(ContractModel):
    answers: tuple[SelectionChoice,...] = Field(min_length=1,max_length=8)

    def to_draft(self,bundles=None):
        bundles=bundles or {}
        choices=[SelectionChoice.model_validate(choice.model_dump()) for choice in self.answers]
        if any(choice.procedure_bundle_id is not None and choice.procedure_bundle_id not in bundles for choice in choices):
            raise ValueError('unknown application-owned procedure bundle')
        return SelectionDraft(answers=[{'topic_id':choice.topic_id,
            'excerpt_ids':[identity for identity in (choice.primary_excerpt_id,choice.qualifier_excerpt_id) if identity is not None],
            'components':choice.components,
            'procedure':bundles[choice.procedure_bundle_id]['parts'] if choice.procedure_bundle_id is not None else None} for choice in choices])


class ScalarChoice(ContractModel):
    topic_id: str
    primary_excerpt_id: Annotated[str,Field(min_length=1)] | None=None
    qualifier_excerpt_id: Annotated[str,Field(min_length=1)] | None=None


class BundleChoice(ContractModel):
    topic_id: str
    procedure_bundle_id: Annotated[str,Field(min_length=1)] | None=None


class ContrastChoice(ContractModel):
    topic_id: str
    components: tuple[ComparisonComponent,...]=Field(default=(),max_length=8)


def _lookup_selectable(entry):
    return entry.get('selectable') is not False and entry.get('lookup_eligible') is not False and entry['kind'] not in ('table','table_row')


def _comparison_selectable(entry,scoped):
    # Scoped comparisons (candidate policy 9) share the lookup pool so section/footnote scope travels with each component.
    if scoped:return _lookup_selectable(entry)
    return entry.get('comparison_eligible',entry.get('selectable') is not False) and len(entry['spans'])==1 and entry['kind'] not in ('table_row','table_cell')


def selection_proposal_schema(plan,candidates,bundles,*,scoped_comparisons=False):
    scalar={key for key,entry in candidates.items() if _lookup_selectable(entry)}
    contrast={key for key,entry in candidates.items() if _comparison_selectable(entry,scoped_comparisons)}
    declared={(entry.get('identifier_type'),entry.get('identifier_name','').strip('`')) for entry in candidates.values() if entry['kind']=='identifier_list_item'}
    pools={}
    def identifiers(name,values):
        values=tuple(sorted(values))
        if not values:return type(None)
        if name not in pools:pools[name]=Enum(name,{f'I{i}':value for i,value in enumerate(values)},type=str)
        return pools[name] | None
    groups={}
    for topic in plan.topics:
        family=BundleChoice if topic.answer_kind in ('procedure','configuration') else ContrastChoice if topic.comparison_subjects else ScalarChoice
        key=(family,topic.identifier_type if topic.answer_kind=='identifier' else None,topic.answer_kind if family is BundleChoice else None)
        groups.setdefault(key,[]).append(topic.id)
    models=[]
    for (family,identifier_type,answer_kind),ids in groups.items():
        fields={'topic_id':(Literal[tuple(ids)],...)}
        if family is ScalarChoice:
            allowed={key for key in scalar if candidates[key].get('identifier_type')==identifier_type} if identifier_type else scalar
            if identifier_type:allowed={key for key in allowed if not (candidates[key]['kind']=='identifier_cell' and (identifier_type,candidates[key].get('identifier_name','').strip('`')) in declared)}
            fields.update(primary_excerpt_id=(identifiers('Identifier'+identifier_type.title() if identifier_type else 'ScalarExcerptID',allowed),None),
                          qualifier_excerpt_id=(identifiers('ScalarExcerptID',scalar),None))
        elif family is BundleChoice:
            outcome='operation' if answer_kind=='procedure' else 'configuration'
            fields['procedure_bundle_id']=(identifiers('Bundle'+outcome.title(),[key for key,bundle in bundles.items() if bundle['outcome']==outcome]),None)
        else:
            component=create_model('BoundComparisonComponent',__base__=ComparisonComponent,excerpt_id=(identifiers('ComparisonExcerptID',contrast),None))
            fields['components']=(tuple[component,...],Field(default=(),max_length=8))
        models.append(create_model(f'{family.__name__}{identifier_type or answer_kind or "ForRequest"}',__base__=family,**fields))
    choice=models[0] if len(models)==1 else Annotated[Union[tuple(models)],Field(discriminator='topic_id')]
    return create_model('SelectionProposal',__base__=SelectionProposal,answers=(tuple[choice,...],Field(min_length=1,max_length=8)))


def source_procedure_bundles(chunks,include_configuration=False):
    from app.procedure_sources import procedure_bundles
    candidates={key:entry for key,entry in source_candidates(chunks).items() if entry.get('selectable') is not False}
    return procedure_bundles(_sources(chunks),candidates,include_configuration=include_configuration)


def _trim(text, start, end):
    raw = text[start:end]
    return start + len(raw) - len(raw.lstrip()), end - len(raw) + len(raw.rstrip())


def _cells(line, offset):
    separators = []; index = 0; fence = 0
    while index < len(line):
        if line[index] == '\\':
            index += 2; continue
        if line[index] == '`':
            end = index + 1
            while end < len(line) and line[end] == '`': end += 1
            size = end - index
            if not fence: fence = size
            elif size == fence: fence = 0
            index = end; continue
        if line[index] == '|' and not fence: separators.append(index)
        index += 1
    bounds = [-1, *separators, len(line)]
    spans = [_trim(line, a + 1, b) for a, b in zip(bounds, bounds[1:])]
    if line.lstrip().startswith('|'): spans = spans[1:]
    if line.rstrip().endswith('|'): spans = spans[:-1]
    return [(offset + start, offset + end) for start, end in spans]


def _entry(identity, source_id, kind, text, spans):
    return {'excerpt_id': identity, 'source_id': source_id, 'kind': kind,
            'text': text, 'spans': tuple(dict.fromkeys((start,end) for start,end in spans if end>start))}


def _scope_header(source):
    spans=[];labels=[]
    for match in re.finditer(r'^\[(Page|Section): (.*)\]$',source,re.M):
        if source[:match.start()].strip() and not all(line.startswith(('[Page:','[Section:')) for line in source[:match.start()].splitlines() if line.strip()):break
        spans.append((match.start(),match.end()));labels.append(match.group(2))
    return spans,labels


def source_candidates(chunks):
    sources = _sources(chunks)
    excerpts = source_excerpts(chunks)
    result = {key: _entry(key, value['source_id'], value['kind'], value['text'], [(value['start'], value['end'])])
              for key, value in excerpts.items()}
    for key, value in list(result.items()):
        if value['kind'] != 'prose': continue
        source = sources[value['source_id']]['text']; start, end = value['spans'][0]
        raw = source[start:end]
        legacy_bullets = list(re.finditer(r'^(\s*)[-*+]\s+', raw, re.M))
        legacy_ids = []
        if len(legacy_bullets) >= 2:
            level = min(len(match.group(1)) for match in legacy_bullets)
            legacy_starts = [match.start() for match in legacy_bullets if len(match.group(1)) == level]
            for number, (a, b) in enumerate(zip(legacy_starts, [*legacy_starts[1:], len(raw)]), 1):
                left, right = _trim(source, start + a, start + b)
                identity = f'{key}:L{number}'
                result[identity] = _entry(identity, value['source_id'], 'prose', source[left:right], [(left, right)])
                legacy_ids.append(identity)
        bullets = list(re.finditer(r'^([ \t]*)[-*+][ \t]+', raw, re.M))
        if not bullets: continue
        leading = source[source.rfind('\n', 0, start) + 1:start]
        base_indent = len(leading) if not leading.strip() else 0
        indents = [len(match.group(1)) + (base_indent if match.start() == 0 else 0) for match in bullets]
        minimum = min(indents)
        starts = [match.start() for match, indent in zip(bullets, indents) if indent == minimum]
        prefix = raw[:starts[0]].strip()
        declaration=prefix;declaration_span=_trim(source,start,start+starts[0]) if prefix else None
        if not declaration:
            preceding=[entry for entry in excerpts.values() if entry['source_id']==value['source_id'] and entry['kind']=='prose'
                       and entry['end']<=start and not source[entry['end']:start].strip()]
            if preceding:
                previous=max(preceding,key=lambda entry:entry['end'])
                declaration=previous['text'];declaration_span=(previous['start'],previous['end'])
        identifier_types={kind.lower() for kind in re.findall(r'\b(model|provider|parameter|field|tool)s?\b',declaration,re.I)} if declaration.endswith(':') else set()
        identifier_type=next(iter(identifier_types)).lower() if len(identifier_types)==1 else None
        if len(starts) > 1 or prefix:
            result[key]['selectable'] = False
        if prefix:
            left, right = _trim(source, start, start + starts[0])
            identity = f'{key}:P1'
            result[identity] = _entry(identity, value['source_id'], 'prose', source[left:right], [(left, right)])
        for number, (a, b) in enumerate(zip(starts, [*starts[1:], len(raw)]), 1):
            left, right = _trim(source, start + a, start + b)
            identity = next((candidate for candidate in (key, *legacy_ids)
                             if result[candidate]['spans'] == ((left, right),)), f'{key}:A{number}')
            if identity not in result:
                result[identity] = _entry(identity, value['source_id'], 'prose', source[left:right], [(left, right)])
            name=re.match(r'[-*+][ \t]+(`+)([^`\n]+)\1(?:[ \t]*[:—-]|[ \t]|$)',source[left:right])
            if identifier_type and name:
                context=declaration_span;id_key=f'{identity}:ID'
                result[id_key]=_entry(id_key,value['source_id'],'identifier_list_item',source[context[0]:context[1]]+'\n\n'+source[left:right],[context,(left,right)])
                result[id_key].update(identifier_type=identifier_type,identifier_name=name.group(2))
        atomic_spans = {_trim(source, start + a, start + b) for a, b in zip(starts, [*starts[1:], len(raw)])}
        for identity in legacy_ids:
            if result[identity]['spans'][0] not in atomic_spans: result[identity]['selectable'] = False
        for number, (match, indent) in enumerate(zip(bullets, indents), 1):
            if match.start() in starts: continue
            stop = next((other.start() for other, level in zip(bullets[number:], indents[number:]) if level <= indent), len(raw))
            left, right = _trim(source, start + match.start(), start + stop)
            identity = f'{key}:N{number}'
            result[identity] = _entry(identity, value['source_id'], 'prose', source[left:right], [(left, right)])
    for source_id, source in sources.items():
        text = source['text']; offset = 0; previous = None
        for block in blocks(text):
            if block.kind == 'table':
                lines = block.text.splitlines(keepends=True)
                header = _cells(lines[0], offset)
                table_start, table_end = _trim(text, offset, offset + len(block.text))
                base = next((key for key, value in excerpts.items() if value['source_id'] == source_id and value['kind'] == 'table'
                             and value['start'] == table_start and value['end'] == table_end), None)
                if base:
                    caption = ()
                    if previous and previous[0] == 'prose':
                        paragraphs = list(re.finditer(r'\S.*?(?=\n\s*\n|\Z)', previous[1], re.S))
                        if paragraphs:
                            paragraph = paragraphs[-1]
                            raw = paragraph.group().strip()
                            if len(raw) <= 600 and not raw.startswith(('#', '[Page:', '[Section:', '<')):
                                caption = (_trim(text, previous[2] + paragraph.start(), previous[2] + paragraph.end()),)
                    row_offset = offset + len(lines[0]) + len(lines[1])
                    for number, line in enumerate(lines[2:], 1):
                        cells = _cells(line, row_offset); row_offset += len(line)
                        if len(cells) != len(header) or not cells or cells[0][0] == cells[0][1]: continue
                        values = [text[a:b] for a, b in cells]
                        headers = [text[a:b] for a, b in header]
                        prefix = (component_text(text[caption[0][0]:caption[0][1]]) + ' ') if caption else ''
                        subject = component_text(values[0])
                        header_kind=re.search(r'\b(model|provider|parameter|field|tool)s?\b',component_text(headers[0]),re.I)
                        if header_kind:
                            identity=f'{base}:R{number}:ID'
                            result[identity]=_entry(identity,source_id,'identifier_cell',prefix+component_text(headers[0])+': '+subject,[*caption,header[0],cells[0]])
                            result[identity].update(identifier_type=header_kind.group(1).lower(),identifier_name=subject,table_location=(base,number))
                        pairs = [f'{component_text(headers[column])}: {component_text(values[column])}' for column in range(1, len(cells)) if headers[column].strip() and values[column].strip()]
                        if pairs:
                            identity = f'{base}:R{number}'
                            result[identity] = _entry(identity, source_id, 'table_row', prefix + subject + ' — ' + '; '.join(pairs), [*caption, *header, *cells])
                        for column in range(1, len(cells)):
                            if not headers[column].strip() or not values[column].strip(): continue
                            identity = f'{base}:R{number}:C{column+1}'
                            result[identity] = _entry(identity, source_id, 'table_cell', prefix + subject + ' — ' + component_text(headers[column]) + ': ' + component_text(values[column]),
                                                      [*caption, cells[0], header[column], cells[column]])
                            result[identity]['table_location']=(base,number)
                            result[identity]['table_subject']=subject.strip('`')
            previous = (block.kind, block.text, offset)
            offset += len(block.text)
    from app.procedure_sources import augment_candidates
    from app.table_footnotes import attach
    result=attach(sources,augment_candidates(sources,result),cells=_cells,trim=_trim)
    for entry in list(result.values()):
        if entry['kind']!='prose' or entry.get('selectable') is False:continue
        source=sources[entry['source_id']]['text'];scope,labels=_scope_header(source)
        if not scope:continue
        spans=sorted(set([*scope,*entry['spans']]))
        if all(not source[b:c].strip() for (_,b),(c,_) in zip(spans,spans[1:])):spans=[(spans[0][0],spans[-1][1])]
        key=entry['excerpt_id']+':SCOPE'
        result[key]={**entry,'excerpt_id':key,'kind':'scoped_prose','text':' > '.join(labels)+':\n\n'+entry['text'],
                     'body_text':entry['text'],'spans':tuple(spans)}
        entry['comparison_eligible']=True
        entry['selectable']=False
    for entry in list(result.values()):
        if entry['kind'] not in ('table_cell','identifier_cell') or entry.get('selectable') is False:continue
        source=sources[entry['source_id']]['text'];scope,labels=_scope_header(source)
        if not scope:continue
        key=entry['excerpt_id']+':SCOPE'
        result[key]={**entry,'excerpt_id':key,'text':' > '.join(labels)+':\n\n'+entry['text'],
                     'spans':tuple(dict.fromkeys([*scope,*entry['spans']]))}
        entry['selectable']=False
        base,number=entry['table_location'];column=1 if entry['kind']=='identifier_cell' else int(entry['excerpt_id'].split(':C',1)[1].split(':',1)[0])
        result[base].setdefault('footnote_cells',{}).setdefault(str(number),{})[str(column)]=key
    return result


def draft_sources(chunks, plan, *, scoped_comparisons=False):
    candidates = source_candidates(chunks)
    procedures=any(topic.answer_kind in ('procedure','configuration') for topic in plan.topics)
    other_topics=any(topic.answer_kind not in ('procedure','configuration') for topic in plan.topics)
    identifiers=any(topic.answer_kind=='identifier' for topic in plan.topics)
    comparisons=any(topic.comparison_subjects for topic in plan.topics)
    scalars=any(not topic.comparison_subjects and topic.answer_kind not in ('procedure','configuration') for topic in plan.topics)
    declared={(entry.get('identifier_type'),entry.get('identifier_name','').strip('`')) for entry in candidates.values() if entry['kind']=='identifier_list_item'}
    result = []
    for identity, source in _sources(chunks).items():
        shown = []
        for entry in candidates.values():
            if entry['source_id'] != identity or entry['kind'] in ('table_row', 'table_cell'):continue
            if scoped_comparisons:
                if entry.get('selectable') is False and entry['kind']!='table':continue
            else:
                if entry.get('selectable') is False and entry['kind']!='table' and not (comparisons and entry.get('comparison_eligible')):continue
                if comparisons and not scalars and not procedures and (len(entry['spans'])!=1 or not entry.get('comparison_eligible',entry.get('selectable') is not False)):continue
            if entry['kind']=='identifier_list_item' and not identifiers:continue
            if entry['kind']=='identifier_cell' and (entry.get('identifier_type'),entry.get('identifier_name','').strip('`')) in declared:continue
            if procedures and not other_topics and not entry.get('procedure_role'):continue
            if not procedures and entry.get('lookup_eligible') is False:continue
            body = entry.get('body_text',entry['text'])
            if entry['kind'] == 'table':
                lines = body.splitlines(keepends=True)
                header = _cells(lines[0], 0)
                columns = '; '.join(f'C{number}={component_text(body[start:end])}' for number, (start, end) in enumerate(header, 1))
                marked = [lines[0], lines[1]]
                for number, line in enumerate(lines[2:], 1):
                    row_id = f"{entry['excerpt_id']}:R{number}"
                    scoped={column:key for column,key in entry.get('footnote_cells',{}).get(str(number),{}).items() if column!='1'}
                    overrides=' [SCOPED CELLS: '+', '.join(f'C{column}={key}' for column,key in scoped.items())+']' if scoped else ''
                    marked.append(f'[{row_id}]{overrides} {line}' if row_id in candidates else line)
                body = f'[COLUMN NUMBERS: {columns}]\n' + ''.join(marked) + '\nSelect a value cell by appending :C<number> to its row ID (columns 2 onward). Row and table IDs are context only, not lookup answers.'
                if entry.get('footnotes'):
                    body+='\nBOUND TABLE FOOTNOTES:\n'+'\n'.join(entry['footnotes'].values())+'\nUse the explicit SCOPED CELL ID when shown; bare footnotes and unscoped referenced cells are not selectable.'
            marker = 'TABLE CONTEXT' if entry['kind'] == 'table' else 'EXCERPT'
            if entry.get('identifier_type'):
                marker+=' IDENTIFIER '+entry['identifier_type'].upper()
            if procedures and entry.get('procedure_role'):
                marker='PROCEDURE '+entry['procedure_role'].upper()
            shown.append(f"[{marker} {entry['excerpt_id']} | {entry['kind']}]\n{body}")
        result.append({'source_id': identity, 'context': '\n'.join(line for line in source['text'].splitlines() if line.startswith(('[Page:', '[Section:'))),
                       'text': '\n\n'.join(shown)})
    return result


def _lookup_body(ids, candidates):
    return ' '.join(component_text(candidates[identity]['text']) for identity in ids)


def _procedure_entries(slot,candidates,configuration=False,*,enforce_selection=True):
    if slot.procedure is None:return []
    if configuration and slot.procedure.execution_id is not None:raise ValueError('configuration request requires a configuration object, not an invocation with unrelated operation settings')
    if slot.procedure.execution_id is None and not (configuration and slot.procedure.configuration_id is not None):raise ValueError('operation requires execution; configuration-only sources cannot replace it')
    if slot.procedure.execution_id is None and candidates.get(slot.procedure.configuration_id,{}).get('kind')!='code':raise ValueError('configuration outcome requires a concrete source configuration object, not an explanation')
    entries=[]
    for role in ('preparation','configuration','execution'):
        identity=getattr(slot.procedure,role+'_id')
        if identity is None:continue
        entry=candidates.get(identity)
        if entry is None or entry.get('procedure_role')!=role:raise ValueError('procedure part must select its declared source role; introductions and response examples are not operations')
        if enforce_selection and entry.get('selectable') is False:raise ValueError('detached table footnotes cannot be procedure steps')
        entries.append((role,entry))
    if len({entry['excerpt_id'] for _,entry in entries})!=len(entries):raise ValueError('duplicate procedure source part')
    return entries


def _procedure_body(entries):
    return '\n\n'.join(entry['text'] for _,entry in entries)


def bind_evidence(plan, draft, chunks, *, scoped_comparisons=False):
    if not isinstance(draft, SelectionDraft): raise ValueError('current answering requires source selections, not model prose')
    topics = {topic.id: topic for topic in plan.topics}; slots = {slot.topic_id: slot for slot in draft.answers}
    if len(slots) != len(draft.answers) or len(topics) != len(plan.topics) or set(slots) != set(topics):
        raise ValueError('one source selection or unknown slot required per frozen request')
    candidates = source_candidates(chunks)
    bound_sources=_sources(chunks)
    for identity, slot in slots.items():
        topic = topics[identity]
        if topic.answer_kind in ('procedure','configuration'):
            if slot.excerpt_ids or slot.components:raise ValueError('procedure request cannot be downgraded to scalar excerpts or comparisons')
            parts=_procedure_entries(slot,candidates,configuration=topic.answer_kind=='configuration')
            if len(_procedure_body(parts))>topic.response_limit:raise ValueError('procedure exceeds its response limit; do not truncate source')
            if len({bound_sources[entry['source_id']]['source_url'] for _,entry in parts})>1:
                raise ValueError('procedure parts must share one source document; do not mix platforms or products')
        elif topic.comparison_subjects:
            if slot.procedure is not None:raise ValueError('comparison cannot change into a procedure')
            if slot.excerpt_ids: raise ValueError('comparison requires per-subject components')
            if not slot.components: continue
            indices = [part.subject_index for part in slot.components]
            if sorted(indices) != list(range(1, len(topic.comparison_subjects)+1)): raise ValueError('one component or unknown required per comparison subject')
            selected = {}
            for part in slot.components:
                if part.excerpt_id is None: continue
                if part.excerpt_id not in candidates: raise ValueError('unretrieved comparison excerpt')
                entry = candidates[part.excerpt_id]
                if scoped_comparisons:
                    if not _comparison_selectable(entry,True): raise ValueError('comparison component must be a selectable scoped statement or field cell, not a combined block, row or table')
                else:
                    if not entry.get('comparison_eligible',entry.get('selectable') is not False): raise ValueError('select an atomic list item or prose prefix, not a combined source block')
                    if len(entry['spans']) != 1: raise ValueError('comparison requires an original contiguous statement')
                selected[part.subject_index] = entry['text']
            if len(comparison_body(topic.comparison_subjects, selected)) > topic.response_limit: raise ValueError('comparison exceeds response limit; do not truncate')
        else:
            if slot.procedure is not None:raise ValueError('lookup cannot change into a procedure')
            if slot.components: raise ValueError('lookup cannot change into a comparison')
            if len(set(slot.excerpt_ids)) != len(slot.excerpt_ids) or any(identity not in candidates for identity in slot.excerpt_ids):
                raise ValueError('lookup selects duplicate or unretrieved source candidate')
            if any(candidates[key].get('selectable') is False for key in slot.excerpt_ids):
                raise ValueError('select atomic list items or prose prefixes, not a combined source block')
            if any(candidates[key]['kind'] in ('table', 'table_row') for key in slot.excerpt_ids):
                raise ValueError('lookup table answers require field cells; whole tables and rows are source context only')
            if any(candidates[key].get('lookup_eligible') is False for key in slot.excerpt_ids):
                raise ValueError('field lookup requires a focused code fragment, not a whole operation/example')
            if topic.answer_kind=='identifier' and slot.excerpt_ids:
                if topic.identifier_type is None:raise ValueError('requested identifier type is missing')
                primary=candidates[slot.excerpt_ids[0]]
                if primary.get('identifier_type')!=topic.identifier_type:raise ValueError('identifier answer must select a source name of the requested type, not a description/provider')
                if len(slot.excerpt_ids)>1 and primary.get('table_location') and candidates[slot.excerpt_ids[1]].get('table_location') and primary['table_location']!=candidates[slot.excerpt_ids[1]]['table_location']:
                    raise ValueError('identifier and qualifier must use the same table row')
                if len(slot.excerpt_ids)>1 and candidates[slot.excerpt_ids[1]].get('table_subject') and primary.get('identifier_name','').strip('`')!=candidates[slot.excerpt_ids[1]]['table_subject']:
                    raise ValueError('identifier qualifier must describe the same named item')
            if len(_lookup_body(slot.excerpt_ids, candidates)) > topic.response_limit: raise ValueError('lookup selections exceed response limit; do not truncate')
    return slots


def verification_targets(plan, draft, chunks, *, scoped_comparisons=False):
    slots = bind_evidence(plan, draft, chunks, scoped_comparisons=scoped_comparisons); candidates = source_candidates(chunks); targets = {}
    for topic in plan.topics:
        slot = slots[topic.id]
        if topic.answer_kind in ('procedure','configuration'):
            parts=_procedure_entries(slot,candidates,configuration=topic.answer_kind=='configuration')
            if parts:
                targets[topic.id]={'topic_id':topic.id,'check_kind':'selected_configuration' if topic.answer_kind=='configuration' else 'selected_procedure','fact_question':topic.question,
                    'answer':_procedure_body(parts),'source_ids':list(dict.fromkeys(entry['source_id'] for _,entry in parts)),
                    'parts':[{'role':role,**entry} for role,entry in parts]}
        elif topic.comparison_subjects:
            for part in slot.components:
                if part.excerpt_id is None: continue
                entry = candidates[part.excerpt_id]
                key = f'{topic.id}:{part.subject_index}'
                targets[key] = {'topic_id': key, 'check_kind': 'selected_excerpt', 'fact_question': topic.question,
                                'required_subject': topic.comparison_subjects[part.subject_index-1],
                                'answer': entry['text'], 'source_ids': [entry['source_id']]}
        elif slot.excerpt_ids:
            selected = [candidates[key] for key in slot.excerpt_ids]
            targets[topic.id] = {'topic_id': topic.id, 'check_kind': 'selected_identifier' if topic.answer_kind=='identifier' else 'selected_lookup', 'fact_question': topic.question,
                'identifier_type':topic.identifier_type,
                'answer': '\n\n'.join(entry['text'] for entry in selected), 'source_ids': list(dict.fromkeys(entry['source_id'] for entry in selected)),
                'selections': selected}
    return targets


def _proofs(entry, source):
    return tuple(ApprovedEvidence(entry['source_id'], source['text'][start:end], sha1(source['text'].encode()).hexdigest(),
                                 source['source_url'], source.get('corpus_id'), source.get('chunk_key'), start, end) for start, end in entry['spans'])


def verify_selection(plan, draft, audit, chunks, *, scoped_comparisons=False):
    slots = bind_evidence(plan, draft, chunks, scoped_comparisons=scoped_comparisons); targets = verification_targets(plan, draft, chunks, scoped_comparisons=scoped_comparisons)
    checks = {check.topic_id: check for check in audit.answers}
    if len(checks) != len(audit.answers) or set(checks) != set(targets): raise ValueError('audit must check every selected target exactly once')
    passed = set()
    for identity, check in checks.items():
        if set(check.supporting_source_ids) - set(targets[identity]['source_ids']) or check.accepted != bool(check.supporting_source_ids):
            raise ValueError('source verdict must name actual selected support')
        if check.accepted:
            if set(check.supporting_source_ids) != set(targets[identity]['source_ids']): raise ValueError('audit must support every selected source, not silently drop context')
            passed.add(identity)
    candidates = source_candidates(chunks); sources = _sources(chunks); approved = []
    for topic in plan.topics:
        slot = slots[topic.id]
        if topic.answer_kind in ('procedure','configuration'):
            if topic.id in passed:
                entries=_procedure_entries(slot,candidates,configuration=topic.answer_kind=='configuration')
                parts=tuple(ApprovedProcedurePart(role,ApprovedSourceSelection(entry['excerpt_id'],entry['kind'],entry['text'],_proofs(entry,sources[entry['source_id']]))) for role,entry in entries)
                approved.append(ApprovedClaim(topic.id,_procedure_body(entries),tuple(proof for part in parts for proof in part.selection.evidence),procedure_parts=parts,configuration=topic.answer_kind=='configuration'))
        elif topic.comparison_subjects:
            parts = []
            for part in slot.components:
                if f'{topic.id}:{part.subject_index}' not in passed: continue
                entry = candidates[part.excerpt_id]
                proofs = _proofs(entry, sources[entry['source_id']])
                scoped = ApprovedSourceSelection(part.excerpt_id, entry['kind'], entry['text'], proofs) if scoped_comparisons else None
                parts.append(ApprovedComponent(part.subject_index, topic.comparison_subjects[part.subject_index-1], part.excerpt_id, entry['text'], proofs[0], scoped))
            if parts:
                text = comparison_body(topic.comparison_subjects, {part.subject_index: part.text for part in parts})
                evidence = tuple(proof for part in parts for proof in (part.selection.evidence if part.selection else (part.evidence,)))
                approved.append(ApprovedClaim(topic.id, text, evidence, tuple(parts), tuple(topic.comparison_subjects), len(parts) == len(topic.comparison_subjects)))
        elif topic.id in passed:
            selections = tuple(ApprovedSourceSelection(key, candidates[key]['kind'], candidates[key]['text'], _proofs(candidates[key], sources[candidates[key]['source_id']])) for key in slot.excerpt_ids)
            approved.append(ApprovedClaim(topic.id, _lookup_body(slot.excerpt_ids, candidates), tuple(proof for selection in selections for proof in selection.evidence), selections=selections))
    covered = {claim.id for claim in approved if claim.complete}
    return VerifiedSelection(tuple(approved), tuple(UnresolvedTopic(topic.id, topic.question) for topic in plan.topics if topic.id not in covered))


def retain_approved(draft, selection, plan):
    slots = {slot.topic_id: slot for slot in draft.answers}
    for claim in selection.claims if selection else ():
        if claim.procedure_parts:
            slots[claim.id]=SelectionSlot(topic_id=claim.id,procedure={part.role+'_id':part.selection.excerpt_id for part in claim.procedure_parts})
        elif claim.comparison_subjects:
            selected = {part.subject_index: part.excerpt_id for part in slots.get(claim.id, SelectionSlot(topic_id=claim.id)).components}
            selected.update({part.subject_index: part.excerpt_id for part in claim.components})
            slots[claim.id] = SelectionSlot(topic_id=claim.id, components=[{'subject_index': index, 'excerpt_id': selected.get(index)} for index in range(1, len(claim.comparison_subjects)+1)])
        else: slots[claim.id] = SelectionSlot(topic_id=claim.id, excerpt_ids=[part.excerpt_id for part in claim.selections])
    return SelectionDraft(answers=[slots[topic.id] for topic in plan.topics])


def _render_entry(entry,citation):
    if entry['kind'] in ('code','code_fragment','instruction_list','identifier_list_item','scoped_prose'):
        prefix='Source fragment (not a complete runnable example):\n\n' if entry['kind']=='code_fragment' else ''
        body=entry['text']
        if entry['kind'] in ('code','code_fragment'):
            lines=body.splitlines(keepends=True)
            content=textwrap.dedent(''.join(lines[1:-1]))
            body=lines[0].strip()+'\n'+content+('' if content.endswith('\n') else '\n')+lines[-1].strip()
        return prefix+body+'\n\n'+citation
    return component_text(entry['text'])+' '+citation


def render_selection(selection, chunks, *, revision=1):
    if type(revision) is not int or revision not in (1, 2, 3, 4): raise ValueError('unsupported source renderer revision')
    sources = _sources(chunks); candidates = source_candidates(chunks); lines = []; shown = set()
    for claim in selection.claims:
        for proof in claim.evidence:
            source = sources.get(proof.source_id)
            if not source or sha1(source['text'].encode()).hexdigest() != proof.content_hash or source['source_url'] != proof.source_url or source.get('corpus_id') != proof.corpus_id or source.get('chunk_key') != proof.chunk_key:
                raise ValueError('selected source changed')
            if source['text'][proof.span_start:proof.span_end] != proof.quote: raise ValueError('selected source span changed')
        if claim.procedure_parts:
            if revision<3 or claim.comparison_subjects or claim.selections:raise ValueError('procedure requires its own rendering contract')
            roles=[part.role for part in claim.procedure_parts]
            if roles!=[role for role in ('preparation','configuration','execution') if role in roles] or not ('execution' in roles or claim.configuration and 'configuration' in roles):
                raise ValueError('procedure roles/order changed')
            slot=SelectionSlot(topic_id=claim.id,procedure={part.role+'_id':part.selection.excerpt_id for part in claim.procedure_parts})
            entries=_procedure_entries(slot,candidates,configuration=claim.configuration and slot.procedure.execution_id is None,enforce_selection=False)
            if _procedure_body(entries)!=claim.text:raise ValueError('procedure composition changed')
            if len({sources[entry['source_id']]['source_url'] for _,entry in entries})!=1:raise ValueError('procedure source document changed')
            pieces=[]
            for part,(role,entry) in zip(claim.procedure_parts,entries):
                selected=part.selection
                if selected.kind!=entry['kind'] or selected.text!=entry['text'] or selected.evidence!=_proofs(entry,sources[entry['source_id']]):
                    raise ValueError('procedure source part changed')
                citation,_=render(f"[{entry['source_id']}]",chunks)
                if citation is None:raise ValueError('invalid procedure citation')
                pieces.append(role.capitalize()+':\n\n'+_render_entry(entry,citation))
            lines.append('\n\n'.join(pieces))
        elif claim.comparison_subjects:
            parts = {part.subject_index: part for part in claim.components}
            if comparison_body(claim.comparison_subjects, {index: part.text for index, part in parts.items()}) != claim.text:
                raise ValueError('comparison composition changed')
            if revision>=4:
                pieces = []
                for index, subject in enumerate(claim.comparison_subjects, 1):
                    if index not in parts: pieces.append(f'{subject}: not verified from retrieved evidence'); continue
                    part = parts[index]; selected = part.selection; entry = candidates.get(part.excerpt_id)
                    if selected is None or not entry or selected.excerpt_id != part.excerpt_id or selected.kind != entry['kind'] or selected.text != entry['text'] or part.text != entry['text']:
                        raise ValueError('scoped comparison component changed')
                    if selected.evidence != _proofs(entry, sources[entry['source_id']]) or part.evidence != selected.evidence[0]:
                        raise ValueError('scoped comparison proof changed')
                    citation, _ = render(f"[{entry['source_id']}]", chunks)
                    if citation is None: raise ValueError('invalid selected citation')
                    pieces.append(subject + ':\n\n' + _render_entry(entry, citation))
                lines.append('\n\n'.join(pieces))
                continue
            pieces = []
            for index, subject in enumerate(claim.comparison_subjects, 1):
                if index not in parts: pieces.append(f'{subject}: not verified from retrieved evidence'); continue
                part = parts[index]; citation, _ = render(f'[{part.evidence.source_id}]', chunks)
                if citation is None: raise ValueError('invalid selected citation')
                entry=candidates.get(part.excerpt_id)
                if revision>=3 and entry and entry['kind']=='code':pieces.append(subject+':\n\n'+_render_entry(entry,citation))
                else:pieces.append(f'{subject}: {component_text(part.text)} {citation}')
            lines.append(('\n\n' if revision>=3 and any(candidates[part.excerpt_id]['kind']=='code' for part in parts.values()) else '; ').join(pieces))
        else:
            if not claim.selections: raise ValueError('current lookup cannot render generated prose')
            pieces = []
            for selected in claim.selections:
                entry = candidates.get(selected.excerpt_id)
                if not entry or entry['text'] != selected.text or _proofs(entry, sources[entry['source_id']]) != selected.evidence or revision>=3 and selected.kind!=entry['kind']:
                    raise ValueError('table/span selection context changed')
                citation, _ = render(f"[{entry['source_id']}]", chunks)
                if citation is None: raise ValueError('invalid lookup selection citation')
                if revision == 1 or selected.excerpt_id not in shown:
                    pieces.append(_render_entry(entry,citation) if revision>=3 else component_text(entry['text']) + ' ' + citation)
                    shown.add(selected.excerpt_id)
            if _lookup_body([part.excerpt_id for part in claim.selections], candidates) != claim.text: raise ValueError('lookup composition changed')
            if pieces: lines.append(('\n\n' if revision>=3 else ' ').join(pieces))
    represented = {claim.id for claim in selection.claims}
    lines.extend('Not verified from the retrieved evidence: ' + topic.question for topic in selection.unresolved if topic.id not in represented)
    return '\n\n'.join(lines)
