"""Atomic answer slots, source binding and application-computed coverage."""
import re
from dataclasses import dataclass
from hashlib import sha1
from typing import Annotated,Literal

from pydantic import BaseModel,ConfigDict,Field,model_validator

from app.citations import citation_id,render
from app.source_scope import SourceScope
from app.markdown_blocks import blocks

ANSWER_SLOT_VERSIONS=('grounded-flow-v2','grounded-flow-v3','grounded-flow-v4','grounded-flow-v5','grounded-flow-v6','grounded-flow-v7','grounded-flow-v8','grounded-flow-v9','grounded-flow-v10','grounded-flow-v11','grounded-flow-v12','grounded-flow-v13','grounded-flow-v14','grounded-flow-v15','grounded-flow-v16','grounded-flow-v17','grounded-flow-v18','grounded-flow-v19','grounded-flow-v20','grounded-flow-v21','grounded-flow-v22','grounded-flow-v23','attributed-flow-v1','portable-attributed-v1')


class ContractModel(BaseModel):
    model_config=ConfigDict(extra='forbid')


class Topic(ContractModel):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1,description='One independently answerable fact requested by the user. For a comparison, ask about one necessary distinguishing property, not a general survey of either item.')
    response_limit: int = Field(default=1600,ge=1,le=6000)
    comparison_subjects: list[str] = Field(default_factory=list,max_length=8)
    answer_kind: Literal['lookup','procedure','configuration','identifier'] = Field(default='lookup',exclude_if=lambda value:value=='lookup')
    identifier_type: str | None = Field(default=None,exclude_if=lambda value:value is None)


class SearchQuery(ContractModel):
    topic_ids: list[str] = Field(min_length=1)
    query: str = Field(min_length=1,max_length=1000)
    scope: SourceScope = Field(default_factory=SourceScope)


class RetrievalPlan(ContractModel):
    topics: list[Topic] = Field(min_length=1,max_length=8,description='Minimal non-overlapping requested facts; no tutorial, background survey or added requirements.')
    queries: list[SearchQuery] = Field(min_length=1,max_length=3)


class FactGroup(ContractModel):
    id: str = Field(min_length=1)
    kind: Literal['lookup','comparison']
    subjects: list[str] = Field(min_length=1,max_length=8,description='Items named by the request, preserving identifiers and conditions. A comparison is one joint relation covering all these subjects.')
    properties: list[Annotated[str,Field(min_length=1,max_length=300)]] = Field(default_factory=list,max_length=8,description='Only independently answerable property questions explicitly requested by the user. For an open comparison leave empty: the actual core contrast will be chosen after retrieving evidence. Do not infer definition, usage, configuration or availability dimensions.')


class FactQuery(ContractModel):
    group_ids: list[str] = Field(min_length=1)
    query: str = Field(min_length=1,max_length=1000)
    scope: SourceScope = Field(default_factory=SourceScope)


class RequestedFacts(ContractModel):
    groups: list[FactGroup] = Field(min_length=1,max_length=8,description='Faithful explicit lookups or joint comparison requests; no domain-dependent comparison dimensions invented before retrieval.')
    queries: list[FactQuery] = Field(min_length=1,max_length=3)

    def compile(self):
        groups={group.id:group for group in self.groups}
        if len(groups)!=len(self.groups):raise ValueError('duplicate fact group ID')
        if set().union(*(set(query.group_ids) for query in self.queries))!=set(groups):
            raise ValueError('queries must cover every fact group without unknown IDs')
        topics=[];ids={};pairs=set()
        for group in self.groups:
            subjects=[subject.strip() for subject in group.subjects]
            if not all(subjects) or len(set(subjects))!=len(subjects):raise ValueError('subjects must be nonempty and distinct')
            properties=[question.strip() for question in group.properties]
            if not all(properties) or len(set(properties))!=len(properties):raise ValueError('properties must be nonempty and distinct')
            if group.kind=='lookup' and not properties:raise ValueError('lookup requires explicit properties')
            if group.kind=='comparison' and len(subjects)<2:raise ValueError('comparison requires at least two subjects')
            ids[group.id]=[]
            if group.kind=='comparison':
                joined='; '.join(subjects)
                units=[(tuple(sorted(subjects)),question,
                        f'{question} (Compare all subjects: {joined})' if question else
                        f'Give one concise joint core contrast between all these subjects, chosen from the retrieved evidence: {joined}. Address every subject; do not write separate definitions or a feature survey.',
                        1600 if question else 600) for question in properties or [None]]
            else:
                units=[((subject,),question,f'{question} (Subject: {subject})',1600) for question in properties for subject in subjects]
            for unit_subjects,property_question,question,limit in units:
                identity_key=(group.kind,unit_subjects,property_question)
                if identity_key in pairs:raise ValueError('duplicate requested unit')
                pairs.add(identity_key)
                identity=f'F{len(topics)+1}';ids[group.id].append(identity)
                topics.append(Topic(id=identity,question=question,response_limit=limit,
                                    comparison_subjects=subjects if group.kind=='comparison' else []))
        queries=[SearchQuery(topic_ids=list(dict.fromkeys(identity for group in query.group_ids for identity in ids[group])),
                             query=query.query,scope=query.scope) for query in self.queries]
        if sum(max(1,len(topic.comparison_subjects)) for topic in topics)>8:raise ValueError('request exceeds eight source-check components')
        return RetrievalPlan(topics=topics,queries=queries)


class ComparisonComponent(ContractModel):
    subject_index: int = Field(ge=1,le=8,strict=True)
    excerpt_id: str | None = Field(default=None,description='Application-owned excerpt ID for this subject, or null when no appropriate statement is supported.')


class AnswerSlot(ContractModel):
    topic_id: str
    text: str | None = Field(default=None,min_length=1,max_length=1600,description='One concise paragraph answering only this fact, including necessary qualifiers. No newlines, lists, Markdown links or citation markers; the application renders citations. Null if not supported.')
    source_ids: list[str] = Field(default_factory=list,max_length=4)
    components: list[ComparisonComponent] = Field(default_factory=list,max_length=8)

    @model_validator(mode='after')
    def evidence_for_answer(self):
        if (self.text is not None)!=bool(self.source_ids):raise ValueError('answer needs citations; unknown slot must not assert evidence')
        if self.components and (self.text is not None or self.source_ids):raise ValueError('comparison prose and citations are application-owned; select components only')
        return self


class Draft(ContractModel):
    answers: list[AnswerSlot] = Field(min_length=1,max_length=8)


class AnswerCheck(ContractModel):
    topic_id: str
    accepted: bool
    supporting_source_ids: list[str] = Field(default_factory=list,max_length=4)
    reason: str = Field(min_length=1,max_length=300)


class SemanticAudit(ContractModel):
    answers: list[AnswerCheck] = Field(max_length=8)


@dataclass(frozen=True)
class ApprovedEvidence:
    source_id: str
    quote: str
    content_hash: str
    source_url: str
    corpus_id: str | None
    chunk_key: str | None
    span_start: int | None=None
    span_end: int | None=None


@dataclass(frozen=True)
class ApprovedComponent:
    subject_index: int
    subject: str
    excerpt_id: str
    text: str
    evidence: ApprovedEvidence
    selection: 'ApprovedSourceSelection | None'=None


@dataclass(frozen=True)
class ApprovedSourceSelection:
    excerpt_id: str
    kind: str
    text: str
    evidence: tuple[ApprovedEvidence,...]


@dataclass(frozen=True)
class ApprovedProcedurePart:
    role: str
    selection: ApprovedSourceSelection


@dataclass(frozen=True)
class ApprovedClaim:
    id: str
    text: str
    evidence: tuple[ApprovedEvidence,...]
    components: tuple[ApprovedComponent,...]=()
    comparison_subjects: tuple[str,...]=()
    complete: bool=True
    selections: tuple[ApprovedSourceSelection,...]=()
    procedure_parts: tuple[ApprovedProcedurePart,...]=()
    configuration: bool=False


@dataclass(frozen=True)
class UnresolvedTopic:
    id: str
    question: str


@dataclass(frozen=True)
class VerifiedSelection:
    claims: tuple[ApprovedClaim,...]
    unresolved: tuple[UnresolvedTopic,...]


def _sources(chunks):
    sources={}
    for chunk in chunks:
        identity=chunk.get('citation_id') or citation_id(chunk)
        if chunk.get('content_hash') and chunk['content_hash']!=sha1(chunk['text'].encode()).hexdigest():raise ValueError('source hash mismatch')
        if identity in sources and any(sources[identity].get(k)!=chunk.get(k) for k in ('source_url','text','corpus_id','chunk_key')):
            raise ValueError('ambiguous source ID')
        sources[identity]=chunk
    return sources


def source_excerpts(chunks):
    result={}
    for identity,source in _sources(chunks).items():
        offset=0;number=0
        for block in blocks(source['text']):
            spans=[]
            if block.kind=='prose':
                for paragraph in re.finditer(r'\S.*?(?=\n\s*\n|\Z)',block.text,re.S):
                    if paragraph.group().startswith(('[Page:','[Section:')):continue
                    for sentence in re.finditer(r'.+?(?:[.!?](?=\s+[A-Z])|\Z)',paragraph.group(),re.S):
                        spans.append((paragraph.start()+sentence.start(),paragraph.start()+sentence.end()))
            else:spans=[(0,len(block.text))]
            for start,end in spans:
                raw=block.text[start:end];start+=len(raw)-len(raw.lstrip());end-=len(raw)-len(raw.rstrip())
                if end<=start:continue
                number+=1;key=f'{identity}:E{number}'
                result[key]={'excerpt_id':key,'source_id':identity,'start':offset+start,'end':offset+end,
                             'text':source['text'][offset+start:offset+end],'kind':block.kind}
            offset+=len(block.text)
    return result


def draft_sources(chunks,plan):
    if not any(topic.comparison_subjects for topic in plan.topics):
        return [{'source_id':identity,'text':source['text']} for identity,source in _sources(chunks).items()]
    excerpts=source_excerpts(chunks)
    return [{'source_id':identity,'context':'\n'.join(line for line in source['text'].splitlines() if line.startswith(('[Page:','[Section:'))),
             'text':'\n\n'.join(f"[EXCERPT {entry['excerpt_id']}]\n{entry['text']}" for entry in excerpts.values() if entry['source_id']==identity)}
            for identity,source in _sources(chunks).items()]


def component_text(text):
    return ' '.join(re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',text).split())


def comparison_body(subjects,components):
    return '; '.join(f'{subject}: {component_text(components[index]) if index in components else "not verified from retrieved evidence"}'
                     for index,subject in enumerate(subjects,1))


def verification_targets(plan,draft,chunks):
    slots=bind_evidence(plan,draft,chunks);excerpts=source_excerpts(chunks);targets={}
    for topic in plan.topics:
        slot=slots[topic.id]
        if topic.comparison_subjects:
            for component in slot.components:
                if component.excerpt_id is None:continue
                excerpt=excerpts[component.excerpt_id];identity=f'{topic.id}:{component.subject_index}'
                targets[identity]={'topic_id':identity,'check_kind':'selected_excerpt',
                                  'fact_question':'Check whether this original-source statement applies to the required subject and is relevant to its part of the requested comparison. It does not need to state the contrast or describe the other subjects.',
                                  'comparison_request':topic.question,
                                  'required_subject':topic.comparison_subjects[component.subject_index-1],
                                  'answer':excerpt['text'],'source_ids':[excerpt['source_id']]}
        elif slot.text is not None:
            targets[topic.id]={'topic_id':topic.id,'check_kind':'lookup','fact_question':topic.question,'answer':slot.text,'source_ids':slot.source_ids}
    return targets


def retain_approved(draft,selection,plan):
    slots={slot.topic_id:slot for slot in draft.answers}
    for claim in selection.claims if selection else ():
        if claim.comparison_subjects:
            selected={part.subject_index:part.excerpt_id for part in slots.get(claim.id,AnswerSlot(topic_id=claim.id)).components}
            selected.update({part.subject_index:part.excerpt_id for part in claim.components})
            slots[claim.id]=AnswerSlot(topic_id=claim.id,components=[ComparisonComponent(subject_index=index,excerpt_id=selected.get(index))
                                      for index in range(1,len(claim.comparison_subjects)+1)])
        else:slots[claim.id]=AnswerSlot(topic_id=claim.id,text=claim.text,source_ids=[quote.source_id for quote in claim.evidence])
    return Draft(answers=[slots[topic.id] for topic in plan.topics])


def bind_evidence(plan,draft,chunks):
    topics={topic.id for topic in plan.topics};ids=[answer.topic_id for answer in draft.answers]
    if len(topics)!=len(plan.topics) or len(set(ids))!=len(ids) or set(ids)!=topics:raise ValueError('one explicit answer or unknown slot required per requested fact')
    sources=_sources(chunks)
    topics_by_id={topic.id:topic for topic in plan.topics};excerpts=source_excerpts(chunks) if any(t.comparison_subjects for t in plan.topics) else {}
    for answer in draft.answers:
        topic=topics_by_id[answer.topic_id]
        if topic.comparison_subjects:
            if answer.text is not None or answer.source_ids:raise ValueError('comparison requires source-backed components, not model prose')
            if not answer.components:continue
            indices=[part.subject_index for part in answer.components]
            if sorted(indices)!=list(range(1,len(topic.comparison_subjects)+1)):raise ValueError('one selected excerpt or unknown component required per comparison subject')
            selected={}
            for part in answer.components:
                if part.excerpt_id is None:continue
                if part.excerpt_id not in excerpts:raise ValueError('comparison selects an unretrieved source excerpt')
                selected[part.subject_index]=excerpts[part.excerpt_id]['text']
            if len(comparison_body(topic.comparison_subjects,selected))>topic.response_limit:raise ValueError('selected comparison excerpts exceed response budget')
            continue
        if answer.components:raise ValueError('lookup cannot contain comparison components')
        if answer.text is None:continue
        if len(answer.text)>topic.response_limit:raise ValueError('answer exceeds compiled response limit; do not truncate approved claims')
        if '\n' in answer.text or re.search(r'\[[^\]]*\]\(|\[S(?:\d+|_)',answer.text):raise ValueError('one paragraph per answer; application owns links')
        if set(answer.source_ids)-set(sources):raise ValueError('answer cites unretrieved source')
        for url in re.findall(r'https?://[^\s<>`]+',answer.text):
            if not any(url.rstrip('.,;') in sources[sid]['text'] for sid in answer.source_ids):raise ValueError('URL lacks source evidence')
    return {answer.topic_id:answer for answer in draft.answers}


def verify_selection(plan,draft,audit,chunks):
    slots=bind_evidence(plan,draft,chunks);checks={check.topic_id:check for check in audit.answers}
    targets=verification_targets(plan,draft,chunks);expected=set(targets)
    if len(checks)!=len(audit.answers) or set(checks)!=expected:raise ValueError('check every proposed answer exactly once; unknown slots need no judgement')
    sources=_sources(chunks);accepted=[];passed=set();excerpts=source_excerpts(chunks)
    for identity,check in checks.items():
        ids=check.supporting_source_ids
        if set(ids)-set(targets[identity]['source_ids']) or check.accepted!=bool(ids):raise ValueError('decision must match actual cited support')
        if not check.accepted:continue
        passed.add(identity)
    for topic in plan.topics:
        slot=slots[topic.id]
        if topic.comparison_subjects:
            parts=[]
            for part in slot.components:
                if f'{topic.id}:{part.subject_index}' not in passed:continue
                excerpt=excerpts[part.excerpt_id];source=sources[excerpt['source_id']]
                proof=ApprovedEvidence(excerpt['source_id'],excerpt['text'],sha1(source['text'].encode()).hexdigest(),
                       source['source_url'],source.get('corpus_id'),source.get('chunk_key'),excerpt['start'],excerpt['end'])
                parts.append(ApprovedComponent(part.subject_index,topic.comparison_subjects[part.subject_index-1],part.excerpt_id,excerpt['text'],proof))
            if parts:
                parts.sort(key=lambda part:part.subject_index)
                text=comparison_body(topic.comparison_subjects,{part.subject_index:part.text for part in parts})
                accepted.append(ApprovedClaim(topic.id,text,tuple(part.evidence for part in parts),tuple(parts),tuple(topic.comparison_subjects),len(parts)==len(topic.comparison_subjects)))
        elif topic.id in passed:
            ids=checks[topic.id].supporting_source_ids
            proof=tuple(ApprovedEvidence(sid,sources[sid]['text'],sha1(sources[sid]['text'].encode()).hexdigest(),
                        sources[sid]['source_url'],sources[sid].get('corpus_id'),sources[sid].get('chunk_key')) for sid in dict.fromkeys(ids))
            accepted.append(ApprovedClaim(topic.id,slot.text,proof))
    covered={answer.id for answer in accepted if answer.complete}
    return VerifiedSelection(tuple(accepted),tuple(UnresolvedTopic(topic.id,topic.question) for topic in plan.topics if topic.id not in covered))


def render_selection(selection,chunks):
    sources=_sources(chunks);lines=[]
    for answer in selection.claims:
        links={}
        for quote in answer.evidence:
            source=sources.get(quote.source_id)
            if (not source or source['source_url']!=quote.source_url or sha1(source['text'].encode()).hexdigest()!=quote.content_hash
                 or source.get('corpus_id')!=quote.corpus_id or source.get('chunk_key')!=quote.chunk_key):raise ValueError('approved source changed')
            if quote.span_start is not None and source['text'][quote.span_start:quote.span_end]!=quote.quote:raise ValueError('approved excerpt changed')
            links.setdefault(quote.source_url,quote.source_id)
        if answer.comparison_subjects:
            parts={part.subject_index:part for part in answer.components};pieces=[]
            if comparison_body(answer.comparison_subjects,{i:part.text for i,part in parts.items()})!=answer.text:raise ValueError('composed comparison changed')
            for index,subject in enumerate(answer.comparison_subjects,1):
                if index not in parts:pieces.append(f'{subject}: not verified from retrieved evidence');continue
                part=parts[index];citation,_=render('['+part.evidence.source_id+']',chunks)
                if citation is None:raise ValueError('invalid comparison citation')
                pieces.append(f'{subject}: {component_text(part.text)} {citation}')
            lines.append('; '.join(pieces))
        else:
            text,_=render(answer.text+' '+' '.join('['+identity+']' for identity in links.values()),chunks)
            if text is None:raise ValueError('invalid citation binding')
            lines.append(text)
    represented={claim.id for claim in selection.claims}
    lines.extend('Not verified from the retrieved evidence: '+topic.question for topic in selection.unresolved if topic.id not in represented)
    return '\n\n'.join(lines)
