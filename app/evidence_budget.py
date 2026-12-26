"""Whole-chunk evidence packing under the existing model-input character cap."""
import json
from dataclasses import asdict,replace
from typing import Any

from app.citations import citation_id
from app.evidence_notes import notes_for
from app.retrieval import format_for_prompt


VERSION='whole-chunk-budget-v1'


def message_chars(message: Any) -> int:
    content='' if getattr(message,'tool_calls',None) else str(message.content)
    return len(content)+len(json.dumps(getattr(message,'tool_calls',[]) or [],ensure_ascii=False))


def reserve_chars(cap: int) -> int:
    return min(8192,max(1024,cap//4))


def evidence_text(chunks):
    notes=notes_for([asdict(c) for c in chunks])
    text=format_for_prompt(chunks)
    if notes:text+='\n\nAPPLICATION EVIDENCE NOTES (not source facts):\n'+'\n'.join(n['note'] for n in notes)
    return text,notes


def pack_chunks(chunks, *, k: int, registry: dict, excluded: set, allowance: int):
    from app.retrieval import format_chunks_for_prompt

    trial=dict(registry);selected=[];seen_ids=set()
    next_id=1+max((int(v[1:]) for v in trial.values() if v.startswith('S') and v[1:].isdigit()),default=0)
    rejected=[]
    approx_chars=0
    for chunk in chunks:
        identity=citation_id(asdict(chunk))
        if identity in excluded or identity in seen_ids:continue
        marker=trial.get(identity) or f'S{next_id}'
        proposed=replace(chunk,citation_id=marker)
        block_len=len(format_chunks_for_prompt([proposed])[0]) + (2 if selected else 0)
        if approx_chars + block_len > allowance:
            rejected.append(identity)
            continue
        # Only run exact evidence_text (including notes) when approaching the budget cap.
        if approx_chars + block_len + 1024 > allowance:
            text,_=evidence_text([*selected,proposed])
            if len(text)>allowance:
                rejected.append(identity)
                continue
        if identity not in trial:trial[identity]=marker;next_id+=1
        selected.append(proposed);seen_ids.add(identity)
        approx_chars+=block_len
        if len(selected)==k:break
    for chunk in selected:
        identity=citation_id(asdict(chunk));registry[identity]=chunk.citation_id
    text,notes=evidence_text(selected)
    if not selected:text='(no new evidence: evidence budget)' if rejected else '(no results)'
    return selected,text,notes,{'version':VERSION,'allowance_chars':allowance,'selected_chunks':len(selected),
                              'omitted_for_size':len(rejected),'payload_chars':len(text)}
