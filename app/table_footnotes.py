"""Bind table references to original footnotes; never offer detached conditions."""
import re

from app.markdown_blocks import blocks


_REFERENCE=re.compile(r'<sup(?:\s[^>]*)?>\s*([^<]+?)\s*</sup>|\[\^([\w-]+)\]',re.I)
_DEFINITION=re.compile(r'^[ \t]*(?:(\d+)[.)]|\[\^([\w-]+)\]:)[ \t]+',re.M)


def _strip_inline_code(text: str) -> str:
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '`':
            j = i
            while j < n and text[j] == '`':
                j += 1
            ticks = j - i
            close = text.find('`' * ticks, j)
            if close != -1:
                i = close + ticks
                continue
            out.append(text[i:j])
            i = j
        else:
            out.append(text[i])
            i += 1
    return ''.join(out)


def references(text):
    text = _strip_inline_code(text)
    return {label for match in _REFERENCE.finditer(text) for label in re.split(r'[,\s]+',match.group(1) or match.group(2)) if label}


def definitions(text,offset,trim):
    markers=list(_DEFINITION.finditer(text));result={}
    if not markers or text[:markers[0].start()].strip():return result
    for i,marker in enumerate(markers):
        label=marker.group(1) or marker.group(2)
        end=markers[i+1].start() if i+1<len(markers) else len(text)
        paragraph_break=re.search(r'\n[ \t]*\n(?=\S)',text[marker.end():end])
        if paragraph_break:end=marker.end()+paragraph_break.start()
        left,right=trim(text,marker.start(),end)
        if label in result:
            result[label].update(span=(result[label]['span'][0],offset+right),ambiguous=True)
        else:result[label]={'span':(offset+left,offset+right),'text':text[left:right]}
    return result


def attach(sources,candidates,*,cells,trim):
    tables=[];definition_spans={};scopes={}
    for identity,source in sources.items():
        pieces=blocks(source['text']);offset=0
        for i,block in enumerate(pieces):
            if block.kind=='table':
                start,end=trim(source['text'],offset,offset+len(block.text))
                base=next((key for key,v in candidates.items() if v['source_id']==identity and v['kind']=='table' and v['spans']==((start,end),)),None)
                labels=references(block.text)
                if base and labels:
                    notes=definitions(pieces[i+1].text,offset+len(block.text),trim) if i+1<len(pieces) and pieces[i+1].kind=='prose' else {}
                    tables.append((identity,base,block.text,offset,notes))
                    scope=(source['source_url'],tuple(source.get('heading_path',())))
                    scopes.setdefault(scope,[]).append((source.get('chunk_index',0),labels))
                    definition_spans.setdefault(identity,[]).extend(note['span'] for label,note in notes.items() if label in labels)
            offset+=len(block.text)
    for identity,source in sources.items():
        scope=(source['source_url'],tuple(source.get('heading_path',())))
        nearby=set().union(*(labels for index,labels in scopes.get(scope,[]) if abs(index-source.get('chunk_index',0))<=1))
        if not nearby:continue
        offset=0
        for block in blocks(source['text']):
            if block.kind=='prose':
                definition_spans.setdefault(identity,[]).extend(note['span'] for label,note in definitions(block.text,offset,trim).items() if label in nearby)
            offset+=len(block.text)
    for entry in candidates.values():
        if entry['kind'] in ('prose','instruction_list') and any(a<d and b>c for a,b in entry['spans'] for c,d in definition_spans.get(entry['source_id'],())):
            entry.update(selectable=False,unscoped_footnote=True)
    for identity,base,text,offset,notes in tables:
        table=candidates[base];table['selectable']=False
        table['footnotes']={label:note['text'] for label,note in notes.items() if label in references(text) and not note.get('ambiguous')}
        table['footnote_cells']={}
        lines=text.splitlines(keepends=True);header=cells(lines[0],offset);position=offset+len(lines[0])+len(lines[1])
        for number,line in enumerate(lines[2:],1):
            row=cells(line,position);position+=len(line)
            if len(row)!=len(header):continue
            row_key=f'{base}:R{number}'
            if row_key in candidates and references(line):candidates[row_key]['selectable']=False
            for column in range(len(row)):
                key=f'{row_key}:ID' if column==0 else f'{row_key}:C{column+1}'
                if key not in candidates:continue
                spans=[header[0],row[0],header[column],row[column]]
                labels=set().union(*(references(sources[identity]['text'][a:b]) for a,b in spans))
                if not labels:continue
                original=candidates[key];scoped={**original};original['selectable']=False
                if not labels<=notes.keys() or any(notes[label].get('ambiguous') for label in labels):continue
                labels=sorted(labels,key=lambda label:(not label.isdigit(),int(label) if label.isdigit() else label))
                new_key=key+':FN'
                scoped.update(excerpt_id=new_key,selectable=True,
                    text=original['text']+'\n\n'+'\n'.join(notes[label]['text'] for label in labels),
                    spans=tuple(dict.fromkeys([*original['spans'],*(notes[label]['span'] for label in labels)])),
                    scoped_footnotes=tuple(labels))
                candidates[new_key]=scoped
                table['footnote_cells'].setdefault(str(number),{})[str(column+1)]=new_key
    return candidates
