"""Render source references from retrieval metadata, never model-chosen hosts."""
import re
from hashlib import sha256
from urllib.parse import urljoin,urlsplit,urlunsplit


def citation_id(chunk: dict) -> str:
    identity = f"{chunk.get('corpus_id')}\n{chunk.get('chunk_key')}\n{chunk['source_url']}\n{chunk['chunk_index']}\n{chunk['text']}"
    return 'S_'+sha256(identity.encode()).hexdigest()[:16]


def canonical(url: str) -> str:
    return urlunsplit(urlsplit(url)._replace(fragment='')).rstrip('/')


def render(text: str,chunks: list[dict]) -> tuple[str | None,list[dict]]:
    sources,by_path,references = {},{},set()
    for chunk in chunks:
        source = {'url':chunk['source_url'],'title':chunk.get('source_title') or 'Source'}
        sources[chunk.get('citation_id') or citation_id(chunk)] = source
        by_path.setdefault(urlsplit(source['url']).path.rstrip('/'),{})[canonical(source['url'])] = source
        for target in re.findall(r'\[[^\]]+\]\(([^)]+)\)',chunk['text']):
            references.add(canonical(urljoin(source['url'],target)))
    changes = []
    invalid = False
    def link(source):
        parsed = urlsplit(source['url'])
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ValueError('citation URL must be http or https')
        title = source['title'].replace('[','\\[').replace(']','\\]')
        url = source['url'].replace('(','%28').replace(')','%29')
        return f"[{title}]({url})"
    def marker(match):
        nonlocal invalid
        identity = match.group(1)
        if identity not in sources:
            invalid = True
            return match.group(0)
        return link(sources[identity])
    def legacy_link(match):
        nonlocal invalid
        label,target = match.group(1),match.group(2)
        exact = [source for source in sources.values() if canonical(source['url']) == canonical(target)]
        candidates = list(by_path.get(urlsplit(target).path.rstrip('/'),{}).values())
        if exact or len(candidates) == 1:
            source = (exact or candidates)[0]
            if canonical(target) != canonical(source['url']):
                changes.append({'kind':'canonical_source_binding','original_url':target,'source_url':source['url']})
            return link(source)
        if canonical(target) in references:
            changes.append({'kind':'secondary_reference_removed','original_url':target})
            return label
        invalid = True
        changes.append({'kind':'unknown_source_rejected','original_url':target})
        return match.group(0)
    def group(match):
        nonlocal invalid
        identities=[identity.strip() for identity in match.group(1).split(',')]
        if any(identity not in sources for identity in identities):
            invalid=True
            return match.group(0)
        return ' '.join(dict.fromkeys(link(sources[identity]) for identity in identities))
    blocks = re.split(r'(```[\s\S]*?```)',text)
    for index,block in enumerate(blocks):
        if block.startswith('```'):
            continue
        block = re.sub(r'\[(S\d+(?:\s*,\s*S\d+)+)\]',group,block)
        block = re.sub(r'\[(S[0-9]+|S_[^\]]*)\]',marker,block)
        blocks[index] = re.sub(r'\[([^\]]+)\]\(([^)]+)\)',legacy_link,block)
    return (None if invalid else ''.join(blocks)),changes
