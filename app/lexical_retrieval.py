"""Opt-in local lexical candidate pool over a pinned immutable corpus."""
import math
from collections import Counter,defaultdict
from threading import Lock

from app.db import get_conn
from app.graph_research import tokens
from app.graph_retrieval import _mentions
from app.serving_bundles import parsed_aliases

_INDEX_LOCK = Lock()
_INDEX_CACHE: dict[str, tuple] = {}


def _index(corpus_id):
    key = str(corpus_id)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    with _INDEX_LOCK:
        cached = _INDEX_CACHE.get(key)
        if cached is not None:
            return cached
        postings=defaultdict(dict)
        lengths={}
        urls={}
        with get_conn() as conn:
            for chunk_key,url,text in conn.execute('SELECT chunk_key,source_url,text FROM rag_versions.chunks WHERE corpus_id=%s ORDER BY chunk_key',(corpus_id,)):
                urls[chunk_key]=url
                counts=Counter(tokens(text));lengths[chunk_key]=sum(counts.values())
                for word,tf in counts.items():postings[word][chunk_key]=tf
        average=sum(lengths.values())/len(lengths) if lengths else 1
        result = (postings,lengths,average,urls)
        if len(_INDEX_CACHE) >= 2:
            _INDEX_CACHE.pop(next(iter(_INDEX_CACHE)))
        _INDEX_CACHE[key] = result
        return result


def _scores(query,bundle):
    from app.runtime import check_run
    check_run()
    aliases=parsed_aliases(bundle)
    extra=[row.name for row in aliases if any(_mentions(query,alias,ignore_case=True) for alias in row.aliases)]
    postings,lengths,average,urls=_index(str(bundle.corpus_id))
    scores=defaultdict(float);n=len(lengths)
    for word in set(tokens(query+' '+' '.join(extra))):
        posting=postings.get(word,{})
        idf=math.log(1+(n-len(posting)+.5)/(len(posting)+.5))
        for key,tf in posting.items():scores[key]+=idf*tf*2.2/(tf+1.2*(.25+.75*lengths[key]/average))
    check_run()
    return scores,urls


def lexical_keys(query,bundle,limit=30, *, scope=None):
    scores,urls=_scores(query,bundle)
    ordered=sorted(scores,key=lambda key:(-scores[key],key))
    selected=[key for key in ordered if not any(part in urls[key] for part in bundle.reader.exclude_path_substrings)
              and (scope is None or scope.includes(urls[key]))][:limit]
    from app.runtime import observe_pipeline
    from hashlib import sha256
    observe_pipeline('lexical_candidates',query_sha256=sha256(query.encode()).hexdigest(),
                     candidates=[{'chunk_key':key,'score':scores[key]} for key in selected])
    return selected


def document_candidate_keys(query,bundle,documents,limit_per_document=128):
    scores,urls=_scores(query,bundle);counts=Counter();selected=[]
    for key in sorted((key for key,url in urls.items() if url in documents),key=lambda key:(-scores.get(key,0),key)):
        if counts[urls[key]]>=limit_per_document:continue
        counts[urls[key]]+=1;selected.append(key)
    return selected
