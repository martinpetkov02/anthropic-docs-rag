"""Bounded indexed-document/link retrieval with heading-aware lexical ranking."""
import json
import math
import re
from collections import Counter,defaultdict
from functools import lru_cache
from hashlib import sha1
from urllib.parse import urljoin,urlsplit,urlunsplit

from app.db import get_conn
from app.lexical_retrieval import _index,document_candidate_keys
from app.graph_research import tokens
from app.retrieval import RetrievedChunk
from app.runtime import check_run,stage


POLICY={'max_seed_documents':6,'max_link_sources':12,'max_documents':12,'candidate_keys_per_document':128,
        'chunks_per_document':2,'max_results':24,'heading_weight':2,'phrase_weight':2,'heading_coverage_slot':True,'model_calls':0,'network_fetches':0,
        'subject_title_seeds':{'match':'exact stopword-normalized title tokens of a frozen request subject','first':True,'counts_in':'max_seed_documents','max_per_subject':1}}
_LINK=re.compile(r'\[[^\]]*\]\(([^\s)]+)\)')


@lru_cache(maxsize=4)
def _titles(corpus_id):
    with get_conn() as conn:
        rows=conn.execute('SELECT DISTINCT source_url,source_title FROM rag_versions.chunks WHERE corpus_id=%s ORDER BY source_url',(corpus_id,)).fetchall()
    titles=defaultdict(list)
    for url,title in rows:
        key=tuple(sorted(set(tokens(title or ''))))
        if key:titles[key].append(url)
    return titles


def select_documents(chunks,bundle,scope,subjects=()):
    indexed=set(_index(str(bundle.corpus_id))[3].values());documents=[];origins={}
    for chunk in chunks:
        if chunk.corpus_id!=str(bundle.corpus_id) or sha1(chunk.text.encode()).hexdigest()!=chunk.content_hash:
            raise ValueError('document search seed changed or belongs to another corpus')
    def add(url,origin):
        if url not in indexed or not scope.includes(url) or any(part in url for part in bundle.reader.exclude_path_substrings):return
        if url not in origins:documents.append(url);origins[url]=origin
    titles=_titles(str(bundle.corpus_id)) if subjects else {}
    for subject in dict.fromkeys(subjects):
        if len(documents)>=POLICY['max_seed_documents']:break
        matches=[url for url in titles.get(tuple(sorted(set(tokens(subject)))),()) if url in indexed and scope.includes(url)]
        if len(matches)==1:add(matches[0],{'kind':'request_subject_title','subject':subject})
    for chunk in chunks:
        if len(documents)>=POLICY['max_seed_documents']:break
        add(chunk.source_url,{'kind':'retrieved_document','seed_chunk_key':chunk.chunk_key})
    for chunk in chunks[:POLICY['max_link_sources']]:
        for match in _LINK.finditer(chunk.text):
            parsed=urlsplit(urljoin(chunk.source_url,match.group(1)))
            add(urlunsplit((parsed.scheme,parsed.netloc,parsed.path,'','')),
                {'kind':'indexed_document_link','seed_chunk_key':chunk.chunk_key})
            if len(documents)>=POLICY['max_documents']:return documents,origins
    return documents,origins


def search_documents(query,chunks,bundle,scope,subjects=()):
    check_run();documents,origins=select_documents(chunks,bundle,scope,subjects)
    if not documents:return []
    keys=document_candidate_keys(query,bundle,set(documents),POLICY['candidate_keys_per_document'])
    atoms={word for word in tokens(query) if '_' in word}
    query_words=tokens(query);query_phrases=set(zip(query_words,query_words[1:]))
    plain_query=' '.join(word for word in tokens(query) if '_' not in word)
    with stage('document_scoped_search'),get_conn() as conn:
        rows=conn.execute(r'''SELECT source_url,source_title,heading_path,text,chunk_index,chunk_key,content_hash,
            tsvector_to_array(to_tsvector('english',regexp_replace(text,%s,'','g'))),
            tsvector_to_array(to_tsvector('english',array_to_string(heading_path,' '))),
            tsvector_to_array(to_tsvector('english',coalesce(source_title,''))),
            tsvector_to_array(to_tsvector('english',%s))
            FROM rag_versions.chunks WHERE corpus_id=%s AND chunk_key=ANY(%s)''',(r'\[Page:[^\n]*\]|\[Section:[^\n]*\]',plain_query,bundle.corpus_id,keys)).fetchall()
    check_run();groups=defaultdict(list)
    for row in rows:
        if row[0] not in origins or sha1(row[3].encode()).hexdigest()!=row[6]:raise ValueError('document-scoped source provenance changed')
        body='\n'.join(line for line in row[3].splitlines() if not line.startswith(('[Page:','[Section:')))
        body_terms=set(row[7])|{word for word in tokens(body) if '_' in word}
        heading_terms=set(row[8])|{word for word in tokens(' '.join(row[2])) if '_' in word}
        body_words=tokens(body);phrases=set(zip(body_words,body_words[1:]))
        groups[row[0]].append((*row[:7],body_terms,heading_terms,set(row[9]),set(row[10])|atoms,phrases))
    ranked={}
    for url,group in groups.items():
        body_df=Counter(word for row in group for word in set(row[7]));heading_df=Counter(word for row in group for word in set(row[8]));phrase_df=Counter(phrase for row in group for phrase in row[11]);n=len(group)
        scored=[]
        for row in group:
            terms=set(row[10])-set(row[9]) or set(row[10])
            idf=lambda df:math.log(1+(n-df+.5)/(df+.5))
            heading_score=POLICY['heading_weight']*sum(idf(heading_df[word]) for word in terms & set(row[8]))
            score=sum(idf(body_df[word]) for word in terms & set(row[7]))+heading_score
            score+=POLICY['phrase_weight']*sum(idf(phrase_df[phrase]) for phrase in query_phrases & row[11])
            scored.append((score,row,heading_score))
        ordered=sorted(scored,key=lambda item:(-item[0],item[1][4],item[1][5]))
        heading=sorted(scored,key=lambda item:(-item[2],-item[0],item[1][4],item[1][5]))
        chosen=[];paths=set()
        for item in heading:
            path=tuple(item[1][2])
            if item[2]<=0 or path in paths:continue
            chosen.append(item);paths.add(path)
            if len(chosen)==POLICY['chunks_per_document']:break
        selected={item[1][5] for item in chosen}
        chosen.extend(item for item in ordered if item[1][5] not in selected)
        ranked[url]=[(score,row) for score,row,_ in chosen[:POLICY['chunks_per_document']]]
    result=[]
    for rank in range(POLICY['chunks_per_document']):
        for url in documents:
            group=ranked.get(url,[])
            if rank>=len(group):continue
            score,row=group[rank];url,title,path,text,index,key,content_hash=row[:7]
            provenance=json.dumps({**origins[url],'kind':'document_scoped_lexical','document_origin':origins[url]['kind'],'score':score},sort_keys=True)
            result.append(RetrievedChunk(url,title,tuple(path),text,2.0,index,corpus_id=str(bundle.corpus_id),graph_id=str(bundle.graph_id),
                bundle_id=str(bundle.id),chunk_key=key,content_hash=content_hash,retrieval_paths=(provenance,)))
    return result[:POLICY['max_results']]
