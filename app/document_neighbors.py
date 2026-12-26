"""Bounded sealed-document context reads, not semantic or graph similarity searches."""
import json
from hashlib import sha1

from app.db import get_conn
from app.retrieval import RetrievedChunk
from app.runtime import check_run,stage


POLICY={'max_documents':3,'max_anchors':6,'anchors_per_document':2,'radius':2,'max_neighbors':24,
        'section_rule':'same root heading; unheaded anchors only expand unheaded chunks',
        'distance':'unscored; 2.0 sentinel, never a computed cosine distance'}


def neighbor_anchors(chunks,bundle):
    anchors=[];documents={};seen=set()
    for chunk in chunks:
        if chunk.corpus_id!=str(bundle.corpus_id) or not chunk.chunk_key:
            raise ValueError('document-neighbor anchor must belong to the pinned corpus')
        if any(part in chunk.source_url for part in bundle.reader.exclude_path_substrings):continue
        if (chunk.source_url,chunk.chunk_index) in seen:continue
        if chunk.source_url not in documents and len(documents)>=POLICY['max_documents']:continue
        if documents.get(chunk.source_url,0)>=POLICY['anchors_per_document']:continue
        if sha1(chunk.text.encode()).hexdigest()!=chunk.content_hash:
            raise ValueError('document-neighbor anchor hash changed')
        documents[chunk.source_url]=documents.get(chunk.source_url,0)+1
        seen.add((chunk.source_url,chunk.chunk_index));anchors.append(chunk)
        if len(anchors)==POLICY['max_anchors']:break
    return anchors


def read_neighbors(chunks,bundle):
    anchors=neighbor_anchors(chunks,bundle)
    if not anchors:return []
    values=','.join(['(%s,%s,%s,%s,%s)']*len(anchors))
    params=[value for index,anchor in enumerate(anchors) for value in (index,anchor.source_url,anchor.chunk_index,anchor.chunk_key,anchor.content_hash)]
    with stage('document_neighbors'),get_conn() as conn:
        check_run()
        rows=conn.execute(f'''WITH anchors(ordinal,source_url,chunk_index,chunk_key,content_hash) AS (VALUES {values})
            SELECT a.ordinal,c.corpus_id,c.source_url,c.source_title,c.heading_path,c.text,
                   c.chunk_index,c.chunk_key,c.content_hash
            FROM anchors a JOIN rag_versions.chunks seed ON seed.corpus_id=%s
              AND seed.chunk_key=a.chunk_key AND seed.source_url=a.source_url
              AND seed.chunk_index=a.chunk_index AND seed.content_hash=a.content_hash
            JOIN rag_versions.chunks c ON c.corpus_id=seed.corpus_id AND c.source_url=seed.source_url
              AND c.chunk_index BETWEEN a.chunk_index-%s AND a.chunk_index+%s
              AND coalesce(c.heading_path[1], '') = coalesce(seed.heading_path[1], '')
            WHERE c.chunk_key<>ALL(%s)
            ORDER BY a.ordinal,abs(c.chunk_index-a.chunk_index),c.chunk_index LIMIT %s''',
            [*params,bundle.corpus_id,POLICY['radius'],POLICY['radius'],
             [anchor.chunk_key for anchor in anchors],POLICY['max_neighbors']]).fetchall()
    check_run();result={}
    for ordinal,corpus,url,title,path,text,index,key,content_hash in rows:
        anchor=anchors[ordinal];offset=index-anchor.chunk_index
        if str(corpus)!=str(bundle.corpus_id) or url!=anchor.source_url or not 0<abs(offset)<=POLICY['radius']:
            raise ValueError('document-neighbor provenance changed')
        if sha1(text.encode()).hexdigest()!=content_hash:raise ValueError('document-neighbor source hash changed')
        if tuple(path[:1])!=anchor.heading_path[:1]:continue
        if key in result:continue
        provenance=json.dumps({'kind':'document_neighbor','anchor_chunk_key':anchor.chunk_key,
                               'anchor_citation_id':anchor.citation_id,'offset':offset},sort_keys=True)
        result[key]=RetrievedChunk(url,title,tuple(path),text,2.0,index,corpus_id=str(corpus),
            graph_id=str(bundle.graph_id),bundle_id=str(bundle.id),chunk_key=key,content_hash=content_hash,
            retrieval_paths=(provenance,))
    return list(result.values())
