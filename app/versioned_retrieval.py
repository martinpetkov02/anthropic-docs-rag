"""Explicit bundle-qualified vector/graph/hybrid reads over immutable snapshots."""
from __future__ import annotations

import json

from dataclasses import replace

import numpy as np

from app import retrieval
from app.db import get_conn
from app.graph import Entity, READABLE_EXTRACTOR_VERSIONS, entity_id, valid_relation_roles
from app.graph_retrieval import _mentions, fuse_candidates
from app.graph_mentions import LINKER_VERSION
from app.serving_bundles import PinnedBundle, parsed_aliases
from app.runtime import stage,observe_pipeline,candidate_observations
from hashlib import sha256


def _embedding(query: str, bundle: PinnedBundle, supplied=None):
    with stage('embedding'):
        vector = (
            retrieval._embed_query(
                query,
                model=bundle.reader.embedding_model,
                dimension=bundle.reader.embedding_dimension,
            )
            if supplied is None
            else np.asarray(supplied,dtype=np.float32)
        )
    if vector.shape != (bundle.reader.embedding_dimension,) or not np.isfinite(vector).all() or not np.any(vector):
        raise ValueError('query embedding is invalid for the pinned corpus')
    return vector


def _chunks(bundle: PinnedBundle, embedding, *, keys: dict | None = None, limit: int = 30, scope=None):
    clauses, params = ['corpus_id=%s'], [bundle.corpus_id]
    if scope is not None:
        extra,values=scope.sql();clauses.extend(extra);params.extend(values)
    if keys is not None:
        if not keys:
            return []
        clauses.append('chunk_key=ANY(%s)')
        params.append(list(keys))
    for excluded in bundle.reader.exclude_path_substrings:
        clauses.append('strpos(source_url,%s)=0')
        params.append(excluded)
    use_hnsw_1024 = keys is None and bundle.reader.embedding_dimension == 1024
    if use_hnsw_1024:
        clauses.append('embedding_dimension = 1024')
        dist_expr = '(embedding::vector(1024)) <=> %s::vector(1024)'
        order_sql = f'ORDER BY {dist_expr} LIMIT %s'
    else:
        dist_expr = 'embedding <=> %s'
        order_sql = f'ORDER BY {dist_expr}, legacy_chunk_id NULLS LAST, chunk_key LIMIT %s'
    with stage('database_search'), get_conn() as conn:
        if use_hnsw_1024:
            conn.execute('SET LOCAL hnsw.ef_search = 200')
            conn.execute('SET LOCAL hnsw.iterative_scan = strict_order')
        rows = conn.execute(f'''SELECT source_url,source_title,heading_path,text,chunk_index,chunk_key,
            content_hash,{dist_expr} AS distance FROM rag_versions.chunks WHERE {' AND '.join(clauses)}
            {order_sql}''',
            [embedding,*params,embedding,limit]).fetchall()
    return [retrieval.RetrievedChunk(url,title,tuple(path),text,float(distance),index,
            corpus_id=str(bundle.corpus_id),graph_id=str(bundle.graph_id),bundle_id=str(bundle.id),
            chunk_key=key,content_hash=content_hash,retrieval_paths=tuple((keys or {}).get(key,())))
            for url,title,path,text,index,key,content_hash,distance in rows]


def seed_entities(query: str, bundle: PinnedBundle) -> list[str]:
    aliases = parsed_aliases(bundle)
    matches = {entity_id(alias) for alias in aliases if any(_mentions(query,name,ignore_case=True) for name in alias.aliases)}
    with get_conn() as conn:
        rows = conn.execute('''SELECT n.entity_id,n.name,n.kind FROM rag_versions.entities n
            WHERE n.graph_id=%s AND n.kind <> 'value' AND
            (strpos(lower(%s),lower(n.name))>0 OR n.entity_id=ANY(%s)) AND
            (EXISTS (SELECT 1 FROM rag_versions.evidence e JOIN rag_versions.relations r
                ON r.graph_id=e.graph_id AND r.relation_id=e.relation_id
                JOIN rag_versions.extractions x ON x.graph_id=e.graph_id AND x.chunk_key=e.chunk_key
                WHERE e.graph_id=n.graph_id AND (r.source_id=n.entity_id OR r.target_id=n.entity_id)
                AND e.review_status='accepted' AND x.extractor_version=ANY(%s)) OR
            EXISTS (SELECT 1 FROM rag_versions.mentions m WHERE m.graph_id=n.graph_id
                AND m.entity_id=n.entity_id AND m.linker_version=%s))
            ORDER BY length(n.name) DESC,n.name,n.entity_id LIMIT 64''',
            (bundle.graph_id,query,list(matches),list(READABLE_EXTRACTOR_VERSIONS),LINKER_VERSION)).fetchall()
    return [identity for identity,name,kind in rows if identity in matches or _mentions(query,name,ignore_case=kind in ('concept','service'))][:bundle.reader.max_seeds]


def neighbor_chunks(seeds: list[str], bundle: PinnedBundle) -> dict:
    frontier,visited = set(seeds),set(seeds)
    edges,paths = set(),{}
    with stage('graph_traversal'), get_conn() as conn:
        for hop in range(bundle.reader.max_hops):
            remaining = bundle.reader.max_edges-len(edges)
            if not frontier or remaining <= 0:
                break
            mentions = conn.execute('''SELECT m.chunk_key,m.entity_id,m.origin FROM rag_versions.mentions m
                JOIN rag_versions.chunks c ON c.corpus_id=m.corpus_id AND c.chunk_key=m.chunk_key
                WHERE m.graph_id=%s AND m.corpus_id=%s AND m.entity_id=ANY(%s) AND m.linker_version=%s
                AND c.content_hash=m.content_hash ORDER BY c.legacy_chunk_id,m.entity_id,m.origin LIMIT %s''',
                (bundle.graph_id,bundle.corpus_id,sorted(frontier),LINKER_VERSION,bundle.reader.max_linked_candidates)).fetchall()
            for key,identity,origin in mentions:
                if key in paths or len(paths) < bundle.reader.max_linked_candidates:
                    paths.setdefault(key,[]).append(json.dumps({'entity_id':identity,'origin':origin,'hop':hop},sort_keys=True))
            relations = conn.execute('''SELECT r.relation_id,r.source_id,r.target_id,r.kind,s.kind,t.kind,
                e.chunk_key,e.quote_sha256,e.qualification FROM rag_versions.relations r
                JOIN rag_versions.entities s ON s.graph_id=r.graph_id AND s.entity_id=r.source_id
                JOIN rag_versions.entities t ON t.graph_id=r.graph_id AND t.entity_id=r.target_id
                JOIN rag_versions.evidence e ON e.graph_id=r.graph_id AND e.relation_id=r.relation_id
                JOIN rag_versions.extractions x ON x.graph_id=e.graph_id AND x.chunk_key=e.chunk_key
                JOIN rag_versions.chunks c ON c.corpus_id=e.corpus_id AND c.chunk_key=e.chunk_key
                WHERE r.graph_id=%s AND e.corpus_id=%s AND e.review_status='accepted'
                AND c.content_hash=x.content_hash AND x.extractor_version=ANY(%s)
                AND (r.source_id=ANY(%s) OR r.target_id=ANY(%s))
                ORDER BY r.relation_id,c.legacy_chunk_id,e.quote_sha256 LIMIT %s''',
                (bundle.graph_id,bundle.corpus_id,list(READABLE_EXTRACTOR_VERSIONS),sorted(frontier),sorted(frontier),remaining)).fetchall()
            next_frontier = set()
            for identity,source,target,kind,source_kind,target_kind,key,quote_hash,qualification in relations:
                if not valid_relation_roles(kind,source_kind,target_kind):
                    continue
                edges.add((identity,key))
                if key in paths or len(paths) < bundle.reader.max_linked_candidates:
                    paths.setdefault(key,[]).append(json.dumps({'relation_id':identity,'source_id':source,
                        'target_id':target,'kind':kind,'quote_sha256':quote_hash,'qualification':qualification,'hop':hop+1},sort_keys=True))
                for node,role in ((source,source_kind),(target,target_kind)):
                    if node not in visited and role != 'value':
                        next_frontier.add(node)
            visited.update(next_frontier)
            frontier = next_frontier
    return paths


def search(query: str, bundle: PinnedBundle, *, mode: str = 'vector', k: int = 5, query_embedding=None, rerank: bool = True, scope=None):
    if mode not in ('vector','graph','hybrid') or type(k) is not int or not 1 <= k <= 30:
        raise ValueError('invalid versioned retrieval mode or result count')
    embedding = _embedding(query,bundle,query_embedding)
    vector = _chunks(bundle,embedding,limit=bundle.reader.candidate_n,scope=scope) if mode != 'graph' else []
    query_hash=sha256(query.encode()).hexdigest()
    observe_pipeline('vector_candidates',query_sha256=query_hash,candidates=candidate_observations(vector))
    from app.config import settings
    if mode=='vector' and settings().experimental_lexical:
        from app.lexical_retrieval import lexical_keys
        from app.graph_research import fuse
        if bundle.reader.candidate_n!=30:
            raise ValueError('the evaluated lexical candidate is bounded to 30 candidates')
        keys=lexical_keys(query,bundle,scope=scope)
        fused=fuse([c.chunk_key for c in vector],keys,limit=30)
        by_key={c.chunk_key:c for c in vector}
        paths={key:tuple(path for path,present in (('vector_candidate',key in by_key),('lexical_candidate',key in keys)) if present) for key in fused}
        missing={key:paths[key] for key in fused if key not in by_key}
        merged={key:replace(by_key[key],retrieval_paths=paths[key]) for key in fused if key in by_key}
        if missing:
            for c in _chunks(bundle,embedding,keys=missing,limit=len(missing),scope=scope):
                merged[c.chunk_key]=c
        vector=[merged[key] for key in fused if key in merged]
        observe_pipeline('fused_candidates',query_sha256=query_hash,candidates=candidate_observations(vector))
        from app.supplemental_sources import supplemental_chunks
        supplements=[c for c in supplemental_chunks(query) if not any(part in c.source_url for part in bundle.reader.exclude_path_substrings)] if scope is None else []
        if supplements:
            vector=[*vector[:30-len(supplements)],*supplements]
    graph = _chunks(bundle,embedding,keys=neighbor_chunks(seed_entities(query,bundle),bundle),limit=bundle.reader.candidate_n,scope=scope) if mode != 'vector' else []
    observe_pipeline('graph_candidates',query_sha256=query_hash,candidates=candidate_observations(graph))
    candidates = vector if mode == 'vector' else graph if mode == 'graph' else fuse_candidates(vector,graph)
    if mode == 'hybrid':
        graph_paths = {(chunk.source_url,chunk.chunk_index):chunk.retrieval_paths for chunk in graph}
        candidates = [replace(chunk,retrieval_paths=graph_paths.get((chunk.source_url,chunk.chunk_index),chunk.retrieval_paths)) for chunk in candidates]
    observe_pipeline('retrieval_selection',query_sha256=query_hash,mode=mode,
                     vector_count=len(vector),graph_count=len(graph),selected_count=len(candidates),
                     fallback='vector_only_empty_graph' if mode=='hybrid' and vector and not graph else None)
    with stage('reranking'):
        return retrieval.rerank_chunks(query,candidates,k=k) if rerank else candidates[:k]
