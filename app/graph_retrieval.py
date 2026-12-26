"""Curated query aliases, bounded graph neighbors and graph/vector rank fusion."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Annotated

from pydantic import Field, StringConstraints

from app import retrieval
from app.db import get_conn
from app.experiments import fingerprint
from app.graph import Entity, READABLE_EXTRACTOR_VERSIONS, entity_id, normalized_name, valid_relation_roles
from app.graph_mentions import LINKER_VERSION, MAX_LINKED_CANDIDATES
from app.tracing import span


MAX_SEEDS = 8
MAX_HOPS = 2
MAX_EDGES = 64
MAX_GRAPH_CHUNKS = 30
RRF_CONSTANT = 60


class EntityAliases(Entity):
    aliases: list[Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]] = Field(min_length=1, max_length=12)


ALIASES = [EntityAliases.model_validate(row) for row in json.loads(
    (Path(__file__).parent / "graph_aliases.json").read_text(encoding="utf-8")
)]
ALIAS_VERSION = fingerprint([row.model_dump() for row in ALIASES])


def _mentions(query: str, name: str, *, ignore_case: bool) -> bool:
    flags = re.IGNORECASE if ignore_case else 0
    return re.search(r"(?<!\w)" + re.escape(normalized_name(name)) + r"(?!\w)", normalized_name(query), flags) is not None


def seed_entities(query: str) -> list[str]:
    alias_ids = {
        entity_id(row) for row in ALIASES
        if any(_mentions(query, alias, ignore_case=True) for alias in row.aliases)
    }
    with get_conn() as conn:
        rows = conn.execute(
            """SELECT n.id, n.name, n.kind FROM graph_entities n
            WHERE n.kind <> 'value' AND (strpos(lower(%s), lower(n.name)) > 0 OR n.id = ANY(%s))
            AND (EXISTS (
                SELECT 1 FROM graph_relations r JOIN graph_relation_evidence e ON e.relation_id=r.id
                JOIN graph_extractions x ON x.chunk_id=e.chunk_id
                JOIN chunks c ON c.id=x.chunk_id AND c.content_hash=x.content_hash
                WHERE (r.source_id=n.id OR r.target_id=n.id) AND e.review_status='accepted'
                AND x.extractor_version=ANY(%s)
            ) OR EXISTS (
                SELECT 1 FROM graph_entity_mentions m JOIN chunks c ON c.id=m.chunk_id
                WHERE m.entity_id=n.id AND m.content_hash=c.content_hash AND m.linker_version=%s
            )) ORDER BY length(n.name) DESC, n.name, n.id LIMIT 64""",
            (query, list(alias_ids), list(READABLE_EXTRACTOR_VERSIONS), LINKER_VERSION),
        ).fetchall()
    return [identity for identity, name, kind in rows if identity in alias_ids or _mentions(
        query, name, ignore_case=kind in ("concept", "service")
    )][:MAX_SEEDS]


def neighbor_chunks(seed_ids: list[str], *, max_hops: int = MAX_HOPS) -> dict[int, str]:
    if type(max_hops) is not int or not 1 <= max_hops <= MAX_HOPS or len(seed_ids) > MAX_SEEDS:
        raise ValueError("graph traversal exceeds seed/hop limits")
    if not seed_ids:
        return {}
    frontier, visited = set(seed_ids), set(seed_ids)
    seen_edges, chunk_ids = set(), {}
    with get_conn() as conn:
        for _ in range(max_hops):
            remaining = MAX_EDGES - len(seen_edges)
            if not frontier or remaining <= 0:
                break
            mentions = conn.execute("""SELECT c.id,c.content_hash FROM graph_entity_mentions m
                JOIN chunks c ON c.id=m.chunk_id AND c.content_hash=m.content_hash
                WHERE m.entity_id=ANY(%s) AND m.linker_version=%s
                GROUP BY c.id,c.content_hash ORDER BY c.id LIMIT %s""",
                (list(frontier),LINKER_VERSION,MAX_LINKED_CANDIDATES)).fetchall()
            for chunk_id,content_hash in mentions:
                if chunk_id in chunk_ids or len(chunk_ids) < MAX_LINKED_CANDIDATES:
                    chunk_ids[chunk_id] = content_hash
            rows = conn.execute(
                """SELECT r.id,r.source_id,r.target_id,r.kind,s.kind,t.kind,c.id,c.content_hash
                FROM graph_relations r JOIN graph_entities s ON s.id=r.source_id
                JOIN graph_entities t ON t.id=r.target_id
                JOIN graph_relation_evidence e ON e.relation_id=r.id
                JOIN graph_extractions x ON x.chunk_id=e.chunk_id
                JOIN chunks c ON c.id=x.chunk_id AND c.content_hash=x.content_hash
                WHERE e.review_status='accepted' AND x.extractor_version=ANY(%s)
                AND (r.source_id=ANY(%s) OR r.target_id=ANY(%s))
                ORDER BY r.id,c.id LIMIT %s""",
                (list(READABLE_EXTRACTOR_VERSIONS), list(frontier), list(frontier), remaining),
            ).fetchall()
            next_frontier = set()
            for relation, source, target, kind, source_kind, target_kind, chunk_id, content_hash in rows:
                if not valid_relation_roles(kind, source_kind, target_kind):
                    continue
                seen_edges.add((relation, chunk_id))
                if chunk_id in chunk_ids or len(chunk_ids) < MAX_LINKED_CANDIDATES:
                    chunk_ids[chunk_id] = content_hash
                for identity, entity_kind in ((source, source_kind), (target, target_kind)):
                    if identity not in visited and entity_kind != "value":
                        next_frontier.add(identity)
            visited.update(next_frontier)
            frontier = next_frontier
    return chunk_ids


def graph_candidates(query: str, *, query_embedding=None) -> list[retrieval.RetrievedChunk]:
    with span("graph.retrieve", input={"query": query}, metadata={"max_hops": MAX_HOPS}) as observation:
        seeds = seed_entities(query)
        ids = neighbor_chunks(seeds)
        if not ids:
            observation.update(output={"n_chunks": 0}, metadata={"n_seeds": len(seeds)})
            return []
        embedding = retrieval._embed_query(query) if query_embedding is None else query_embedding
        with get_conn() as conn:
            rows = conn.execute(
                """WITH selected_sources AS MATERIALIZED (
                SELECT c.* FROM chunks c JOIN unnest(%s::integer[],%s::text[]) picked(id,hash)
                ON c.id=picked.id AND c.content_hash=picked.hash
                WHERE EXISTS (SELECT 1 FROM graph_relation_evidence e
                    JOIN graph_extractions x ON x.chunk_id=e.chunk_id
                    WHERE x.chunk_id=c.id AND x.content_hash=c.content_hash
                    AND x.extractor_version=ANY(%s) AND e.review_status='accepted')
                OR EXISTS (SELECT 1 FROM graph_entity_mentions m
                    WHERE m.chunk_id=c.id AND m.content_hash=c.content_hash AND m.linker_version=%s)
                ) SELECT source_url,source_title,heading_path,text,embedding <=> %s,chunk_index
                FROM selected_sources ORDER BY embedding <=> %s,id LIMIT %s""",
                (list(ids), list(ids.values()), list(READABLE_EXTRACTOR_VERSIONS),LINKER_VERSION,
                 embedding,embedding,MAX_GRAPH_CHUNKS),
            ).fetchall()
        chunks = [retrieval.RetrievedChunk(url,title,tuple(path or ()),text,float(distance),index)
                  for url,title,path,text,distance,index in rows]
        observation.update(output={"n_chunks": len(chunks)}, metadata={"n_seeds": len(seeds)})
        return chunks


def fuse_candidates(vector: list, graph: list) -> list:
    scores, chunks = {}, {}
    for ranked in (vector, graph):
        seen = set()
        for rank, chunk in enumerate(ranked, start=1):
            key = (chunk.source_url, chunk.chunk_index)
            if key in seen:
                continue
            seen.add(key)
            chunks.setdefault(key, chunk)
            scores[key] = scores.get(key, 0.0) + 1.0 / (RRF_CONSTANT + rank)
    order = sorted(chunks, key=lambda key: (-scores[key], key))
    return [chunks[key] for key in order[:retrieval.DEFAULT_CANDIDATE_N]]


def search_graph(query: str, *, k: int = 5) -> list[retrieval.RetrievedChunk]:
    return retrieval.rerank_chunks(query, graph_candidates(query), k=k)


def search_hybrid(query: str, *, k: int = 5) -> list[retrieval.RetrievedChunk]:
    with span("retrieval.hybrid", input={"query": query}, metadata={"rrf_constant": RRF_CONSTANT}) as observation:
        embedding = retrieval._embed_query(query)
        vector = retrieval.search(query, k=retrieval.DEFAULT_CANDIDATE_N, rerank=False, query_embedding=embedding)
        graph = graph_candidates(query, query_embedding=embedding)
        fused = fuse_candidates(vector, graph)
        result = retrieval.rerank_chunks(query, fused, k=k)
        observation.update(output={"vector_candidates": len(vector), "graph_candidates": len(graph),
                                   "fused_candidates": len(fused), "returned": len(result),
                                   "vector_only_fallback": not graph})
        return result
