"""Verified name/topic-to-source links, without inventing factual relationships."""
from __future__ import annotations

import re

from app.db import get_conn
from app.experiments import fingerprint
from app.graph import Entity, entity_id, normalized_name


LINKER_VERSION = fingerprint({"name": "literal-topic-source-links", "version": 1})
MAX_LINKED_CANDIDATES = 1000


def contains_name(text: str, entity: Entity) -> bool:
    flags = re.IGNORECASE if entity.kind in ("concept", "service") else 0
    pattern = r"(?<!\w)" + re.escape(normalized_name(entity.name)) + r"(?!\w)"
    return re.search(pattern, normalized_name(text), flags) is not None


def index_mentions(sources: list[str], *, limit: int = MAX_LINKED_CANDIDATES) -> dict:
    if not sources or len(sources) > 12 or any(not source.strip() for source in sources):
        raise ValueError("provide 1-12 nonblank source URL fragments")
    if type(limit) is not int or not 1 <= limit <= MAX_LINKED_CANDIDATES:
        raise ValueError("mention batch exceeds its 1000-chunk limit")
    with get_conn() as conn:
        rows = conn.execute("""SELECT c.id,c.source_title,c.heading_path,c.text,c.content_hash
            FROM chunks c WHERE EXISTS (
                SELECT 1 FROM unnest(%s::text[]) selected(fragment)
                WHERE strpos(c.source_url,selected.fragment)>0
            ) ORDER BY c.source_url,c.chunk_index LIMIT %s FOR SHARE""", (sources, limit)).fetchall()
        catalog = {entity_id(entity): entity for name,kind in conn.execute(
            "SELECT name,kind FROM graph_entities WHERE kind <> 'value'"
        ).fetchall() for entity in (Entity(name=name,kind=kind),)}
        topics = {}
        for chunk_id,title,path,text,content_hash in rows:
            topic_name = title or (path[0] if path else None)
            topic = Entity(name=topic_name,kind="concept") if topic_name else None
            if topic and contains_name(text, topic):
                identity = entity_id(topic)
                catalog[identity] = topic
                conn.execute("INSERT INTO graph_entities (id,name,kind) VALUES (%s,%s,%s) ON CONFLICT DO NOTHING",
                             (identity, normalized_name(topic.name), topic.kind))
                topics[chunk_id] = identity
        linked = 0
        for chunk_id,title,path,text,content_hash in rows:
            links = [(topics[chunk_id], "topic")] if chunk_id in topics else []
            body = "\n".join(line for line in text.splitlines() if not line.startswith(("[Page:", "[Section:")))
            links.extend((identity,"literal") for identity,entity in catalog.items() if contains_name(body,entity))
            for identity,origin in links:
                conn.execute("""INSERT INTO graph_entity_mentions
                    (entity_id,chunk_id,content_hash,origin,linker_version) VALUES (%s,%s,%s,%s,%s)
                    ON CONFLICT (entity_id,chunk_id,origin) DO UPDATE SET
                    content_hash=EXCLUDED.content_hash, linker_version=EXCLUDED.linker_version""",
                    (identity,chunk_id,content_hash,origin,LINKER_VERSION))
            linked += bool(links)
    return {"processed_chunks": len(rows), "linked_chunks": linked, "linker_version": LINKER_VERSION}
