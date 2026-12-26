"""Indexer — orchestrates loader → extractor → chunker → embedder → DB upsert.

Design notes:

  * Incremental re-indexing: each chunk's `content_hash` (sha1 of its text)
    is the unit of change detection. On every page re-index we diff the
    new chunk hashes against what's already in the DB:
      - hashes in DB but not in new set      → delete (chunk removed)
      - hashes in new set but not in DB      → embed + insert (chunk added/changed)
      - hashes in both                       → no-op (unchanged content)
    This avoids paying the embedding cost for chunks that didn't actually
    change.

  * Embedding batching: OpenAI's embeddings endpoint accepts up to 2048
    inputs per call; we batch at EMBED_BATCH_SIZE. For a page with 50 new
    chunks that's 1 call instead of 50.

  * Per-page transactions: each page is committed independently so that a
    crash mid-corpus leaves the DB in a consistent state for already-
    indexed pages.

  * The function returns an iterator of `IndexResult` so the caller can
    log progress live.

  * Embeddings are routed through the LLM proxy (same as the Anthropic
    client). The proxy exposes OpenAI's API at /openai/v1/embeddings.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Iterator

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from app.chunker import Chunk, chunk
from app.db import get_conn
from app.config import openai_key,settings
from app.extractor import parse
from app.loader import LoadedDocument, SitemapEntry, iter_documents

load_dotenv()

log = logging.getLogger(__name__)

EMBED_MODEL = "text-embedding-3-small"  # 1536-dim, $0.02/M tokens
EMBED_BATCH_SIZE = 96  # OpenAI allows up to 2048; smaller keeps payloads tame.


@dataclass(frozen=True)
class IndexResult:
    """Per-page summary of what the indexer did."""

    url: str
    n_chunks_total: int
    n_inserted: int   # newly embedded + written
    n_deleted: int    # rows in DB no longer matching any chunk
    n_unchanged: int  # rows preserved (content_hash unchanged)
    skipped_reason: str | None = None  # e.g. "no chunks", "fetch failed"


# --- Embedding --------------------------------------------------------------


def _make_embedding_client() -> OpenAI:
    """Construct an OpenAI client pointing at the LLM proxy.

    The proxy mounts OpenAI's API under /openai. The local API key (a UUID)
    is shared with the Anthropic side — the same env var holds it, since
    the proxy authenticates per-tool not per-provider.
    """
    return OpenAI(
        api_key=openai_key(),base_url=settings().openai_url,
        timeout=settings().provider_timeout_s,max_retries=0,
    )


def embed_batch(client: OpenAI, texts: list[str]) -> list[np.ndarray]:
    """Embed `texts` in batches of EMBED_BATCH_SIZE. Returns a list of
    float32 numpy arrays, one per input, in the same order.

    Note: OpenAI's text-embedding-3-* models do NOT have an asymmetric
    document/query mode (unlike Voyage / Cohere). The same model is used
    for both indexing and retrieval; we just embed the query at search time
    with no separate flag.

    `encoding_format="float"` is required when going through the LLM
    proxy. The SDK defaults to "base64" (faster on the wire, decoded
    client-side), but the proxy returns PROXY_READ_ERROR on that path.
    """
    out: list[np.ndarray] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        resp = client.embeddings.create(
            model=EMBED_MODEL, input=batch, encoding_format="float"
        )
        ordered = sorted(resp.data, key=lambda item: getattr(item, "index", 0))
        for item in ordered:
            out.append(np.asarray(item.embedding, dtype=np.float32))
    return out


# --- Per-page DB ops --------------------------------------------------------


def _existing_embeddings_for(conn, url: str) -> dict[str, np.ndarray]:
    rows = conn.execute(
        "SELECT content_hash, embedding FROM chunks WHERE source_url = %s;", (url,)
    ).fetchall()
    return {r[0]: np.asarray(r[1], dtype=np.float32) for r in rows}


def _upsert_chunks(conn, chunks: list[Chunk], embeddings: list[np.ndarray]) -> int:
    if not chunks:
        return 0
    rows = [
        (
            ch.source_url,
            ch.source_title,
            ch.chunk_index,
            ch.text,
            ch.content_hash,
            list(ch.heading_path),
            ch.token_count,
            emb,
        )
        for ch, emb in zip(chunks, embeddings, strict=True)
    ]
    with conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO chunks (
                source_url, source_title, chunk_index, text, content_hash,
                heading_path, token_count, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (source_url, chunk_index) DO UPDATE SET
                source_title = EXCLUDED.source_title,
                text         = EXCLUDED.text,
                content_hash = EXCLUDED.content_hash,
                heading_path = EXCLUDED.heading_path,
                token_count  = EXCLUDED.token_count,
                embedding    = EXCLUDED.embedding,
                updated_at   = NOW();
            """,
            rows,
        )
    return len(rows)


# --- Driver -----------------------------------------------------------------


def index_one(
    conn,
    embedder: OpenAI,
    doc: LoadedDocument,
) -> IndexResult:
    """Index a single loaded document transactionally, reusing unchanged embeddings."""
    parsed = parse(doc.url, doc.body)
    new_chunks = chunk(parsed)

    if not new_chunks:
        cur = conn.execute("DELETE FROM chunks WHERE source_url = %s;", (doc.url,))
        conn.commit()
        return IndexResult(
            url=doc.url,
            n_chunks_total=0,
            n_inserted=0,
            n_deleted=cur.rowcount,
            n_unchanged=0,
            skipped_reason="no chunks produced",
        )

    existing_map = _existing_embeddings_for(conn, doc.url)
    to_embed = [c for c in new_chunks if c.content_hash not in existing_map]
    fresh_embeddings = embed_batch(embedder, [c.text for c in to_embed]) if to_embed else []
    emb_by_hash = dict(existing_map)
    for c, emb in zip(to_embed, fresh_embeddings, strict=True):
        emb_by_hash[c.content_hash] = emb

    all_embeddings = [emb_by_hash[c.content_hash] for c in new_chunks]
    cur = conn.execute(
        "DELETE FROM chunks WHERE source_url = %s AND chunk_index >= %s;",
        (doc.url, len(new_chunks)),
    )
    n_deleted = cur.rowcount
    _upsert_chunks(conn, new_chunks, all_embeddings)
    conn.commit()

    return IndexResult(
        url=doc.url,
        n_chunks_total=len(new_chunks),
        n_inserted=len(to_embed),
        n_deleted=n_deleted,
        n_unchanged=len(new_chunks) - len(to_embed),
    )


def index_documents(
    entries: list[SitemapEntry],
    *,
    force: bool = False,
) -> Iterator[IndexResult]:
    embedder = _make_embedding_client()
    with get_conn() as conn:
        for doc in iter_documents(entries, force=force):
            try:
                yield index_one(conn, embedder, doc)
            except Exception as exc:
                conn.rollback()
                log.error("indexing failed for %s: %s", doc.url, exc)
                yield IndexResult(
                    url=doc.url,
                    n_chunks_total=0,
                    n_inserted=0,
                    n_deleted=0,
                    n_unchanged=0,
                    skipped_reason=f"error: {exc.__class__.__name__}",
                )
