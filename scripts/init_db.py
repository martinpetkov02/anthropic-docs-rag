"""Initialize the Postgres schema.

Idempotent — safe to re-run. Creates the pgvector extension, the `chunks`
table, and the HNSW vector index.
"""
from __future__ import annotations

from app.db import get_conn

# OpenAI text-embedding-3-small emits 1536-dim vectors. pgvector column
# dimensions are fixed at table creation time — switching embedding models
# (or even just dimensions) requires re-creating the table and re-embedding
# everything.
EMBEDDING_DIM = 1536

SCHEMA_SQL = f"""
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS chunks (
    id            SERIAL PRIMARY KEY,
    source_url    TEXT          NOT NULL,
    source_title  TEXT,
    chunk_index   INTEGER       NOT NULL,
    text          TEXT          NOT NULL,
    -- SHA-1 of `text`. Used for incremental re-indexing: when a doc is
    -- re-fetched, only chunks whose hash changed need re-embedding.
    content_hash  TEXT          NOT NULL,
    -- Heading hierarchy this chunk lives under, e.g.
    -- ['Prompt caching','How it works','Cache TTL']. Powers filtered queries
    -- and richer citations.
    heading_path  TEXT[]        NOT NULL DEFAULT '{{}}',
    -- Token count via tiktoken cl100k_base (OpenAI's tokenizer used as a
    -- portable proxy). Used for cost tracking and retrieval budgeting.
    token_count   INTEGER       NOT NULL,
    embedding     vector({EMBEDDING_DIM}) NOT NULL,
    created_at    TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ   NOT NULL DEFAULT NOW(),
    UNIQUE (source_url, chunk_index)
);

-- HNSW index on cosine distance. With <10K rows brute force is faster, but
-- we add the index anyway so the production query path is exercised in dev.
-- Defaults: m=16, ef_construction=64. Tune ef_search at query time.
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding vector_cosine_ops);

-- Convenience indexes for filtered queries we'll use later.
CREATE INDEX IF NOT EXISTS chunks_source_url_idx ON chunks (source_url);
"""


def main() -> None:
    with get_conn() as conn:
        conn.execute(SCHEMA_SQL)
        conn.commit()

        ext = conn.execute(
            "SELECT extname, extversion FROM pg_extension WHERE extname = 'vector';"
        ).fetchone()
        n_rows = conn.execute("SELECT COUNT(*) FROM chunks;").fetchone()[0]
        cols = conn.execute(
            """
            SELECT column_name, data_type
              FROM information_schema.columns
             WHERE table_name = 'chunks'
             ORDER BY ordinal_position;
            """
        ).fetchall()

    print(f"pgvector extension: {ext[0]} v{ext[1]}")
    print(f"chunks table ready, current row count: {n_rows}")
    print("columns:")
    for name, dtype in cols:
        print(f"  {name:14s} {dtype}")


if __name__ == "__main__":
    main()
