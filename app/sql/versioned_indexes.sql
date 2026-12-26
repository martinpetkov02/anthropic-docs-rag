CREATE SCHEMA IF NOT EXISTS rag_versions;
CREATE TABLE IF NOT EXISTS rag_versions.schema_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS rag_versions.corpora (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft','sealed')),
    embedding_dimension INTEGER NOT NULL CHECK (embedding_dimension > 0),
    metadata JSONB NOT NULL,
    manifest JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    sealed_at TIMESTAMPTZ,
    UNIQUE (id, embedding_dimension)
);
CREATE TABLE IF NOT EXISTS rag_versions.chunks (
    corpus_id UUID NOT NULL REFERENCES rag_versions.corpora(id),
    chunk_key TEXT NOT NULL,
    legacy_chunk_id INTEGER,
    source_url TEXT NOT NULL,
    source_title TEXT,
    chunk_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    heading_path TEXT[] NOT NULL,
    token_count INTEGER NOT NULL,
    embedding VECTOR NOT NULL,
    embedding_dimension INTEGER NOT NULL,
    source_created_at TIMESTAMPTZ NOT NULL,
    source_updated_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (corpus_id, chunk_key),
    UNIQUE (corpus_id, legacy_chunk_id),
    UNIQUE (corpus_id, source_url, chunk_index),
    UNIQUE (corpus_id, chunk_key, content_hash),
    FOREIGN KEY (corpus_id, embedding_dimension)
        REFERENCES rag_versions.corpora(id, embedding_dimension),
    CHECK (vector_dims(embedding) = embedding_dimension)
);
CREATE TABLE IF NOT EXISTS rag_versions.graphs (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    corpus_id UUID NOT NULL REFERENCES rag_versions.corpora(id),
    status TEXT NOT NULL DEFAULT 'draft' CHECK (status IN ('draft','sealed')),
    metadata JSONB NOT NULL,
    aliases JSONB NOT NULL,
    manifest JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    sealed_at TIMESTAMPTZ,
    UNIQUE (id, corpus_id)
);
CREATE TABLE IF NOT EXISTS rag_versions.entities (
    graph_id UUID NOT NULL REFERENCES rag_versions.graphs(id),
    entity_id TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    PRIMARY KEY (graph_id, entity_id)
);
CREATE TABLE IF NOT EXISTS rag_versions.relations (
    graph_id UUID NOT NULL REFERENCES rag_versions.graphs(id),
    relation_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    PRIMARY KEY (graph_id, relation_id),
    FOREIGN KEY (graph_id, source_id) REFERENCES rag_versions.entities(graph_id, entity_id),
    FOREIGN KEY (graph_id, target_id) REFERENCES rag_versions.entities(graph_id, entity_id),
    CHECK (source_id <> target_id)
);
CREATE TABLE IF NOT EXISTS rag_versions.extractions (
    graph_id UUID NOT NULL,
    corpus_id UUID NOT NULL,
    chunk_key TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    extractor_version TEXT NOT NULL,
    relationship_count INTEGER NOT NULL CHECK (relationship_count >= 0),
    extracted_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (graph_id, chunk_key),
    FOREIGN KEY (graph_id, corpus_id) REFERENCES rag_versions.graphs(id, corpus_id),
    FOREIGN KEY (corpus_id, chunk_key, content_hash)
        REFERENCES rag_versions.chunks(corpus_id, chunk_key, content_hash)
);
CREATE TABLE IF NOT EXISTS rag_versions.evidence (
    graph_id UUID NOT NULL,
    corpus_id UUID NOT NULL,
    relation_id TEXT NOT NULL,
    chunk_key TEXT NOT NULL,
    quote TEXT NOT NULL,
    quote_sha256 TEXT NOT NULL,
    review_status TEXT NOT NULL CHECK (review_status IN ('pending','accepted','rejected')),
    reviewed_by TEXT,
    reviewed_at TIMESTAMPTZ,
    review_reason TEXT NOT NULL,
    qualification TEXT NOT NULL,
    PRIMARY KEY (graph_id, relation_id, chunk_key, quote_sha256),
    FOREIGN KEY (graph_id, corpus_id) REFERENCES rag_versions.graphs(id, corpus_id),
    FOREIGN KEY (corpus_id, chunk_key) REFERENCES rag_versions.chunks(corpus_id, chunk_key),
    FOREIGN KEY (graph_id, chunk_key) REFERENCES rag_versions.extractions(graph_id, chunk_key),
    FOREIGN KEY (graph_id, relation_id) REFERENCES rag_versions.relations(graph_id, relation_id)
);
CREATE TABLE IF NOT EXISTS rag_versions.mentions (
    graph_id UUID NOT NULL,
    corpus_id UUID NOT NULL,
    entity_id TEXT NOT NULL,
    chunk_key TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    origin TEXT NOT NULL CHECK (origin IN ('literal','topic')),
    linker_version TEXT NOT NULL,
    PRIMARY KEY (graph_id, entity_id, chunk_key, origin),
    FOREIGN KEY (graph_id, corpus_id) REFERENCES rag_versions.graphs(id, corpus_id),
    FOREIGN KEY (corpus_id, chunk_key, content_hash)
        REFERENCES rag_versions.chunks(corpus_id, chunk_key, content_hash),
    FOREIGN KEY (graph_id, entity_id) REFERENCES rag_versions.entities(graph_id, entity_id)
);
CREATE TABLE IF NOT EXISTS rag_versions.reviews (
    graph_id UUID NOT NULL,
    event_key TEXT NOT NULL,
    legacy_review_id BIGINT,
    relation_id TEXT NOT NULL,
    chunk_key TEXT NOT NULL,
    quote_sha256 TEXT NOT NULL,
    review_status TEXT NOT NULL CHECK (review_status IN ('pending','accepted','rejected')),
    reviewer TEXT NOT NULL,
    reason TEXT NOT NULL,
    qualification TEXT NOT NULL,
    recorded_at TIMESTAMPTZ NOT NULL,
    origin TEXT NOT NULL,
    PRIMARY KEY (graph_id, event_key),
    UNIQUE (graph_id, legacy_review_id),
    FOREIGN KEY (graph_id, relation_id, chunk_key, quote_sha256)
        REFERENCES rag_versions.evidence(graph_id, relation_id, chunk_key, quote_sha256)
);

CREATE OR REPLACE FUNCTION rag_versions.guard_registry() RETURNS TRIGGER AS $$
BEGIN
    IF OLD.status = 'sealed' THEN
        RAISE EXCEPTION 'sealed version registry is immutable';
    END IF;
    IF TG_OP = 'UPDATE' AND TG_TABLE_NAME = 'graphs' THEN
        IF OLD.corpus_id <> NEW.corpus_id THEN
            RAISE EXCEPTION 'graph corpus is pinned at creation';
        END IF;
    END IF;
    IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION rag_versions.guard_records() RETURNS TRIGGER AS $$
DECLARE
    old_parent UUID;
    new_parent UUID;
    parent_status TEXT;
BEGIN
    IF TG_OP <> 'INSERT' THEN
        IF TG_TABLE_NAME = 'chunks' THEN old_parent := OLD.corpus_id;
        ELSE old_parent := OLD.graph_id; END IF;
        IF TG_TABLE_NAME = 'chunks' THEN
            SELECT status INTO parent_status FROM rag_versions.corpora WHERE id = old_parent FOR SHARE;
        ELSE
            SELECT status INTO parent_status FROM rag_versions.graphs WHERE id = old_parent FOR SHARE;
        END IF;
        IF parent_status IS DISTINCT FROM 'draft' THEN
            RAISE EXCEPTION 'version records require a draft parent';
        END IF;
    END IF;
    IF TG_OP <> 'DELETE' THEN
        IF TG_TABLE_NAME = 'chunks' THEN new_parent := NEW.corpus_id;
        ELSE new_parent := NEW.graph_id; END IF;
        IF TG_TABLE_NAME = 'chunks' THEN
            SELECT status INTO parent_status FROM rag_versions.corpora WHERE id = new_parent FOR SHARE;
        ELSE
            SELECT status INTO parent_status FROM rag_versions.graphs WHERE id = new_parent FOR SHARE;
        END IF;
        IF parent_status IS DISTINCT FROM 'draft' THEN
            RAISE EXCEPTION 'version records require a draft parent';
        END IF;
    END IF;
    IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

CREATE OR REPLACE FUNCTION rag_versions.guard_truncate() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'version-store truncation requires an explicit retention migration';
END;
$$ LANGUAGE plpgsql;

DO $$
DECLARE
    target TEXT;
BEGIN
    FOREACH target IN ARRAY ARRAY['corpora','graphs'] LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'version_registry_guard'
            AND tgrelid = format('rag_versions.%I', target)::regclass) THEN
            EXECUTE format('CREATE TRIGGER version_registry_guard BEFORE UPDATE OR DELETE ON rag_versions.%I
                FOR EACH ROW EXECUTE FUNCTION rag_versions.guard_registry()', target);
        END IF;
    END LOOP;
    FOREACH target IN ARRAY ARRAY['chunks','entities','relations','extractions','evidence','mentions','reviews'] LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'version_record_guard'
            AND tgrelid = format('rag_versions.%I', target)::regclass) THEN
            EXECUTE format('CREATE TRIGGER version_record_guard BEFORE INSERT OR UPDATE OR DELETE ON rag_versions.%I
                FOR EACH ROW EXECUTE FUNCTION rag_versions.guard_records()', target);
        END IF;
    END LOOP;
    FOREACH target IN ARRAY ARRAY['corpora','graphs','chunks','entities','relations','extractions','evidence','mentions','reviews'] LOOP
        IF NOT EXISTS (SELECT 1 FROM pg_trigger WHERE tgname = 'version_truncate_guard'
            AND tgrelid = format('rag_versions.%I', target)::regclass) THEN
            EXECUTE format('CREATE TRIGGER version_truncate_guard BEFORE TRUNCATE ON rag_versions.%I
                FOR EACH STATEMENT EXECUTE FUNCTION rag_versions.guard_truncate()', target);
        END IF;
    END LOOP;
END;
$$;

CREATE INDEX IF NOT EXISTS chunks_embedding_1024_hnsw_idx
    ON rag_versions.chunks USING hnsw ((embedding::vector(1024)) vector_cosine_ops)
    WHERE embedding_dimension = 1024;
CREATE INDEX IF NOT EXISTS relations_graph_source_idx
    ON rag_versions.relations (graph_id, source_id);
CREATE INDEX IF NOT EXISTS relations_graph_target_idx
    ON rag_versions.relations (graph_id, target_id);
CREATE INDEX IF NOT EXISTS evidence_graph_chunk_idx
    ON rag_versions.evidence (graph_id, chunk_key);
CREATE INDEX IF NOT EXISTS evidence_graph_review_status_idx
    ON rag_versions.evidence (graph_id, review_status);
CREATE INDEX IF NOT EXISTS mentions_graph_chunk_idx
    ON rag_versions.mentions (graph_id, chunk_key);
