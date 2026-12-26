CREATE TABLE rag_versions.jobs (
    graph_id UUID NOT NULL,
    job_key TEXT NOT NULL,
    corpus_id UUID NOT NULL,
    chunk_key TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('extract','link','review')),
    recipe TEXT NOT NULL,
    input_sha256 TEXT NOT NULL,
    input_data JSONB NOT NULL,
    state TEXT NOT NULL DEFAULT 'queued' CHECK (state IN ('queued','running','completed','failed')),
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts BETWEEN 1 AND 5),
    lease_token UUID,
    lease_owner TEXT,
    lease_until TIMESTAMPTZ,
    output JSONB,
    error_kind TEXT,
    history JSONB NOT NULL DEFAULT '[]',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (graph_id,job_key),
    FOREIGN KEY (graph_id,corpus_id) REFERENCES rag_versions.graphs(id,corpus_id),
    FOREIGN KEY (corpus_id,chunk_key,content_hash)
        REFERENCES rag_versions.chunks(corpus_id,chunk_key,content_hash)
);
CREATE INDEX version_jobs_claim_idx ON rag_versions.jobs(graph_id,state,created_at);
CREATE TRIGGER version_record_guard BEFORE INSERT OR UPDATE OR DELETE ON rag_versions.jobs
    FOR EACH ROW EXECUTE FUNCTION rag_versions.guard_records();
CREATE TRIGGER version_truncate_guard BEFORE TRUNCATE ON rag_versions.jobs
    FOR EACH STATEMENT EXECUTE FUNCTION rag_versions.guard_truncate();
