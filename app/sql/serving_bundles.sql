CREATE TABLE rag_versions.serving_bundles (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    corpus_id UUID NOT NULL,
    graph_id UUID NOT NULL,
    specification JSONB NOT NULL,
    specification_sha256 TEXT NOT NULL UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    FOREIGN KEY (graph_id,corpus_id) REFERENCES rag_versions.graphs(id,corpus_id)
);
CREATE TABLE rag_versions.active_bundles (
    channel TEXT PRIMARY KEY CHECK (channel IN ('experiment','serving')),
    bundle_id UUID NOT NULL REFERENCES rag_versions.serving_bundles(id),
    generation BIGINT NOT NULL CHECK (generation > 0)
);
CREATE TABLE rag_versions.bundle_events (
    id UUID PRIMARY KEY,
    channel TEXT NOT NULL CHECK (channel IN ('experiment','serving')),
    generation BIGINT NOT NULL CHECK (generation > 0),
    previous_bundle_id UUID REFERENCES rag_versions.serving_bundles(id),
    bundle_id UUID NOT NULL REFERENCES rag_versions.serving_bundles(id),
    kind TEXT NOT NULL CHECK (kind IN ('activate','rollback')),
    reason TEXT NOT NULL CHECK (length(trim(reason)) BETWEEN 1 AND 400),
    recorded_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (channel,generation)
);
CREATE FUNCTION rag_versions.guard_bundle_immutable() RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION 'bundle specifications and activation events are immutable';
END;
$$ LANGUAGE plpgsql;
CREATE FUNCTION rag_versions.guard_bundle_insert() RETURNS TRIGGER AS $$
DECLARE
    graph_status TEXT;
    corpus_status TEXT;
BEGIN
    SELECT g.status,c.status INTO graph_status,corpus_status
    FROM rag_versions.graphs g JOIN rag_versions.corpora c ON c.id=g.corpus_id
    WHERE g.id=NEW.graph_id AND c.id=NEW.corpus_id FOR SHARE OF g,c;
    IF graph_status IS DISTINCT FROM 'sealed' OR corpus_status IS DISTINCT FROM 'sealed' THEN
        RAISE EXCEPTION 'bundles require a sealed graph and its sealed corpus';
    END IF;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;
CREATE TRIGGER bundle_insert_guard BEFORE INSERT ON rag_versions.serving_bundles
    FOR EACH ROW EXECUTE FUNCTION rag_versions.guard_bundle_insert();
CREATE TRIGGER bundle_immutable_guard BEFORE UPDATE OR DELETE ON rag_versions.serving_bundles
    FOR EACH ROW EXECUTE FUNCTION rag_versions.guard_bundle_immutable();
CREATE TRIGGER bundle_event_immutable_guard BEFORE UPDATE OR DELETE ON rag_versions.bundle_events
    FOR EACH ROW EXECUTE FUNCTION rag_versions.guard_bundle_immutable();
CREATE TRIGGER bundle_truncate_guard BEFORE TRUNCATE ON rag_versions.serving_bundles
    FOR EACH STATEMENT EXECUTE FUNCTION rag_versions.guard_truncate();
CREATE TRIGGER bundle_event_truncate_guard BEFORE TRUNCATE ON rag_versions.bundle_events
    FOR EACH STATEMENT EXECUTE FUNCTION rag_versions.guard_truncate();
CREATE TRIGGER active_bundle_truncate_guard BEFORE TRUNCATE ON rag_versions.active_bundles
    FOR EACH STATEMENT EXECUTE FUNCTION rag_versions.guard_truncate();
CREATE INDEX IF NOT EXISTS bundle_events_channel_bundle_idx
    ON rag_versions.bundle_events (channel, bundle_id);
