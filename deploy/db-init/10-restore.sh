#!/bin/sh
# Runs once on an empty data volume: verifies checksum (if present) and restores the sealed rag_versions export.
set -eu
if [ -f /import/rag_versions.dump.sha256 ]; then
    (cd /import && sha256sum -c rag_versions.dump.sha256)
fi
psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c 'CREATE EXTENSION IF NOT EXISTS vector'
pg_restore --no-owner --no-privileges --exit-on-error -U "$POSTGRES_USER" -d "$POSTGRES_DB" /import/rag_versions.dump
psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c 'ANALYZE'
