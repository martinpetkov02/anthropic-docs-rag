# Versioned storage — first baseline snapshot

**Implemented 2026-11-29:** additive storage and verified legacy import only.
Draft/fork creation and version-qualified job helpers are now implemented and
validated separately: see `docs/draft-jobs.md`. No serving-bundle activation,
version-aware query routing or bulk model extraction has been performed.
The current API still uses legacy tables.

## What was added

- `app/sql/versioned_indexes.sql`: isolated `rag_versions` schema.
- `app/index_versions.py`: schema setup, legacy preflight/copy, data manifests,
  immutable snapshot sealing and independent verification.
- `scripts/snapshot_indexes.py`: explicit create/reuse and verification commands.

The namespace contains corpus/graph registries plus version-qualified chunks,
entities, relations, extractions, evidence, mentions and reviews. These are not
views over the live tables: the baseline is a real copy, including actual vector
values, source timestamps/text/metadata, rejected/uncertain evidence, qualifications
and review provenance. No vectors were regenerated and no source was refreshed.

Keys include the corpus or graph UUID. The imported chunk-key format is
`legacy:<id>` **within that corpus**, not a globally stable identifier across
re-chunking. Original IDs are kept for comparison. Composite foreign keys enforce
graph-to-corpus and source-content-hash membership. Vectors retain their dimension,
checked against the corpus namespace; future namespaces may use other dimensions.

There are no foreign keys from these copied records to mutable legacy chunks.
Removing a legacy source therefore doesn't delete this version's source/history.
This preserves public experimental data; it is not a private-data purge policy.

## Import and verification

The importer uses a consistent PostgreSQL snapshot and a short-lived label-specific
session lock. A repeat of the same label reuses the verified pair only when the
legacy data/aliases still match; changed data requires a new label. Concurrent
repeats do not create duplicate versions. Existing/unrecognized storage schemas
are not overwritten: the DDL signature must match or an explicit migration is needed.

Preflight rejects empty/mixed-dimension corpora, stale/orphan extraction/source
links, quotes absent from their source, and inconsistent quote hashes. It does not
silently omit such records. Handling a future stale legacy import requires an
explicit archive/remediation strategy rather than relabeling evidence as current.

All seven data collections are compared by row count and canonical content hash.
The chunk comparison includes metadata, exact vector representation and timestamps;
the graph comparison includes all statuses, conditions and review-history origins.
Alias/config JSON roundtrips are verified and their checksums exposed in reports.
Source extractor signatures are recorded as their actual old values, separately
from the current snapshot tooling's code/recipe metadata.

The copy and sealing commit atomically. On failure, the new snapshot transaction
rolls back; original tables aren't changed. The serving API has no dependency on
these new registries yet.

## What sealed means here

`sealed` means a frozen, mechanically verified **baseline copy**, not a quality
approval or active production index. The imported metadata explicitly has
`quality_approved: false`. It retains the known errors rather than claiming a clean pass.

Ordinary INSERT/UPDATE/DELETE guards reject writes against sealed parents, including
moving a sealed record into another draft. A graph's corpus cannot be reassigned.
Parent locks coordinate record writes with status updates. Truncation is blocked
by a statement guard. These are integrity protections, not tamper-proof controls
against a privileged database owner disabling triggers. App/database access roles,
private-source revocation/purge and a complete activation/sealing workflow remain
later work; source/history retention must not be mistaken for bank compliance.

New draft writes remain namespace-isolated. Sealed reviews cannot be appended or
edited in place: correction/fork versions are the planned mechanism.

## Current imported pair

Label: `legacy-baseline-2026-11-29`

- Corpus: `bc73c2e2-f0c5-4590-a4b6-76a1b68f46af`
- Graph: `9e47b5ec-9626-4335-87bc-8e35b15c0c2a`
- 3,427 chunks, 37 entities, 30 relations, 8 extraction records.
- 30 evidence records, 651 source links, 32 review events.
- 1,536-dimensional stored embeddings; the configured model is recorded, but its
  historical provider revision wasn't recorded. Preserved vectors are the source
  of truth, not a claim that today's model alias recreates them.
- Alias snapshot, source recipe signatures and original review decisions retained.

Reports:
- `graph_runs/2026-11-29-versioned-baseline.json`
- `graph_runs/2026-11-29-versioned-baseline-verified.json`

```bash
uv run python -m scripts.snapshot_indexes --name my-baseline \
  --output graph_runs/my-baseline.json
uv run python -m scripts.snapshot_indexes \
  --verify CORPUS_UUID GRAPH_UUID --output graph_runs/my-verification.json
```

Creation writes new versioned data; verification does not copy or activate it.
Choose a new report path, since reports are never overwritten. Reusing an unchanged
label is idempotent; using a new label creates another independent snapshot.

## Validation performed

Temporary assertion runners verified independent hashes/counts, sequential and
concurrent idempotence, sealed text/alias/entity/registry protection, draft entity
namespace isolation, wrong corpus/dimension rejection, pinned graph corpus, and a
temporary legacy source deletion leaving its versioned copy intact. Fixtures ran
inside rollback-only transactions and the sealed baseline was reverified afterward.
Legacy data manifests were unchanged. Model/extraction/review calls were prohibited
in validation and weren't invoked. No formal unit-test files/new dependencies,
commits or pushes were added. Existing API health/request validation still works.

## Next

Draft/fork and version-qualified job/review/link helpers are implemented and
locally validated. Compatible bundle resolution, sealing and experimental
activation/rollback helpers now pass local checks (`docs/serving-bundles.md`).
Next, wire version-qualified readers and actual one-bundle-per-request behavior
before a reader/writer cutover. Do not use the legacy replacement writer for broader extraction just
because a backup now exists. Hold-out coverage and small semantic pilots follow;
original pricing/judge/security issues and Docker/React/Azure work remain tracked.
