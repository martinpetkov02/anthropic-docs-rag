# Pinned bundles and validated graph sealing

Implemented and locally validated 2026-11-29. **No API/writer cutover or active
pointer change.** Version-aware retrieval and agent request wiring come next.

## What a bundle pins

`app/serving_bundles.py` combines a sealed corpus and its sealed graph with:

- Exact alias snapshot and checksum.
- Full effective review revision, including qualifications and review history.
- Effective retrieval evidence/source-link checksum: accepted evidence and source
  links only; pending/rejected evidence remains preserved but not factual input.
- Corpus/graph metadata checksums and full version-qualified data manifests.
- Supported embedding model identity/dimension, reranker identity, reader schema,
  traversal/candidate/fusion limits and source exclusions.
- The actual extractor/linker recipes present, checked against explicit supported
  recipes rather than treating every historical hash as compatible.

`PinnedBundle` and its reader settings are immutable Pydantic objects. Aliases are
stored in an immutable JSON string, not a mutable list embedded in a frozen object.
The resolver returns the selected UUID/revision/generation once. A caller can keep
that object across an active-pointer switch; **the agent does not use it yet**.
Passing it through every search in one answer is the next integration step.

Registration/activation do full structural/hash verification. Request resolution
checks the small immutable bundle/registry records and current reader compatibility;
it does not scan all stored vectors on every request. That relies on sealed-record
guards and controlled database access, not protection against an owner disabling
triggers. Revocation/purge and role-based access remain separate work.

The new qualified manifests include chunk keys, corpus references and event keys,
including non-legacy records. Legacy snapshot manifest encoding is retained so
previous baseline hashes remain verifiable. Metadata still records that the
historical embedding provider revision wasn't known; an alias/dimension check is
not a claim that today's provider reproduces the original embedding space exactly.
Code/model-image archives and reranker artifact pinning remain later work.

## Sealing is compare-before-write

1. `inspect_graph` validates the pinned corpus, typed identities, evidence quotes/
   hashes, accepted relation roles, source links and aliases. It returns a revision
   and exact job manifest.
2. `seal_graph` takes that expected revision and exact expected job keys, locks the
   draft, revalidates and rejects changed content or incomplete/failed jobs.
3. It freezes the data, effective read set and review revision in a validation
   receipt, then rechecks the sealed snapshot before committing.

Empty successful extractions count as completed work. Pending/uncertain evidence
may be retained in a sealed experimental graph, but is excluded from factual reads.
This verifies the explicitly declared work, not that all corpus chunks were indexed
or that the chosen work manifest covers the right topics. Unrelated orphan entities
remain audit data; they are not proof of retrieval coverage.

**Sealing does not grant quality approval.** This helper sets
`quality_approved: false`. The imported baseline is a supported frozen legacy
snapshot, not retroactively relabeled as a new extraction or quality-approved run.
There is no new arbitrary evaluation threshold or quality-approval API here.

## Activation and rollback

`app/sql/serving_bundles.sql` adds immutable bundle registrations and immutable
activation events plus two pointer channels:

| Channel | Purpose |
|---|---|
| `experiment` | Explicit local validation of unapproved sealed bundles. |
| `serving` | Rejects unapproved bundles; not connected to the legacy API. |

An activation takes the expected generation and reason, verifies the complete
compatible target and atomically updates the pointer plus audit event. Generation
comparison prevents stale switching, including an A → B → A change. Re-selecting
the current bundle at the current generation is a no-op. Rollback requires a target
previously active on that channel and revalidates it; it does not mutate old data.
Missing/incompatible bundles fail explicitly, without silent legacy fallback.

The audit records previous/next bundle, generation, reason and event kind. It is
not authenticated operator identity. The quality flag is an integrity gate, not a
complete approval system; serving remains blocked until calibrated quality and
authorization procedures exist. No HTTP administration endpoints were exposed.

## CLI

```bash
uv run python -m scripts.manage_bundles inspect --graph GRAPH_UUID
uv run python -m scripts.manage_bundles seal --graph DRAFT_UUID \
  --expected-revision INSPECTED_REVISION --expected-job-key JOB_KEY
uv run python -m scripts.manage_bundles create --name my-bundle --graph SEALED_GRAPH_UUID
uv run python -m scripts.manage_bundles resolve --bundle BUNDLE_UUID
uv run python -m scripts.manage_bundles resolve --active-channel experiment
uv run python -m scripts.manage_bundles activate --bundle BUNDLE_UUID \
  --channel experiment --expected-generation 0 --reason 'Local experiment'
```

Repeat `--expected-job-key` for every intended job; omit it only for an empty job
manifest. Activations are writes: the example is not an instruction to activate the
current baseline. For rollback, add `--rollback` and supply the current generation.

## Actual preserved state

Registered but **not activated**:
`legacy-baseline-bundle-2026-11-29` /
`2d4d2fec-71b4-4aea-86f9-9e04d3dc39e6`.

It references the original sealed baseline graph/corpus and remains unapproved.
Both pointer channels and activation-event history are empty. The real correction
fork remains a draft, identical to the baseline; it was not sealed during validation.

Reports:
- `graph_runs/2026-11-29-bundle-validation.json`
- `graph_runs/2026-11-29-bundle-validation-extended.json`
- `graph_runs/2026-11-29-bundle-validation-findings.json`
- `graph_runs/2026-11-29-baseline-bundle-registered.json`

Rollback-only PostgreSQL fixtures checked stale inspections, work manifests,
queued/failed/completed jobs, frozen reviews/jobs, same-dimension wrong embedding
namespace, wrong corpus pairing, invalid aliases, unsupported readers, unapproved
serving activation, experimental switches/rollback/generation checks, pinned object
stability, atomic failure after pointer update and immutable registrations/events.
The resolver was checked with corpus-scanning helpers prohibited. This is local
functional validation, not a concurrent load test or end-to-end agent consistency
proof. No model calls or formal unit-test files were added.

The initial baseline inspection rejected a topic link because of a case-sensitive
name comparison. The graph already uses case-insensitive concept identity; the
validator was corrected to use that existing identity without changing stored data.
A Pydantic field-shadow warning was also fixed by naming the setting `storage_schema`.

All fixture corpus/graph seals, pointers, bundles and events were rolled back.
The real baseline and fork/legacy hashes reverified unchanged. Only the additive
schema and inactive baseline-bundle registration were persisted. No new dependencies,
commits, pushes, bulk extraction or serving changes.

## Next

Implement version-qualified vector/graph/hybrid readers and pass one pinned bundle
through every agent search in an opt-in path. Compare against unchanged legacy
retrieval before a cutover. Known pricing, extraction/identity, judge calibration
and security issues remain; Docker/React/Azure/final publication are still in scope.
