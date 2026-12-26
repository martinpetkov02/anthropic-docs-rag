# Knowledge graph — extraction/storage pilot

## Why Postgres first

The app already uses Postgres/pgvector. Entity/edge/evidence tables let us learn
graph indexing, traversal and fusion without introducing a second database.
Neo4j remains an option if graph query/operations needs justify it. This is a
custom graph-augmented RAG path, not the complete Microsoft GraphRAG community,
global-search or DRIFT pipeline.

LangGraph's nodes/edges describe the application's execution. This knowledge
graph's nodes/edges describe facts in the documentation. They are separate graphs.

Example from the reviewed pilot:

```text
automatic caching ──uses──> cache_control
explicit cache breakpoints ──alternative_to──> automatic caching
```

Every edge retains the supporting chunk ID, literal quote and review status.
Graph evidence will eventually retrieve related chunks, not replace source text
with an LLM-generated fact detached from its context or qualifications.

## Implementation

- `app/graph.py`: Pydantic entity/relation/proposal schemas, extraction prompt,
  evidence materialization, validation and extractor-version fingerprint.
- `app/prompts/extract_graph.md`: version-controlled extraction instructions.
- `app/graph_store.py`: schema, pending-chunk selection, transactional writes,
  current accepted-evidence reads and review decisions.
- `scripts/index_graph.py`: bounded CLI batch, dry-run by default; `--write`
  initializes graph tables and stores proposals pending review.

There are six tables:

| Table | Responsibility |
|---|---|
| `graph_entities` | Typed names and stable IDs. |
| `graph_relations` | Directed source/predicate/target proposals. |
| `graph_extractions` | Per-chunk content hash, extractor version and proposal count. |
| `graph_relation_evidence` | Source quote and pending/accepted/rejected review metadata. |
| `graph_review_history` | Review decisions/reasons recorded by the review helper. |
| `graph_entity_mentions` | Verified literal/topic-to-chunk source links, not factual approvals. |

Six entity kinds cover concepts, APIs, models, parameters, values and services.
Predicates are bounded (`uses`, `supports`, `requires`, `has_parameter`,
`default_value`, `returns`, `limits`, `alternative_to`). Exact normalized names
have deterministic IDs; concept/service capitalization is folded, while code
identifier case is preserved. Semantic aliases are **not** automatically merged.

## Extraction and provenance flow

1. Read a chunk from the existing index; don't re-embed or alter it.
2. Remove fenced examples from the extraction input while preserving source text.
   Skip the model for chunks containing only metadata/code.
3. Give the remaining text numbered lines. The model proposes entities, a
   predicate and inclusive evidence start/end line numbers, at most eight edges.
4. Code copies the selected original text; the model does not retype quotes.
5. Validate schema/range/length, literal evidence occurrence, entity-name presence,
   self-edge exclusion and explicit default wording for `default_value` edges.
6. Before committing, lock/recheck the source chunk and atomically store a
   per-chunk extraction and evidence. New evidence is pending, not approved.
7. Review evidence support separately. Reads use accepted evidence only, joined
   to the current content hash and extractor version.

Schema validation and quote occurrence are **not semantic proof**. A model can
select real text but propose the wrong relationship. Review status is a workflow
gate, not proof of universal correctness; reviewer labels are audit metadata,
not an authenticated authorization boundary. No review API is exposed yet.

The cache signature includes prompt, schemas, model/settings and validation/input
projection versions. Repeated writes of an already-current extraction preserve
existing evidence/reviews. Changed versions/content are re-extracted, with new
evidence pending review. Removed chunks cascade-delete extraction/evidence.
Unchanged IDs aren't silently accepted across changed source content.

Orphan entity/relation cleanup and semantic review at larger scale are still
pending. Don't traverse raw relation rows without the accepted/current evidence
join; those rows intentionally retain rejected or evidence-less proposals.

## Pilot results — 2026-11-26

Three chunks from the indexed prompt-caching page:
- Chunk 0: six entities and seven proposed edges; six accepted, one rejected.
- Chunks 1/2: SDK example code; zero relationships, processed without model calls
  in the final extraction design.
- Rejected: `automatic caching -> alternative_to -> prompt caching`. Automatic
  caching is a way to enable prompt caching, not its alternative. The proposal
  remains in the DB but is excluded from accepted-evidence reads.
- Review performed by the coding assistant against source text, not independent
  human calibration. ZDR support evidence retains its arrangement qualification;
  it is not an unconditional data-retention promise.
- The original 3,427 chunk texts/vectors and their corpus fingerprint are unchanged.
- Artifact: `graph_runs/2026-11-26-pilot.json` contains actual reviewed evidence.

Early dry-runs exposed rewritten quotes and example values mistaken for defaults.
No early failed results were persisted. Line-selected quotes, prose projection
and explicit-default checks address those mechanisms. The later semantic error
demonstrates why correct quote copying alone isn't enough.

Validation used temporary assertions, including a real Postgres fixture in a
rollback-only transaction: cache idempotence, pending-review exclusion, approval,
stale-source rejection/exclusion and chunk-deletion cascades. No formal unit-test
files or full-corpus extraction pass were created/run.

## Running a bounded batch

```bash
uv run python -m scripts.index_graph \
  --source /build-with-claude/prompt-caching --limit 3
uv run python -m scripts.index_graph \
  --source /build-with-claude/prompt-caching --limit 3 --write
```

Dry-run can still call the model; it only avoids DB writes. `--write` processes
the next matching pending batch, not necessarily the first three chunks again.
The maximum batch is 100; bulk extraction/review strategy and cost need evaluation
before processing the entire corpus. Existing provider configuration is still
used; independent personal endpoints remain a later portability task.

## Next

### Cross-document expansion and model review — 2026-11-26

The graph now has 33 entities and 30 evidence-backed proposals across eight
processed chunks on three pages: prompt caching, token counting and tool use with
prompt caching. There are **18 accepted, 11 rejected and one uncertain/pending**
evidence records. This is a bounded expansion, not a full-corpus graph index.
Two attempted chunk extractions failed schema/entity-presence validation and
remain uncached; they were not silently marked processed.

`app/graph_review.py` uses a separate review prompt and structured decisions,
checking each numbered proposal against the source. It uses the existing Sonnet
4.6 model, not an independently calibrated or stronger judge. Item coverage,
uniqueness and complete output are checked in code before recording decisions.
Accepted evidence can retain source-specific conditions in `qualification`,
such as the one-hour TTL's cost basis or token-count estimates.

`scripts/review_graph.py --limit 5 --write` reviews pending source chunks. Without
`--write`, it previews decisions but still calls the model. Uncertainty stays
pending and isn't automatically retried by the same reviewer version. Automatic
updates cannot overwrite already reviewed evidence, and a source-content hash
guard prevents applying a decision made against an older context even when the
quote still appears in an updated chunk. Existing manual pilot reviews remain.

The review helper appends history alongside updating current status. Pre-history
decisions are marked `initial_snapshot`; two false model approvals observed in
this run were preserved as `observed_model_review` backfills, not invented
original timestamps. History is not tamper-proof/compliance-grade and cascades
when its source evidence is deleted. Public experiment artifacts retain the
observed results independently of the live index.

The model accepted 14 new proposals, rejected eight and left one uncertain.
Source inspection found **two false approvals**, corrected and retained:
- `cache_control -> uses -> prompt caching` reverses feature/parameter direction.
- `token count -> returns -> estimate` confuses a described property with an API
  operation returning a result.

The reviewer also rejected six cache-invalidation proposals because `limits`
doesn't accurately express `invalidates`. This is an ontology-design gap, not
proof that the source lacks useful relationships. The vocabulary/role checks below
now address part of that gap; broader entity resolution and review calibration remain next work;
do not globally merge similar names or treat model acceptance as truth.

Artifact: `graph_runs/2026-11-26-cross-document.json` includes evidence, review
history, qualifications, coverage and failed targets. Original vector corpus
fingerprint is unchanged. Temporary validation checked uncertainty caching,
manual-review protection, source-context guards, history and deletion cascades.
No formal unit-test framework or new dependency was introduced.

For targeted extraction, repeat `--chunk-index` alongside the existing source
filter. This permits reproducible small batches rather than consuming a large
index just to inspect a few conceptual sections.

## Operational graph/vector/hybrid retrieval — 2026-11-26

`app/graph_retrieval.py` now provides the graph path. Query entities are matched
by exact names and curated aliases in `app/graph_aliases.json`. Aliases resolve
user wording to existing IDs; they do not globally merge entities or erase the
distinction between an API and its associated concept. Identifier case and token
boundaries are preserved, with explicit aliases for common query wording.

Traversal has eight initial seeds, at most two hops and a 64-edge budget. It
reads only accepted evidence tied to unchanged chunks and explicitly readable
extractor versions, and excludes invalid entity roles. Values are not traversal
hubs. Candidate chunks retain the traversed content hash, rechecked when fetching
text; pending/rejected or stale evidence is not a source of graph results.

Graph candidate selection uses these relationships, then orders up to 30 source
chunks by actual query cosine distance and applies the existing BGE reranker.
This is not an embedding-free graph mode. The model receives original source
chunks, not graph triples presented as infallible facts.

Hybrid computes one query embedding, recalls 30 vector candidates, obtains graph
candidates, deduplicates source URL/chunk-index pairs and fuses ranks using
`1 / (60 + rank)`. It keeps at most 30 fused candidates and reranks once. With
no graph matches it still has vector candidates; traces report that fallback.
Graph-only mode returns no hits rather than silently changing to vector mode.

`/query`, `ask()` and the one-shot/streaming CLI accept the optional mode; defaults
remain vector. The API returns the selected mode. The evaluator supports `--mode`
for generation, not for re-scoring frozen outputs, and fingerprints accepted graph
evidence plus the active alias mapping before/after collection. Changed/unverified
graph state prevents a fixed-graph scoring claim.

### Ontology and compatible existing data

New extraction vocabulary includes `invalidates`, `eligible_for`, `is_estimate`
and `configures`, with code-level entity-role checks. Parameter -> uses -> feature
and concept -> returns -> value are blocked; default values require parameter/value
roles, and alternatives require matching kinds. These are conservative structural
checks, not a complete semantic or hierarchy validator.

New proposals use a new extractor signature. The explicitly reviewed earlier
pilot signature remains readable under the current role checks. Its 30 evidence
records and 32 history records were preserved; no corpus/index pass was rerun.
The relation-kind CHECK constraint was extended in a targeted transaction.
Previously rejected edges were not relabeled or magically repaired. Re-indexing
an old chunk still replaces that chunk's evidence under the current store design;
true side-by-side versioned indexing remains a migration consideration before bulk
work. Historical public artifacts preserve the prior observations.

### Validation and next work

Real API requests passed in vector, graph and hybrid modes for default cache TTL;
graph returned three source chunks and hybrid/vector five. The graph CLI passed.
A hybrid capture is saved at `eval_runs/2026-11-26-hybrid-mode-smoke.outputs.json`;
it retains the alias revision used when it was generated. Token-API aliases added
afterward were checked with SQL/mocks without repeating model calls.
Checkpoint: `graph_runs/2026-11-26-retrieval-smoke.json`.

Validation covered mode/default routing, invalid modes, alias/token boundaries,
RRF and deduplication, one hybrid embedding/rerank, hop bounds, stale traversal
sources, and graph/corpus preservation. No formal unit-test files or new dependency
were added. `/health` still loads without DB/model credentials.

The graph is operational but sparse: eight processed chunks on three pages.
Next compare modes on relationship-rich and regression cases, inspect misses and
latency, then decide how to expand/review/index the corpus. No answer-quality or
performance improvement has been demonstrated yet. Independent human calibration,
full corpus coverage, broader entity resolution and multi-turn mode selection are
still pending. Microsoft GraphRAG/Neo4j remain optional comparisons, not dependencies
added just for their names. Earlier pricing/judge failures remain in the backlog.

## Source-linking and bounded finalization — 2026-11-27

The initial graph required every retrievable chunk to have an accepted factual
edge. That excluded useful negative statements, code examples and paragraphs
where entity mention/topic context was sufficient to identify the source. The
first comparison exposed this: a page could be found without its last-tool or
token-count FAQ passage.

`app/graph_mentions.py` adds **entity -> source chunk** links. Code verifies literal
names or document-topic metadata against the indexed chunk. It does not invent
semantic relationships, treat examples as defaults, or approve factual claims.
Document titles become topic entities; value nodes aren't traversal hubs. Links
record origin, content hash and linker version.

The bounded pass covers six existing pages (294 chunks): caching, tool caching,
token counting, streaming, parallel tools and stop reasons. No LLM/embedding calls
or original text/vector changes. Existing 30 semantic proposals/evidence and 32
review-history rows remain; four topic entities were added, for 37 entities and
651 source links. Rejected relationships stay rejected. Earlier extraction failures
aren't fixed by this; their source passages can now be retrieved independently.

Graph seeding/source retrieval uses fresh source links as well as approved edges.
Only reviewed semantic relations are traversed (two hops/64 edges). Source
collection is capped at 1,000 chunks; exact cosine ranking selects at most 30
before BGE. A materialized source CTE filters **before** ranking, avoiding selective
ANN post-filter behavior. Stale links are excluded; chunk deletion cascades to
mentions. A returned paragraph is not an approved fact just because it is linked.

```bash
uv run python -m scripts.index_graph_mentions \
  --source /build-with-claude/token-counting \
  --source /tool-use/tool-use-with-prompt-caching
```

Choose explicit source fragments (up to 12) and a batch limit up to 1,000. Linking
is idempotent, not full semantic extraction or private-document ACL enforcement.
The six-page choice is a focused diagnostic repair; broader coverage needs evals.

### Stop policy

The agent suppresses identical normalized query/K searches within a run and tracks
novelty by URL/index/text hash, not changing result ordinal labels. Two successive
successful search rounds with no new evidence trigger finalization. At most six
search attempts execute; the model-step budget remains six. Backend/argument errors
remain explicit, not factual evidence.

The last model slot can be reserved for `tool_choice: none`, retaining valid prior
tool definitions/results. Partial-evidence finalization uses `app/prompts/finalize.md`
as temporary model input, not a fake user message stored in history. It asks for
missing details to be stated without treating retrieval failure as proof that a
feature doesn't exist. This remains model-based/fallible; completion isn't a
factual-coverage verdict.

With **zero evidence**, code returns fixed abstention without another model call.
A live fallback test otherwise mentioned prior-knowledge TTL numbers despite the
instruction: prompt wording alone isn't a hard boundary. API/trace/eval record
termination reason and search counts/novelty. Streaming/chat filters include the
finalization node. Very small budgets can still yield incomplete output; no extra
hidden model call is added.

### Validation and measurement

Temporary checks cover repeated-query suppression, matching result IDs, evidence
novelty, budgets, zero-source abstention, temporary final instructions, streams/chat,
link idempotence, code-only retrieval, stale links and deletion cascades. PostgreSQL
fixtures were rollback-only; the original corpus fingerprint stayed unchanged.
No formal unit-test files or new dependency were introduced.

Fixed-query graph retrieval found 3/5 required passages after linking versus 1/5
before, matching the earlier vector/hybrid fixed-query result. This isn't an
end-to-end quality verdict: agents need focused follow-ups for remaining passages.
The unchanged four-case comparison is being rerun with linking and stop-policy
changes; an ablation would be needed to isolate their separate effects.
The rerun has now completed: all modes finished 4/4 with 5/5 required passages and
all 48 judge metrics present. Answers terminated naturally; the guard wasn't needed
in that run. See `docs/mode-comparison.md` for results and limitations. The shared
incorrect cache-price claim remains open; this is not a full accuracy or security pass.
