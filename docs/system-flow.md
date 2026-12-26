# System flow — canonical map

**Verified against the working tree and read-only database state on 2026-12-04.**
This is the current-state map, not a claim that the system is production-ready.
The approved evidence-first redesign is described separately in section 12 and is
**implemented experimentally, not serving-approved**.

Evidence snapshots:
- `graph_runs/2026-12-04-system-flow-baseline.json`: nonsecret fresh-process settings,
  actual corpus/bundle/channel counts. No provider calls or database writes.
- `graph_runs/2026-12-04-system-flow-inventory.json`: hashes, definitions and local
  imports for126 Python files,55 retained run reports and actual database indexes.
  Static imports are an inventory, **not** proof a branch executed.
- `graph_runs/2026-12-04-system-flow-source.zip` and its `-manifest.json`:150 verified
  source/configuration-template files captured before the redesign. No credentials,
  environment values, model weights or database export. This preserves source bytes,
  not merely hashes; future steps must create their own snapshots before edits.

## 1. The three things we must not confuse

| Path | What selects it | Data | Answer/quality behavior |
|---|---|---|---|
| Current local API/CLI/chat | Grounded policy; default active experiment channel, or explicit bundle override | Sealed 76,778-row corpus `0e3d8e0f...`, bundle `54643d43...` | One grounded v20 development controller; app-owned request quotes/source rendering; no legacy answering fallback |
| Historical legacy replay | Explicit development-only archived implementation/source recipes | Preserved historical corpora/captures | Archived legacy behavior, not a current query policy |
| Explicit grounded experiment | Compatible pinned bundle or direct controller invocation | Explicit sealed corpus/graph | Same bounded controller; dataset/model/selector pins must be recorded |

Current development policy is **v20** (2026-12-06): inventory9 copies original-word ranges
and freezes lookup/comparison/procedure/configuration/typed-identifier intent. Queries use
one scalar indexed-family key; guide/reference cannot carry SDK-language fields. Selector
emits primary/qualifier IDs or one application-owned same-document procedure bundle.
Its per-request schema derives allowed fields/IDs from frozen kinds: scalar choices cannot
emit comparison components; bundle choices cannot emit scalar excerpts. Non-comparison
inventory uses one scalar subject span, while comparisons use a separate subject list.
Operations require execution; configuration-only requests cannot substitute an invocation.
Model identifiers must name source models, not provider descriptions. Verifier16 receives
bound URL/title/section as well as source text and preserves recommendation versus ownership
and documentation-scope qualifications. It emits target/bool/reason; app derives all-or-none
support IDs. Its wire names selection_answers_requested_field, not the user's yes/no
answer value; legacy accepted fields still parse. Candidate8 also binds declared identifier-list introductions/items and table
footnotes to the referenced row/column and definition, retaining focused field
cells and stable historical snippet IDs; renderer3 preserves code layout and source proofs.
Four normal/six maximum calls, one shared repair and eight source-check components remain.
Generator/query/draft Sonnet4.6; inventory/evidence Opus4.8. All callers share this flow.

User approved one bounded same-document neighbor read inside the existing shared repair
for unresolved procedure/configuration topics. It uses three documents/six anchors (two
per document), radius two and at most24 rows, restricted to the same root heading. Sealed
anchor key/URL/index/hash must join; returned chunks retain exact source hashes and explicit
neighbor provenance. It counts as one of six searches, replacing one semantic repair query;
no extra model stage, second repair, embeddings, reranking or larger evidence cap.

Targeted neighbor repair now fixes the tool-definition retrieval failure and a live mixed
token-field/configuration request preserves and rechecks its previously accepted field.
The mixed model-name/configuration regression now passes after scalar inventory, typed
selector-wire and source-declared list binding corrections. Its documented model option
retains the no-own-model qualification; it is not an exclusive corporate endorsement.
The close-out review accounts for10positive/2safety cases, with12current API/stream replays
and96historical benchmark renders unchanged. Original good captures were retained and only
affected cases retargeted; this is not a fresh full v18 benchmark or production approval.

**Fresh preflight subsequently failed (same unchanged v18):** two of three new questions
were correct; Files/provider response generalized a MicrosoftFoundry-specific PDF-support
footnote after losing its row/ordinal scope. Controller completeness was a false quality
signal. Full benchmark is blocked, not launched. Four real scorer paths on a preserved
code answer completed, but mixed-query precision0.0 reflects judgments demanding both
answer components in every individual chunk; raw scores remain unchanged. No runtime or
scorer tuning occurred on these fresh cases. See `fresh-preflight-run/preflight-review.json`.

**Approved scope/precision repair:** v19 rejects detached table-footnote claims and offers
new scoped `:FN` cells with source proofs; original rendering stays reproducible. Precision
v4 calibrates partial substantive support (12controls passed, no wrong-role/scope accepts),
while explicit legacy v3 remains available. Same frozen row CP0.0→0.84116 under the new
judge policy; this is not retrieval improvement and old scores were not rewritten.
Files/provider regression now safely returns unknown: correct unsupported-feature passages
are absent from retrieval and a repair picks an invalid row ID. Full benchmark is still
blocked despite the scope/scorer fixes.

**Subsequent approved v20 repair:** indexed-document/link scoped retrieval (12docs/24whole
chunks max, one of six searches) recovers provider limitations without topic-specific
rules or network/model calls. Current wire enums exclude invalid scalar IDs; bound page/
section scopes and named-item declarations prevent lost negatives or bare-name selection.
Alternative question clauses are preserved independently. Provider evidence, comparison
and qualified model/configuration controls now reviewed;96historical outputs unchanged.
"Direct API" must be disambiguated as API surface versus endpoint/deployment scope before
grading exclusivity; earlier ambiguous failed controls were not relabeled. No new unseen
pass, full benchmark or production approval is implied. Latest review is in the handoff.

Historical v11 full benchmark completed96generations/360metriccells (270numeric/90N/A),$23.5887incl
readiness/failures,allimmutable-source/hash checks passing. Manual review nevertheless
finds falsely complete procedural/model-name answers and broken code formatting. This
is NOT a serving/publication/Docker approval. Read `grounded-benchmark-final-review.md`.

**Historical pre-cutover state follows:** grounded policy **v10**, with source-only lookup/table selections and per-subject comparison
components, app-owned composition/completeness and counterevidence rechecks. Live v8
diagnostics covered seven of eight requests; pricing failed at the original-question
anchor before retrieval. The new
historical request checker **v10** uses structured inventories/mappings and original-question
token anchors or exact coordination fragments. Expanded30-case calibration completed:
all15positives accepted, zero false accepts, but N04malformed output failed the
all-valid gate. No calibration or E2E job is active.
v9clarified complete envelopes:all30CAL-012responses were valid, but P15singularized a
quoted fragment and failed the strict gate (14/15positives,0false accepts). Working
v10distinguishes expanded canonical labels from verbatim quote fragments, preserving
original inflection. CAL-013had all30valid/all15positives accepted but2false accepts:
merged plans N02/N03caused the model to collapse independently required fields into a
single inventory unit. Both CAL-012/013FAILED; no latest-request/E2Eapproval follows.
No more wording retries planned. User approved DESIGN-002; original-question-only
inventory v2and query-only planner replace plan-then-check in current grounded v9.
App freezes tuple-based units, assigns IDs and composes labels from anchored fragments.
Original-only inventory v2first-attempt calibrations remain FAILED (20/21then22/23).
Separate bounded-stage validation matched23terminal controls using the existing one
structural repair; no first-pass score relabeling. Over8components fails without repair.
Four direct v9E2Eplus two actual API-worker/chat checks completed with full checked
coverage and4model calls each, no repair. Source hashes/spans and sealed data verified.
Current caller JSON/strict tuple and chat context-key fixes are tested; no serving or
full/newest-code benchmark approval follows from the six focused requests.
Subsequent10functional/mode checks matched7complete/1partial/2abstention outcomes.
Known/unknown repair rechecked retained text; a separate synthetic real-model conflict
control validly revoked an old approval. HTTP observer cleanup now survives recording
faults, and versioned selection explicitly names mode/counts/hybrid fallback. Source/
corpus hashes verified; no formal tests, final benchmark or activation.
Earlier29-control application replay and its original failed report are retained.
The failed free-form joint calibration is preserved. Corrected component applicability
calibration passed41frozen controls; eight fresh v8E2E diagnostics completed with
seven fully covered and one false request-anchor rejection.
No serving approval or legacy retirement follows yet. Structured v5
failed plan-contaminated field extraction. Earlier Boolean checkers v3/v4 failed merged-field
controls; the prior v2 scope checker also failed. An earlier live grounded run using
**v5/request-checker v1** accepted an expanded comparison survey. No serving approval.

The read-only baseline found:
- Fresh-process settings: local, legacy, vector/K5, lexical off; public provider URLs.
- No `RAG_BUNDLE_ID` override, no `RAG_INDEX_CHANNEL`, and **no active bundle rows**.
- Original sealed corpus `bc73c2e2-f0c5-4590-a4b6-76a1b68f46af`:3,427 rows, no
  explicit `source_scopes` metadata.
- Experimental corpus `f1047026-5c34-43fb-8907-0ec59c3b908a`:62,279 rows, sealed,
  scopes guide/reference/mixed.
- Experimental bundle `a0ee39c1-159a-4575-80d9-48abd6962d65`, graph
  `ed9e7c7a-c4d2-4e9e-972d-0fd43ca2ff2f`:unapproved; graph entities, relations,
  evidence, mentions and jobs are all empty.

Original read-only graph readiness inventory also found4populated sealed graph bundles
on the old3,427-row corpus (source_scopes absent), with18or41accepted evidence records.
None can exercise current grounded nonempty-graph retrieval unchanged. All41quotes
from the212-entity graph match verbatim at the same URLs in one corrected chunk each;
this permits a bounded alignment proposal, not automatic review transfer or activation.
User approved alignment. New inactive bundle `e5609274-49df-4b45-bae4-f59cef7d5500`
pins corrected corpus and graph `25482f03-8036-4c4b-98e3-52c35f5b2943`:46endpoint
entities,41aligned evidence records (34accepted/7rejected),54literal links/11chunks.
Old212auxiliary nodes and old approval flags were not copied blindly. Failed initial
review draft remains unsealed;5VALID current reviews reused,1manual dependency reject,
35fresh reviews. Source graph/corpora/old partial snapshot unchanged,0active bundles.
Four same questions in3modes completed with real graph/hybrid paths, but manual review
caught an unsupported mandatory-helper clause despite source audit acceptance. No clean
12-case semantic pass, graph-utility claim or serving approval follows.
Artifacts:`eval_runs/2026-12-04-broader-pipeline-validation-trial/graph-*.json`.

These are settings of the inspected process, **not proof of a separately running
server's startup environment**. Diagnostic commands explicitly use the local proxy,
grounded policy and experimental bundle. A normally launched API is a different recipe.

## 2. Entry points and selection

```mermaid
flowchart TD
    HTTP[POST /query or /query/stream] --> Admission[HTTP validation and admission]
    Admission --> Worker[Thread worker with RunControl]
    CLI[scripts.ask] --> Ask[app.agent.ask]
    Worker --> Ask
    Chat[scripts.chat] -->|reference context only| Ask
    Ask --> Grounded[app.grounded_agent.ask_grounded]
    Trial[scripts.root_pipeline_trial] -->|direct call, explicit bundle| Grounded
    Grounded --> Final[app.agent.final_answer]
```

Code anchors:
- HTTP: `app/api.py::_run_query`, `_submit`, `_wait`, `query_stream`.
- CLI: `scripts/ask.py::run`, `run_streaming`; warmup runs before CLI queries.
- Chat: `scripts/chat.py::_stream_turn` delegates to the same agent entrypoint. Chat uses
  recent human/assistant text only for reference disambiguation, not source evidence.
- Dispatch: `app/agent.py::ask`, `stream_tokens`, `stream_answer`.
- Trials **bypass** API admission and `agent.ask` selection, calling `ask_grounded`
  directly with one explicit bundle and a run-wide control/ledger.
- Grounded dispatch/chat deserialize JSON-mode bundle dictionaries with
  `PinnedBundle.model_validate_json`, not Python-mode validation of strict tuple fields.
  Chat now emits content-shaped context; original inventory anchors accept prior text
  or content keys. Caller replay and two real API-worker/chat checks covered these
  integration boundaries without launching an HTTP server or changing serving selection.
  Provider-free HTTP fault checks now cover auth/shape/body/host/rate, deadline/admission
  ownership, redacted failure, disconnect cancellation and bounded SSE producer cleanup.
  Metrics recording is best-effort; its exception cannot skip cache/done/semaphore cleanup
  or replace a successful core result. Ledger/budget enforcement remains independent.

`app/agent.py::pin_bundle` precedence:
1. Explicit CLI/function bundle or `RAG_BUNDLE_ID` → resolve that bundle.
2. Local channel selector → resolve that active channel.
3. Local default → active experiment channel. Service → approved serving channel only.

Service mode forbids arbitrary experiment overrides and experimental lexical settings.
With no approved serving channel,
service readiness cannot be assumed. Sealing/registering a bundle does **not** activate it.

Prompts and models are independent selectors:
- Legacy: `prompt_ops.load_answer_prompt` reads `registry.json`; `RAG_ANSWER_PROMPT`
  is a local override. Prompt text is loaded at import; promotion requires restart.
- Grounded: `PLAN_PROMPT`/`DRAFT_PROMPT` in `grounded_agent.py`, not `answer.md`.
- Legacy generator and grounded query planner/drafter:Sonnet4.6.
- Original-question inventory extraction:Opus4.8, with no candidate plan or sources.
  Historical plan-conditioned checker is not called/imported by current runtime.
- Evidence checker:configured by `verifier_model`; successful evidence calibration
  and diagnostics used Opus4.8, while the fresh-process default is Sonnet4.6.
- Provider URLs default to public APIs; local experiments explicitly select proxy
  mounts `/anthropic` and `/openai/v1`. Never infer routing from a code comment.

### Structured-output transport boundary — DIAG-004

Offline SDK HTTP-body capture established the following with installed
`langchain-anthropic1.4.6`/`anthropic0.109.2`;8mock requests,0provider calls:
- Runtime request checker `with_structured_output(...,method='function_calling')`
  sends the expected `input_schema` and forces the named tool, but omits `strict`.
  Forced tool choice is not constrained schema decoding.
- Passing `strict=True` to this installed wrapper is ignored and produces the same
  request body. Explicit `bind_tools(...,strict=True)` emits the flag; this remains
  diagnostic-only and is not a runtime replacement.
- Native `method='json_schema'` emits `output_config.format.type='json_schema'`
  and its schema at the SDK HTTP boundary. This does not prove proxy forwarding or
  backend enforcement. The retained live native probe remains schema-invalid.
- Local parsers accept synthetic valid input and reject retained malformed aliases;
  no alias-normalizing fallback or relaxed acceptance was introduced.

Evidence: `eval_runs/2026-12-04-sdk-wire-diagnostic/` captures nonsecret request
bodies, fixtures, parsing failures, versions and source snapshot. No headers/credentials.

DIAG-005 confirmed via provider gateway documentation that the Anthropic-compatible
proxy endpoint did not guarantee `output_config`/strict JSON schema enforcement across
all constraints, motivating the minimal-schema protocol probe in DIAG-006.

DIAG-006 completed a four-call minimal-schema protocol comparison, not a calibration
rerun or runtime switch. Official Anthropic docs support the chosen object/enum schema.
Local inspection of saved DIAG-004 requests found native schema stripped unsupported
constraints, while the explicit strict-tool body still has15unsupported constraints;
blindly applying strict to the full schema is not justified. Plan/source snapshot:
`eval_runs/2026-12-04-minimal-schema-probe-preflight/`. Inherited
credential initially unavailable. User explicitly approved normal application `.env`
loading, without displaying/storing credentials; do not repeat that permission question.
Direct credential inspection/extraction remains excluded.

Observed live DIAG-006:native output returned prompt-only JSON rather than the required
schema-only marker; both loose and strict tools matched the minimal schema. DIAG-007
then sent a raw unsupported maxLength constraint:both loose and strict tools returned
HTTP200and violated the complete probe schema, rather than rejecting it. Strict flag
forwarding/validation remains unverified (ignored versus transformed cannot be localized).
Six calls total, all completed, no runtime change or active jobs. Full raw artifacts in
`eval_runs/2026-12-04-minimal-schema-probe-live/` and
`eval_runs/2026-12-04-strict-schema-rejection-live/`.
Stop same-hypothesis protocol retries. Keep forced-tool/local Pydantic fail-closed checks;
next work returns to explicit request-inspection output fidelity, not another protocol
fallback. CAL-011remains failed; the seven successful E2Eanswers need not be regenerated.

## 3. Data preparation and storage

```mermaid
flowchart LR
    Site[Sitemap and Markdown endpoints] --> Cache[data/raw bodies and metadata]
    Cache --> Parse[extractor.parse]
    Parse --> Chunk[chunker.chunk]
    Chunk --> Mutable[indexer.index_one]
    Mutable --> Public[public.chunks]
    Cache --> Projection[Offline frozen projection]
    Projection --> Rebuild[corpus_rebuild.rebuild]
    Rebuild --> Draft[Draft rag_versions corpus]
    Draft --> Seal[Validate complete row manifest and seal]
    Seal --> Graph[Draft or sealed graph container]
    Graph --> Bundle[Registered bundle]
    Bundle --> Active[Separate explicit channel activation]
```

### Loader → sections → chunks

- `loader.py`: sitemap discovery, URL prefix filters, robots check, Markdown URL
  rewrite, conditional HTTP cache, bounded HTTP retry/backoff. Cache bodies and
  metadata are keyed by SHA1 of canonical URL. **Cached is not indexed.**
- `extractor.py`: strips frontmatter/selected MDX wrappers without editing code
  literals; tracks headings/fences and nested typed fields; preserves preambles and
  heading-free body sections. Output is `ParsedDocument` with `Section` objects.
- `markdown_blocks.py` and `chunker.py`: preserve fences and repeated table headers,
  split at valid Unicode boundaries, retain short nonempty sections, prefix page and
  heading context. Hard600-token chunk cap uses `cl100k_base` as a proxy tokenizer,
  not Anthropic's tokenizer. Text SHA1 is the content identity.
- Some comments/docstrings still mention obsolete Voyage choices or “dropping tiny
  stubs”; current implementation and validation receipts take precedence.

### Mutable ingestion versus isolated rebuild

- `scripts/index_docs.py` → `indexer.index_documents/index_one`: diff content hashes
  per URL, embed changes in96-input batches, delete obsolete public rows and upsert
  into `public.chunks`; per-page commits. **This is a mutating maintenance command.**
  Default prefix/exclusion strings reflect older `/docs/en/` paths; current sitemap
  matching must be checked before reuse. Do not run it during an immutable experiment.
- `scripts/prepare_root_index.py`: offline corrected guide projection plus cached
  canonical references. SDK mirrors are excluded from the claimed index coverage.
  Source-key identity is SHA256(URL + chunk index); projection/hash inputs are frozen.
- `corpus_rebuild.py`: imports additively into a new draft corpus. Reuses embeddings
  only from compatible sealed data or checkpoint-verified draft rows; validates
  text hashes/dimensions/vectors.192 unique embedding texts per metered batch.
  Resume skips existing rows and deduplicates missing text. Full row agreement and
  embedding-sensitive manifest precede sealing.
- `index_versions.py`: snapshots/manifest verification. `rag_versions` triggers
  prohibit record writes against sealed parents and broad truncation.

Stored/query embeddings are `text-embedding-3-small`,1,536 dimensions, float transport.
This is distinct from the local cross-encoder and all language-model roles.

### Graph administration is not serving

- `graph.py`: prose-only extraction proposals; source line spans/quotes, entity
  identities and role constraints validated by code. Original code blocks are not
  graph prose. This path can make paid calls even in an extraction “dry run”.
- Legacy `graph_store.py`, `graph_review.py`, `graph_mentions.py`: public graph data,
  source-backed reviews and source links. Only accepted/relevant evidence is readable.
- Versioned `graph_drafts.py`/`graph_jobs.py`: sealed corpus pin, captured recipes,
  immutable job inputs, lease tokens, bounded attempts, SKIP LOCKED claiming and
  transactional output application. Stale/expired worker writes fail. Explicit retry
  is separate from a successful source record or an API query retry.
- `serving_bundles.py`: inspect/revision receipt → seal graph → register compatible
  specification → explicit compare-and-swap channel activation/rollback.
  Sealing sets quality approval false; serving activation requires approval true.
  The mapped tools do not currently provide a general approval-writing transition.
  **Do not bypass sealed metadata guards to invent one.**
- The earlier experimental empty graph is only a bundle-contract container. It cannot
  establish graph retrieval gains; graph-only mode on it has no graph candidates.

## 4. Retrieval pipeline and every loss point

Common payload is immutable `RetrievedChunk`: URL/title/path/text/index, scores,
corpus/graph/bundle/key/hash, retrieval path hints and eventually a citation ID.

### Legacy public reader

`retrieval.search` → query embedding → cosine search over public chunks → top30
candidates → local cross-encoder → return requested K. Public table actually has an
HNSW cosine index. Approximate retrieval and database query plans are not the same
as the exact scoped versioned reader.

### Versioned reader

```mermaid
flowchart LR
    Q[Query plus SourceScope and PinnedBundle] --> Emb[Query embedding]
    Emb --> Vec[Scoped corpus cosine top30]
    Q --> Lex[Optional lexical pool top30]
    Vec --> Fuse[Rank fusion limit30]
    Lex --> Fuse
    Q --> Graph[Optional bounded graph candidates]
    Fuse --> Rerank[Cross-encoder]
    Graph --> Rerank
    Rerank --> Pack[Whole-chunk packing and stable source IDs]
    Pack --> Payload[Actual model payload]
```

- `versioned_retrieval._chunks`: corpus predicate, scope/exclusions, optional graph
  key set, cosine ordering and limit. Actual versioned table has B-tree identity
  indexes and **no HNSW vector index** in the inspected database. Do not describe
  both readers as the same indexed top30 operation or attribute all timing to models.
- `source_scope.py`: guide = outside `/en/api/`; reference = canonical `/en/api/`
  excluding SDK mirrors; SDK = explicit indexed language; mixed = non-SDK union.
  Filtering happens before final candidate limits. Pricing is in guides/about docs,
  not necessarily API references. Correct evidence outside the chosen scope is lost.
- `lexical_retrieval.py`: cached corpus-wide postings, global length/IDF statistics,
  BM25-like scoring, aliases and scope/exclusion filter before its top30 slice.
  Statistics are **not recomputed per scope**. No embedding call in lexical scoring.
- Vector+lexical fusion uses RRF60, trimmed to30 **before** reranking; it is not a
 60-candidate reranker pool. Graph/vector fusion is separately bounded to30.
- Graph retrieval selects reviewed/linked source chunks via8 seeds,2 hops,64 edges,
  up to1,000 linked keys; returns up to30 scored chunks. Graph triples navigate to
  passages; they are not independent factual authority in the answer prompt.
- `retrieval.rerank_chunks`: serialized local `BAAI/bge-reranker-v2-m3` scoring;
  request-local score cache; sorts by score and slices K. Its8,192-token model limit
  is distinct from600-token chunks and the64,000-character generation cap.
- Unscoped versioned lexical legacy retrieval can call `supplemental_chunks`.
  Grounded queries always carry a `SourceScope`; their path therefore **does not**
  inject the old REST supplement. Do not assume supplements were deleted.

### Packing versus model input

`evidence_budget.pack_chunks` assigns S1/S2… using stable source identity, deduplicates
whole chunks, checks formatted payload size, skips oversized chunks and continues
backfilling until K/allowance. It never silently slices a source mid-chunk.

- Legacy tool path: fetch/rerank up to30, pack at tool K(default5/max10), current
  conversation allowance and28,000-character tool cap; tool body includes formatted
  metadata and applicable hash-bound evidence notes.
- Grounded `Evidence.retrieve`: each query returns up to30; interleaves fresh/old
  result groups by rank, retains approved source IDs first, packs up to30 under
  `(max_context_chars - 8192)/2` (27,904 chars at current default).
- Packing calculates a formatted string **including evidence notes**, but grounded
  drafting sends JSON containing only source ID and chunk text. The packed string
  and notes are discarded there. Evaluation contexts add URL/title formatting again.
  These are different representations; “retrieved contexts” is not the actual wire.

Failure localization order:
1. Raw page missing/stale?2. Fact dropped/malformed by parsing/chunking?
3. Correct corpus/scope?4. Candidate present?5. Survived fusion?
6. Survived reranking?7. Packed?8. Included in actual model request?
9. Correct answer generated?10. Checked against the right request and sources?
11. Rendered without mutation? Never jump from a final bad answer straight to a prompt patch.

## 5. Legacy answering flow

`agent.build_graph`:START → llm → tools → llm or finalize → quality → END.

- Sonnet chooses tool arguments and may search repeatedly. Query/evidence signatures
  prevent repeated work; six searches, stalled-round and model-step bounds apply.
- `project_messages` removes rejected drafts, suppresses assistant prose accompanying
  tool calls, drops whole older turns to meet the character cap. Current oversized
  context raises; `paired_history` drops dangling tool pairs.
- Finalization uses existing tool evidence; no evidence yields explicit refusal.
- `quality_node` invokes legacy regex/table attribution rules, forced excerpt profiles,
  hyperlink normalization, one correction and possible abstention. These checks are
  **not the calibrated new semantic/request checkers**.
- Domain modules still present: `answer_quality.py`, `claim_scope.py`, `model_scope.py`,
  `evidence_responses.py/.json`, `evidence_notes.py/source_conflicts.json`,
  `supplemental_sources.py/.json`. Their retention is temporary, not final design.

## 6. Current experimental grounded flow — v9

```mermaid
flowchart TD
    Q[Original question and disambiguation context] --> Inventory[Opus original-only quoted request units]
    Inventory --> Freeze[App validates anchors and freezes units/F IDs]
    Freeze -->|repairable invalid; repair unused| Correct[One inventory correction]
    Correct --> Freeze
    Freeze -->|invalid again| Unknown[Explicit unverified request]
    Freeze -->|component bound exceeded; no repair| Unknown
    Freeze -->|valid| Plan[Sonnet queries referencing frozen IDs only]
    Plan --> Bind[App requires all frozen IDs/no mutations]
    Bind -->|invalid; repair unused| QueryRepair[One query correction; same frozen inventory]
    QueryRepair --> Bind
    Bind -->|invalid again| Unknown
    Bind -->|valid| Retrieve[Scoped evidence retrieval]
    Retrieve --> Draft[Comparison source-excerpt selections per subject; lookup prose]
    Draft --> Full[Combine unchanged prior texts with new slots]
    Full --> Evidence[Opus evidence check against all current passages]
    Evidence -->|complete| Render[Application render]
    Evidence -->|missing; repair unused| Repair[Derived fact queries or draft correction]
    Repair --> Draft
    Evidence -->|no repair left| Partial[Approved facts plus explicit unknowns]
    Partial --> Render
```

Contracts/owners:

| Boundary | Input/output | What code actually establishes |
|---|---|---|
| `request_inventory.extract_request` | Original question/disambiguation only → quoted lookup/comparison units | No candidate plan/source/answer to influence extraction. Model extraction correctness still needs calibration |
| `freeze_request` / `FrozenRequest` | Anchored original units → immutable tuples, app F IDs/labels/manifest | No model IDs/expanded labels; subject and field anchors, unit structure/uniqueness,8source-check components |
| `QueryPlan` / `bind_queries` | Frozen manifest → query-only plan → RetrievalPlan | All frozen IDs covered, no unknown/duplicate IDs or changed groups/topics. Queries cannot modify requirements |
| `versioned_retrieval.search` selection trace | Mode/vector/graph/fused counts → selected candidates | Graph-only never substitutes vectors; hybrid empty-graph vector-only selection is explicitly recorded, not graph utility |
| `bind_evidence` | Plan + answer/null slots or per-subject excerpt selections + chunks | Required subject inventory, exact excerpt IDs/spans, hashes/known citations, response budget; not semantic relevance |
| `semantic_verifier.audit_claims` | User question + fact questions + proposed texts + all current passages → per-ID support verdicts | Calibrated model judgement of full meaning/conditions and cited support; no plan grading |
| `verify_selection` | Draft selections + per-component audit + original chunks | Component acceptance cannot stand in for another subject; complete only if all required components approved; partials remain explicit |
| `render_selection` | Frozen components/lookup claims + matching sources | Copy source statements, label subjects and app-owned links; verify selected original spans; explicit missing subjects |

One repair allowance is shared by request, evidence and structural draft errors.
Model calls remain bounded at six; embeddings/searches are separate operations.

Typical schedules:
- Initial valid request and answer:inventory→queries→draft→evidence =4 model calls.
- Initial invalid inventory or query:one correction plus queries/draft/evidence =5; no later
  evidence repair remains.
- Initial valid request with evidence repair:inventory→queries→draft→evidence→redraft→
  evidence =6; repair queries are derived in application code, no query-planning LLM.
- Source checker makes no call when all proposed slots are null. Counterevidence
  recheck can still make a call for retained prior non-null texts.

v7 retains the v6 recheck of every prior approval against new passages without allowing
the generator to rewrite prior texts. Valid contradictions revoke approval; invalid
rechecks fail closed. Invalid repair drafts can leave new facts null while rechecking
old facts. **Only development fixtures verify this v6 edge so far.**

`final_answer` recomputes rendered text and rejects changes. Claimed v5/v6 answers
also require `request_plan_validated=True`. An abstention has no approved claims.

Current validation position:41source-role controls passed the historical v4contract.
Working source-verifier v6is UNAPPROVED:45-case v5andv6gates both FAILED. v6accepted
an obviously reversed tool-result order and again accepted SDK-helper guidance as
exclusive necessity. No same-policy prompt retries planned. Historical plan-conditioned checker failed malformed-output,
quote and merged-field controls; those reports remain unchanged. User-approved original
inventory/query-only ownership removes candidate-plan input during extraction. Its21
and23first-pass gates remain FAILED; distinct bounded-stage validation matched23terminal
controls with one structural correction. Nine free development groups cover repair/ID/
renderer/counterevidence/bound failures. Six focused live v9requests had full coverage
with4calls/no repair, including fixed pricing and actual dispatch/chat integration.
Raw artifacts:`inventory-bounded-stage-validation/`, `frozen-request-focused-e2e-trial/`,
`frozen-request-public-caller-trial/` under eval_runs/2026-12-04-*. No model infallibility,
full benchmark, legacy retirement or serving approval inferred. User deferred formal
unit tests and explicitly rejected treating them as the next milestone/finalization gate;
continue broader real pipeline validation. No job is active.

Source excerpts are deterministic original-text spans with stable IDs. Draft input
shows excerpt-labelled source content; semantic checks receive the original passages
and exact selected statements. One check per selected component determines subject/
scope relevance; the app, not the model, computes complete comparison coverage.
Empty components are unknown, missing/duplicate subject selections invalid, wrong
source IDs cannot justify an excerpt from another source. Partial approved components
are retained for repair but rechecked. Required units are limited to eight total
source-check components; requests exceeding that bound fail rather than silently drop
fields. This differs from eight joint units regardless of their subject count.
The earlier implicit-dimension problem is addressed structurally:open comparisons
remain joint requests until source-informed drafting, with a600-character body limit
that rejects rather than truncates. Explicit dimensions retain1,600-character limits.

## 7. Status is not quality

| Signal | Meaning | Does not establish |
|---|---|---|
| `completion_status=completed` | Controller finished its normal output path | Complete/accurate answer; it can be an abstention |
| `answer_outcome=answered` | Some approved response content exists | All requested facts covered |
| `request_plan_validated` | Original inventory passed app anchoring/freezing and query plan covers frozen IDs | Independent semantic proof of extraction completeness or infallible intent/minimality |
| `coverage_complete` | Accepted request flag plus no unresolved proposed slots | Unique/correct user-request decomposition or truth beyond verifier quality |
| Checker calibration passed | Frozen controls met thresholds | General capability or current changed-code E2E approval |
| Bundle sealed | Snapshot/manifests/write invariants hold | Answer quality or active serving |
| Run `frozen_state_preserved` | Recorded code/input/snapshot pins stayed fixed during that run | Current code is the same after later edits |
| HTTP `/ready` | Keys/config/DB and selected bundle checked | Model connectivity, gate calibration, source-scope compatibility, response quality |

HTTP `QueryResponse` currently does **not** expose grounded coverage/request-checker
flags or approved slot inventory. Internal root captures do. `/metrics` counts
worker success, not semantic correctness. A completed abstention is not a failed worker.

## 8. Runtime, cancellation and client ownership

- `runtime.run_scope` uses a context-local `RunControl`; nested calls inherit it.
  API:one per admitted request. Root diagnostics:one shared control across all cases.
  Do not assume CLI run-wide budgets equal production per-request admission.
- Defaults:45s provider timeout,180s request deadline,$2 request reserve ceiling,
  20 requests/minute,one concurrent query,$5 process minute budget,64k characters.
  These are technical safeguards, not recurring user approval prompts.
- API worker permits remain held until synchronous work **actually exits**, even
  after HTTP timeout/disconnect. Cancellation is cooperative; SDK/local reranker
  calls are not forcibly killed. No guarantee of an exact wall-clock hard kill.
- Provider calls reserve conservatively before dispatch and settle from usage;
  unknown failure usage retains reservation. Correct Opus rates are passed by both
  new checkers. Ragas callbacks use their Sonnet accounting path. Public-rate cost
  is not verified provider billing.
- Model/embedding SDK retries disabled. HTTP loader retries and fenced graph-job
  retries are separate, bounded mechanisms. Do not call every “retry” the same loop.
- Embeddings cached within a `RunControl`; reranker scores cached per control and
  scoring is serialized. Lexical indexes/model objects/SDKs can be process-cached;
  there is no cross-user answer cache.
- `db.py`:optional connection pool; connect/acquisition/30s statement limits,
  rollback on context exceptions and lock/session reset on pool return.
- Budget/deadline checks occur between stages. Metadata reads/pinning in CLI and
  `Evidence` construction are not all included in grounded stage timers. API outer
  admission covers more wall time than a controller's reported `elapsed_s`.

User policy:choose reasonable bounded task limits; small work within agreed scope
does not require repeated approval; ask before expected spending around$10or more.
It does not authorize deployment, promotion, commits or blind repeated stalled runs.

## 9. Observability and gaps — do not paper over these

Existing observations:
- `runtime.observe_pipeline`: bounded event list(max256), candidate preview cap128,
  digest-only model input/system text, candidate/fusion/rerank/packing snapshots.
- `grounding_trace`: local request-plan outputs/decisions, draft raw outputs, audits,
  source-binding errors and derived repair queries.
- Root captures:accepted request plan, checker flag, approved selection, source
  chunks, model usage/stages, repair use and exact final response.
- Optional Langfuse manual spans are sanitized when content tracing is off. Full
  LangChain content callbacks require explicit trace-content opt-in. Hashes/local
  captures are not a PII-scrubbing guarantee.

Known gaps, mapped before adding instrumentation:
1. Generic `model_input.evidence` only inspects ToolMessage artifacts. Grounded
   sources are JSON in HumanMessages, so that field can be empty despite evidence
   being sent. A digest proves input identity, not which S IDs appeared in it.
2. Grounded results omit `pipeline_trace_truncated`; legacy results expose dropped
   event counts. Absence of a grounded truncation flag is not proof of a full trace.
3. `structured_call` records raw output/invalid status but not the exact parser
   exception. Some reasons require replaying the saved tool args against schemas.
4. Root runner journals complete cases, not every intermediate stage durably.
   A mid-case failure can leave state only in memory; generic failure handling
   records kind, not necessarily the full stopped state. The general E2E collector
   handles stopped-state capture differently. No automatic replay should erase this.
5. Captured eval contexts include formatting not supplied verbatim to grounded
   models. Correct citations/hash matching alone do not verify actual-wire entailment.
6. Code hashes detect edits but do not archive all historical source bytes. Before
   the next implementation change, capture the full source snapshot needed to replay
   that recipe; do not pretend a hash is a source backup.
7. Existing README diagrams and module comments describe different historical
   stages. This map plus dated receipts supersede them; update docs, not assumptions.

## 10. Evaluation is a separate set of workflows

| Workflow | Invokes serving path? | Establishes |
|---|---|---|
| `app.eval` retrieval-only | No answer generator | Expected-page hit-rate@K/MRR, not exhaustive fact recall |
| `scripts.eval_e2e.collect_agent_outputs` | `agent.ask`, selected policy/bundle | Frozen answer/context/reference rows and failures |
| `metric_scoring.score_cell` | No retrieval/generation if using saved rows | One Ragas metric with compatible frozen inputs |
| `quality_judge.judge_row` | Diagnostic only | Claim inventory/numbered source spans and reference fact coverage |
| `calibrate_request_plans` | Checker only, no passages | Positive/negative request-plan control acceptance |
| `root_pipeline_trial` | Direct grounded controller, not API | Explicit scoped index/calibration/canary development trial |
| Versioned benchmark/recovery scripts | Recipe-dependent | Frozen cohorts, compatible reuse, metric coverage and retained failures |

Ragas metrics:faithfulness, answer relevance, context precision, context recall.
They do not replace manual source review, intent calibration or exact required-field
checks. Reference answers and retrieved-context formatting affect what they measure.
Missing/invalid scores are missing, not zeros or recovered passes.

`metric_scoring.py` owns one async loop/client session and serialized judge dispatch;
embedding calls for relevance and metric-specific timeouts can differ. It still
uses private transport/cache interfaces. “max_workers=1” is not alone proof every
underlying provider request is sequential; inspect actual adapter/gate behavior.

Current evaluator model names are not uniform:
- Runtime evidence/request diagnostics use Opus4.8.
- Scored Ragas cells use Sonnet4.6.
- The optional general E2E `opus` judge maps to Opus4.7 and its factory supplies
  temperature; that differs from the newer no-sampling Opus adapters and should
  be checked before future use. Do not silently change old scoring definitions.
- `_eval_e2e_generated.py` is actually imported into `E2E_CASES`; it is not orphan
  code to delete based on its name.

Historical full benchmark scripts contain version-specific prompt/guard/budget and
reuse recipes. They are not automatically the final v6/evidence-first benchmark.
Root preflight requires a matching **passed real** request calibration; current
request-checker v2 has none, so a paid current root verification is correctly blocked.

## 11. Why we went in circles — verified mechanisms

| Loop | What happened | Boundary we confused |
|---|---|---|
| Topic guards → new wording failures | Narrow phrases caught known errors, missed paraphrases | Word match vs semantic truth |
| Parser repair → ranking claim | Valid rechunking restored facts but broad lexical witness rank worsened | Stored fact vs retrievable candidate |
| Pricing query rewrites | Both initial/repair queries excluded the guide namespace | Query wording vs allowed corpus scope |
| Typed plan → coverage pass | A4.5 subject or compound attribute compiled successfully | Structural schema vs correct user request |
| Property groups → same survey | Separate IDs were generated for semantically broad properties | Data shape vs atomic meaning/minimum scope |
| Checker24-case pass → live false accept | A repaired expanded survey was absent from the original negative controls | Calibration sample vs general correctness |
| Stricter scope checker → false reject |27-case gate rejected the original minimal positive | No-passage minimum judgement vs grounded defining contrast |
| Preserved fact → stale approval risk | v5 subset audit never rechecked known claims against new passages | Immutable text vs irreversible truth |
| JSON writer failure → “paused run” | Immutable writer used for repeated checkpoint updates | Recorder failure vs provider failure |
| Diagnostic passed → API readiness assumption | Direct grounded calls bypass normal selectors/admission | Experimental recipe vs serving behavior |

The response is not another general-purpose framework. It is explicit stage ownership,
one reproducible recipe per run, and tests aimed at the boundary that failed.

## 12. Approved direction — implemented experimentally, validation in progress

User approved:retain strict early checks for **explicit** subjects/identifiers/fields;
choose a brief core comparison **after retrieving evidence**; allow detailed surveys
when requested. The working v9 implements these request units and source-informed
drafting; it is not calibrated/end-to-end approved yet. No source-free judge must
certify the unique defining dimension of a vague comparison. No topic/model regex patch.

Implemented boundary changes, awaiting calibration/E2E verification:
1. Input constraints/query planning:faithful explicit request, not invented comparison
   dimensions. Early checker does not assess domain-dependent minimum coverage.
2. Scoped retrieval:retain corrected sealed corpus, provenance, lexical/vector and
   budget controls; queries are hypotheses, not factual authority.
3. Evidence-informed comparison/fact selection:derive the core contrast from actual
   passages while preserving the explicit requested fields. Record the chosen scope
   and sources; do not silently convert a broad model survey into extra user requirements.
4. Draft/evidence check/app rendering:one checked answer or explicit unknown per
   required unit; full counterevidence rechecks after repair; no invented source IDs.
5. Single repair budget and bounded calls remain design constraints. Verify a concrete
   schedule before changing signatures or introducing another LLM stage.

Proposed output units for the approved redesign:

| User request | Required unit | What must not happen before retrieval |
|---|---|---|
| Explicit lookup | One subject/explicit field, e.g. method and path remain separate | Invent another field or alter identifier/condition |
| Open comparison | One joint core-contrast unit containing all requested subjects | Invent definition/use/configuration/availability dimensions |
| Explicit multi-dimension comparison | One relational comparison unit per requested dimension, containing all compared subjects | Drop requested dimensions merely to be brief |
| Mixed request | Preserve each of the above units independently | Create a global subject/property Cartesian product |

For an open comparison the input contract identifies the subjects and relation,
**not** a domain property such as reasoning effort. The drafter selects the actual
core contrast after seeing passages. A checked answer must address the joint relation
and all named subjects; one subject's definition alone cannot fulfill it. A truthful
unknown remains unknown when evidence does not support the required relation.

Implemented experimental schedule:original-only inventory → app freeze → query-only plan →
retrieval(non-model) → evidence-informed draft → evidence check → app render. Four
normal model calls; one shared repair can consume two more. No separate source-free
minimum-dimension judge or new post-retrieval planning call. Format/briefness limits
must reject or redraft, not truncate already-approved source claims. The implemented
source-backed component contract and frozen controls are described in section6.

These are design decisions, not one-off exceptions. Log their changed callers and
calibration contracts; local/calibration evidence does not establish serving readiness.

Next validation sequence:source snapshot → free branch/ownership checks → separately
frozen calibration controls → bounded same-recipe E2E → source/fact/manual review →
legacy retirement → agreed final newest-code benchmark → possible Docker discussion.
No step substitutes for the next; no deployment or promotion is implicit.

## 13. Working protocol from now on

**Current Dec5 refinement:**indentation-preserving corpus0e3d8e0f... is now sealed with
76,778rows. Verifier v10model verdicts contain only target/bool/reason; app owns support
IDs. Candidate policy3uses field cells for table lookups,not whole records.38terminal
controls pass,including2explicit mechanical binding boundaries; previous v9/table-row
failures remain failed. Latest safety bundle54643d43.../graph eafb041b... is inactive,
27accepted/9rejected/1pending after explicit manual advisor-exception rejection in a new
fork. Two affected fresh requests passed; seven local HTTP/runtime groups pass. Management
manifest streaming and meter relocation preserve exact hashes/accounting behavior.

Default API/CLI remains legacy. Next genuine gate is LOCAL-only default cutover/legacy
archive authorization and final full-benchmark budget (~$25–35,$40cap),not another routine
micro-check approval. No activation/benchmark/cloud deployment/commit/push performed.

**Latest Dec5 state:**new dated corpus `d3eba7c2-7194-4641-b6d7-40d8fbc46892` sealed
with76,415deduplicated chunks/all444canonical pages from447fresh receipts. Metadata
persists actual fetched_at/raw hashes/redirect validators, not import-time freshness.
Eight literal NUL-bearing API snippets use an approved reversible visible `\\u0000`
representation with original/encoded chunk offsets/hashes; raw files stay unchanged.
Failed14,615-row donor and provider pauses preserved, only missing embeddings resumed.

Source auditor v8passed SAME30fresh selection controls (16positive/15negative targets,
zero false accepts/invalids,30correct coverage). First v7failed on a303-character reason
and remains failed. v8adds explicit20word/160charreason guidance only; schema/semantic
contract and4normal/6maximum calls unchanged. No native strict-enforcement guarantee.

Fresh graph model review was manually checked: one generated qualification omitted
the token-counting advisor exception. Preserve its sealed model graph; new safety fork
`eff6e3ef-2cc8-48e4-b114-c9590a32cc00` explicitly rejects that edge (27accepted/7rejected/
3pending). Bundle `52799081-8bbd-4636-a57a-ce7d88b71e69` is inactive/unapproved. Four
historical endpoint spelling/format mismatches are explicitly unmapped, not disproven
facts. All old sealed/public/active state verified unchanged. Twelve focused three-mode
requests completed:10full answers/2correct graph-only partials or abstentions; manual
source/intent/mode/render review done. Renderer revision2 deduplicates identical lookup
excerpts while keeping separate fact IDs; old saved states retain revision1behavior.
Free12-selection replay/eight ownership groups pass, not new generation. Still tighten
extra whole-list/page-preface selections before retirement. No full benchmark/activation/
default switch/legacy retirement/Docker yet.

**Historical Dec5source freshness finding:**447old indexed pages have raw fetched_atJune19.
Dec3source_created_at/source_updated_at are import timestamps.311APIcache bodies still
match the frozen projection. Four current .md samples differ, including actual C#MCP
helper availability; source copying cannot make an old document current. Preserve old
cache/corpora, and obtain a separate dated download/offline-delta scope before refreshed
corpus/graph construction or current-world release validation.
User approved dated download/offline preparation; complete447fetches now stored in
separate new caches (285reused from first partial attempt,162recovery fetches).
444canonical pages,no parser errors. Raw projection156,415rows includes80,000exact
same-page/context/text duplicates. Offline dedup candidate76,415rows preserves all
URLs/unique texts;75,394new embedding inputs/8.804Mtokens,~$0.176086estimate. No DBimport,
embedding call,activation or old-data overwrite. Fresh graph quotes4/34verbatim matches
need separate current-context review. New corpus import/dedup policy approval is next.

**DESIGN-003approved/implemented experimentally:**v10SelectionDraft forbids generated
lookup text/source_ids/labels. App copies selected spans or renders original table row/
column/value context with bound proofs. Source auditor v8checks selections only; old
prose auditor contracts retired. Eight free ownership/table/repair groups passed and
compact table prompt views fit saved contexts. Fresh selection calibration now passes;
focused current-source E2E/manual review is ongoing, with no release approval.

**Historical DESIGN-003proposal (now approved):**extend source-selected
answer ownership to lookups as well as comparisons. Model selects exact source spans
or table candidates; app renders original statements/row-column-value context and
citations, not arbitrary generated paragraphs that a fallible checker can approve.
Tradeoff:more extractive/less conversational; relevance/completeness still need
validation. Same4normal/6maximum calls/shared repair, but lookup draft/binding/verifier/
render interfaces changed with approval. No new graph/corpus changes implied; source
freshness/refresh is a separate scope decision, and v10has only free checks so far.

**Approved/implemented experimentally — DESIGN-002:**replace historical Sonnet
request-plan → Opus plan-check with original-question-only Opus inventory → application
freeze of units/IDs → Sonnet query-only plan. Queries cannot mutate the frozen request.
Keep retrieval/draft/evidence/render downstream and4normal/6maximum model calls with
one shared repair. This removes candidate-plan influence at extraction, not a proof
that Opus always extracts the right units; calibrate original-only extraction separately.
User approved the controller/schema/tracing/calibration change.23-terminal bounded
inventory validation and six focused live v9checks completed; first-pass failures remain
failed. No overall serving approval. Do not relabel old failures or rerun7successful
v8E2Eanswers wholesale. Formal tests are deferred, not a progression gate. The user
reaffirmed quality/validation → legacy consolidation → final benchmark → Docker →
small React → Azure → safe personal publication, with scope/budget decisions when needed.

For every consequential step record:
- Goal, hypothesis, stage and failing boundary; observed fact vs assumption.
- Exact engine, corpus/bundle, source scopes, models/prompts, selectors/endpoints,
  recipe/code/input hashes and execution bounds—no credential values.
- Expected result/control cases **before** calls; what would falsify the approach.
- Changed files/callers/contracts, preservation snapshot and raw artifact paths.
- Actual result, invalid/missing records, retained failed work and next decision.

Keep one current map and one append-only log. Older reports stay immutable as evidence;
they are not competing current plans. Pause before a new patch when the failing stage
cannot be localized, the recipe differs, or the contract is unclear. Repeated paid
runs without a new falsifiable hypothesis are not progress.
