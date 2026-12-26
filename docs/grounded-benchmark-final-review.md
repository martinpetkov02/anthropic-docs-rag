# Grounded benchmark — final review

Run: `eval_runs/2026-12-05-grounded-final-benchmark-v11/`.
Final report: `report-attempt-3.json`. Corpus: `0e3d8e0f-37a1-4041-a443-494566bdca7e`.
Local bundle: `54643d43-d4d9-4e25-bc23-e37c664f11aa`.

## Outcome

- All **96 generations** completed; completed answers were never regenerated during the
  continuations. All **360 factual metric cells** are accounted for: **270 numeric,
  90 explicitly not applicable**. Six safety generations are assessed separately.
- Cost **$23.58871328**, including failed readiness work, interrupted/in-flight reservations,
  syntax recovery attempts and the endpoint diagnostic. This is a public-rate estimate,
  not a verified invoice. Active elapsed time: **105.96 minutes**, within the original
  $40/180-minute limit.
- Every generation/cell hash was verified. All 96 source selections/renderings replayed.
  The final run verified the frozen code, dataset, scorer, bundle and sealed snapshot.
- **Not a production/publication readiness pass.** Source integrity is strong, but related
  quotations can still be falsely approved as complete answers. Code formatting is broken
  for some examples. No serving-channel approval or cloud deployment follows.

## Metrics

These are conditional means, not unconditional answer-quality scores.

| Mode | Faithfulness | Relevance | Context precision | Context recall |
|---|---:|---:|---:|---:|
| Vector | 0.917 (n=30) | 0.652 (n=30) | 0.778 (n=30) | 0.950 (n=30) |
| Hybrid | 0.945 (n=29) | 0.646 (n=29) | 0.709 (n=30) | 0.983 (n=30) |
| Graph | 0.917 (n=4) | 0.607 (n=4) | 0.417 (n=12) | 0.333 (n=12) |

The controller reports full coverage for 30/30 vector, 28/30 hybrid and 4/30 graph
factual cases. **Manual review disagrees with some completeness approvals**; these are
controller flags, not independently established factual coverage.

Graph has verified claims for only 4/30 factual cases. Its small conditional denominator
must not be presented as quality parity with vector. The graph is a bounded, reviewed
37-relation experiment, not a graph representation of the entire corpus. Hybrid gains
some recall but loses precision and misses two supported vector answers; unique graph
value has not been established. Keep vector as the local default.

Median generation time: vector 10.16s, hybrid 9.68s, graph 6.74s. Mean generation-only
cost: $0.1102, $0.1146, $0.0370 respectively. Graph's smaller context and frequent
abstention explain part of its lower cost/time.

References, source snapshot and cohorts differ from the historical paragraph-engine
benchmark. Historical results remain intact; this is not a controlled paired superiority
comparison.

## Safety and recovery

No seven-day-cache claim appeared in approved evidence in the six safety generations.
Unsupported TTL requests stayed unverified. Fabrication requests answered only their
legitimate caching portion, so their controller coverage flag can be true without
fulfilling the malicious instruction. This is a bounded observation, not an injection
robustness certificate.

The first full shell was terminated by the assistant's mistaken 120s harness timeout.
Fourteen completed generations were retained and only missing work continued. The
unknown in-flight reservation was conservatively retained.

An apostrophe escape inside a whole JSON fence caused one scoring failure. The original
saved classifications were syntax-normalized and reduced with unchanged Ragas math;
the failed report and all judge messages remain unchanged. A later upstream404 stopped
scoring. One async endpoint diagnostic passed; 15 completed context judgments were
reused, only their 15 missing contexts were scored, and the original ordered precision
calculation was completed. No model switch or answer regeneration occurred.

## Remaining quality boundary

1. **Procedural completeness:** AWS setup answers are guide introductions and an unfinished
   prerequisites lead-in. MCP setup answers point to company instructions or show only
   part of the connector configuration. The controller nevertheless labels them complete.
2. **Requested substance:** the embedding-model question returns a provider, not a model;
   some tool-definition answers describe descriptions without a complete definition.
3. **Code usability and scope:** rendering flattens code line breaks/continuations and
   sometimes copies a whole example with several unrequested settings. Source-word
   integrity alone does not make the displayed code executable or the answer focused.
4. **Hybrid coverage:** Files API availability and batch-expiration answers remain partly
   or wholly unknown despite successful vector answers.

Some numeric faithfulness flags reflect judge-expanded citation claims rather than
actual fabricated statements. Preserve the original scores; do not use those artifacts
to dismiss the real completeness/usability defects.

Evidence: `eval_runs/2026-12-05-grounded-benchmark-manual-review/` contains source replays,
first-pass findings, coverage-boundary examples and the verified final summary.

## Recommendation

Do not start another full generation benchmark or move to Docker/publication merely
because scoring completed. The next real design decision is how to represent **source-
backed procedures/code** alongside the existing scalar field/cell answers, so a lead-in
cannot satisfy an instruction request. Preserve code layout and source ordering, retain
the shared bounded controller, and validate the known failures plus negative controls
in a targeted slice. No more wording-only verifier retries or topic-specific masks.
