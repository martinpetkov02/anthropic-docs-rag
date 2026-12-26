# Graph utility conclusion — matched free-first test

**Decision: a graph is not justified as a required serving component of this
application on the evidence collected. Keep vector as default and graph optional.**
This is a conclusion about the tested implementation/workload, not proof that
graphs never help documentation or that a much richer semantic graph cannot help.

## Why this comparison is fairer

Questions and minimum factual witness labels were frozen before expansion:
19 original broad queries and eight relationship/feature-interaction questions.
All 3,427 chunks on 136 pages received deterministic source links in a separate
sealed, inactive fork; no semantic extraction or test-derived aliases were added.
Existing semantic facts/rejections/history remain unchanged.

Eight ablations share the corpus, query embeddings, aliases, 30-candidate/K=5
budgets and cross-encoder scores. Links-only is compared with semantic traversal;
vector hybrids are compared with a strong local BM25+vector baseline. A complete
777-edge document-link graph is compared with degree-preserving shuffled links.
Graph pools are bounded by the full small corpus before cosine ranking, removing
the arbitrary first-1,000-source-ID coverage bias from this research test.

## Raw results

| Method | Original page hit@5 (19 queries) | Mean required-witness fraction@5 (8 relationship queries) |
|---|---:|---:|
| Vector | 84.2% | 77.1% |
| Lexical + vector | 94.7% | 72.9% |
| Full links only | 47.4% | 70.8% |
| Full links + semantic edges | 47.4% | 70.8% |
| Vector + links | 84.2% | 77.1% |
| Vector + semantic graph | 84.2% | 77.1% |
| Vector + document graph | 84.2% | 77.1% |
| Vector + shuffled document graph | 84.2% | 77.1% |

At K=10, vector and all vector+graph variants have the same 83.3% mean witness
coverage; full links/semantic-only have 77.1%. Lexical+vector also has 83.3% at K=10.
Candidate-stage witness coverage is 100% for lexical+vector, 95.8% for vector and
its graph hybrids, and 89.6% for graph-only. Several remaining misses are therefore
ranking/context allocation, not missing underlying source content.

The decisive ablations:
- Semantic traversal and links-only produce **identical top-five lists for all
  27 questions**, including their vector hybrids. Existing semantic edges add no
  observed selected-evidence benefit.
- All vector+graph variants produce the **same top-five lists as plain vector on
  every relationship question**. There is no graph-specific evidence win to verify
  with an expensive answer generator or LLM judge.
- Real and shuffled document links have identical labelled evidence results.
  Some unlabelled selections differ, but meaningful topology provides no measured
  advantage over this negative control or plain vector.

## Manual review prevents overclaiming

All method-specific labelled wins/losses were inspected against returned text:

1. **Reuse expensive context:** vector and graph hybrids returned a Manage Tool
   Context passage explicitly describing cached-prefix reuse. The original label
   only credits the Prompt Caching page. This is a page-label false negative, not
   an actual graph evidence loss or a proven lexical-only quality improvement.
2. **Model Context Protocol setup:** lexical+vector returns actual Messages API/
   Managed Agents MCP setup sources; vector/graph hybrids return context-management
   content. This is a real lexical enrichment gain. The query is generic, so both
   MCP source families can be useful; do not conflate their contracts.
3. **Batch TTL/cost:** lexical+vector drops the explicit 2× one-hour price witness
   that vector and graph hybrids retain. This is a real lexical ranking regression,
   but **plain vector already wins**; it is not evidence that a graph is needed.

Raw labels/scores were not rewritten. Minimum witness labels are not exhaustive
relevance judgements. Other broad selection changes did not establish new requested
evidence; no statistical population-level winner is declared from 27 questions.

## Semantic scope and practical recommendation

Only four of the 18 labelled requirements have accepted semantic evidence at their
witness chunks. Full source linking does not turn 18 extractions into a complete
semantic knowledge graph. This test cannot rule out a differently modelled, fully
extracted graph—but it supplies no justification to spend on one for this project.
The complete free document graph independently tested another plausible graph path
and also did not earn a retrieval advantage.

For this application:
- Keep vector as the serving default.
- Do not make semantic graph ingestion/traversal a production prerequisite or pay
  for full-corpus extraction merely to justify previous implementation effort.
- Preserve graph workflows/artifacts as an optional documented experiment, not an
  advertised quality improvement or an automatically activated index.
- Lexical+vector is a more promising cheap candidate than the graph on broad queries,
  but its relationship-pricing regression means it should not silently replace vector.
- Query diversity/reranking at small K is a better-scoped future improvement than
  unbounded graph expansion. That is a separate decision, not extra work in this test.

## Cost and state

Source linking, labels, lexical/graph processing and reranking were local. The only
provider spend was missing cached query embeddings: **$0.00000624 at public rates**.
There were **zero** semantic-extraction, answer-generation or judge calls. The
optional paid follow-up gate was not triggered; the permitted $15 was a ceiling,
not a target. Actual proxy invoicing is unverified.

The full-link graph is `c29308f1-760d-416b-a987-738f39a2b141`, inactive bundle
`91e078f1-8b2c-47c0-bc3a-0731ad3b48ac`, 212 entities/10,193 mentions/3,427 completed
link jobs. Existing corpus, parent semantic records/review history and original
baseline/legacy data were reverified unchanged. No serving pointer, current API
configuration, Docker, commits or publication changed.

Artifacts: `eval_runs/2026-11-30-graph-utility/{report,manual-conclusion}.json`,
`manual-review-candidates.json`, frozen plan and cached query embeddings. Protocol:
`docs/graph-utility-protocol.md`.
