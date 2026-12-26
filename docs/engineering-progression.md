# Engineering Progression & Measurable Evaluation Wins

Every major architectural choice in `anthropic-docs-rag` was driven by controlled, frozen-dataset ablations rather than intuition. This document consolidates the before → after progression across retrieval, embeddings, generation/verification, and production database/runtime tuning — each linked to its committed evaluation receipt.

---

## Executive Progression Summary (`dataset-v3`, 33 Frozen Cases)

| Milestone | Key Architectural Change | Coverage (`33`) | Critical Defects | Span Align | Cost / Query | Median Latency | Key Receipt |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **1. GraphRAG Ablation** *(Nov 30)* | Tested semantic graph & shuffled-link null control vs vector + BM25 | — *(27-q retrieval)* | — | — | `$0.000` | — | [`docs/graph-utility-conclusion.md`](graph-utility-conclusion.md) |
| **2. `grounded-flow-v23`** *(Dec 8)* | Extractive AST sentence/table catalog + Opus audit (`vector` vs `hybrid`) | `26 / 33` (`78.8%`) | `0` | `1.000` | `$0.155` | `11.69s` | `eval_runs/2026-12-08-final-benchmark/final-report.json` |
| **3. `attributed-flow-v1`** *(Dec 11)* | Claude Citations API (`char_location`) + Python exact slice & SHA-1 check | **`32 / 33` (`97.0%`)** | `0` | `1.000` | `$0.161` | `15.08s` | `eval_runs/2026-12-11-attributed-measurement/summary-vs-v23.json` |
| **4. Open-Weight Embeddings** *(Dec 14–15)* | 7-model (`11`-config) shootout → `Harrier-0.6B` (`1024d`, MIT, CPU) | `80/91` R1 recall | — | — | **`$0.000`** | `72.6 ms` CPU | [`docs/open-weight-embedding-evaluation-report.md`](open-weight-embedding-evaluation-report.md) |
| **5. `$0` Portable v1** *(Dec 15)* | Cloudflare `Gemma 4 26B` + `$ref`-free JSON + atom-exact verbatim proof | `31 / 33` → **`32 / 33`**\* | `0` | `1.000` | **`$0.000`** | `48.65s` | `eval_runs/2026-12-15-portable-measurement/comparison-report.json` |
| **6. HNSW + Hardened Final** *(Dec 21–23)* | `pgvector` HNSW (`iterative_scan = strict_order`) + Stage-4 `max_tokens=2560` + review hardening | **`32 / 33` (`97.0%`)** | **`0`** | **`1.000`** | **`$0.000`** | **`36.92s`** | `eval_runs/2026-12-21-final-portable-measurement/comparison-report.json` |

\* *Dec 15 initial run scored `31/33`; raising Stage-4 verifier `max_tokens` (`1280 → 2560`) recovered `fresh-editor-view-limit` (`post-benchmark-max-tokens-check.json`), then confirmed across the full 33-case Dec 21–23 run (`32/33`, `7/7` `v23_limitation_cases` passed).*

---

## 1. Retrieval Ablation: Why We Said No to GraphRAG & Kept Python Okapi BM25

**Receipt:** [`docs/graph-utility-conclusion.md`](graph-utility-conclusion.md)

We built a full versioned PostgreSQL entity-relation graph (`entities`, `relations`, quote-verified `evidence`, review history) and evaluated it on `19` broad documentation queries + `8` multi-feature relationship queries under identical `30`-candidate / `K=5` budgets and `BAAI/bge-reranker-v2-m3` scoring — including a **degree-preserving shuffled-link null control**:

| Retrieval Variant | Broad Page Hit@5 (`19` q) | Relationship Witness@5 (`8` q) | Verdict |
| :--- | :---: | :---: | :--- |
| **Okapi BM25 + Vector (Hybrid)** | **`94.7%` (`18/19`)** | `72.9%` (`83.3%` @K=10) | **Winner for exact API identifiers** |
| **Plain Vector (Heading-Aware + BGE)** | `84.2%` (`16/19`) | **`77.1%`** | **Clean default** |
| Vector + Semantic Knowledge Graph | `84.2%` (`16/19`) | `77.1%` | Tied plain vector (`0` top-5 wins) |
| **Vector + Shuffled-Link Null Control** | **`84.2%` (`16/19`)** | **`77.1%`** | **Random edges tied the real graph** |
| Graph Links / Semantic Edges Only | `47.4%` (`9/19`) | `70.8%` | Severe recall loss alone |

**Decisions made:**
- **GraphRAG kept optional, never required:** Real semantic edges produced identical top-5 evidence lists to plain vector and random shuffled edges on clean hierarchical API docs. In full `v23` E2E scoring, `vector` (`26/33`, `Faithfulness 0.980`) also edged out `hybrid` graph (`25/33`, `Faithfulness 0.965`).
- **Python Okapi BM25 retained over Postgres `ts_rank`:** Exact corpus IDF and Okapi length normalization (`k1=1.2, b=0.75`) catch exact SDK/API tokens (`allowed_callers`, `cache_control`, `max_characters`, `text_editor_20250728`) that dense vectors blur. Instead of degrading lexical quality to Postgres `ts_rank`, we protected the in-memory index with a thread lock and lifespan startup warmup (`~1.5 GB` total single-process RSS).

---

## 2. Controller Architecture: Extractive `v23` → Attributed Synthesis

**Receipts:** `eval_runs/2026-12-08-final-benchmark/final-report.json` → `eval_runs/2026-12-11-attributed-measurement/summary-vs-v23.json`

`grounded-flow-v23` forced an LLM to select sentence/table-cell IDs from a ~1,000-line AST catalog and stitch them extractively. While safe (`0` defects), it abstained on `7/33` cases whenever answering required synthesizing across table cells or stating an explicit negative (`"not supported"`).

Switching to the 4-stage attributed controller (frozen 1-based word-span inventory → scoped retrieval → attributed synthesis with exact character-slice + `SHA-1` verification → adversarial entailment audit + 1 bounded repair round):

- **Complete Coverage:** `26 / 33` (`78.8%`) → **`32 / 33` (`97.0%`)** (`+6` previously abstained cases solved; `7/7` `v23_limitation_cases` resolved).
- **Ragas `Answer Relevancy` (same Sonnet referee):** `0.668` → **`0.792`** (`+0.124`).
- **Ragas `Faithfulness`:** `0.980` → **`0.985`**, with **`0` critical defects** and **`1.000` deterministic span alignment** preserved.

---

## 3. Open-Weight Embedding Shootout: Replacing OpenAI at `$0.00`

**Receipt:** [`docs/open-weight-embedding-evaluation-report.md`](open-weight-embedding-evaluation-report.md) (`eval_runs/2026-12-14-open-embeddings/step1a-all8-models.json`)

Rather than trusting public MTEB leaderboards, we benchmarked **7 open-weight models (`11` configurations)** directly against our `91` approved gold evidence chunks across all `33` `dataset-v3` cases (pure dense cosine `Recall@30`, before BM25 and reranking):

| Model | Dims | Scoped `Recall@30` (`91` gold) | Raw `Recall@30` | `eval19` Hit@5 | CPU Query |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`microsoft/harrier-oss-v1-0.6b` (MIT)** ⭐ | **`1024`** | **`85.7%` (`78/91`)** | `81.3%` (`74/91`) | **`84.2%`** | **`72.6 ms`** |
| `nvidia/Nemotron-3-Embed-1B-BF16` *(MRL)* | `1024` | `85.7%` (`78/91`) | `83.5%` (`76/91`) | `79.0%` | `83.3 ms` |
| `Qwen/Qwen3-Embedding-4B` | `2560` | `81.3%` (`74/91`) | `79.1%` (`72/91`) | `84.2%` | `279.3 ms` |
| `Qwen/Qwen3-Embedding-0.6B` | `1024` | `81.3%` (`74/91`) | `78.0%` (`71/91`) | `84.2%` | `60.6 ms` |
| `openai/text-embedding-3-small` *(paid baseline)* | `1536` | `78.0%` (`71/91`) | `76.9%` (`70/91`) | `79.0%` | Network API |
| `Octen/Octen-Embedding-0.6B` | `1024` | `74.7%` (`68/91`) | `75.8%` (`69/91`) | `79.0%` | `73.4 ms` |
| `MongoDB/voyage-4-nano` *(MRL)* | `1024` | `72.5%` (`66/91`) | `78.0%` (`71/91`) | `84.2%` | `29.5 ms` |

**Impact on the full `76,778`-chunk sealed corpus (`step1b-corpus-and-recall-report.json`):**
- **`+7.7` pts dense `Recall@30` over paid OpenAI `text-embedding-3-small`** (`85.7%` vs `78.0%`), and **`+4.4` pts over `Qwen3-Embedding-4B`** at 1/7th the parameter count.
- **33% smaller vector storage:** `300 MB` (`1024d`) vs `450 MB` (`1536d`), enabling a single `347 MB` reproducible `pg_dump` snapshot.
- **`87.9%` (`80/91`) Round-1 gold recall** across all `76,778` chunks at **`$0.00`** provider cost.

---

## 4. Portable LLM Engineering: Verifier Calibration, Thinking Mode & Token Tuning

**Receipts:** `eval_runs/2026-12-15-portable-llm/step2b-verifier-shootout.json`, `post-benchmark-max-tokens-check.json`

Replacing paid Claude Opus/Sonnet (`$0.161/query`) with `$0` open-weight inference exposed four concrete failure modes — each caught by calibration gates and fixed deterministically:

1. **12-Case Adversarial Verifier Shootout (`step2b-verifier-shootout.json`):**
   - `cloudflare/gemma-4-26b-a4b-it`: **`12 / 12`** (`6/6` positives accepted, **`0/6` false accepts**, `239` neurons) — **PASS**.
   - `cloudflare/gpt-oss-120b`: `11 / 12` (`5/6` positives — over-rejected truthful 7-day TTL disproof; `561` neurons) — FAIL.
   - `gemini/gemini-3.5-flash-lite`: `11 / 12` (`1/6` false accept on `N02_p1_narrowed_scope_pdf` — missed PDF-vs-Files scope drift) — FAIL.
2. **Stage-4 `enable_thinking=True` (`11/12 → 12/12`):** Disabling reasoning on Stage 4 caused `Gemma 4 26B` to drop the subtle PDF-vs-Files scope boundary trap (`N02`). Keeping `enable_thinking=True` exclusively on Stage 4 (while keeping Stages 1–3 non-thinking for speed) restored `12/12` with `0` false accepts.
3. **Stage-3 `frequency_penalty=0.15` + `$ref`-Free Strict JSON Schemas:** Prevented degenerate JSON key/token repetition loops on long multi-quote synthesis responses while staying 100% compatible with Cloudflare, Gemini, and Ollama structured-output parsers.
4. **Stage-4 Verifier `max_tokens: 1280 → 2560` (`31/33 → 32/33`):** On `fresh-editor-view-limit`, Stage-4 thinking tokens exhausted the `1280`-token ceiling before emitting the closing JSON verdict, triggering a fail-closed abstention. Raising `max_tokens` to `2560` resolved the truncation (`post-benchmark-max-tokens-check.json`) and lifted full benchmark coverage from `31/33` to **`32/33`**, tying paid Claude (`attributed-flow-v1`) on the exact same `dataset-v3` suite.

---

## 5. `pgvector` HNSW Indexing & Final Post-Review Benchmark (Dec 15 → Dec 21–23)

**Receipt:** `eval_runs/2026-12-21-final-portable-measurement/comparison-report.json`

Adding a `pgvector` HNSW cosine index (`m=16, ef_construction=64`) over all `76,778` `Harrier-0.6B` (`1024d`) vectors initially risks **post-filter starvation** on scoped `guide` / `reference` queries (`WHERE source_family = ...` filtering out top-`ef_search` HNSW hits). Pairing HNSW with per-transaction `SET LOCAL hnsw.ef_search = 200` and `SET LOCAL hnsw.iterative_scan = strict_order` eliminated filter starvation completely while delivering major latency and quality gains:

| Metric | Dec 15 Pre-HNSW (`portable-attributed-v1`) | Dec 21–23 Final (HNSW + Hardened) | Measurable Win |
| :--- | :---: | :---: | :--- |
| **`database_search` p50 (`p90`)** | `~180–280 ms` *(sequential scan)* | **`35.3 ms` (`192.1 ms`, `n=96`)** | **`~5–8×` faster DB search** |
| **Median E2E Latency (`p90`)** | `48.65s` (`113.02s`) | **`36.92s` (`79.52s`)** | **`-24.1%` median (`-29.6%` p90)** |
| **Complete Coverage (`33` cases)** | `31 / 33` (`93.9%`) | **`32 / 33` (`97.0%`)** | **`+1` case (ties paid Claude)** |
| **Cloudflare Neurons (total / mean)** | `8,292` (`251.3 / case`) | **`7,528` (`228.1 / case`)** | **`-9.2%` compute** |
| **Portable Ragas `Faithfulness`** | `0.9713` (`n=29`) | **`0.9889` (`n=30`)** | **`+0.0176`** |
| **Portable Ragas `Context Recall`** | `0.9086` (`n=31`) | **`0.9301` (`n=31`)** | **`+0.0215`** |
| **Portable Ragas `Context Precision`** | *incomplete* | **`0.7201` (`n=31`, `31/31` scored)** | **Full 5/5 `$0` Ragas baseline** |
| **Deterministic Span Alignment** | `1.0000` (`31/31`) | **`1.0000` (`32/32`)** | **100% exact slice + SHA-1** |
| **Critical Safety Defects** | `0` | **`0`** (`1` safe abstention) | **Fail-closed safety preserved** |
