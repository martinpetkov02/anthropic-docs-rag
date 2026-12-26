# Open-Weight Embedding Models Report for `anthropic-docs-rag`

**Date:** 2026-12-14  
**Purpose:** Decision brief for evaluating a move from `openai/text-embedding-3-small` to an open-weight embedding model in `anthropic-docs-rag`.  
**Sources:** Live MTEB Leaderboard API (`mteb-leaderboard-backend.hf.space`, queried 2026-12-14 across `MTEB(eng, v2)`, `MTEB(Multilingual, v2)`, `BEIR`, `RTEB(eng, beta)`, `MTEB(Code, v1)`, `LongEmbed`) and Hugging Face Hub API / model cards (`config.json`, safetensors metadata, licenses).

---

## 1. Executive Summary & Recommendation

1. **Timing reality check (critical):** Current retrieval recall in `anthropic-docs-rag` is already **0.95 (vector) / 0.94 (hybrid)** using `text-embedding-3-small` + `BAAI/bge-reranker-v2-m3` + `experimental_lexical=True` (2026-12-08 benchmark). Switching embedders requires re-embedding all **76,778 chunks** into a new `rag_versions` corpus, creating a new serving bundle, and re-validating retrieval.
   - If the priority is **unblocking Phase 3 Azure deployment fast with zero benchmark drift**, keeping `text-embedding-3-small` via direct OpenAI HTTPS API (pennies/month for query embeddings only; keeps sealed corpus `0e3d8e0f-…` byte-identical) is the lowest-risk option (~90% confidence).
   - If the priority is **eliminating the OpenAI dependency / moving to a fully open-weight retrieval stack**, modern `0.6B` open-weight models already beat `text-embedding-3-small` decisively on English retrieval and code, and fit directly into the existing CPU container architecture.

2. **Recommended shortlist by deployment path:**
   - **Path A — In-process in the existing CPU container (`sentence-transformers`, $0 API cost, offline `/opt/hf`):**
     1. **Primary pick:** **`Qwen/Qwen3-Embedding-0.6B`** *(Apache 2.0, 596M, 1024d, 32k ctx, `trust_remote_code=False`)* — Best combination of English retrieval, code retrieval, 95–100% zero-shot credibility, Matryoshka (MRL) support, and ecosystem maturity.
     2. **RAG-retrieval challenger to A/B test:** **`Octen/Octen-Embedding-0.6B`** *(Apache 2.0, 596M, 1024d, 32k ctx, `trust_remote_code=False`)* — Fine-tuned from `Qwen3-Embedding-0.6B`; ranks **#27 on private/uncontaminated RTEB(eng) (100% ZS)** vs. `text-embedding-3-small`'s #59, though less broadly benchmarked on public suites.
     3. **Multilingual runner-up:** **`microsoft/harrier-oss-v1-0.6b`** *(MIT, 596M, 1024d, 32k ctx, `trust_remote_code=False`)* — #1 sub-1B on MTEB Multilingual v2, but trails `Qwen3-Embedding-0.6B` on English retrieval and code (what Anthropic docs actually need).
   - **Path B — Hosted OpenAI-compatible inference API (`4B–8B` models, keeps API container slim):**
     1. **Primary pick:** **`Qwen/Qwen3-Embedding-4B`** *(or `8B`)* *(Apache 2.0, MRL-truncated to 1024d or 1536d)* — Widely hosted, 95–100% zero-shot across English/BEIR/Code/RTEB/LongEmbed.
     2. **Top pure-retrieval specialists (if hosted or on GPU):** **`Octen/Octen-Embedding-4B / 8B`** *(Apache 2.0, #8 / #3 on RTEB(eng) at 100% ZS)* and **`nvidia/Nemotron-3-Embed-8B-BF16`** *(OpenMDW-1.1, #2 overall / #1 open-weight rank on RTEB(eng) and RTEB Multilingual)*.

---

## 2. Project Constraints That Narrow the Field

From the current `anthropic-docs-rag` codebase (`pyproject.toml`, `Dockerfile`, `app/retrieval.py`, `app/sql/versioned_indexes.sql`):

| Constraint | Current Repo Fact | Implication for Model Choice |
| :--- | :--- | :--- |
| **Corpus profile** | **76,778 Markdown chunks** of English Anthropic technical docs, API specs, tables, and code blocks (no images/audio/video). | Prioritize **English Retrieval + Code Retrieval + Long/Technical Docs**, not multilingual or multimodal omni models. |
| **Runtime container** | `python:3.13.2-slim` + `torch` (**`pytorch-cpu`** on Linux) + `sentence-transformers>=5.6`, offline `/opt/hf` (`HF_HUB_OFFLINE=1`). | **In-process models must be `<=1B`** to stay fast on Azure CPU containers alongside `BAAI/bge-reranker-v2-m3` (~1.1 GB weights). `4B–8B` models require a hosted API or GPU. |
| **Security hygiene** | `app/retrieval.py` enforces `trust_remote_code=False` and `use_safetensors=True`; container builds offline with pinned HF revisions. | Prefer **ungated**, **native `transformers`** architectures (`needsRemoteCode: false`) with permissive commercial licenses (**MIT / Apache 2.0**). |
| **Second-stage reranker** | `BAAI/bge-reranker-v2-m3` reranks top-N dense candidates (+ `experimental_lexical=True`). | Dense embedder's job is **high top-30 recall** (especially on API identifiers, parameters, and code concepts), not top-1 precision alone. |
| **pgvector schema & HNSW** | `rag_versions.corpora` supports any `embedding_dimension`, **but** pgvector 0.8.0 HNSW on float32 `vector` caps at **2000 dims** (`halfvec` caps at 4000). | Native `<=1024d` (all `0.6B` picks) works out of the box and cuts vector storage by **33%** vs. 1536d. `4B`/`8B` models (2560–4096d) need MRL truncation (`<=1536d`) or `halfvec`. |
| **Versioned storage & Graph** | Sealed corpus `0e3d8e0f-…` is immutable; `rag_versions.graphs` pins to a `corpus_id`. | Switching embedder creates a **new draft corpus + serving bundle** (non-destructive). Note: graph-only/hybrid modes would require re-linking/migrating graph records to the new `corpus_id`, or staying vector-only (aligned with the GraphRAG negative-ablation finding). |

---

## 3. Live Benchmark Comparison (Baseline vs. Candidates)

All scores below are pulled directly from the MTEB Leaderboard API on **2026-12-14** (`--` = model not evaluated on all tasks of that benchmark; `ZS` = zero-shot % of benchmark tasks not in model's training set).

### A. Lightweight / In-Process CPU Candidates (`<= 1B`) vs. Current Baseline

| Model | Params | Dim | Max Tok | License | `trust_remote_code` | MTEB Eng v2 Ret *(ZS)* | BEIR *(ZS)* | RTEB(eng) Rank / Score *(ZS)* | MTEB Code v1 *(ZS)* | LongEmbed |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`openai/text-embedding-3-small`** *(current)* | API | 1536 | 8k | Proprietary | N/A | 53.48 | 51.08 | #59 / -- | #85 / -- | 53.55 |
| `openai/text-embedding-3-large` *(ref)* | API | 3072 | 8k | Proprietary | N/A | 57.98 | 55.43 | #42 / -- | #49 / -- | 52.42 |
| **`Qwen/Qwen3-Embedding-0.6B`** | **596M** | **1024** *(MRL)* | **32k** | **Apache-2.0** | **No** | **61.83** *(95%)* | **55.52** *(73%)* | #136* / -- *(100%)* | **75.42** *(100%)* | -- *(100%)* |
| **`Octen/Octen-Embedding-0.6B`** | **596M** | **1024** | **32k** | **Apache-2.0** | **No** | -- | -- | **#27** / -- *(100%)* | -- *(100%)* | -- |
| **`microsoft/harrier-oss-v1-0.6b`** | **596M** | **1024** | **32k** | **MIT** | **No** | 58.45 *(87%)* | -- *(46%)* | #134* / -- *(93%)* | 72.17 *(50%)* | -- *(100%)* |
| `microsoft/harrier-oss-v1-270m` | 268M | 640 | 32k | MIT | No | 53.90 *(87%)* | 53.75 *(46%)* | #46 / 50.78 *(93%)* | 63.44 *(50%)* | 64.89 |
| `perplexity-ai/pplx-embed-v1-0.6b` | 596M | 1024 *(MRL)* | 32k | MIT | **Yes** | -- *(92%)* | -- *(66%)* | -- *(100%)* | 75.85 *(100%)* | -- |
| `google/embeddinggemma-2` | 744M *(270M txt)* | 768 *(MRL)* | 8k | Apache-2.0 | No | **51.33** *(95%)* | -- *(80%)* | -- *(100%)* | **77.88** *(100%)* | -- |
| `google/embeddinggemma-300m` | 303M | 768 *(MRL)* | 2k | Gemma *(gated)* | No | 55.69 *(95%)* | 54.25 *(80%)* | #28 / 60.80 *(100%)* | 68.76 *(100%)* | 55.32 |
| `codefuse-ai/F2LLM-v2-0.6B` | 596M | 1024 | 40k | Apache-2.0 | No | 54.31 *(43%)* | 51.37 *(40%)* | #44 / -- *(100%)* | 77.41 *(58%)* | 70.81 |
| `Snowflake/snowflake-arctic-embed-l-v2.0` | 568M | 1024 *(MRL)* | 8k | Apache-2.0 | No | 58.56 *(95%)* | 55.22 *(80%)* | #66 / -- *(100%)* | -- *(100%)* | 63.73 |
| `BAAI/bge-m3` | 568M | 1024 | 8k | MIT | No | -- *(97%)* | -- *(80%)* | #68 / -- *(100%)* | -- *(100%)* | 59.46 |

*\*Ranks where `meanTask` is `--` on RTEB indicate partial task coverage on the private/beta split, so rank alone isn't directly comparable to fully-evaluated models unless scores are reported.*

### B. Hosted Open-Weight API / GPU Candidates (`1B–8B`)

| Model | Params | Native Dim | Max Tok | License | MTEB Eng v2 Ret *(ZS)* | BEIR *(ZS)* | RTEB(eng) Rank / Score *(ZS)* | MTEB Code v1 *(ZS)* | LongEmbed |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`Qwen/Qwen3-Embedding-4B`** | 4.0B | 2560 *(MRL)* | 32k | **Apache-2.0** | **68.46** *(95%)* | **61.58** *(73%)* | #16 / **67.22** *(100%)* | **80.07** *(100%)* | **78.85** |
| **`Qwen/Qwen3-Embedding-8B`** | 7.6B | 4096 *(MRL)* | 32k | **Apache-2.0** | **69.44** *(95%)* | **62.76** *(73%)* | #12 / **69.59** *(100%)* | **80.69** *(100%)* | **78.28** |
| **`Octen/Octen-Embedding-4B`** | 4.0B | 2560 | 32k | **Apache-2.0** | -- | -- | **#8 / 74.07** *(100%)* | -- | -- |
| **`Octen/Octen-Embedding-8B`** | 7.6B | 4096 | 32k | **Apache-2.0** | -- | -- | **#3 / 76.33** *(100%)* | -- | -- |
| **`nvidia/Nemotron-3-Embed-8B-BF16`** | 8.0B | 4096 | 32k | OpenMDW-1.1 | -- | -- | **#2 / 74.67** *(80%)* | -- | -- |
| `nvidia/Nemotron-3-Embed-1B-BF16` | 1.1B | 2048 | 32k | OpenMDW-1.1 | -- | -- | #21 / -- *(80%)* | -- | -- |
| `perplexity-ai/pplx-embed-v1-4b` | 4.0B | 2560 *(MRL)* | 32k | MIT *(remote code)* | -- | -- | -- | 78.73 *(100%)* | -- |
| `codefuse-ai/F2LLM-v2-4B` | 4.0B | 2560 | 40k | Apache-2.0 | 59.13 *(43%)* | 56.93 *(40%)* | #15 / 66.85 *(100%)* | 80.15 *(58%)* | 75.36 |

*(Closed reference on RTEB(eng): `mongodb/voyage-4-large` is #1 overall at 73.35–75.07 depending on dims/prompting.)*

---

## 4. Model-by-Model Assessment for `anthropic-docs-rag`

### Why **`Qwen/Qwen3-Embedding-0.6B`** is the safest in-process pick
- **Clear quality jump over current baseline:** +8.35 pts on MTEB English v2 Retrieval (61.83 vs 53.48), +4.44 pts on BEIR (55.52 vs 51.08 — slightly ahead of `text-embedding-3-large`), and 75.42 on MTEB Code at **100% zero-shot**.
- **Drop-in fit for the existing container:** Native `Qwen3ForCausalLM` (`trust_remote_code=False`), ungated Apache 2.0, `sentence-transformers` `modules.json` included, 1024-dim (33% smaller than 1536d), 32k context, supports MRL down to 512d if needed.
- **Caveat:** Expects an instruction prefix on **queries only** (`prompt_name="query"` in `sentence-transformers`), NOT on document chunks.

### Why **`Octen/Octen-Embedding-0.6B`** (and `4B`/`8B`) is worth A/B testing
- Fine-tuned directly on top of `Qwen3-Embedding` specifically for enterprise retrieval domains (legal, finance, healthcare, code).
- Dominates **RTEB** (private/uncontaminated retrieval): `8B` is #3 overall (76.33, 100% ZS), `4B` is #8 (74.07, 100% ZS), and `0.6B` is #27 (100% ZS).
- Same Apache 2.0 license, native `Qwen3Model` (`trust_remote_code=False`), 1024d at 0.6B.
- **Caveat:** Much narrower community track record and fewer public benchmark scores than base `Qwen3-Embedding`; validate on `anthropic-docs-rag`'s own `app/eval.py` before committing.

### Why **`microsoft/harrier-oss-v1-0.6b`** is #2/#3 for this specific project
- Very strong MIT-licensed `0.6B` model (`Qwen3Model`, `trust_remote_code=False`), #1 sub-1B on **Multilingual** MTEB v2 (69.01).
- However, `anthropic-docs-rag` is an **English technical/API/code corpus**, where `Qwen3-Embedding-0.6B` leads on both English Retrieval (61.83 vs 58.45) and Code (75.42 vs 72.17) with higher zero-shot coverage (95%/100% vs 87%/50%).

### Notable models to **skip** for `anthropic-docs-rag` (and why)
- **`google/embeddinggemma-2` (744M):** Great Apache-2.0 omni model for on-device multimodal + code (77.88 Code), **but** English Retrieval (51.33) is *below* `text-embedding-3-small` (53.48), and 470M of its 744M params are vision+audio encoders unused by Markdown docs.
- **`google/embeddinggemma-300m`:** **Gated** (`gated: manual`) + custom Gemma license + 2k max token limit — friction for clean reproducible container builds.
- **`perplexity-ai/pplx-embed-v1-*` / `pplx-embed-context-v1-*`:** Technically very interesting (MIT, native INT8/binary, no query instruction prompts, and `context-v1` embeds chunks with surrounding-document context), **but requires `trust_remote_code=True`** (`PPLXQwen3Model`), conflicting with the repo's `trust_remote_code=False` policy. Also `context-v1` requires grouping all chunks of a document together at index time (changing `app/indexer.py`).
- **`infgrad/Jasper-Token-Compression-600M` & `opensearch-project/opensearch-neural-embed-v1`:** Look strong on public MTEB English v2 (74.75 / 73.77), **but only 46–48% zero-shot**; Jasper drops to 57.05 on private RTEB.
- **`jinaai/jina-embeddings-v5-*`:** **CC-BY-NC-4.0** (non-commercial) — poor fit for a production-like publishable repo.
- **`microsoft/harrier-oss-v1-27b`:** #1 overall on MTEB Multilingual v2, but 27B (~51 GB) is wildly disproportionate for 76k docs behind a cross-encoder reranker.

---

## 5. Practical Migration & Engineering Checklist (If Approved)

If you decide in the main session to switch embeddings:

1. **Cheap local validation first (before touching the full 76,778-chunk corpus):**
   - Run a small A/B test comparing `text-embedding-3-small` vs. `Qwen/Qwen3-Embedding-0.6B` vs. `Octen/Octen-Embedding-0.6B` (and `Qwen3-Embedding-4B` if considering Path B) on `app/eval.py` (raw-vector MRR / expected-page hit-rate@K) and the 33-question retrieval set.
   - Check both **raw dense top-30 recall** and **post-`bge-reranker-v2-m3` top-5 recall**. Because `bge-reranker-v2-m3` + `experimental_lexical=True` already do heavy lifting, verify that switching embedders doesn't regress exact API identifier / parameter lookup queries.
2. **Watch query instruction formatting:**
   - Pass query-only instructions (e.g., `model.encode(query, prompt_name="query")` for Qwen3-Embedding); keep document chunks unprefixed.
   - Record the exact prompt template + HF revision SHA in `rag_versions.corpora.metadata` (per `docs/serving-bundles.md`).
3. **Offline indexing hardware:**
   - Embed the 76,778 chunks on the **Mac host using MPS** (Apple Silicon GPU) — rough estimate ~15–45 min for a `0.6B` model (time a 1,000-chunk sample first). Do **not** run bulk indexing on CPU inside Podman.
4. **Container size & Azure RAM budget (Path A only):**
   - Baking a `0.6B` BF16 model into `/opt/hf` alongside `BAAI/bge-reranker-v2-m3` adds **~1.2 GB** to the image and **~1.2–2.0 GB** runtime RAM. Budget **>= 4 GiB RAM** (ideally 6–8 GiB) for the Azure Container App and add embedder warmup to `app/retrieval.py:warmup()` alongside the reranker.
   - Measure single-query CPU latency on `linux/amd64` (expected ~50–250 ms for a short query on modern x86 CPU — negligible compared to multi-second LLM calls).
5. **Code & schema touchpoints:**
   - `app/retrieval.py` & `app/indexer.py`: abstract embedding backend (`openai` API vs. local `sentence-transformers`), wire query-only prompt prefix, update cost ledger to `$0` for local embeddings.
   - `Dockerfile`: `snapshot_download` pinned revision + `refs/main` pointer (same pattern as `RERANKER_REVISION`).
   - `rag_versions`: build & seal a new corpus (`embedding_dimension=1024`), create a new serving bundle, and decide whether to migrate graph links or serve vector-only on the new bundle.
   - **HNSW index:** `1024d` fits cleanly in pgvector float32 HNSW (`<= 2000d`). If using Path B `4B`/`8B`, truncate via MRL to `1024` or `1536` dims.

---

## 6. Decision Questions for the Main Session

1. **Now or later?** Keep `text-embedding-3-small` via direct OpenAI API (zero re-indexing, preserves exact benchmark identity), or switch embeddings to a fully open-weight CPU stack?
2. **Path A (in-process `0.6B`, $0 API cost, +1.2 GB image/RAM) or Path B (hosted `4B` API, slim container, tiny per-query cost)?**
3. **If Path A:** go straight with **`Qwen/Qwen3-Embedding-0.6B`**, or run a quick local A/B against **`Octen/Octen-Embedding-0.6B`** first?

---

## 7. Empirical Shootout Results on `anthropic-docs-rag` & Reusable Protocol (2026-12-15)

### A. Benchmark Slice & Methodology (Saved for Future Model Evaluations)

To evaluate candidate embedders on **actual `anthropic-docs-rag` retrieval tasks** without spending hours encoding all 76,778 chunks for every contender, we built a deterministic **9,654-chunk evaluation slice** from sealed corpus `0e3d8e0f-37a1-4041-a443-494566bdca7e`:
1. **All `7,398` guide chunks** (`source_url NOT LIKE '%/en/api/%'`).
2. **All `/en/api/` chunks retrieved or approved** across the 33 frozen `dataset-v3` runs (`eval_runs/2026-12-11-attributed-measurement/*-vector.generation.json`).
3. **`2,000` deterministic `/en/api/` distractor chunks** (`ORDER BY md5(chunk_key)`) so OpenAPI schema dilution is realistically represented.

**What we measure (pure dense vector cosine similarity, isolating the embedder before BM25 lexical fusion and `BAAI/bge-reranker-v2-m3`):**
- **`33-Case Scoped Plan Recall@30` *(Primary decision metric)*:** Across all 33 `dataset-v3` questions (`91` total approved evidence chunks in `attributed-flow-v1`), runs the exact `query_plan` queries (respecting `guide` / `reference` / `mixed` scope filters) and measures what fraction of the 91 needed chunks enter the **top-30 candidate pool (`candidate_n = 30`)** handed to the cross-encoder reranker. *(Note: ~13 of the 91 chunks in the full pipeline come from same-document neighbor expansion or Round-2 repair rather than Round-1 dense search.)*
- **`33-Case Raw Question Recall@30` *(Secondary robustness metric)*:** Same top-30 recall check using the raw user question directly (`mixed` scope), testing robustness when `query_plan` adds no helpful keywords.
- **`eval19 Hit@5 / Hit@10 / Hit@30 & MRR` *(Diagnostic metrics)*:** Expected-page hit rate and Mean Reciprocal Rank on the 19 hand-curated `GOLDEN_QUERIES` in `app/eval_dataset.py` (guide subset, un-reranked). Less decisive than `Recall@30` because `bge-reranker-v2-m3` re-orders the top-30 in production.
- **Systems metrics:** Apple M4 Pro MPS batch throughput (`chunks/s` with length-sorted adaptive batching, `max_seq_length=640`) and single-query CPU latency (`ms/query` median in `float32` on `device="cpu"`).

### B. Complete Empirical Results (7 Models, 11 Configurations)

Raw JSON artifact: `eval_runs/2026-12-14-open-embeddings/step1a-all8-models.json`.

| Rank | Model (`revision` prefix) | Query / Doc Prompts | Dims | `eval19` Hit@5 | `eval19` MRR | **33-Case Raw `Recall@30`** | **33-Case Scoped `Recall@30`** | CPU Query | MPS Speed (Est. 76k) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`microsoft/harrier-oss-v1-0.6b`** (`f9b9dc8d36`) ⭐ **SELECTED** | `web_search_query` / `None` | **`1024`** | **`84.21%`** | **`0.7649`** | `74/91` (`81.3%`) | **`78/91` (`85.7%`)** | **`72.6 ms`** | `~80–90/s` sorted (`~14m`) |
| **2** | `nvidia/Nemotron-3-Embed-1B-BF16` (`0cdc5d16d3`) | `query` / `document` | `1024` *(MRL)* | `78.95%` | `0.7325` | **`76/91` (`83.5%`)** | **`78/91` (`85.7%`)** | `83.3 ms` | `10.0/s` (`~22m` sorted) |
| **3** | `nvidia/Nemotron-3-Embed-1B-BF16` (`0cdc5d16d3`) | `query` / `document` | `2048` | `78.95%` | `0.6952` | `75/91` (`82.4%`) | **`78/91` (`85.7%`)** | `83.3 ms` | `10.0/s` |
| **4** | `Qwen/Qwen3-Embedding-4B` (`5cf2132abc`) | `query` / `None` | `2560` | **`84.21%`** | `0.7434` | `72/91` (`79.1%`) | `74/91` (`81.3%`) | `279.3 ms` | `2.5/s` (`~8.3h`) |
| **5** | `Qwen/Qwen3-Embedding-0.6B` (`97b0c614be`) | `query` / `None` | `1024` | **`84.21%`** | `0.7474` | `71/91` (`78.0%`) | `74/91` (`81.3%`) | `60.6 ms` | `~85/s` sorted (`~14m`) |
| **6** | `Qwen/Qwen3-Embedding-4B` (`5cf2132abc`) | `query` / `None` | `1024` *(MRL)* | **`84.21%`** | `0.7575` | `71/91` (`78.0%`) | `73/91` (`80.2%`) | `279.3 ms` | `2.5/s` (`~8.3h`) |
| **7** | `Qwen/Qwen3-Embedding-4B` (`5cf2132abc`) | `query` / `None` | `1536` *(MRL)* | **`84.21%`** | `0.7487` | `71/91` (`78.0%`) | `72/91` (`79.1%`) | `279.3 ms` | `2.5/s` (`~8.3h`) |
| **8** | `openai/text-embedding-3-small` *(baseline)* | OpenAI default | `1536` | `78.95%` | `0.6906` | `70/91` (`76.9%`) | `71/91` (`78.0%`) | Network API | API |
| **9** | `Octen/Octen-Embedding-0.6B` (`b54faa2ba2`) | `query` / `None` | `1024` | `78.95%` | **`0.7982`** | `69/91` (`75.8%`) | `68/91` (`74.7%`) | `73.4 ms` | `12.5/s` |
| **10** | `MongoDB/voyage-4-nano` (`587d8d6dca`) | `query` / `document` | `1024` *(MRL)* | **`84.21%`** | `0.7318` | `71/91` (`78.0%`) | `66/91` (`72.5%`) | **`29.5 ms`** | `30.4/s` (`~6m`) |
| **11** | `Octen/Octen-Embedding-0.6B` (`b54faa2ba2`) | unprefixed | `1024` | **`84.21%`** | `0.7628` | `63/91` (`69.2%`) | `64/91` (`70.3%`) | `73.4 ms` | `12.5/s` |

**Key empirical takeaways:**
1. **Domain benchmarking beat leaderboard assumptions:** Although `Qwen3-Embedding-4B` (+6.6 pts MTEB Eng) and `Octen` (#27/#8 RTEB) ranked higher on public suites, **`microsoft/harrier-oss-v1-0.6b` (`1024d`, MIT, `trust_remote_code=False`) outperformed `Qwen3-Embedding-4B [2560d]` by `+4.4` percentage points (`78/91` vs `74/91`) and `text-embedding-3-small` by `+7.7` percentage points (`78/91` vs `71/91`)** on our actual Anthropic API documentation queries, at 1/7th the weight size and `72.6 ms` CPU query latency.
2. **`Octen-4B` skipped with data:** After `Octen-0.6B` trailed by `11.0` pts (`68/91`) and `Qwen-4B` proved `4B` models take ~8.3 hours to index 76k chunks and `279 ms`/query on CPU without beating `0.6B` `Harrier`, `Octen-4B` was skipped.

### C. How to Benchmark Any New Embedding Model in the Future

1. Append an entry to `ROUND2_CANDIDATES` in `eval_runs/2026-12-14-open-embeddings/step1a_round2_5models.py` with the new model's Hugging Face ID, 40-char commit `revision`, `doc_prompt_name` / `query_prompt_name` (checked in its `config_sentence_transformers.json`), and target `dims`.
2. Run:
   ```bash
   PYTHONPATH=. uv run python eval_runs/2026-12-14-open-embeddings/step1a_round2_5models.py
   ```
   Completed models in `step1a-all8-models.json` are skipped automatically; only the newly added model runs (~3–12 minutes for a `<=1B` model on MPS, `0` DB writes) and appends directly into `step1a-all8-models.json`.
### D. Full 76,778-Chunk Sealed Corpus & Bundle Verification (2026-12-15)

- **Corpus ID:** `b706b010-2026-4d15-b001-000000001024` (`fresh-docs-2026-12-15-harrier-oss-v1-0.6b-1024`, `76,778` rows, `sealed`, `300 MB` vector column vs `450 MB` on OpenAI `1536d` — **33% smaller**, `$0.00` provider spend).
- **Graph ID:** `a706b010-2026-4d15-b002-000000001024` (42-entity reviewed graph cloned & `sealed`).
- **Serving Bundle ID:** **`e91f68cd-3689-4d54-86cd-189bc1cb2aaf`** (`harrier-oss-v1-0.6b-1024-bundle-2026-12-15`; selectable via `RAG_BUNDLE_ID=e91f68cd-3689-4d54-86cd-189bc1cb2aaf` with zero `OPENAI_API_KEY` required; original `0e3d8e0f` / `54643d43` verified 100% untouched).
- **Full 76k Pipeline Verification (`step1b-corpus-and-recall-report.json`):** Across all 33 `dataset-v3` cases (`Evidence.retrieve` + BM25 lexical + `bge-reranker-v2-m3` + document neighbors), Round-1 hit **`80 / 91` (`87.9%`)** of the final approved chunks (`$0` provider spend); the remaining 4 URL misses (`client-tool-error-order`, `fresh-tool-caller-field`, `fresh-editor-view-limit`, `fresh-batch-expiration`) are the exact same `scope="reference"` cases that used Round-2 `evidence_repair` in the OpenAI benchmark.
