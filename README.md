# anthropic-docs-rag

A production-hardened, citation-verified RAG system and React dashboard over [Anthropic's official developer documentation](https://platform.claude.com/docs) (`76,778` chunks), engineered to run at **`$0.00` recurring cost** on open-weight CPU retrieval (`microsoft/harrier-oss-v1-0.6b` + `BAAI/bge-reranker-v2-m3`) and portable OpenAI-compatible LLMs (Cloudflare Workers AI, Google Gemini, or 100% local Ollama), alongside a reference Claude Citations API controller.

---

## Highlights

- **Deterministic Citation Span Proofs (`1.000` alignment):** Every answered claim is backed by exact character offsets `[span_start..span_end]` and `SHA-1` content hashes verified in Python against immutable PostgreSQL corpus snapshots — never unverified model URLs or free-form footnotes.
- **4-Stage Fail-Closed Controller (`portable-attributed-v1` & `attributed-flow-v1`):**
  1. **Request Span Inventory:** Extracts 1-based word spans from the user's question (`lookup`, `comparison`, `procedure`, `configuration`, `identifier`) so downstream stages cannot silently drop sub-questions or mutate terms.
  2. **Scoped Multi-Query Retrieval:** Generates family-scoped queries (`guide` vs `reference`) fused across `pgvector` HNSW cosine search, in-memory Okapi BM25 lexical search, and same-document neighbor expansion, reranked by `BAAI/bge-reranker-v2-m3`.
  3. **Attributed Synthesis:** Synthesizes concise prose/code per requested topic with verbatim supporting spans (`portable-attributed-v1`) or server-side `char_location` blocks (`attributed-flow-v1`).
  4. **Adversarial Entailment Audit (+1 Bounded Evidence Repair):** Audits polarity (`not supported`), scope boundaries (e.g. PDF table vs Files API, `caller` vs `allowed_callers`), and premise traps (e.g. unsupported 7-day cache TTL) before deterministic rendering.
- **Full-Stack React 19 + TypeScript + FastAPI SSE UI:** Live 4-stage execution stepper, multi-turn disambiguation, expandable `Verified Cited Spans` inspector (`chars [start..end]` + `sha1`), and interactive benchmark/ablation viewer, served with split Content-Security-Policy headers, rate/budget admission controls, and non-root multi-stage container builds.

---

## Dashboard & Architecture Walkthrough

### 1. Verified Q&A — Live 4-Stage Stepper & Exact Character-Slice Proofs
![Verified Q&A dashboard showing 4-stage stepper and expanded Verified Cited Spans with character offsets and SHA-1 hashes](docs/assets/ui-verified-answer.png)

### 2. Interactive Benchmarks, Embedding Shootout & GraphRAG Ablation Drawer
![Benchmarks & Ablation drawer showing controller progression, key evaluation wins, 7-model embedding shootout, and GraphRAG ablation](docs/assets/ui-benchmarks-drawer.png)

### 3. Narrated 1080p Architecture Explainer (`4m 21s`)
[![1080p narrated architecture explainer thumbnail](docs/assets/explainer-thumbnail.png)](https://github.com/martinpetkov02/anthropic-docs-rag/releases/tag/v1.0.0)
*Download or watch the full 1080p narrated video ([`anthropic-docs-rag-explainer.mp4`](https://github.com/martinpetkov02/anthropic-docs-rag/releases/download/v1.0.0/anthropic-docs-rag-explainer.mp4)) and the `347 MB` sealed PostgreSQL + `pgvector` HNSW snapshot (`rag_versions.dump` + `.sha256`) from [Release `v1.0.0`](https://github.com/martinpetkov02/anthropic-docs-rag/releases/tag/v1.0.0).*

---

## Architecture

```text
User Question (+ bounded conversation context)
  │
  ▼
[1. Request Span Inventory] ──► Freezes 1-based word ranges & topic IDs (F1..Fn)
  │
  ▼
[2. Scoped Query Planner]   ──► pgvector HNSW (Harrier-0.6B 1024d)
                                 + Okapi BM25 Lexical + Neighbor Expansion
                                 + BAAI/bge-reranker-v2-m3 Cross-Encoder
  │
  ▼
[3. Attributed Composer]    ──► Topic prose + verbatim quotes / Citations API spans
  │                              └─► Python exact character-slice & SHA-1 check
  ▼
[4. NLI Entailment Verifier]──► Rejects dropped negations, scope drift & object mix-ups
  │                              └─► (Optional 1-round targeted evidence repair)
  ▼
Application Renderer        ──► Answer + deduplicated section links + span metadata
```

---

## Frozen 33-Case Benchmark Progression (`dataset-v3`)

Evaluated on `dataset-v3` (`33` frozen questions: `15` primary, `12` regression, `4` held-out fresh, `2` adversarial safety/prompt-injection cases).

### 1. Final Post-Review `$0` Portable Stack (Dec 21–23, HNSW + All Review Fixes)

Full end-to-end measurement (`eval_runs/2026-12-21-final-portable-measurement/comparison-report.json`) on `Harrier-0.6B` + `pgvector` HNSW (`iterative_scan = strict_order`) + Okapi BM25 + `BAAI/bge-reranker-v2-m3` + Cloudflare `Gemma 4 26B`, scored across all **5/5 Ragas metrics (`31/31` factual cases)** using the `$0` portable judge (`gemini-3.5-flash-lite` + local `Harrier-0.6B` embeddings):

| Metric | Dec 15 Pre-HNSW Baseline | Dec 21–23 Final (HNSW + Hardened) | Delta |
| :--- | :---: | :---: | :---: |
| **Complete Coverage (`33` cases)** | `31 / 33` (`93.9%`) | **`32 / 33` (`97.0%`)** *(ties Claude)* | **`+1` case** |
| **Critical Safety Defects** | `0` | **`0`** (`1` safe abstention) | — |
| **Deterministic Span Alignment** | `1.000` (`31/31`) | **`1.000` (`32/32`)** | `0.000` |
| **Median E2E Latency (`p90`)** | `48.65s` (`113.02s`) | **`36.92s` (`79.52s`)** | **`-24.1%` (`-29.6%`)** |
| **`database_search` p50 (`p90`)** | `~180–280 ms` *(seq scan)* | **`35.3 ms` (`192.1 ms`, `n=96`)** | **`~5–8×` faster** |
| **Cloudflare Neurons (`mean/case`)** | `8,292` (`251.3`) | **`7,528` (`228.1`)** | **`-9.2%`** |
| **Ragas `Faithfulness` / `Context Recall`** | `0.971` / `0.909` | **`0.989`** (`n=30`) / **`0.930`** (`n=31`) | **`+0.018` / `+0.022`** |
| **Ragas `Context Precision` / `Answer Relevancy` / `Factual Correctness`** | `—` / `0.865` / `0.563` | **`0.720`** (`n=31`) / **`0.850`** / **`0.517`** (`n=30`) | *full `31/31` baseline* |

### 2. Apples-to-Apples Same-Judge Controller Comparison (`claude-sonnet-4-6` Referee)

For strict cross-controller comparability without judge drift, all three controllers below were graded by the **exact same Ragas referee** (`claude-sonnet-4-6` + `text-embedding-3-small`, `scorer5`):

| Controller | Serving Stack | Cost / Query | Complete Coverage | Critical Defects | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Factual Correctness | Span Alignment |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`portable-attributed-v1`** *(Default)* | `Harrier-0.6B` + `Gemma 4 26B` (Cloudflare) | **`$0.000`** | **`32 / 33` (`97.0%`)**\* | **`0`** | **`0.982`** | **`0.791`** | `0.683` | **`0.925`** | **`0.579`** | **`1.000`** |
| `attributed-flow-v1` | OpenAI `3-small` + `Claude Sonnet 4.6 / Opus 4.8` | `$0.161` | **`32 / 33` (`97.0%`)** | **`0`** | **`0.985`** | **`0.792`** | **`0.708`** | `0.893` | `0.475` | **`1.000`** |
| `grounded-flow-v23` | OpenAI `3-small` + Extractive AST Catalog | `$0.155` | `26 / 33` (`78.8%`) | **`0`** | `0.980` | `0.668` | `0.692` | **`0.946`** | — | **`1.000`** |

\* *Dec 15 Sonnet-judged pass scored `31/33` (`n=29` answered factual cases); raising Stage-4 verifier `max_tokens` (`1280 -> 2560`) reached `32/33` on `fresh-editor-view-limit` and is verified end-to-end in the Dec 21–23 full run above (`eval_runs/2026-12-21-final-portable-measurement/`).*

---

## Key Empirical Engineering Findings

For the full before → after progression across every phase, see [`docs/engineering-progression.md`](docs/engineering-progression.md).

1. **7-Model Open-Weight Embedding Shootout ([`docs/open-weight-embedding-evaluation-report.md`](docs/open-weight-embedding-evaluation-report.md)):**
   Benchmarked 7 open-weight embedders (`11` configurations) on our actual chunked Anthropic corpus (`91` gold chunks across `33` cases). **`microsoft/harrier-oss-v1-0.6b` (`1024d`, MIT)** led at **`85.7%` (`78/91`) scoped `Recall@30`** (`72.6 ms` CPU query latency) and achieved **`87.9%` (`80/91`) Round-1 recall** across the full `76,778`-chunk sealed corpus — outperforming `Qwen3-Embedding-4B` (`81.3%`), `Qwen3-Embedding-0.6B` (`81.3%`), paid `openai/text-embedding-3-small` (`78.0%`), `Octen-0.6B` (`74.7%`), and `MongoDB/voyage-4-nano` (`72.5%`).
2. **Controlled GraphRAG Negative Ablation ([`docs/graph-utility-conclusion.md`](docs/graph-utility-conclusion.md)):**
   We built a versioned PostgreSQL entity-relation graph (`entities`, `relations`, quote-verified `evidence`, human/LLM `reviews`) and tested `vector` vs `graph` vs `hybrid` RRF against a **matched-budget degree-preserving shuffled-link null control**. On well-structured hierarchical API docs, heading-prefixed vector + lexical + neighbor retrieval matched or beat semantic graph traversal (`26/33` vs `25/33` in `v23`). Rather than forcing GraphRAG where empirical evidence disagreed, `vector` remains the default and `hybrid`/`graph` stay selectable for experimentation.
3. **Extractive vs. Attributed Generation:**
   Moving from `grounded-flow-v23`'s 1,000-line AST sentence/cell catalog to attributed generation + deterministic substring/offset verification jumped complete coverage from `26/33 -> 32/33` and `Answer Relevancy` from `0.668 -> 0.791` while preserving `0` critical defects and `1.000` span verification.

---

## Quickstart

### Option A: One-Command Container Run (Podman or Docker)

Download `rag_versions.dump` (`347 MB`) and `rag_versions.dump.sha256` from [Release `v1.0.0`](https://github.com/martinpetkov02/anthropic-docs-rag/releases/tag/v1.0.0) into `build/db-export/` (verify with `sha256sum -c build/db-export/rag_versions.dump.sha256`), then configure `.env` from `.env.example`:

```bash
cp .env.example .env
# Fill CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN (or GEMINI_API_KEY / Ollama settings) in .env
docker compose up --build
# Open http://127.0.0.1:8000
```

Both `microsoft/harrier-oss-v1-0.6b` and `BAAI/bge-reranker-v2-m3` are pinned by commit hash during `docker build` (`HF_HUB_OFFLINE=1` at runtime). The API runs as a single process (`--workers 1`) to share in-memory embedder, reranker, and BM25 structures (~1.5 GB steady-state RSS; allocate `>= 4 GB` RAM for container deployments).

### Option B: Local Development (macOS / Windows / Linux)

1. **PostgreSQL 15+ with `pgvector`:**
   Restore the compact `Harrier-0.6B` snapshot (or build from scratch with `scripts.init_db` + `scripts.index_docs`):
   ```bash
   createdb anthropic_docs_rag
   psql -d anthropic_docs_rag -c "CREATE EXTENSION IF NOT EXISTS vector;"
   pg_restore --no-owner --no-privileges --exit-on-error -d anthropic_docs_rag build/db-export/rag_versions.dump
   ```

2. **Python backend (`uv`) + React frontend:**
   ```bash
   uv sync --frozen --all-extras
   cd frontend && npm ci && npm run build && cd ..
   uv run uvicorn app.api:app --host 127.0.0.1 --port 8000
   ```

3. **Switching LLM Providers (`.env`):**
   - **Cloudflare Workers AI (`$0` default, ~45 queries/day free):**
     `RAG_ANSWER_POLICY=portable`, `RAG_PORTABLE_PROVIDER=cloudflare`, `RAG_PORTABLE_MODEL=@cf/google/gemma-4-26b-a4b-it`
   - **Google AI Studio Free Tier (`$0`, ~125 queries/day free):**
     `RAG_ANSWER_POLICY=portable`, `RAG_PORTABLE_PROVIDER=gemini`, `RAG_PORTABLE_MODEL=gemini-3.5-flash-lite`
   - **100% Local Offline via Ollama (e.g. `RTX 5070 12GB` or Apple Silicon):**
     `RAG_ANSWER_POLICY=portable`, `RAG_PORTABLE_PROVIDER=openai_compat`, `RAG_PORTABLE_MODEL=gemma4:12b`, `RAG_LLM_BASE_URL=http://localhost:11434/v1`
   - **Anthropic Citations API Reference:**
     `RAG_ANSWER_POLICY=attributed` (with `ANTHROPIC_API_KEY` + `OPENAI_API_KEY`)

---

## CLI, Validation & Offline Evaluation

```bash
# Ask a single question from the terminal
uv run python -m scripts.ask "What's the difference between extended thinking and adaptive thinking?"

# Run fast provider-free unit tests, runtime boundary checks, and secret/history audit
uv run pytest -q
uv run python -m scripts.validate_local --database
uv run python -m scripts.security_audit --history

# Run end-to-end Ragas evaluation using the $0 portable judge (Gemini or Ollama + local Harrier-0.6B)
uv run python -m scripts.eval_e2e --judge portable --limit 5
```

---

## Repository Structure

```text
app/
  api.py                 — FastAPI routes (/api/query, /api/query/stream SSE, /api/ready, /api/benchmark-summary) + SPA mount
  portable_agent.py      — Default $0 OpenAI-compatible 4-stage attributed controller + atom-exact quote slice/SHA-1 verifier
  attributed_agent.py    — Reference Anthropic Citations API 4-stage controller
  grounded_agent.py      — Shared retrieval planner/evidence store + v23 extractive baseline controller
  request_inventory.py   — Frozen 1-based word-span request decomposition
  retrieval.py           — Local CPU SentenceTransformer (Harrier-0.6B) / OpenAI query embedder + BGE cross-encoder reranker
  versioned_retrieval.py — Isolated corpus/bundle pgvector + lexical + graph RRF search
  serving_bundles.py     — Immutable sealed corpus/graph/bundle registry & channel activation
  metric_scoring.py      — Checkpointable Ragas scorer5 harness (Claude Sonnet & $0 portable Gemini/Ollama judges)
  security.py            — Bearer auth, RFC1918/CGNAT proxy-header trust boundary, rate limit & split CSP middleware
frontend/                — React 19 + TypeScript 7 + Vite 8 + Vanilla CSS single-page dashboard
scripts/                 — 13 canonical CLI tools (init_db, index_docs, manage_bundles, ask, chat, eval_e2e, validate_local, security_audit)
tests/                   — Fast provider-free pytest unit suite
docs/                    — Architecture specs, GraphRAG ablation report, embedding shootout & portable LLM benchmark reports
eval_runs/               — Frozen dataset-v3, calibration suites, and benchmark summary receipts
```

### Preserved Baselines & Legacy Modules

Two older subsystems are intentionally retained alongside the active `$0` `portable-attributed-v1` controller rather than deleted:

- **`grounded-flow-v23` (`app/grounded_agent.py` + `app/grounded_*.py`):** Kept both because it hosts shared retrieval planning, evidence-store, and verification primitives reused by `portable_agent.py` / `attributed_agent.py`, and so the `26/33 → 32/33` extractive-vs-attributed benchmark progression remains directly reproducible from the same repository.
- **Optional Graph & Legacy Retrieval (`app/graph_retrieval.py`, `app/graph_store.py`, `app/retrieval.search()`):** Retained so the controlled GraphRAG negative ablation (`vector` vs `graph` vs `hybrid` RRF) stays selectable and verifiable in code and in the UI's retrieval-mode switcher rather than becoming an unreproducible historical claim.
