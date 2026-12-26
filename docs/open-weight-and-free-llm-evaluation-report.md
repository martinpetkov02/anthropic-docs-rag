# Open-Weight & Free-Tier LLM Evaluation Report for `anthropic-docs-rag`

**Date:** 2026-12-14 *(Updated 2026-12-15 with live empirical calibration & canary results — see [`docs/portable-llm-calibration-and-canary-report.md`](portable-llm-calibration-and-canary-report.md) and [`docs/track-a-free-cloud-llm-report-2026-12-15.md`](track-a-free-cloud-llm-report-2026-12-15.md))*  
**Purpose:** Live-sourced decision brief for adding a **$0, vendor-independent portable LLM pipeline** alongside the benchmarked Anthropic `attributed-flow-v1` runtime.  
**Primary Sources (queried live 2026-12-14):**
- Google Gemini Developer API docs (`ai.google.dev/gemini-api/docs/{models,pricing,rate-limits,openai}`)
- GroqCloud docs (`console.groq.com/docs/{models,rate-limits}`)
- OpenRouter Models API (`openrouter.ai/api/v1/models`)
- Ollama Library (`ollama.com/library/{qwen4,qwen3.8,qwen3.6,qwen3.5,gemma4,nemotron-3.5-lightning,gpt-oss}`)
- Hugging Face Hub REST API (`huggingface.co/api/models`, sorted by downloads and trending score)

**Non-destructive migration rule:** Existing corpora (`0e3d8e0f-…`), bundles (`54643d43-…`), `grounded-flow-v23`, and Anthropic `attributed-flow-v1` code/receipts **must remain untouched and selectable** until the new stack is verified end-to-end for quality and reliability.

---

## 1. What LLM Roles Exist in `anthropic-docs-rag`?

Every user query in `attributed-flow-v1` runs up to **4 LLM calls (6 max with 1 repair)** across **3 distinct functional roles**:

| Stage / Role | Current Model | Input / Output Size | Technical Requirements |
| :--- | :--- | :--- | :--- |
| **1. `request_inventory`** | `claude-opus-4-8` | ~500 in / ~250 out | **Strict structured JSON / tool output.** Extracts 1-based word index spans `(first_word, last_word)` and `kind` (`lookup`, `comparison`, `procedure`, `configuration`, `identifier`) without paraphrasing. |
| **2a. `query_plan`** | `claude-sonnet-4-6` | ~600 in / ~150 out | **Structured JSON.** Generates 1–3 search queries and routes `scope_key` (`guide`, `reference`, `mixed`). |
| **2b. `compose` (Generation)** | `claude-sonnet-4-6` | **~8,000–10,000 in** / ~400 out | **Long-context synthesis + exact citation grounding.** Reads up to ~28k chars of retrieved chunks and writes fluent prose/code per `[[F1]]` topic without inventing facts. |
| **3. `verification` (Entailment Audit)** | `claude-opus-4-8` | **~8,000–10,000 in** / ~200 out | **High-precision NLI + structured JSON (`AttributedAudit`).** Rejects dropped negations (`not`), sub-feature scope narrowing (PDF vs Files API), and near-miss object fields (`caller` vs `allowed_callers`). |
| *(Offline only: Ragas Judge)* | `claude-sonnet-4-6` | ~2,000–8,000 in | Used only during benchmark runs (`app/metric_scoring.py`), never on live user queries. |

**Key sizing constraint:** A single RAG question sends **~18,000–22,000 total input tokens** across `compose` + `verification`. Any free API tier with a low per-minute token ceiling (such as `<15,000 TPM`) will fail with `429 Too Many Requests` on a single query.

---

## 2. Executive Summary & Recommendations

Build **one unified OpenAI-compatible attributed pipeline (`portable-attributed-v1`)** that pairs structured JSON outputs (`response_format` / tool calling) with **deterministic Python substring-quote verification** (`quote in chunk["text"]` + `sha1`). Because Google Gemini AI Studio, OpenRouter, and Ollama all expose OpenAI-compatible `/v1/chat/completions` endpoints, the exact same code runs in the cloud for $0 AND 100% locally on your Windows PC:

1. **Best $0 Hosted Cloud API (works on any laptop + Hugging Face Spaces, no credit card):**
   - **Primary pick (~90% confidence):** **Google Gemini Developer API (Free Tier)** via its official OpenAI-compatible endpoint (`https://generativelanguage.googleapis.com/v1beta/openai/`):
     - **`gemini-4-hydrogen`** (`Gemini 4 Hydrogen`, 1M context, **Free of charge** on Free Tier, native Pydantic `chat.completions.parse` structured outputs & configurable `reasoning_effort`).
     - **`gemini-3.8-flash`** (`Gemini 3.8 Flash`, 1M context, **Free of charge** on Free Tier — flagship Flash model replacing deprecated `gemini-2.5-pro`).
     - *Note:* `gemini-2.5-flash` and `gemini-2.5-pro` are officially **deprecated** as of late 2026; `gemini-4-carbon` and `gemini-4-neon` are Paid-only. Free-tier prompts may be used by Google to improve products (safe here because our corpus is public Anthropic documentation).
   - **Secondary $0 Cloud Fallback:** **OpenRouter `:free` endpoints** (`https://openrouter.ai/api/v1`):
     - Top verified free models with `tools` + `structured_outputs` (live API check 2026-12-14): **`z-ai/glm-5.3:free`** (`1M` ctx), **`meta/muse-ember-1.1:free`** (`1M` ctx), **`google/gemma-4-31b-it:free`** (`262K` ctx), and **`google/gemma-4-26b-a4b-it:free`** (`262K` ctx).
   - **Provider to AVOID on Free Plan:** **Groq Free Tier** — live docs (`console.groq.com/docs/rate-limits`) cap Free Plan models (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) at **`8,000 TPM` and `100 RPD`**, which is too small for ~10k-token RAG compose/verify prompts (`llama-3.3-70b-versatile` is also no longer on the self-serve Free table).

2. **Best $0 Local Open-Weight Models (100% offline via Ollama on your Windows PC: `Ryzen 7 7700` + `RTX 5070 12GB GDDR7` + `32GB DDR5-6000`):**
   - **Fastest 100%-in-VRAM tier (`<= 8.5 GB` weights — leaves ~3.5–4 GB VRAM for `16k–32k` KV cache -> ~70–130 tok/s):**
     1. **`gemma4:12b`** *(7.7–8.0 GB, 256K ctx, native `system` role, `tools`, configurable thinking)* — Sweet-spot dense 12B model fitting completely inside 12 GB GDDR7.
     2. **`qwen3.5:9b`** *(6.6–7.6 GB, 256K ctx, `tools` + `thinking`)* — Fastest high-headroom fit on 12 GB VRAM alongside local embeddings/reranker.
   - **Highest-Intelligence Hybrid MoE tier (`14–23 GB` weights, `3B–4B` active params — `RTX 5070` + `DDR5-6000` partial offload -> ~25–50 tok/s):**
     1. **`gemma4:26b` (`26B-A4B` MoE)** *(16–19 GB, 3.8B active, 256K ctx — 82.6% MMLU-Pro, 88.3% AIME26, 77.1% LiveCodeBench v6)* — Frontier-near reasoning while activating only 3.8B parameters per token.
     2. **`gpt-oss:20b`** *(14 GB MXFP4, Apache 2.0, 128K ctx, native `tools` + structured outputs)* — Overflows 12 GB VRAM by only ~2–3 GB; strong structured-output fidelity.
     3. **`qwen3.6:35b` (`35B-A3B` MoE, 23 GB)** or **`nemotron-3.5-lightning:30b` (`30B-A3B` MoE, 19 GB, 1M ctx)** — Built specifically for low-latency agentic execution; NVIDIA also ships native Blackwell **`NVFP4`** checkpoints (`nvidia/Gemma-4-26B-A4B-NVFP4`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`) matching your RTX 5070's FP4 Tensor Cores.

---

## 3. Live Comparison Tables (Verified 2026-12-14)

### A. Free-Tier Hosted Cloud LLM APIs ($0, No Credit Card)

| Provider & Endpoint | Free-Tier Models (Verified Live) | Context | Structured Outputs / Tools | Free Rate Limits | Verdict for `anthropic-docs-rag` |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Google Gemini API** (`generativelanguage.googleapis.com/v1beta/openai/`) | **`gemini-4-hydrogen`**, **`gemini-3.8-flash`**, `gemini-3.5-flash-lite` | **1M** | **Yes** (`chat.completions.parse` + `tools`) | Project-level RPM/TPM/RPD (comfortable for interactive & 33-case evals; logs used to improve Google products on Free tier) | **#1 Cloud Pick** — Modern Dec 2026 frontier-class models, 1M context easily handles 28k-char chunks, official OpenAI SDK compatibility. |
| **OpenRouter** (`openrouter.ai/api/v1`) | **`z-ai/glm-5.3:free`**, **`meta/muse-ember-1.1:free`**, **`google/gemma-4-31b-it:free`**, `nvidia/nemotron-3-ultra-550b-a55b:free` | **256K–1M** | **Yes** (`structured_outputs` + `tools`) | Shared free pool (~20 RPM / daily cap; occasional queue spikes) | **#2 Cloud Fallback / Cross-Family Verifier** — Great for pairing a second model family as verifier without a second SDK. |
| **GroqCloud** (`api.groq.com/openai/v1`) | `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b` | 131K | Yes | **`8K TPM`**, `10 RPM`, `100 RPD` on Free Plan | **Skip for full RAG compose/verify** — `8,000 TPM` ceiling breaks on ~10k-token context prompts (usable only for tiny `request_inventory` / `query_plan` calls). |

### B. Local Open-Weight Models Mapped to Your Hardware (`RTX 5070 12GB GDDR7` + `32GB DDR5-6000` & Current `48GB M4 Pro` Mac)

| Ollama / HF Model | Arch & Active Params | Disk / Q4 RAM | Context | License | Fit on `RTX 5070 (12GB) + 32GB DDR5` | Fit on Current `M4 Pro (48GB)` | Notes for RAG Compose + Verify |
| :--- | :---: | :---: | :---: | :--- | :--- | :--- | :--- |
| **`gemma4:12b`** | Dense 12B | **7.7–8.0 GB** | 256K | Gemma | **100% in VRAM** (~80+ tok/s) | Easy (Unified RAM) | Native `system` role + `tools` + thinking toggle; `76.7%` IFBench, `60.0%` LongBench v2 — best pure-VRAM RAG fit. |
| **`openbmb/MiniCPM5-15B-A2.5B`** *(HF GGUF `Q4_K_M`)* | **MoE 15B (`2.5B` active)** | **9.12 GB** | 524K *(~8–12K practical on 12GB)* | **Apache-2.0** | **100% in VRAM at `<=8–12K` ctx** | Easy | **#1 sub-20B coding/math** (`82.1%` LiveCodeBench v6, `95.8%` AIME26), but trails Gemma 4 on `IFBench` (`64.3%` vs `76.7–83.7%`) and `LongBench v2` (`51.1%` vs `60.0%`), with tight 12GB VRAM headroom on ~10k-token RAG prompts. |
| **`qwen3.5:9b`** | Hybrid 9B | **6.6–7.6 GB** | 256K | Apache-2.0 / Qwen | **100% in VRAM** (~100+ tok/s) | Easy | Leaves ~4.5 GB VRAM free; ideal fast composer/planner + vision. |
| **`gpt-oss:20b`** | MoE 20B (MXFP4) | **14 GB** | 128K | **Apache-2.0** | **Mostly VRAM + ~3 GB DDR5** (~45+ tok/s) | Easy | Strong OpenAI-style structured JSON & tool schemas; configurable `reasoning_effort`. |
| **`gemma4:26b`** | **MoE 25.2B (`3.8B` active)** | **16–19 GB** | 256K | Gemma | **VRAM + DDR5 MoE split** (~35–50 tok/s) | Easy | Near-31B reasoning (`82.6%` MMLU-Pro) at 4B compute cost per token. |
| **`nemotron-3.5-lightning:30b`** | **MoE 30B (`3B` active)** | **19 GB** | **1M** | NVIDIA Open | **VRAM + DDR5 MoE split** (or native Blackwell `NVFP4`) | Easy | Built for structured extraction, policy checking & fast agent loops. |
| **`qwen3.6:35b`** | **MoE 35B (`3B` active)** | **23 GB** | 256K | Apache-2.0 | Tight in 32GB Windows RAM alongside OS + DB; run on CPU+GPU only when browser/Docker light | Easy | Strong coding/reasoning; tight once Windows + Postgres + reranker take ~10 GB RAM. |
| `qwen3.8:27b` / `gemma4:31b` | **Dense 27B–31B** | 18–20 GB | 256K | Open | **Slow (~5–8 tok/s)** — dense layers spilled to DDR5 bottleneck every token | Good on 48GB M4 Pro (~18–22 tok/s) | Great for testing on the 48GB Mac now, **prefer MoE (`26B-A4B`) or `12B` on the 12GB RTX 5070**. |
| `qwen4:35b-a3b` | MoE 35B (`3B` active) | **36–37 GB** | 1M | Apache-2.0 | **Does NOT fit 32GB RAM** (standard Ollama Q4 tag is 37 GB; requires 3.5-bit community GGUF ~11 GB) | Fits tightly on 48GB Mac | Newest Dec 2026 Qwen4 release, but default 37 GB tag exceeds 32 GB Windows RAM. |

---

## 4. How Attributed Citations Work Without Anthropic's Proprietary `Citations API`

Anthropic's server-side `document` block `char_location` citations only exist on Claude. To keep **100% deterministic source-span integrity (`sha1` + `[span_start..span_end]`)** on Gemini, OpenRouter, and Ollama without re-introducing v23's 1,000-line candidate catalog:

1. **Structured Attribution Output (`compose` stage):**
   The composer returns structured JSON (supported natively by `gemini-4-hydrogen`, `gemini-3.8-flash`, `gpt-oss:20b`, `gemma4`, and `qwen3.5`) containing per-topic `{ topic_id, status: "answered" | "unknown", prose, citations: [{ source_id: "S1", verbatim_quote: "..." }] }`.
2. **Deterministic Python Span Finder (0 LLM calls, fail-closed):**
   - First checks exact substring `chunk["text"].find(verbatim_quote)` -> recovers exact `(span_start, span_end)` and verifies `sha1(chunk["text"]) == content_hash`.
   - If whitespace/newline normalization differs slightly (`\r\n` vs `\n` or collapsed spaces), maps normalized token offsets back to the **exact character slice `(span_start, span_end)` in `chunk["text"]`** — and **rejects** any quote whose words do not appear contiguously and verbatim in `S1`!
3. **Same Strict NLI Entailment Audit (`verification` stage):**
   - Verifies that `prose` is strictly entailed by the resolved `chunk["text"][span_start:span_end]` spans within their `heading_path` scope (catching dropped `"not"`, PDF-vs-Files-API scope narrowing, and `caller` vs `allowed_callers` object mismatches).
   - Produces the **exact same `VerifiedSelection` / `ApprovedEvidence` / `QueryResponse` objects** — so the React dashboard's `Verified Cited Spans` inspector (`chars [start..end]`, `sha1`, external links) works identically with **zero frontend changes**!

---

## 5. Recommended Non-Destructive Execution Plan

1. **Keep everything existing untouched:**
   - Sealed corpus `0e3d8e0f-…` (OpenAI 1536d), bundle `54643d43-…`, `grounded-flow-v23`, and Anthropic `attributed-flow-v1` stay intact and selectable.
2. **Step 1 — Embedding Selection & Additive Corpus (`$0`, local MPS on this M4 Pro):**
   - Per `docs/open-weight-embedding-evaluation-report.md`, run a fast local retrieval A/B check between **`Qwen/Qwen3-Embedding-0.6B`** (`1024d`, Apache 2.0, `trust_remote_code=False`) and **`Octen/Octen-Embedding-0.6B`** (or go straight with `Qwen/Qwen3-Embedding-0.6B`), then index the active chunks into a **new additive `rag_versions` corpus + bundle** (leaving `0e3d8e0f-…` untouched) and compare 33-case recall against `text-embedding-3-small`.
   - Note on Windows PC VRAM sharing: running `Qwen3-Embedding-0.6B` + `bge-reranker-v2-m3` on CPU (`RAG_RETRIEVAL_DEVICE=cpu` on your 8-core `Ryzen 7 7700`, `<150 ms`/query) leaves **100% of your `12 GB RTX 5070` VRAM dedicated to Ollama**!
3. **Step 2 — OpenAI-Compatible `portable-attributed-v1` Adapter (`$0`):**
   - Implement the OpenAI-compatible provider path (`RAG_ANSWER_POLICY=portable` or `RAG_LLM_PROVIDER=openai_compat`, keeping `anthropic` intact) supporting **Google Gemini Free Tier (`gemini-4-hydrogen` / `gemini-3.8-flash`)**, **OpenRouter `:free`**, and **local `Ollama` (`gemma4:12b` / `gemma4:26b` / `qwen3.5:9b`)**.
4. **Step 3 — Calibrate & Compare Side-by-Side (`$0`):**
   - Run the exact same **12-case adversarial verifier calibration** (`step3b`) + **live canaries / 33-case benchmark** on the free stack and compare directly against Anthropic `attributed-flow-v1` (`32/33`, `0.985` Faithfulness, `0.792` AR) before promoting or retiring anything.
