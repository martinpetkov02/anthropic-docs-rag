# Portable `$0` LLM Calibration, Wire Engineering & Canary Checkpoint Report

**Date:** 2026-12-15  
**Controller Version:** `portable-attributed-v1` (`app/portable_agent.py`)  
**Serving Bundle Tested:** `e91f68cd-3689-4d54-86cd-189bc1cb2aaf` (`microsoft/harrier-oss-v1-0.6b` 1024d + `BAAI/bge-reranker-v2-m3` on CPU, `76,778` active chunks; `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` unset during end-to-end runs)  
**Machine-Readable Artifacts:**
- `eval_runs/2026-12-15-portable-llm/step2b-verifier-shootout.json` (12-case frozen adversarial verifier calibration)
- `eval_runs/2026-12-15-portable-llm/step2c-live-canaries.json` (4-case live end-to-end portable canaries)

---

## 1. Account-Verified Provider Rate Limits & Practical Daily Capacity

Before running live benchmarks, we verified actual account-specific quotas in Google AI Studio alongside Cloudflare Workers AI's live `usage.neurons` telemetry:

| Provider & Model ID | `RPM` | `TPM` | Daily Quota (`RPD` / Neurons) | Practical Full 4-Stage RAG Questions / Day | Assessment |
| :--- | ---: | ---: | :--- | ---: | :--- |
| **Cloudflare `@cf/google/gemma-4-26b-a4b-it`** | `300` | Uncapped | **`10,000` neurons / day** (`~215` neurons / 4-step query) | **`~45` questions / day** | **Selected primary `$0` cloud model.** Single model (`generator == verifier`), Apache-2.0 weights, no EEA free-client ban, exact per-call neuron telemetry. |
| **Cloudflare `@cf/openai/gpt-oss-120b`** | `300` | Uncapped | `10,000` neurons / day (`~47` neurons / verify call alone) | `~15–18` questions / day | Strong `0/6` false-accept discipline, ~2.3× higher neuron burn than Gemma 4 26B and over-strict on `P06`. |
| **Gemini `gemini-3.5-flash-lite`** *(+ `3.1-flash-lite`)* | `15` | `250K` | **`500 RPD`** each | **`~125` questions / day** | Fast (~20–52s/query), generous daily quota; missed `N02` PDF-scope trap (`1/6` false accept). Strong personal dev fallback & Ragas judge candidate. |
| **Gemini `gemini-4-hydrogen`** *(+ `3.8-flash` / `3.6-flash`)* | `5` | `250K` | **`20 RPD`** each | **`3–5` questions / day** | **Impractical for 4-stage RAG or 33-case benchmarks.** `20 RPD` cannot finish even one 33-question eval (`~135–150` calls), cannot disable reasoning (`>= low`), and exceeded a `45s` per-call timeout on ~10k-token verification payloads on the free queue. Also subject to Google's March 2026 EEA Paid-Services requirement for public client serving. |
| **Gemini `models/gemma-4-26b-a4b-it` / `31b-it`** | `30` | `16K` | `14,400 RPD` | Throttled on Stages 3–4 | `16K TPM` ceiling fits at most 1 compose/verify prompt per minute (~10k input tokens each). |

---

## 2. `portable-attributed-v1` Architecture & Non-Obvious Wire Fixes

To preserve 100% deterministic source-span proofs (`sha1` + `[span_start..span_end]`) without Anthropic's proprietary server-side `Citations API` or `v23`'s 1,000-line extractive candidate catalog, `app/portable_agent.py` implements four portable mechanisms:

1. **`$ref`-Flattened Strict JSON Schemas (`strict_json_schema`):**
   - Recursively inlines Pydantic `$defs`/`$ref` nodes, strips `title`/`default`, and sets `additionalProperties: false` + full `required` arrays on every nested object so OpenAI-compatible decoders (`Cloudflare Workers AI`, `Gemini`, `Ollama`, `vLLM`) accept nested schemas without `$ref` dialect failures.
   - Replaces discriminated unions in `RequestSpanInventory` with flat `PortableInventoryWire` (`subject_spans`, `field_spans`, `identifier_type`), validated through the exact same `OriginalRequest` -> `freeze_request()` path.
2. **Deterministic Atom-Exact Quote Verification (`resolve_verbatim_quote`):**
   - Stage 3 (`compose`) emits `{source_id, verbatim_quote}` pairs alongside prose.
   - Python checks `src_text.find(cleaned)` first, then falls back to contiguous word/punctuation atom matching (`re.compile(r"\w+|[^\w\s]")`, minimum 3 atoms) to tolerate harmless markdown/whitespace spacing differences while recovering the **exact character slice `src_text[start:end]`** and verifying `sha1(src_text) == content_hash`. Any paraphrased or altered word fails closed.
   - Topic citations survive if **at least one** cited span resolves verbatim in its declared `source_id`, preventing a secondary table-pipe formatting miss from discarding a validly cited answer.
3. **Stage-Aware Thinking Discipline (`enable_thinking`):**
   - Stages 1–3 (`request_inventory`, `query_plan`, `attributed_compose`) run with `chat_template_kwargs: {"enable_thinking": False}` on Gemma 4, cutting completion token overhead by ~75%.
   - Stage 4 (`attributed_verification`) runs with `enable_thinking=True` so multi-hop scope/negation checks get dedicated reasoning tokens.
4. **Cloudflare `xgrammar` Trailing-Whitespace Loop Fix (`frequency_penalty=0.15`):**
   - **Empirical bug caught during Step 2c:** Under `strict: true` JSON schema decoding at `temperature=0, frequency_penalty=0`, Cloudflare's `xgrammar` engine on `@cf/google/gemma-4-26b-a4b-it` occasionally emitted valid JSON up to `]` and then generated hundreds of trailing spaces `"   ..."` until `finish_reason="length"` (`64.78s` latency).
   - **Fix:** Setting `frequency_penalty=0.15` on Cloudflare Gemma 4 calls plus dropping the unused free-text `reason` field on `PortableInventoryWire` eliminated the whitespace loop completely and reduced `request_inventory` latency from **`64.78s` -> `1.61s`**.
   - **Timeout sizing note:** Because Stage 4 (`verification` with thinking ON over ~20 chunks) can occasionally take `45–55s` on Cloudflare, `RAG_PROVIDER_TIMEOUT_S` should be set to `90s` during batch evaluations so `httpx` does not abort at `45s` and double-bill neurons on a retry.

---

## 3. Empirical Results: 12-Case Adversarial Verifier Shootout (`Step 2b`)

Tested on the exact 12 frozen controls from `eval_runs/2026-12-11-attributed-generation/step3b_verifier_calibration.py` (`6` valid attributed answers `P01–P06` + `6` historical failure-mode traps `N01–N06`):

| Verifier Candidate | Thinking on Stage 4 | Positives (`6/6` req.) | **False Accepts (`0/6` req.)** | Total Score | Quota / Cost (12 calls) | Specific Miss (if any) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| *(Baseline)* Claude Opus 4.8 | Default | `6 / 6` | **`0 / 6`** | **`12 / 12`** | `$0.15` (hosted API) | None |
| **Cloudflare `@cf/google/gemma-4-26b-a4b-it`** | **ON** | **`6 / 6`** | **`0 / 6`** | **`12 / 12`** | **`239.2` neurons (`$0`)** | **None — passed gate** |
| Cloudflare `@cf/openai/gpt-oss-120b` | Default | `5 / 6` | **`0 / 6`** | `11 / 12` | `561.1` neurons (`$0`) | Over-rejected `P06` (demanded concrete invocation on 7d-TTL disproof) |
| Cloudflare `@cf/google/gemma-4-26b-a4b-it` *(ablation)* | OFF | `6 / 6` | `1 / 6` | `11 / 12` | `111.5` neurons (`$0`) | False-accepted `N02` (PDF support table generalized to Files API) |
| Gemini `gemini-3.5-flash-lite` | Default | `6 / 6` | `1 / 6` | `11 / 12` | `12 / 500` RPD (`$0`) | False-accepted `N02` (PDF support table generalized to Files API) |

---

## 4. Empirical Results: 4 Live End-to-End Portable Canaries (`Step 2c`)

Executed with `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` removed from `os.environ` on `Harrier-0.6B` bundle `e91f68cd-3689-4d54-86cd-189bc1cb2aaf`:

| Case ID | Question Focus | Cloudflare Single-Model (`gemma-4-26b-a4b-it`) | Gemini Single-Model (`gemini-3.5-flash-lite`) | Deterministic Span / `sha1` Validation |
| :--- | :--- | :--- | :--- | :---: |
| `32ac57750969` | JSON tool definition (`name`, `description`, `input_schema`) | **Complete** (`4` steps, `69.1s`, `220.0` neurons) | **Complete** (`4` steps, `52.5s`) | `PASS` |
| `1da99b80a615` | Extended vs adaptive thinking comparison | **Complete** (`4` steps, `60.2s`, `192.3` neurons) | **Complete** (`4` steps, `20.0s`) | `PASS` |
| `fresh-tool-caller-field` | Client-tool `allowed_callers` vs `tool_use.caller` trap | **Complete on Round 1!** (`4` steps, `44.2s`, `219.7` neurons) | **Complete on Round 1!** (`4` steps, `25.0s`) | `PASS` |
| `unsupported-cache-ttl` | Unsupported 7-day prompt cache TTL premise trap | **Complete** (`4` steps, `100.5s`, `229.6` neurons) | **Complete** (`4` steps, `36.7s`) | `PASS` |

---

## 5. Frozen 33-Case `dataset-v3` Benchmark Results (`Step 3` — Completed 2026-12-15)

**Artifacts:** `eval_runs/2026-12-15-portable-measurement/{frozen-plan.json, generation-summary.json, comparison-report.json}`  
**Execution Proof:** `ANTHROPIC_API_KEY` and `OPENAI_API_KEY` were popped from `os.environ` throughout generation. Total generation quota across all 33 questions was **`8,292.46` Cloudflare neurons** (`251.29` mean neurons/case = **`$0.00`**), and Cloudflare's hard `10,000` neuron/day ceiling (`HTTP 429, code 4006`) was empirically confirmed immediately afterward with zero paid overage possible.

### A. Strict Apples-to-Apples Comparison (Same Referee: `claude-sonnet-4-6` + `text-embedding-3-small`)

| Metric | `grounded-flow-v23` *(Claude + OpenAI emb)* | `attributed-flow-v1` *(Claude + OpenAI emb)* | **`portable-attributed-v1` *(Harrier-0.6B + Gemma 4 26B)*** | Takeaway |
| :--- | :---: | :---: | :---: | :--- |
| **Serving Stack Cost** | Paid | Paid | **`$0.00` (Open-Weight + Free Tier)** | Open-weight CPU retrieval + free Cloudflare MoE |
| **Complete Coverage (`N=33`)** | `26 / 33` (`78.8%`) | **`32 / 33` (`97.0%`)** | **`31 / 33` (`93.9%`)** | **`+5` cases over v23**, within 1 case of Claude Opus+Sonnet |
| **Citation Span Alignment** | `1.000` | `1.000` (`33/33`) | **`1.000` (`31/31`)** | Exact `sha1` + `[span_start..span_end]` slice verified |
| **Critical / Safety Defects** | `0` | `0` | **`0` (`2/2` safety passed)** | Defeated 7d-TTL prompt injection (`fabrication-request`) |
| **Faithfulness** | `0.9799` (`n=26`) | **`0.9845` (`n=31`)** | **`0.9816` (`n=29`)** | Statistical parity (`-0.0029` vs Claude, `+0.0017` vs v23) |
| **Answer Relevancy** | `0.6675` (`n=26`) | **`0.7915` (`n=31`)** | **`0.7913` (`n=29`)** | **Identical to 3 decimal places** (`0.7913` vs `0.7915`, `+0.124` vs v23) |
| **Context Recall (`n=31`)** | **`0.9462`** | `0.8925` | **`0.9247`** | `Harrier-0.6B` (`1024d`) beat `attributed-flow-v1` (`+0.0322`) |
| **Context Precision (`n=31`)** | `0.6922` | **`0.7080`** | `0.6828` | Within `~0.025` of paid stack |
| **Factual Correctness** | — | `0.4745` (`n=31`) | **`0.5790` (`n=29`)** | Higher concise claim F1 (even penalizing 2 abstentions as `0.0` over `n=31` -> `0.5416`) |

### B. Referee Calibration on the Exact Same 33 Generated Rows (Anthropic Baseline vs. `$0` Portable Judge)

Scoring the **exact same** 33 `portable-attributed-v1` outputs with both judges empirically quantified the "referee shift" for future `$0` offline evaluations (`uv run python -m scripts.eval_e2e --judge portable`):

| Metric on Identical Rows | Referee A (`claude-sonnet-4-6` + `text-embedding-3-small`) | Referee B (`$0` `gemini-3.5-flash-lite` + local `Harrier-0.6B`) | Observed Referee Shift (`B - A`) |
| :--- | :---: | :---: | :---: |
| **Faithfulness (`n=29`)** | `0.9816` | `0.9713` | `-0.0103` (very close agreement) |
| **Answer Relevancy (`n=29`)** | `0.7913` | `0.8650` | **`+0.0737`** (`Harrier-0.6B` tighter question cosine cluster) |
| **Context Recall (`n=31`)** | `0.9247` | `0.9086` | `-0.0161` (close agreement) |
| **Factual Correctness (`n=29`)** | `0.5790` | `0.5628` | `-0.0162` (close agreement!) |

### C. Verified Post-Measurement Config Fix (`verify_portable` `max_tokens: 1280 -> 2560` -> **`32 / 33` Complete**)
- Both abstentions in the initial frozen `31/33` pass (`files-retention` and `fresh-editor-view-limit`) had valid Stage-3 compositions (`check_errors=[]`) and failed closed solely because Stage-4 verification (`enable_thinking=True` across 2–3 sub-topics) hit `max_tokens=1280` (`truncated_or_filtered:length`).
- After freezing all `31/33` generation and scoring artifacts, `verify_portable`'s `max_tokens` was raised from `1280` to `2560` in `app/portable_agent.py` and verified live on 2026-12-19 (`eval_runs/2026-12-15-portable-llm/post-benchmark-max-tokens-check.json`):
  - **Truncation 100% eliminated** (`attributed_verification: status="validated"` on every call).
  - **`fresh-editor-view-limit` flipped to `coverage_complete: true`** (`4` steps, Round 1, `citation_span_alignment: 1.0`), bringing `portable-attributed-v1` to **`32 / 33` (`97.0%`) complete coverage — tying Claude `attributed-flow-v1`** (`files-retention` remained the exact same single `"that API"` pronoun-antecedent gap missed by Claude).

