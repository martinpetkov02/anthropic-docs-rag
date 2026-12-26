# Track A: $0 hosted cloud LLM decision report

**Research date: 15 December 2026.** Official documentation and public APIs were retrieved live on this date. This is a research recommendation, not an inference benchmark or deployment approval.

## 1. Decision

**Best recurring-$0 candidate: Cloudflare Workers AI.** Start qualification with `@cf/openai/gpt-oss-120b` for all four stages; the preferred quota-efficient serving configuration, if it passes the same quality gates, is `@cf/google/gemma-4-26b-a4b-it` for inventory, planning and composition plus `@cf/openai/gpt-oss-120b` for verification. Both are listed without the paid-model gate. Their advertised context windows accommodate the workload. Cloudflare supplies 10,000 free neurons/day, not unlimited inference. [C1–C7]

**Independent-provider fallback candidate: OpenRouter `meta/muse-ember-1.1:free`.** It has schema-support metadata and two relatively healthy free endpoints in the live snapshot. It is limited to **50 calls/day at $0**, shared across free models. Its operational free-variant documentation conflicts with a general prepaid-credit statement in its Terms; clarify that conflict and prove actual no-card access before activating it. Do not substitute GLM 5.3 solely because it sounds stronger: its sole free endpoint reported poor one-day uptime. [O1–O7]

**Cross-family offline Ragas judge: Cohere Trial `command-a-plus-05-2026`.** Its documented trial limit is 20 RPM and 1,000 calls/month; its live model listing gives 128K context and its compatibility API documents schema output. Use it for development evaluation, not as an assumed production-serving entitlement. Signup/card/region eligibility still needs confirmation on the author's account. [H1–H5]

**No audited option establishes the entire requested promise: a no-card, always-on hosted Python RAG application with guaranteed availability and baseline-level correctness, indefinitely, for $0.** Cloud API access can remove the dependency on the personal PC. Hosting, database capacity, semantic correctness and quota exhaustion remain separate constraints. In particular, current Hugging Face documentation says new Docker Spaces require a paid plan, and free hardware sleeps. [F1]

Confidence: **high (~95%)** in the documented exclusions and quota arithmetic; **moderate (~75%)** that Cloudflare is the best first qualification target; **unestablished** that any replacement matches the Claude baseline's faithfulness and difficult entailment decisions.

## 2. Scope and evidence standard

- Application, database, `.env` and evaluation artifacts were not modified. No account was created, payment method attached, paid inference performed, or authenticated inference benchmark run.
- Project requirements come from `docs/track-a-free-cloud-llm-research-handoff.md`. Read-only inspection covered `app/attributed_agent.py`, `app/request_inventory.py`, `app/metric_scoring.py` and `app/config.py`.
- Preserve `attributed-flow-v1`: 33 questions, 32/33 complete, Faithfulness 0.9845, Answer Relevancy 0.7915, zero critical defects, as recorded in the handoff. A portable replacement must have its own version and results.
- Harrier embeddings (`microsoft/harrier-oss-v1-0.6b`, 1024d) and the CPU reranker are settled inputs, not recommendations reopened by this report.
- **Catalog-listed** means a live official catalog or documentation lists the model. It does not prove successful inference, free-account entitlement, schema enforcement, latency or correctness.
- **NP** means not publicly established in the retrieved evidence. It does **not** mean unlimited. **N/A** means no applicable free API service exists.
- Context is a model/endpoint limit; input must leave room for instructions, schema, conversation, completion and reasoning as applicable. A null `max_prompt_tokens` or `per_request_limits` field is not proof of unrestricted input.
- No comparable, live official IFBench/LongBench results for these exact hosted free endpoints were established. This ranking therefore prioritizes access, context, schema interfaces, quota and observed endpoint availability—not invented benchmark scores or parameter-count-based quality claims.

## 3. Provider and free-access table

### 3.1 Recurring free or development-evaluation candidates

| Provider / exact model IDs | Documented context; effective free input evidence | Free RPM / TPM / RPD and other quota | Card required? | EU/EEA and use restrictions | OpenAI-compatible base URL | Structured output evidence |
| --- | --- | --- | --- | --- | --- | --- |
| **Cloudflare** `@cf/openai/gpt-oss-120b` | 128,000 context; no separate 4K/8K free prompt cap documented; actual 12K request still needs smoke test | 300 RPM default text generation; TPM and fixed RPD NP; **10,000 neurons/day account allowance** | **No paid method documented for this model**; free REST onboarding requires account + token, not billing; signup not exercised | No Gemini-style EEA paid-only clause found in audited Workers AI docs; not an EU-residency guarantee | `https://api.cloudflare.com/client/v4/accounts/{ACCOUNT_ID}/ai/v1` | Model input schema includes `response_format` / JSON schema; generic JSON-mode support list does not name it, so exact enforcement is a qualification gate [C1–C6] |
| **Cloudflare** `@cf/google/gemma-4-26b-a4b-it` | **256,000** on this provider's model page; do not substitute OpenRouter's 262,144 value | Same account allowance and default 300 RPM; TPM/RPD NP | **No paid method documented for this model** | Cloudflare terms + model license; official Gemma 4 license page is Apache 2.0, not Gemini Developer API terms | Same Cloudflare URL | Raw input schema explicitly accepts standard `json_schema` envelope and `strict`; generic JSON-mode list omits this newer model [C1–C3, C7–C9] |
| **Cloudflare** `@cf/qwen/qwen3.8-27b` | 262,144 context; separate free input cap NP | Same allowance / 300 RPM; TPM/RPD NP; much higher output-neuron cost | **No paid method documented for this model** | Same Cloudflare qualification; residency NP | Same Cloudflare URL | Raw schema accepts `json_schema`, `strict`, tools; actual constrained output not tested [C1–C3, C10–C11] |
| **Cloudflare** `@cf/meta/llama-3.3-70b-instruct-fp8-fast` | **24,000**, not 128K on this endpoint; still sufficient for an 8K–12K call with sensible reserve | Same allowance / 300 RPM; TPM/RPD NP | **No paid method documented for this model** | Same Cloudflare qualification; review model license | Same Cloudflare URL | Explicitly listed on generic JSON-mode page; documented schema failure must be handled [C6, C12] |
| **OpenRouter** `meta/muse-ember-1.1:free`, `z-ai/glm-5.3:free` | Both 1,048,576 catalog context; endpoint `max_prompt_tokens=null`, catalog `per_request_limits=null`; actual free input ceiling NP | **20 RPM / TPM NP / 50 RPD** for $0 account. Shared daily free-model counter, not 50/model | **No according to specific free-variant/limit docs; Terms conflict unresolved** | No blanket EEA free-use ban found; upstream terms apply. EU in-region routing requires Business/Enterprise | `https://openrouter.ai/api/v1` | Both advertise `structured_outputs`, `response_format`, tools; enforcement is endpoint-specific, not guaranteed just by `strict=true` [O1–O8] |
| **Gemini** `gemini-4-hydrogen` | **1,048,576 unified input+output**; normal synchronous max output 65,536; no separate free 8K input cap documented | Exact text-model **RPM/TPM/RPD NP publicly**; active project quotas shown in AI Studio | **No** for ordinary free quota; some accounts/projects require mobile-device verification | Bulgaria is supported, **but API clients offered to EEA/Swiss/UK users may use only Paid Services** | `https://generativelanguage.googleapis.com/v1beta/openai/` | Pydantic `response_format` parsing explicitly documented; structured output supported [G1–G6] |
| **Gemini** `gemini-3.8-flash`, `gemini-3.5-flash-lite` | Each 1,048,576 input / 65,536 output; free input/output listed | Same **NP** account-specific text-model quotas; do not borrow transcription/Decision/paid-batch limits | **No** for ordinary free quota; verification may apply | Same EEA client restriction. Suitable only for separately qualified personal development/evaluation, not default free EEA public serving | Same Gemini URL | Both document structured output; compatibility parameters still model-specific [G1–G7] |
| **SambaNova** `gpt-oss-120b`, `gemma-4-31B-it` | Both **128K** in current SambaCloud catalog; separate free prompt cap NP | **20 RPM / TPM NP / 20 RPD / 200K TPD** for each listed free model; verify counter scope in account | **No**: Free Tier explicitly means no linked payment method | **All SambaCloud models are Preview, evaluation/experimentation only; should not be used in production**, limited capacity/removable | `https://api.sambanova.ai/v1` | JSON/schema and tool interfaces documented; exact model schema behavior untested [S1–S4] |
| **Cohere Trial** `command-a-plus-05-2026`; alternatives `command-a-03-2025`, `command-r-plus-08-2024` | A+: **128K**, output 64K; A: 256K/output 8K; R+ 08-2024: 128K/output 4K. Separate trial input ceiling NP | **20 RPM / TPM NP / RPD NP / 1,000 API calls/month**; budget this as a shared trial-key allowance | **NP explicitly**; docs say trial use is free by signing up, no deposit stated, but no-card signup not independently completed | Trial/PoC evaluation entitlement; account-specific Bulgaria access and residency NP; no blanket EEA paid-only clause found in audited pages | `https://api.cohere.ai/compatibility/v1` | Schema output and strict tool features documented, with important unsupported schema constraints [H1–H6] |
| **NVIDIA developer endpoints** `nvidia/nemotron-3-ultra-550b-a55b`, `z-ai/glm-5.3-flash` | IDs found in unauthenticated official `/v1/models` (33 entries); exact free input/context limits NP | **RPM/TPM/RPD and renewable allowance NP** in retrieved FAQ/catalog; do not claim historical 40 RPM or a fixed number of credits | **NP explicitly**; Developer Program free access documented | Development/testing/prototyping entitlement, not proven public production fallback. Exact regional/data-use terms NP | Official catalog host: `https://integrate.api.nvidia.com/v1`; per-model invocation compatibility needs confirmation | Exact endpoint schema support NP; cannot infer from self-hosted NIM features [N1–N2] |

**Cloudflare billing trap:** current pricing lists Kimi K2.6/K2.7 Code, GLM 5.2/5.3/5.3 Flash, several DeepSeek V4/V4.1 models and Inkling 2 Small as requiring Workers Paid or prepaid AI Gateway credits. They are not no-card alternatives just because Workers AI has a free allowance. [C1]

### 3.2 Excluded or materially changed services

| Provider | Live December finding | Decision |
| --- | --- | --- |
| **Mistral La Plateforme / Studio** | Current usage docs: **Free mode includes no API usage**. Keys can be created, but chat requests fail **HTTP 402, code 2314** until prepaid pay-as-you-go or a Pro/Team plan is enabled. No current free model/RPM/TPM/monthly API allowance exists to report. Old Experiment-tier phone/card advice is not applicable evidence. | Exclude. Mistral Small/Large/Magistral/Codestral naming or paid schema support does not restore $0 access. [M1] |
| **Cerebras Shared Inference** | **No permanent free tier.** $5 trial credits require a **verified payment method**, expire after **30 days**; access inactive without that method. Trial: `gpt-oss-120b` 5 RPM / 30K uncached TPM / 90K total TPM / 1M TPH and TPD; `inkling-2-small` 15 RPM / 30K uncached / 150K total / 1M TPH and TPD; `qwen-3.8-27b` 300 RPM / 150K uncached / 750K temporary total TPM / no hourly or daily token cap. RPD not specified. | Technically interesting, **fails no-card and recurring-$0 requirements**. No effective no-card free input window; trial context/schema details are not acceptance evidence. [B1] |
| **GitHub Models** | Official docs: fully retired **30 July 2026**, including playground, catalog, inference API and BYOK. | Exclude. Historical 8K input caps, free RPD and personal-token demo restrictions are moot; no active service to integrate. [X1] |
| **Hugging Face Inference Providers** | Current free-user monthly credits: **None**. Free accounts must purchase credits or upgrade to PRO; PRO $2/month compute credits require the subscription. Compatible URL `https://router.huggingface.co/v1` does not imply free inference. | Exclude as recurring no-spend API. Do not repeat historical $0.10 free-user credits. [F2] |
| **Groq Free** | Independently verified: `openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`: **10 RPM / 8K TPM / 100 RPD / 200K TPD**. Cached tokens do not count, but cache hits cannot be assumed. | Exclude for the required full-context stages; an uncached ~10K prompt exceeds its TPM bucket before completion. Could only be reconsidered for a separately scoped small-stage role. [Q1] |

## 4. OpenRouter model and reliability audit

The live `GET https://openrouter.ai/api/v1/models` returned **470 models, 13 `:free` entries**. All five handoff example IDs were present, but they do not have identical capabilities. [O2]

| Exact free ID | Catalog context / maximum completion | Schema metadata | Interpretation |
| --- | --- | --- | --- |
| `meta/muse-ember-1.1:free` | 1,048,576 / 524,288 | `structured_outputs`, `response_format`, tools | Best first independent fallback qualification target on access/interface/health evidence—not a demonstrated best NLI model |
| `z-ai/glm-5.3:free` | 1,048,576 / 943,718 | `structured_outputs`, `response_format`, tools | Schema-capable catalog candidate, but poor observed free endpoint health |
| `google/gemma-4-31b-it:free` | 262,144 / 32,768 | `response_format`, tools; **no `structured_outputs` flag** | Do not assume strict JSON schema from JSON-format support |
| `google/gemma-4-26b-a4b-it:free` | 262,144 / 32,768 | `response_format`, tools; **no `structured_outputs` flag** | Same warning; also shares Gemma family with proposed Cloudflare composer |
| `nvidia/nemotron-3-ultra-550b-a55b:free` | 1,000,000 / 65,536 | tools; **no `response_format` or `structured_outputs` flag** | Not a drop-in strict-schema verifier solely from its size/reasoning label |
| `nvidia/nemotron-3.5-super-vl:free` | 1,000,000 / 131,072 | `structured_outputs`, `response_format`, tools | Additional candidate worth bounded qualification; exact endpoint health not audited |

Other free entries were Flint Latest, Flint 1.1, ScaleDown ToolCall, Liquid LFM 3 1.7B, GLM Latest, Nemotron 3.5 Lightning and Nemotron 3 Nano Omni. A router/alias is not preferable to a pinned reproducible model. Liquid's small-model label does not establish suitability for difficult verification. No broader model bake-off was performed.

### Endpoint snapshot, not an SLA

Official per-model endpoint APIs returned these values during this audit: [O3–O4]

| Model / upstream | Endpoint context | Reported uptime: last 30 min / last 1 day | Relevant limitation |
| --- | --- | --- | --- |
| GLM 5.3 free / **Decart** | 1,048,576 | **75.86% / 27.73%** | Sole returned free endpoint; `status=-2` (raw value, not interpreted). Do not make this the default based on model branding |
| Muse Ember 1.1 free / **Google** | 1,048,576 | **100% / 100%** | Supports schema metadata; forced tool choice `required`/named function **false** |
| Muse Ember 1.1 free / **Meta** | 1,048,576 | **100% / 98.26%** | Same forced-tool limitation; second independent upstream within OpenRouter |

Both Muse endpoints reported only `auto` tool choice supported. **Use JSON-schema output, not a required named tool call**, for inventory and audits on these endpoints. Values can change immediately; observed uptime does not predict latency or future availability. Both models returned `max_prompt_tokens=null`, which leaves the actual per-request free input ceiling unproven.

### Free access and Terms discrepancy

Specific free-variant docs explicitly say access is without cost, and rate docs describe the 50 RPD tier below 10 lifetime purchased credits. The general Terms section 4.1 nevertheless says users must purchase credits to make API calls, minimum $5. **Record both; do not silently resolve the contradiction.** No-card access is operationally documented, but legal/account assurance requires clarification. [O1, O5, O7]

The higher daily free ceiling is based on **lifetime purchased credits**, not a $10 current balance: advertised threshold 10, with the current rate page mentioning a 9-credit tolerance for fees/rounding. Purchasing anything is outside this task and outside the strict zero-spend objective. Negative balance can block even free requests. Free-model counters reset by UTC day. [O1]

## 5. Gemini: technically suitable, not the free EEA serving default

All three requested IDs are confirmed in current official model/pricing documentation. Hydrogen was updated November 2026, Flash September 2026, Flash-Lite July 2026. No inference call was made. [G3, G6, G7]

### Exact quotas: unavailable publicly for these text models

The current rate page redirects users to **their active project quotas in AI Studio**. It does not publish a text-model free RPM/TPM/RPD table for Hydrogen, Flash 3.8 or Flash-Lite 3.5. Tables for Transcribe, Live, Decision, Priority or paid Batch are different products/consumption modes. **No numeric free quota for these three text models can honestly be claimed from those tables.** [G1]

Before any development evaluation, inspect each project's model quotas and record RPM, input TPM, RPD and any TPD. Minimum acceptance is the handoff's 25K TPM target plus a sufficient per-request budget; quota must also account for concurrent users, output/thinking policies and repair. RPD resets midnight Pacific, not UTC. Keys in one project share quota.

### Europe: availability is not permission for free client serving

The available-region list includes **Bulgaria**. However the effective **23 March 2026** Gemini API Terms state:

> You may use only Paid Services when making API Clients available to users in the European Economic Area, Switzerland, or the United Kingdom.

Separately, EEA/Swiss/UK users receive the paid-services **data-use treatment** even on unpaid quota. That data-protection exception **does not waive the paid-services client restriction**, and linking billing changes the API to Paid Services rather than proving an indefinitely free no-card app. Moving the server outside Europe is not a documented workaround for European end-users. [G2, G4]

Personal development/evaluation should be treated separately and qualified against the Terms; it is not the public EEA fallback recommendation.

### Compatibility and thinking

- The OpenAI compatibility guide explicitly demonstrates `client.beta.chat.completions.parse(..., response_format=PydanticModel)` with Hydrogen. [G5]
- Hydrogen supports reasoning levels `low`, `medium`, `high`, `xhigh`; cannot switch off reasoning. Flash 3.8 supports `low`, `medium`, `high` and its model page says **`minimal` errors**. The compatibility guide's generic Gemini 3 Flash mapping is broader: trust model-specific restrictions rather than applying the generic row indiscriminately. [G3, G5, G6]
- Do not set both `reasoning_effort` and native thinking level/budget. Provider-native fields require the documented `extra_body` envelope.
- Free input/output prices do not guarantee adequate quota. Thinking consumes output allowance; a 200-token audit response may require considerably more generated tokens internally.
- Some free projects/accounts require a QR-code mobile-device check, not SMS/phone-number submission. It requires a suitable physical Android phone or iPhone; billing is an alternative, not something to enable automatically. [G8]

## 6. Ranked serving, fallback and judge setup

### #1 Primary: Cloudflare Workers AI, qualified in two configurations

**First qualification configuration: one model, GPT-OSS 120B, all four calls.** This isolates the provider/citation-adapter change instead of simultaneously changing composer and verifier families. It has the lowest architectural complexity and clear published per-token neuron costs. This is not a claim that its verifier equals Opus. [C4]

**Preferred operating configuration after quality validation:**

| Stage | Candidate | Reason for the split |
| --- | --- | --- |
| Inventory | `@cf/google/gemma-4-26b-a4b-it` | Small payload; documented standard schema envelope; cheap neuron rate |
| Query plan | Same Gemma model | Small schema output; preserve frozen-request coverage validation |
| Compose | Same Gemma model | Lower input cost for the large context; exact quote checks stay application-owned |
| Verify | `@cf/openai/gpt-oss-120b` | Separate family for the hardest entailment check; allocate reasoning here, subject to calibration |

This split is chosen for **quota efficiency and family separation**, not proven comparative strength. If Gemma fails quote extraction or inventory semantics, keep single-model GPT-OSS rather than weakening the gates. If GPT-OSS fails scope/negation/field-object audits, there is no established safe replacement merely by changing the model label.

**Qualification blockers:** Cloudflare's generic JSON-mode page is an incomplete/conflicting source for the newer models: they expose schema parameters in their raw schemas, but are absent from that page's explicit support list. Verify exact Pydantic output contracts, full 12K uncached input, reasoning/output accounting and semantic controls on the selected endpoints. Generic JSON mode also explicitly documents failure instead of guaranteed success. No published TPM figure establishes a 25K allowance. [C5–C8]

Cloudflare-hosted Gemma is governed by Cloudflare's service and its model license, **not automatically by Gemini Developer API's EEA restriction**. This avoids conflating model creator with inference service. It still does not establish EU-only processing. [C3, C9]

### #2 Automatic fallback: OpenRouter Muse Ember 1.1 free, conditional activation

Use **only** the pinned `meta/muse-ember-1.1:free` after proving account free access, resolving the Terms discrepancy, checking upstream permissions/data policies and passing full-context/schema/semantic qualification. Do not default to a changing `openrouter/free` router for a reproducible attributed pipeline.

Proposed behavior, not implemented here:

1. Distinguish temporary provider capacity/5xx failures from a daily account quota exhaustion. Honor `Retry-After`; allow only a bounded retry within the overall request deadline.
2. If primary remains unavailable and fallback has sufficient remaining quota for the needed stages and possible repair, retry the failed stage on the qualified fallback. Keep inventory/topic IDs and retrieved evidence frozen.
3. Revalidate its output exactly as for primary. Never reinterpret a structural/semantic failure as successful fallback; never bypass verification because quota ran out.
4. If fallback has no capacity or validation fails, fail safely/return an explicit service-unavailable or supported partial result. Do not hang until tomorrow or silently return unverified prose.
5. Log resolved model, provider, stage, retry and validation outcome. Keep a fixed provider/model for an offline benchmark; mixed fallback runs need separate attribution.

Set `provider.require_parameters=true` and schema output. No-card free limits remain **50 shared calls/day** regardless of which free model is chosen. Use `provider.data_collection="deny"` / ZDR if required, but recognize that these filters can remove all free endpoints. Require no paid fallback models and no paid plugins/search. [O1, O5–O8]

**This is a candidate fallback, not a fully verified independent service guarantee.** SambaNova and NVIDIA are not substitutes for production failover just because their developer endpoints are free. If OpenRouter's qualification fails, the honest current plan is Cloudflare plus safe downtime—not a claimed robust dual-provider $0 SLA.

### #3 Offline judge: Cohere Trial Command A+

Use `command-a-plus-05-2026` for all Ragas judge cells in a separately versioned portable evaluation. Its family differs from both Gemma and GPT-OSS, and its quota is on a different service. Current live alternatives are `command-a-03-2025` or `command-r-plus-08-2024`; **do not use deprecated `command-r-plus` alias**. [H1–H3]

- 130–160 expected judge calls use **13–16%** of the monthly trial allowance. Six 160-call runs nearly exhaust it before retries/development; plan **at most five** such judge runs with reserve if no other trial traffic.
- At 20 RPM, the request-count lower bound is **6.5–8 minutes**; actual wall time includes generation and metric dependency chains. Use conservative serial pacing around **4 seconds between dispatches** plus global gating, not an assertion that the run finishes in eight minutes.
- Its schema API does not enforce numeric `minimum`/`maximum`, array `minItems`/`maxItems` or string length constraints. These matter for 1-based request spans and 1–3 queries if the model is ever used beyond judging. Retain local validation. [H4]
- Compatibility uses `response_format={"type":"json_object","schema":...}` in its documented example; do not assume the default OpenAI `json_schema` Pydantic envelope works unchanged. `reasoning_effort` accepts **`none` or `high` only**, not low/medium. [H3]
- Do not use native Cohere `documents`/RAG mode for the portable judge or composer: its compatibility API does not expose native document/citation parameters, and JSON output has a native-RAG-mode caveat. Supplied passages remain ordinary prompt content.
- Free trial signup/card status, regional access and actual prompt limit must be checked before treating it as available. Trial/PoC use does not justify silently promoting it to a public production API.

If Cohere is unavailable, Cloudflare Qwen 3.8 is an alternate cross-family judge **only for single-model GPT-OSS serving or the proposed Gemma/GPT-OSS split**, but it shares the primary's neuron allowance and is expensive in output. OpenRouter judging instead needs 3–4 quota days for 130–160 calls alone, and shares fallback's daily quota. Neither is an equivalent independent judge budget.

## 7. Quota arithmetic and benchmark pacing

### Workload assumptions

Handoff estimates per normal question:

| Stage | Input | Visible output |
| --- | --- | --- |
| Inventory | 200–500 | 250 |
| Planning | 400–600 | 150 |
| Composition | 8,000–12,000 | 400–800 |
| Verification | 8,000–12,000 | 200 |
| **Total** | **16,600–25,100** | **1,000–1,400** |

The handoff conservatively budgets 18K–25K for the two large stages. Use that for admission; the lower arithmetic bound above is not a reason to shrink reserves. **These are estimates, not measured portable requests.** Current inventory prompt/schema are substantially longer than a bare short question, and portable citation JSON adds tokens; measure complete serialized messages/schema with the provider tokenizer before fixing budgets.

For 33 questions: **132 calls without repair**, approximately **140 planning calls** with a few repairs, up to **198 semantic-stage calls** if all questions use the allowed two-call repair. Network retries can add provider dispatches beyond the semantic-step count. Estimated no-repair input is **548K–828K**, visible output **33K–46.2K**. Judge workload adds another **130–160 calls**, not included in those token totals.

### Cloudflare: daily neurons are the bottleneck

Published rates per million input/output tokens: [C1]

| Model | Input neurons / M | Output neurons / M |
| --- | --- | --- |
| GPT-OSS 120B | 31,818 | 68,182 |
| Gemma 4 26B A4B | 9,091 | 27,273 |
| Qwen 3.8 27B | 40,909 | 290,909 |

Formula: `neurons = input_tokens × input_rate / 1e6 + billed_output_tokens × output_rate / 1e6`. Visible text is only a lower-bound output assumption for reasoning models; confirm provider usage/billing behavior and count reasoning conservatively. No cache savings assumed.

| Serving configuration | Normal question, visible-output-only estimate | 33 normal questions | Minimum daily allocation days |
| --- | --- | --- | --- |
| GPT-OSS for all four stages | **~596–894 neurons** | **~19.7K–29.5K** | **2–3**, before reasoning, repairs, retries and other traffic |
| Gemma inventory/plan/compose + GPT-OSS verify | **~368–547 neurons** | **~12.1K–18.1K** | **2**, before those extras |

At midpoints (21K input, 1,200 visible output), all-GPT is **750 neurons/question**. The split is **~458 neurons/question**. Theoretical daily maxima are ~13 vs ~21 questions; a practical **8,000-neuron application cap** leaves reserve and permits approximately **10 vs 17 midpoint questions**, fewer with substantial thinking/repair.

Plan **3–4 allocation days for initial single-model qualification/benchmark**, or **2–3 for the qualified split**, rather than promising a one-session 33-case evaluation. Judge traffic on Cohere is separate. These are planning ranges, not guaranteed upper bounds; checkpoint valid results and resume without rerunning them.

For sensitivity: a Qwen judge call with 2,000 input and 500 billed output costs about **227 neurons**. 160 such calls consume **~36.4K neurons**, at least four full daily allocations **before serving**. Actual Ragas cell prompts differ; no fixed judge-token count was measured.

### OpenRouter: daily request count, not prompt context, dominates

- 50 RPD permits **12 complete four-call questions**, or **8 six-call repaired questions**, ignoring retries and other usage. Reserve capacity before admitting a question.
- ~140 pipeline calls require **at least 3 UTC quota days**; worst-case 198 require **4**.
- 130–160 judge calls require **3–4 days** alone. ~140 pipeline + 130–160 judge calls = **270–300**, at least **6 days** at $0, without retries.
- Respect 20 RPM with a global serial dispatcher starting around 4 seconds spacing, but endpoint latency/capacity may require slower pacing. Daily quota cannot be repaired by shorter sleeps, another key, another free model or another account.

### Other providers

- **SambaNova:** a model's 20 RPD is only five normal questions; 200K TPD can bind earlier with larger prompts/repair. ~140 calls on one model require at least seven days, and Preview use restrictions still exclude production serving.
- **Groq:** pacing cannot make a single uncached 10K prompt fit an 8K TPM bucket. This differs from a 20K TPM service that could accept one 10K call but not both in the same minute. The handoff's **25K TPM remains the acceptance target**; a lower ceiling is not universally a per-request cap, but it misses the requested operating envelope.
- **Gemini:** no credible benchmark duration/day count without the author's actual model quotas. Require daily capacity for assigned stage calls, retries and other users; do not infer it from free pricing.
- **Cerebras:** prompt + reserved maximum completion affects admission to its token buckets; setting `max_completion_tokens` excessively high can reject an otherwise small request. Its verified-payment, expiring trial excludes it regardless.

## 8. Integration and correctness caveats

### Not a base-URL-only switch

`app/attributed_agent.py` composes using Anthropic document blocks with server-side citations; `app/request_inventory.py` uses `ChatAnthropic`; `app/metric_scoring.py` constructs an Anthropic judge and a separately configured OpenAI embedder. `app/config.py` restricts verifier models to Claude IDs. A new portable adapter/pipeline is required; changing the embedding OpenAI URL does not change those generation paths.

For later implementation, preserve existing callers/public response shape and baseline version; provider selection, parsing, token accounting and resolved-model metadata need their own contracts. This report authorizes none of those code changes.

### Application-owned attribution

- Composer returns exact `{source_id, verbatim_quote}` substrings plus claims/topics. Validate membership in the retrieved source, byte-preserving quote identity and deterministic hash before semantic audit.
- Reject invented source IDs, altered whitespace/Unicode, reconstructed JSON, omitted negations and paraphrased quotes. Do not normalize a mismatch into acceptance.
- A valid quote is **not** proof that a claim is entailed. Retain heading hierarchy, necessary surrounding context and counterevidence; audit PDF-vs-Files scope and `caller`-vs-`allowed_callers` independently.
- Preserve inventory word spans, source IDs, cardinality and frozen-topic coverage with Python validation. Schema conformity cannot prove correct extraction.
- An invalid/truncated/refused audit is a failure, not an empty list of objections. Keep the one shared semantic repair budget; do not create unlimited provider/parser repair loops.

### Schema envelopes and reasoning

| Provider | Practical qualification issue |
| --- | --- |
| Cloudflare GPT-OSS | Native raw schema exposes `response_format.json_schema` directly, unlike the standard named OpenAI envelope shown for newer Gemma/Qwen. Confirm native-vs-compatible endpoint handling; generic JSON mode is non-streaming and can return `JSON Mode couldn't be met` |
| Cloudflare Gemma/Qwen | Raw schemas explicitly contain standard `json_schema: {name, schema, strict}`. Pydantic acceptance and actual enforcement still need a real call; do not confuse a request schema with an output guarantee |
| OpenRouter | Endpoint-specific schema support. `require_parameters=true` prevents unsupported-parameter routing, but the docs say some providers enforce strictly and others translate/treat schema as a hint. Muse forced tool choice unsupported in the snapshot |
| Gemini | Pydantic parse documented; supported JSON Schema is provider-specific; reasoning cannot be disabled on Gemini 3/4. Model-specific effort restrictions override a generic mapping |
| Cohere | Different documented JSON envelope; unsupported range/length constraints; compatibility effort only none/high |

Cloudflare Qwen defaults to **`xhigh`** reasoning and accepts low/medium/xhigh; do not leave that default accidentally enabled on cheap stages. GPT-OSS's page describes low/medium/high but its native raw input schema does not expose the same effort parameter, so confirm endpoint-specific control instead of copying Qwen settings. Gemma exposes `chat_template_kwargs.enable_thinking` in its raw schema; prove compatible-client handling. [C4–C8, C10–C11]

Do not use a tiny 200-token completion cap simply because audit JSON is usually short: thinking, quotes and schema can require more. Conversely, enormous caps can consume admission/quota unnecessarily. Record visible and reasoning usage separately where reported.

### Ragas remains a separate controlled evaluation

The current scorer wraps a Claude judge with JSON-safe handling and uses metric-specific prompts. A provider change affects parser behavior, sampling/reasoning and the meaning/comparability of scores. Version the judge and scoring manifest; do not present new scores as a like-for-like improvement over the preserved Claude-judged baseline.

Ragas relevancy/other metric internals may dispatch multiple calls per cell, even with outer `max_workers=1`. Enforce one shared provider gate around **actual HTTP calls**, including synchronous and asynchronous paths. Do not alter metric definitions or reduce the number of calls just to fit quotas without declaring that different evaluation protocol. The selected local embedding integration must remain separately identifiable; no cloud embedding spend is assumed here.

## 9. Data use, geographic access and deployment

| Service | Documented disclosure / remaining qualification |
| --- | --- |
| **Cloudflare Workers AI** | Standard stateless inference: no training on Customer Content and zero retention after request processing, with operational metadata and safety/legal exceptions. AI Gateway logging/caching, storage services, batch or other stateful features can retain content. Do not enable Gateway logging assuming Workers AI ZDR covers it. EU-only processing is not established [C3] |
| **OpenRouter** | Prompt logging and OpenRouter improvement use are off by default; metadata retained, sampled anonymized categorization, safety/CSAM exceptions. Upstreams have separate training/retention policies, including unknown/provisional ones. Free and paid provider-training preferences are separate. Business/Enterprise regional hosts are not a free EU-residency feature [O6, O8] |
| **Gemini** | Generic unpaid tier uses inputs/responses for product/model improvement and may involve human review; avoid secrets/private data. EEA/Swiss/UK data-use exception applies paid-services treatment to unpaid quota, but does not authorize free public EEA client serving. Contributor tier is invite-only, not general free capacity [G2–G4] |
| **Cohere Trial** | Command A+ official documentation says de-identified Cohere-hosted inputs may be used where controls/terms permit. Terms give broad rights to process customer data and improve the service. Confirm trial controls/retention; do not borrow enterprise-private-deployment assurances for trial API [H5–H6] |
| **SambaNova / NVIDIA** | Account-specific geographic access, retention/training and exact public-demo permission were not established. Known development/Preview restrictions already prevent treating them as production fallbacks [S1, N1] |

No audited source establishes an EU access ban on Cloudflare's selected free models or Cohere Trial comparable to Gemini's explicit clause. **Absence of a ban found is not confirmed account availability or EU residency.** Validate the author's account from Bulgaria and the hosted service's actual egress location before deployment.

### The hosted-app premise needs a separate decision

Current Hugging Face Spaces docs state: [F1]

- Static Spaces are free.
- Creating/duplicating Docker or Gradio compute Spaces requires PRO for personal accounts or Team/Enterprise for organizations, except up to two ZeroGPU Gradio Spaces for eligible free personal accounts.
- CPU Basic is advertised with no hourly cost, **but the paid-plan creation gate remains**.
- Free hardware sleeps when unused; indefinite operation requires paid hardware.
- Egress is limited to ports 80/443/8080. A standard Postgres TCP connection on port 5432 would not fit that documented rule; an HTTPS database interface or other compatible arrangement requires separate validation.

Thus **“free Docker Space + free Postgres + always awake” is not established and contradicts current platform documentation**. This is not fixed by picking a cloud LLM. Cloudflare inference can be called from any suitable hosted backend; it does not automatically host the existing Python app with CPU embeddings/reranker or its 76,778-chunk database. A static frontend also does not supply that backend.

## 10. Acceptance checklist before implementation or promotion

1. **Account access:** author creates/uses intended personal accounts; confirm no card/deposit, accepted regional/service terms and actual free endpoint entitlements. Resolve OpenRouter's prepaid/free-doc conflict; confirm Cohere trial eligibility.
2. **Full-context wire checks:** real uncached 12K-input compose/audit requests; record complete prompt/schema tokens, output reserve, headers, actual input cap and reasoning usage. No automatic spending or paid fallback.
3. **Structure:** exact `RequestSpanInventory`, `QueryProposal`, portable citation and `AttributedAudit` schema support; nullable fields/enums/arrays/ranges and failure modes validated locally. Confirm Muse schema path rather than required tools.
4. **Semantic qualification:** fixed positive/negative controls for negation, heading scope, object/field near-misses, wrong model identifiers, exact quotes and unsupported premises. Do not lower gates to make a candidate pass.
5. **Quota controller:** shared calls/token-or-neuron counters, reserve for remaining stages/repair, hard application daily cap, bounded retries, explicit reset time, stable checkpoint/resume and safe unavailable behavior.
6. **Separate 33-case portable benchmark:** explicit authorization, immutable baseline/artifacts, pinned provider/model/judge, no hidden mixed fallback or recycled incompatible scores. This research does not launch it or authorize formal unit tests.
7. **Hosting decision:** independently qualify always-on compute, database storage/egress, CPU model memory/latency, credential storage and traffic limits. Do not claim a 24/7 service until that succeeds.

**Bottom line:** qualify Cloudflare first; use OpenRouter Muse only as a qualified, quota-limited independent fallback; reserve Cohere Trial for the cross-family offline judge. Preserve the Anthropic baseline. If strict output, entailment or hosting qualification fails, explicitly report that the complete $0 objective remains unmet rather than disguising a trial or an unreliable free endpoint as production-ready.

## Official sources retrieved 15 December 2026

### Cloudflare

- **C1** [Workers AI pricing, daily neurons and paid-model gates](https://developers.cloudflare.com/workers-ai/platform/pricing/) — page metadata modified 2026-12-14.
- **C2** [Workers AI rate limits](https://developers.cloudflare.com/workers-ai/platform/limits/) — modified 2026-12-11.
- **C3** [Workers AI data usage](https://developers.cloudflare.com/workers-ai/platform/data-usage/).
- **C4** [GPT-OSS 120B model](https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/).
- **C5** [GPT-OSS raw synchronous input schema](https://developers.cloudflare.com/workers-ai/models/gpt-oss-120b/sync-input.json) — public JSON API fetched directly.
- **C6** [JSON Mode and support/failure caveats](https://developers.cloudflare.com/workers-ai/features/json-mode/).
- **C7** [Gemma 4 26B A4B model](https://developers.cloudflare.com/workers-ai/models/gemma-4-26b-a4b-it/).
- **C8** [Gemma raw synchronous input schema](https://developers.cloudflare.com/workers-ai/models/gemma-4-26b-a4b-it/sync-input.json).
- **C9** [Official Gemma 4 Apache 2.0 license](https://ai.google.dev/gemma/docs/gemma_4_license).
- **C10** [Qwen 3.8 27B model](https://developers.cloudflare.com/workers-ai/models/qwen3.8-27b/).
- **C11** [Qwen raw synchronous input schema](https://developers.cloudflare.com/workers-ai/models/qwen3.8-27b/sync-input.json).
- **C12** [Llama 3.3 70B endpoint](https://developers.cloudflare.com/workers-ai/models/llama-3.3-70b-instruct-fp8-fast/).
- **C13** [OpenAI-compatible endpoints](https://developers.cloudflare.com/workers-ai/configuration/open-ai-compatibility/) and [REST API onboarding](https://developers.cloudflare.com/workers-ai/get-started/rest-api/).

### OpenRouter

- **O1** [Limits: free request tiers, counters, credits and resets](https://openrouter.ai/docs/api/reference/limits).
- **O2** [Live public model catalog](https://openrouter.ai/api/v1/models) — returned 470 models, 13 free entries in this audit.
- **O3** [Live GLM 5.3 free endpoints API](https://openrouter.ai/api/v1/models/z-ai/glm-5.3:free/endpoints).
- **O4** [Live Muse Ember 1.1 free endpoints API](https://openrouter.ai/api/v1/models/meta/muse-ember-1.1:free/endpoints).
- **O5** [Free variant and paid-fallback warning](https://openrouter.ai/docs/guides/routing/model-variants/free.md).
- **O6** [Data collection](https://openrouter.ai/docs/guides/privacy/data-collection.md) and [provider logging/regional routing](https://openrouter.ai/docs/guides/privacy/provider-logging.md).
- **O7** [Terms, especially section 4.1 prepaid access](https://openrouter.ai/terms).
- **O8** [Structured output and endpoint enforcement caveats](https://openrouter.ai/docs/guides/features/structured-outputs.md), [provider routing/data policy parameters](https://openrouter.ai/docs/guides/routing/provider-selection.md), [OpenAI SDK quickstart](https://openrouter.ai/docs/quickstart.md).

### Gemini

- **G1** [Rate limits / active-project quotas](https://ai.google.dev/gemini-api/docs/rate-limits).
- **G2** [Gemini API Terms, effective 23 March 2026](https://ai.google.dev/gemini-api/terms).
- **G3** [Hydrogen model, limits, thinking and free pricing](https://ai.google.dev/gemini-api/docs/models/gemini-4-hydrogen).
- **G4** [Available regions, including Bulgaria](https://ai.google.dev/gemini-api/docs/available-regions).
- **G5** [OpenAI compatibility / Pydantic parsing](https://ai.google.dev/gemini-api/docs/openai), also retrieved as [official Markdown](https://aistudio.google.com/docs/openai.md).
- **G6** [Flash 3.8 model and effort restrictions](https://ai.google.dev/gemini-api/docs/models/gemini-3.8-flash).
- **G7** [Flash-Lite 3.5 model and free pricing](https://ai.google.dev/gemini-api/docs/models/gemini-3.5-flash-lite).
- **G8** [Project/account mobile verification](https://aistudio.google.com/docs/verification.md).

### Other providers and hosting

- **H1** [Cohere trial/production/evaluation limits](https://docs.cohere.com/docs/rate-limits).
- **H2** [Cohere live models, context and deprecations](https://docs.cohere.com/docs/models.md).
- **H3** [Cohere OpenAI compatibility](https://docs.cohere.com/docs/compatibility-api).
- **H4** [Cohere structured outputs and unsupported schema features](https://docs.cohere.com/docs/structured-outputs).
- **H5** [Cohere pricing / free trial signup](https://docs.cohere.com/docs/how-does-cohere-pricing-work.md) and [Command A+ hosted-data disclosure](https://docs.cohere.com/docs/command-a-plus).
- **H6** [Cohere Terms of Use](https://cohere.com/terms-of-use).
- **S1** [SambaCloud free limits and Preview restriction](https://docs.sambanova.ai/docs/en/models/rate-limits.md).
- **S2** [SambaCloud model catalog / context](https://docs.sambanova.ai/docs/en/models/sambacloud-models.md).
- **S3** [SambaNova API keys and URLs](https://docs.sambanova.ai/docs/en/get-started/api-keys-urls.md).
- **S4** [OpenAI compatibility](https://docs.sambanova.ai/docs/en/features/openai-compatibility.md) and [function calling / JSON schema](https://docs.sambanova.ai/docs/en/features/function-calling.md).
- **N1** [NVIDIA NIM FAQ / Developer Program / production definition](https://docs.api.nvidia.com/nim/docs/product).
- **N2** [NVIDIA live public hosted model catalog](https://integrate.api.nvidia.com/v1/models) — 33 entries returned; listing is not inference/entitlement proof.
- **M1** [Mistral current usage/rate limits and Free mode API exclusion](https://docs.mistral.ai/deployment/ai-studio/tier) — old tier URL resolves to current Admin usage/rate-limit content.
- **B1** [Cerebras rate limits / card-gated expiring trial / no permanent free tier](https://inference-docs.cerebras.ai/support/rate-limits).
- **X1** [GitHub Models retirement](https://docs.github.com/en/github-models/prototyping-with-ai-models).
- **Q1** [Groq current free rate table](https://console.groq.com/docs/rate-limits).
- **F1** [Hugging Face Spaces: paid compute-creation gate, sleep and egress](https://huggingface.co/docs/hub/spaces-overview).
- **F2** [Hugging Face Inference Providers: no free-user monthly credits](https://huggingface.co/docs/inference-providers/pricing).
