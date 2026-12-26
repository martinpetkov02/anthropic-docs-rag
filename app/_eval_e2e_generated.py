"""Generated end-to-end eval cases.

Synthesized from retrieval over the indexed Anthropic docs corpus, then
verified against the source markdown in `data/raw/`. Spot-check before
merging into `eval_dataset_e2e.E2E_CASES`.
"""
from __future__ import annotations

from app.eval_dataset_e2e import E2ECase


GENERATED_CASES: list[E2ECase] = [
    E2ECase(
        query="what does the stop_reason field tell me",
        expected_url_substrings=("/build-with-claude/handling-stop-reasons",),
        reference_answer=(
            "The `stop_reason` field is part of every successful Messages API response and tells you "
            "why Claude stopped generating. It is distinct from errors (which indicate failed requests) "
            "— a response with a `stop_reason` was successful, but the value tells you how to handle it.\n\n"
            "The possible values are:\n\n"
            "- `end_turn` — Claude finished its response naturally.\n"
            "- `max_tokens` — generation hit the `max_tokens` limit; if the last block is an incomplete "
            "`tool_use`, retry with a higher `max_tokens`.\n"
            "- `stop_sequence` — a custom stop sequence you provided was emitted.\n"
            "- `tool_use` — Claude wants to call a tool; run the tool and return a `tool_result`.\n"
            "- `pause_turn` — a long-running server tool (e.g. web search) hit its iteration limit; send "
            "the response back as-is to continue.\n"
            "- `refusal` — Claude declined to generate the requested content.\n"
            "- `model_context_window_exceeded` — the response hit the model's context window before "
            "`max_tokens`; available by default on Sonnet 4.5+ and via beta header on earlier models.\n\n"
            "When streaming, `stop_reason` is `null` in the `message_start` event and is delivered in "
            "the `message_delta` event. See [Stop reasons and fallback]"
            "(https://platform.claude.com/docs/en/build-with-claude/handling-stop-reasons) for full "
            "details and per-language handling examples."
        ),
        expected_facts=(
            "stop_reason indicates why Claude stopped generating its response.",
            "stop_reason is part of a successful response, distinct from error responses.",
            "Possible values include end_turn, max_tokens, stop_sequence, tool_use, pause_turn, and refusal.",
            "max_tokens means the response hit the max_tokens limit and may need to be retried with a higher limit.",
            "tool_use means Claude wants to call a tool and you should return a tool_result.",
            "pause_turn occurs when a server-tool sampling loop hits its iteration limit; continue by sending the response back.",
            "When streaming, stop_reason arrives in the message_delta event.",
        ),
        note="",
    ),

    E2ECase(
        query="how do I stream a response from the messages API",
        expected_url_substrings=("/build-with-claude/streaming",),
        reference_answer=(
            "Set `\"stream\": true` on a Messages API request to incrementally stream the response as "
            "[server-sent events](https://platform.claude.com/docs/en/build-with-claude/streaming) (SSE).\n\n"
            "The event flow is:\n\n"
            "1. `message_start` — a `Message` object with empty `content`.\n"
            "2. A series of content blocks, each as a `content_block_start`, one or more "
            "`content_block_delta` events, and a `content_block_stop`.\n"
            "3. One or more `message_delta` events with top-level changes (this is where `stop_reason` "
            "arrives).\n"
            "4. A final `message_stop` event.\n\n"
            "Periodic `ping` events also appear; new event types may be added, so handle unknown types "
            "gracefully.\n\n"
            "The Python and TypeScript SDKs provide helpers — `client.messages.stream(...)` returns a "
            "context manager whose `text_stream` yields text deltas, or you can iterate the raw events. "
            "If you only want the final `Message` object, use the SDK's accumulator (e.g. "
            "`stream.get_final_message()` in Python); this is also useful for large `max_tokens` values "
            "where the SDKs require streaming to avoid HTTP timeouts."
        ),
        expected_facts=(
            "Streaming is enabled by setting stream: true on a Messages API request.",
            "The transport is server-sent events (SSE).",
            "A stream begins with message_start and ends with message_stop.",
            "Each content block is delivered as content_block_start, content_block_delta(s), and content_block_stop.",
            "message_delta events carry top-level updates such as stop_reason.",
            "The Python and TypeScript SDKs expose a messages.stream() helper that yields text or events.",
            "Code should handle unknown event types gracefully because new ones may be added.",
        ),
        note="",
    ),

    E2ECase(
        query="how to define tools for claude",
        expected_url_substrings=("/agents-and-tools/tool-use/define-tools",),
        reference_answer=(
            "Tools are passed in the top-level `tools` parameter of a Messages API request. Each tool "
            "definition has three required fields:\n\n"
            "- `name` — must match `^[a-zA-Z0-9_-]{1,64}$`.\n"
            "- `description` — a detailed plaintext description of what the tool does, when to use it, "
            "and what each parameter means. This is the most important factor in tool performance — aim "
            "for at least 3-4 sentences per tool.\n"
            "- `input_schema` — a [JSON Schema](https://json-schema.org/) object defining the expected "
            "parameters.\n\n"
            "Optionally, `input_examples` can provide schema-validated example inputs to help Claude "
            "with complex or format-sensitive tools.\n\n"
            "Control whether and which tools Claude calls with `tool_choice`: `auto` (default when "
            "tools are provided), `any` (must use one of the tools), `tool` (force a specific tool by "
            "name), or `none`. Note that `any` and `tool` prefill the assistant turn so Claude won't "
            "emit natural-language text before the tool call. Forced tool use is incompatible with "
            "extended thinking.\n\n"
            "See [Define tools]"
            "(https://platform.claude.com/docs/en/agents-and-tools/tool-use/define-tools) for the full "
            "list of optional properties (`cache_control`, `strict`, `defer_loading`, etc.) on the "
            "[Tool reference](https://platform.claude.com/docs/en/agents-and-tools/tool-use/tool-reference)."
        ),
        expected_facts=(
            "Tools are specified in the top-level tools parameter of the Messages API request.",
            "Each tool definition requires name, description, and input_schema fields.",
            "input_schema is a JSON Schema object describing the tool's expected parameters.",
            "tool name must match the regex ^[a-zA-Z0-9_-]{1,64}$.",
            "Detailed tool descriptions are the most important factor in tool-use performance.",
            "tool_choice controls behavior with values auto, any, tool, and none.",
            "input_examples can provide schema-validated examples for complex tools.",
        ),
        note="",
    ),

    E2ECase(
        query="how does parallel tool calling work",
        expected_url_substrings=("/agents-and-tools/tool-use/parallel-tool-use",),
        reference_answer=(
            "By default, Claude can return multiple `tool_use` blocks in a single assistant turn — that "
            "is parallel tool use. The API does not prescribe an execution order: you can run the calls "
            "concurrently (e.g. `asyncio.gather`, `Promise.all`), sequentially, or any mix. Choose based "
            "on your tools — independent read-only operations are usually safe to run in parallel; "
            "tools with side effects or ordering requirements may need to be serialized.\n\n"
            "Whichever strategy you use, you must return one `tool_result` for each `tool_use`, all "
            "together in the **next single user message**. If you skip running a call (for example "
            "because an earlier one failed), still return a `tool_result` with `is_error: true`. "
            "Splitting tool results across multiple user messages teaches Claude to avoid parallelism.\n\n"
            "To disable parallel calls, set `disable_parallel_tool_use=true`. With `tool_choice: auto` "
            "this caps Claude at most one tool; with `tool_choice: any` or `tool` it forces exactly one. "
            "To encourage more parallelism, add a system prompt instruction such as: *\"For maximum "
            "efficiency, whenever you perform multiple independent operations, invoke all relevant "
            "tools simultaneously rather than sequentially.\"* See [Parallel tool use]"
            "(https://platform.claude.com/docs/en/agents-and-tools/tool-use/parallel-tool-use) for the "
            "full guide."
        ),
        expected_facts=(
            "Parallel tool use means Claude returns multiple tool_use blocks in a single assistant turn.",
            "The API does not prescribe an execution order — clients can run calls concurrently, sequentially, or mixed.",
            "All tool_result blocks for a turn must be returned in a single user message.",
            "Skipped calls should still be returned as a tool_result with is_error: true.",
            "Setting disable_parallel_tool_use=true turns off parallel tool calls.",
            "A system-prompt instruction can encourage Claude to call independent tools simultaneously.",
        ),
        note="",
    ),

    E2ECase(
        query="what is extended thinking and how do I use it",
        expected_url_substrings=("/build-with-claude/extended-thinking",),
        reference_answer=(
            "Extended thinking gives Claude enhanced reasoning for complex tasks by letting it generate "
            "step-by-step thinking blocks before its final answer. Enable it on the Messages API by "
            "setting the `thinking` parameter on the request.\n\n"
            "There are two modes:\n\n"
            "- **Manual** — `thinking: {\"type\": \"enabled\", \"budget_tokens\": N}`. The minimum "
            "budget is 1,024 tokens, and `budget_tokens` must be less than `max_tokens` (except with "
            "interleaved thinking and tools). For budgets above 32k, use [batch processing]"
            "(https://platform.claude.com/docs/en/build-with-claude/batch-processing) to avoid "
            "timeouts. Manual mode is deprecated on Opus 4.6 and Sonnet 4.6, and rejected with a 400 on "
            "Opus 4.7 and Opus 4.8.\n"
            "- **Adaptive** — `thinking: {\"type\": \"adaptive\"}`, the recommended and only supported "
            "thinking mode on Claude Opus 4.7 and Opus 4.8. Claude decides per-request whether and how "
            "much to think; combine with the `effort` parameter (`low`, `medium`, `high` (default), "
            "`xhigh`, `max`) to bias the depth.\n\n"
            "On Claude Fable 5 and Mythos 5, thinking is always on and cannot be disabled.\n\n"
            "Thinking output tokens are billed; with summarized display, billing is on the original "
            "thinking tokens, not the summary. Extended thinking is eligible for Zero Data Retention. "
            "See [Building with extended thinking]"
            "(https://platform.claude.com/docs/en/build-with-claude/extended-thinking)."
        ),
        expected_facts=(
            "Extended thinking lets Claude produce reasoning blocks before its final answer.",
            "It is enabled via the thinking parameter on the Messages API.",
            "Manual mode uses thinking: {type: enabled, budget_tokens: N} with a minimum of 1,024 tokens.",
            "budget_tokens must be less than max_tokens.",
            "Adaptive mode (thinking: {type: adaptive}) is the recommended way to use thinking on newer models.",
            "Adaptive thinking is the only supported mode on Claude Opus 4.7 and Opus 4.8.",
            "Thinking tokens are billed as output tokens.",
        ),
        note="",
    ),

    E2ECase(
        query="what's the difference between extended thinking and adaptive thinking",
        expected_url_substrings=(
            "/build-with-claude/extended-thinking",
            "/build-with-claude/adaptive-thinking",
        ),
        reference_answer=(
            "**Extended thinking** is the umbrella feature: Claude generates internal thinking blocks "
            "before responding. It has two modes that differ in who controls the thinking budget.\n\n"
            "**Manual extended thinking** (`thinking: {\"type\": \"enabled\", \"budget_tokens\": N}`) "
            "is the original mode. You set a fixed token budget and Claude thinks up to that limit. "
            "It's deprecated on Opus 4.6 and Sonnet 4.6 and rejected with a 400 error on Opus 4.7 and "
            "Opus 4.8.\n\n"
            "**Adaptive thinking** (`thinking: {\"type\": \"adaptive\"}`) is newer and recommended. "
            "Claude evaluates each request and decides whether and how much to think — at the default "
            "`effort: \"high\"` it almost always thinks, at lower effort levels it may skip thinking "
            "for simple problems. Adaptive thinking automatically enables interleaved thinking, so "
            "Claude can think between tool calls in agentic workflows. You bias depth with the "
            "[`effort` parameter](https://platform.claude.com/docs/en/build-with-claude/effort) "
            "(`low`, `medium`, `high`, `xhigh`, `max`) instead of a hard token budget.\n\n"
            "Practical takeaways: on Claude Opus 4.7 and Opus 4.8, adaptive is the only supported mode. "
            "On Fable 5 and Mythos 5, adaptive is always on and cannot be disabled. On Opus 4.6 / "
            "Sonnet 4.6, both work but adaptive is preferred. Switching between `adaptive` and "
            "`enabled`/`disabled` invalidates message-level prompt cache breakpoints (system prompts "
            "and tool definitions stay cached). See [Adaptive thinking]"
            "(https://platform.claude.com/docs/en/build-with-claude/adaptive-thinking)."
        ),
        expected_facts=(
            "Extended thinking is the umbrella feature; adaptive and manual are two modes of it.",
            "Manual mode (type: enabled with budget_tokens) gives a fixed token budget for thinking.",
            "Adaptive mode (type: adaptive) lets Claude decide whether and how much to think per request.",
            "Adaptive thinking is the only supported mode on Claude Opus 4.7 and Opus 4.8.",
            "Adaptive thinking automatically enables interleaved thinking with tools.",
            "Adaptive thinking depth is biased via the effort parameter rather than a token budget.",
            "Manual mode (type: enabled) is deprecated on Opus 4.6 and Sonnet 4.6.",
        ),
        note="",
    ),

    E2ECase(
        query="how do I send a PDF to claude",
        expected_url_substrings=("/build-with-claude/pdf-support",),
        reference_answer=(
            "Send a PDF as a `document` content block on a user message in the Messages API. There are "
            "three source types:\n\n"
            "1. **URL** — `source: {\"type\": \"url\", \"url\": \"https://...\"}` for a publicly "
            "hosted PDF.\n"
            "2. **Base64** — `source: {\"type\": \"base64\", \"media_type\": \"application/pdf\", "
            "\"data\": \"<base64>\"}` for local files.\n"
            "3. **Files API** — upload once with the [Files API]"
            "(https://platform.claude.com/docs/en/build-with-claude/files) and reference by `file_id`. "
            "This is the recommended path for large PDFs because it keeps request payloads small.\n\n"
            "On Amazon Bedrock and Vertex AI, only base64 sources are currently supported.\n\n"
            "Limits per request: max 32 MB request size (varies by platform), max 600 pages (100 for "
            "models with a 200k-token context window), and the PDF must be a standard, unencrypted PDF. "
            "Internally, Claude rasterizes each page to an image and extracts the text, providing both "
            "to the model — so each page typically costs 1,500-3,000 text tokens plus image tokens. "
            "For best results, place the PDF before any text in the request and consider prompt "
            "caching for repeated queries against the same document. See [PDF support]"
            "(https://platform.claude.com/docs/en/build-with-claude/pdf-support)."
        ),
        expected_facts=(
            "PDFs are sent as document content blocks on a user message.",
            "There are three PDF source types: URL, base64, and Files API file_id.",
            "Base64 PDFs use media_type \"application/pdf\".",
            "Maximum 600 pages per request (100 for models with a 200k-token context window).",
            "Maximum request size is 32 MB.",
            "Each PDF page is rasterized to an image and its text is extracted; both are sent to the model.",
            "On Amazon Bedrock and Vertex AI, only base64 sources are currently supported.",
        ),
        note="",
    ),

    E2ECase(
        query="can claude analyze images",
        expected_url_substrings=("/build-with-claude/vision",),
        reference_answer=(
            "Yes — Claude has vision capabilities and can analyze images you include in a Messages API "
            "request. Provide images as `image` content blocks in three ways:\n\n"
            "1. **Base64-encoded** — `source: {\"type\": \"base64\", \"media_type\": \"image/jpeg\", "
            "\"data\": ...}`.\n"
            "2. **URL reference** — `source: {\"type\": \"url\", \"url\": \"https://...\"}`.\n"
            "3. **Files API** — upload once and reference by `file_id`.\n\n"
            "Supported formats are JPEG, PNG, GIF, and WebP (animations use only the first frame). "
            "Per-request limits: up to 100 images for 200k-context models and 600 for others, max "
            "8000×8000 px per image, and max 10 MB per image (5 MB on Bedrock and Vertex). On Bedrock "
            "and Vertex AI, only base64 sources are supported.\n\n"
            "Claude views images in 28×28-pixel patches, so an image costs `⌈width/28⌉ × ⌈height/28⌉` "
            "visual tokens. Most models cap at 1568 visual tokens / 1568 px on the long edge; Claude "
            "Opus 4.7 and later support high-resolution images up to 4784 tokens / 2576 px. Multiple "
            "images in one request are analyzed jointly, which is useful for comparison. For best "
            "results, place images before text in the prompt. See [Vision]"
            "(https://platform.claude.com/docs/en/build-with-claude/vision)."
        ),
        expected_facts=(
            "Claude can analyze images supplied as image content blocks in Messages API requests.",
            "Images can be provided as base64, URL, or Files API file_id.",
            "Supported image formats are JPEG, PNG, GIF, and WebP.",
            "An image's token cost is ceil(width/28) * ceil(height/28) visual tokens.",
            "Most models cap images at 1568 tokens / 1568 px; Opus 4.7+ supports 4784 tokens / 2576 px.",
            "Multiple images can be sent in one request and Claude analyzes them jointly.",
            "Images placed before text in the prompt produce the best results.",
        ),
        note="",
    ),

    E2ECase(
        query="which embedding model does anthropic recommend",
        expected_url_substrings=("/build-with-claude/embeddings",),
        reference_answer=(
            "Anthropic does not offer its own embedding model. The [Embeddings page]"
            "(https://platform.claude.com/docs/en/build-with-claude/embeddings) recommends [Voyage AI]"
            "(https://voyageai.com/) as one provider that covers a wide range of options, while "
            "noting you should still evaluate multiple vendors against your use case.\n\n"
            "Voyage's current recommended text models (Voyage 4 generation):\n\n"
            "- `voyage-4-large` — best general-purpose multilingual retrieval quality.\n"
            "- `voyage-4` — balances quality and efficiency.\n"
            "- `voyage-4-lite` — optimized for latency and cost.\n"
            "- `voyage-4-nano` — open-weight (Apache 2.0) model on Hugging Face.\n\n"
            "All Voyage 4 models have a 32,000-token context length and 1024-dimensional embeddings by "
            "default (also 256, 512, and 2048). Domain-specialized options include `voyage-code-3` "
            "(code), `voyage-finance-2`, and `voyage-law-2`. For multimodal embeddings (text + images, "
            "and video on 3.5), use `voyage-multimodal-3.5` or `voyage-multimodal-3`.\n\n"
            "Use the `voyageai` Python client (`pip install voyageai`) or hit the Voyage HTTP API "
            "directly at `https://api.voyageai.com/v1/embeddings`."
        ),
        expected_facts=(
            "Anthropic does not provide its own embedding model.",
            "Anthropic's docs recommend Voyage AI as an embeddings provider.",
            "Voyage's latest generation is the Voyage 4 family (voyage-4-large, voyage-4, voyage-4-lite, voyage-4-nano).",
            "Voyage 4 models support a 32,000-token context length.",
            "Voyage 4 default embedding dimension is 1024 (with 256, 512, and 2048 also supported).",
            "Voyage offers domain-specialized models including voyage-code-3, voyage-finance-2, and voyage-law-2.",
            "Multimodal embedding models include voyage-multimodal-3.5 and voyage-multimodal-3.",
        ),
        note="",
    ),

    E2ECase(
        query="how do I run claude on AWS Bedrock",
        expected_url_substrings=(
            "/build-with-claude/claude-in-amazon-bedrock",
            "/build-with-claude/claude-platform-on-aws",
        ),
        reference_answer=(
            "There are two AWS-native ways to run Claude, and they have different operators.\n\n"
            "**[Claude in Amazon Bedrock]"
            "(https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock)** is the "
            "AWS-operated offering. Anthropic personnel have no access to the inference infrastructure. "
            "It serves the Messages API at `/anthropic/v1/messages` on `bedrock-mantle.{region}.api.aws` "
            "and uses AWS IAM authentication (SigV4) — typically via a Bedrock service role with "
            "`iam:PassRole`, IAM assumed roles, or bearer tokens. Install with `pip install "
            "\"anthropic[bedrock]\"` (or the equivalent Bedrock SDK in other languages). Choose Bedrock "
            "for FedRAMP High / IL4 / IL5 / HIPAA workloads or when AWS must be the sole data processor. "
            "The legacy `InvokeModel`/`Converse` integration is still available as [Claude on Amazon "
            "Bedrock (legacy)](https://platform.claude.com/docs/en/build-with-claude/claude-on-amazon-bedrock-legacy).\n\n"
            "**[Claude Platform on AWS]"
            "(https://platform.claude.com/docs/en/build-with-claude/claude-platform-on-aws)** is the "
            "Anthropic-operated alternative on AWS, billed through AWS Marketplace. It uses the regular "
            "Claude API endpoints (`/v1/{endpoint}`) on `aws-external-anthropic.{region}.api.aws`, with "
            "either SigV4 or API-key auth. You get full feature parity with the first-party Claude API "
            "— Agent Skills, code execution, beta headers, MCP — typically with same-day access to new "
            "features. Pick this when you need the full Anthropic feature set inside AWS.\n\n"
            "Both run as separate capacity pools, and you can fail over between them."
        ),
        expected_facts=(
            "Claude in Amazon Bedrock is operated by AWS with no Anthropic operator access.",
            "Claude in Amazon Bedrock serves the Messages API at /anthropic/v1/messages.",
            "Claude in Amazon Bedrock authenticates via AWS IAM (SigV4), typically with a Bedrock service role.",
            "The Anthropic SDKs add Bedrock support via packages like anthropic[bedrock].",
            "Claude Platform on AWS is Anthropic-operated and billed through AWS Marketplace.",
            "Claude Platform on AWS uses regular Claude API endpoints with SigV4 or API key auth.",
            "Bedrock is the right choice for FedRAMP High, IL4, IL5, or HIPAA workloads.",
        ),
        note="",
    ),

    E2ECase(
        query="how do I set up an MCP connection",
        expected_url_substrings=(
            "/agents-and-tools/mcp-connector",
            "/agents-and-tools/remote-mcp-servers",
        ),
        reference_answer=(
            "Use the [MCP connector]"
            "(https://platform.claude.com/docs/en/agents-and-tools/mcp-connector) to connect to remote "
            "MCP servers directly from the Messages API — no separate MCP client needed. The current "
            "version requires the beta header `anthropic-beta: mcp-client-2025-11-20`.\n\n"
            "A request has two parts:\n\n"
            "- `mcp_servers` — an array of server definitions. Each entry has `type: \"url\"`, the "
            "server `url`, a `name`, and optional `authorization_token` for OAuth bearer auth.\n"
            "- `tools` — entries of type `mcp_toolset` referencing a server by `mcp_server_name`. You "
            "can enable all tools, allowlist specific tools, or denylist unwanted ones.\n\n"
            "Servers must be publicly reachable over HTTP (Streamable HTTP or SSE transports); local "
            "stdio servers cannot be connected directly. Only MCP tool calls are currently supported "
            "from the spec — not prompts, resources, or sampling. Responses include `mcp_tool_use` and "
            "`mcp_tool_result` content blocks, each tagged with `server_name`.\n\n"
            "If you manage your own MCP client (e.g. for stdio servers, prompts, or resources), the "
            "Anthropic SDKs provide helper functions (`mcpTools`, `mcpMessages`, `mcpResourceToContent`, "
            "`mcpResourceToFile`) to convert between MCP and Claude API types.\n\n"
            "The MCP connector is available on the Claude API, Claude Platform on AWS, and Microsoft "
            "Foundry; it is **not** available on Amazon Bedrock or Vertex AI. For a directory of "
            "third-party servers you can connect to, see [Remote MCP servers]"
            "(https://platform.claude.com/docs/en/agents-and-tools/remote-mcp-servers)."
        ),
        expected_facts=(
            "The MCP connector lets you connect to remote MCP servers directly from the Messages API.",
            "It requires the beta header anthropic-beta: mcp-client-2025-11-20.",
            "Server connections are configured via the mcp_servers array (type, url, name, authorization_token).",
            "Tools are enabled with entries of type mcp_toolset that reference a server by mcp_server_name.",
            "Servers must be publicly accessible over HTTP; local stdio MCP servers cannot be connected directly.",
            "Currently only MCP tool calls are supported (not prompts, resources, or sampling).",
            "The MCP connector is not available on Amazon Bedrock or Vertex AI.",
        ),
        note="",
    ),
]
