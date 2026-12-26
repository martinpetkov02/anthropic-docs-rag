"""Hand-curated golden dataset for retrieval eval.

Each entry: a query a real user might ask, plus URL substring(s) that
identify the page(s) considered correct hits.

Categories of queries we deliberately include:
  - Short keyword queries (1-3 words)
  - Full-sentence questions
  - Paraphrased terminology (user says "memory" but doc says "cache")
  - Specific API/parameter names
  - "How do I..." procedural questions
  - Questions whose answer spans multiple pages

We page-level label rather than chunk-level because chunk indexes change
on every re-chunk; page identity is stable.
"""
from __future__ import annotations

from app.eval import QueryCase

GOLDEN_QUERIES: list[QueryCase] = [
    # --- Prompt caching cluster (paraphrasing / synonyms) ---
    QueryCase(
        query="how does prompt caching work",
        expected_url_substrings=("/build-with-claude/prompt-caching",),
        note="Direct lookup — should be top-1.",
    ),
    QueryCase(
        query="cache TTL",
        expected_url_substrings=("/build-with-claude/prompt-caching",),
        note="Short keyword query about cache lifetime.",
    ),
    QueryCase(
        query="reuse expensive context across API calls",
        expected_url_substrings=("/build-with-claude/prompt-caching",),
        note="Paraphrased — user describes the problem prompt caching solves "
             "without using the term 'cache'.",
    ),

    # --- Stop reasons / streaming ---
    QueryCase(
        query="what does the stop_reason field tell me",
        expected_url_substrings=("/build-with-claude/handling-stop-reasons",),
    ),
    QueryCase(
        query="why did claude stop generating early",
        expected_url_substrings=(
            "/build-with-claude/handling-stop-reasons",
            "/build-with-claude/refusals-and-fallback",
        ),
        note="Either page is a reasonable hit.",
    ),
    QueryCase(
        query="streaming responses server sent events",
        expected_url_substrings=("/build-with-claude/streaming",),
    ),

    # --- Tool use ---
    QueryCase(
        query="how to define tools for claude",
        expected_url_substrings=("/agents-and-tools/tool-use/define-tools",),
    ),
    QueryCase(
        query="parallel tool calls",
        expected_url_substrings=("/agents-and-tools/tool-use/parallel-tool-use",),
    ),
    QueryCase(
        query="agent loop tool use example",
        expected_url_substrings=(
            "/agents-and-tools/tool-use/build-a-tool-using-agent",
            "/agents-and-tools/tool-use/how-tool-use-works",
        ),
    ),

    # --- Token counting / cost ---
    QueryCase(
        query="how to count tokens in a request",
        expected_url_substrings=("/build-with-claude/token-counting",),
    ),
    QueryCase(
        query="cost of an API call",
        expected_url_substrings=(
            "/build-with-claude/token-counting",
            "/build-with-claude/cache-diagnostics",
        ),
        note="No dedicated 'cost' page — token counting is the closest.",
    ),

    # --- Extended thinking / reasoning ---
    QueryCase(
        query="extended thinking budget",
        expected_url_substrings=(
            "/build-with-claude/extended-thinking",
            "/build-with-claude/task-budgets",
        ),
    ),
    QueryCase(
        query="how to control claude's reasoning depth",
        expected_url_substrings=(
            "/build-with-claude/extended-thinking",
            "/build-with-claude/effort",
            "/build-with-claude/adaptive-thinking",
        ),
    ),

    # --- Files / vision / PDFs ---
    QueryCase(
        query="upload a PDF to claude",
        expected_url_substrings=(
            "/build-with-claude/pdf-support",
            "/build-with-claude/files",
        ),
    ),
    QueryCase(
        query="claude can see images",
        expected_url_substrings=("/build-with-claude/vision",),
        note="Plain-language phrasing.",
    ),

    # --- MCP ---
    QueryCase(
        query="model context protocol setup",
        expected_url_substrings=(
            "/agents-and-tools/mcp-connector",
            "/agents-and-tools/mcp-tunnels/",
            "/agents-and-tools/remote-mcp-servers",
        ),
    ),

    # --- Embeddings (meta — Anthropic has docs about embeddings even though
    # they don't sell embeddings) ---
    QueryCase(
        query="which embedding model does anthropic recommend",
        expected_url_substrings=("/build-with-claude/embeddings",),
    ),

    # --- Bedrock / Vertex / cloud deployments ---
    QueryCase(
        query="claude on AWS Bedrock",
        expected_url_substrings=(
            "/build-with-claude/claude-in-amazon-bedrock",
            "/build-with-claude/claude-platform-on-aws",
        ),
    ),
    QueryCase(
        query="claude on google cloud vertex",
        expected_url_substrings=("/build-with-claude/claude-on-vertex-ai",),
    ),

    # --- Adversarial: a query whose answer is intentionally NOT in the
    # focused subset, to test whether retrieval gracefully degrades.
    # Comment this out if running before the full English index lands.
    # QueryCase(
    #     query="how to set up authentication and get an API key",
    #     expected_url_substrings=("/getting-started/",),
    #     note="Coverage test — only works after expanding to English-only.",
    # ),
]
