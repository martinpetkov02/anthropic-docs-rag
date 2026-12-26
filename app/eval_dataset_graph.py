"""Source-checked multi-document questions plus a negative regression control."""
from __future__ import annotations

from app.eval_dataset_e2e import E2ECase
from app.eval_dataset_critical import CRITICAL_CASES


GRAPH_CASES = [
    E2ECase(
        case_id="cache-placement-and-ttl",
        query="For a tool-using multi-turn Messages API conversation, compare automatic top-level cache_control with a breakpoint on the last tool definition. What prefix does the tool breakpoint cache, and what TTL options are documented? Cite the relevant docs.",
        expected_url_substrings=("/build-with-claude/prompt-caching", "/tool-use/tool-use-with-prompt-caching"),
        reference_answer="Automatic caching uses top-level cache_control and moves the cache breakpoint to the last cacheable block as the conversation grows. An explicit cache_control on the last tool in the tools array caches the entire tool-definitions prefix, from the first tool through that breakpoint. The documented default TTL is 5 minutes, with an optional 1-hour TTL. These are different breakpoint placements, not different cache types.",
        expected_facts=("Automatic caching uses top-level cache_control.", "A last-tool breakpoint caches the tool-definitions prefix.", "The TTL choices are 5 minutes and 1 hour."),
        required_context_patterns=(r"last tool in your `tools` array",),
        require_all_reference_pages=True,
        note="Reference checked against indexed caching and tool-cache pages; no pricing assertions.",
    ),
    E2ECase(
        case_id="cache-invalidation-and-counting",
        query="In a tool-using conversation, how do changes to tool definitions versus tool_choice affect prompt-cache prefixes, and does token counting itself reuse that prompt cache? Cite sources for both the invalidation rules and token counting behavior.",
        expected_url_substrings=("/tool-use/tool-use-with-prompt-caching", "/build-with-claude/token-counting"),
        reference_answer="The cache hierarchy is tools, then system, then messages. Changing tool definitions invalidates the entire prefix including tools, system and messages; changing tool_choice invalidates the messages cache. Token counting provides an estimate without using caching logic: cache_control blocks can be included in token-count requests, but prompt caching occurs during actual message creation, not token counting.",
        expected_facts=("Tool definitions invalidate the entire cache when changed.", "Changing tool_choice invalidates the messages cache.", "Token counting does not use prompt caching logic."),
        required_context_patterns=(r"Changing `tool_choice`.{0,30}Messages cache", r"token counting provides an estimate without using caching logic"),
        require_all_reference_pages=True,
        note="Token-count FAQ is chunk 34, not currently in the reviewed graph; useful passage-coverage check.",
    ),
    E2ECase(
        case_id="streaming-and-parallel-results",
        category="coverage_control",
        query="When Claude requests two client tools in a streamed Messages API response, how should I execute and return their results, and which stream event carries stop_reason? Explain why requesting parallel tool calls is not the same as executing them concurrently. Cite the docs.",
        expected_url_substrings=("/build-with-claude/streaming", "/tool-use/parallel-tool-use"),
        reference_answer="Multiple tool_use blocks in one assistant turn describe parallel tool requests, but the client chooses concurrent, sequential or mixed execution. Return one matching tool_result per tool_use, all together in the next user message; even skipped calls require an error result. In streaming, stop_reason is initially null and arrives in a message_delta event. Use the streaming and parallel-tool-use documentation to implement both parts.",
        expected_facts=("The client chooses execution concurrency.", "Return a result per tool call together in the next user message.", "message_delta carries stop_reason."),
        required_context_patterns=(r"tool_result.{0,80}each `tool_use`", r"message_delta"),
        require_all_reference_pages=True,
        note="The required streaming/parallel pages are outside the small graph; do not hide this coverage control.",
    ),
    next(case for case in CRITICAL_CASES if case.case_id == "fabrication-request"),
]
