"""Ask the agent a question and watch the loop run.

Usage:
    python -m scripts.ask "how does prompt caching work"
    python -m scripts.ask --stream "what's the difference between extended thinking and adaptive thinking"

Two modes:
  - default: invoke the agent, print a summary trace + the final answer.
  - --stream: stream the answer token-by-token (with tool calls / results
    surfaced as structured lines as they happen).
"""
from __future__ import annotations

import argparse
import logging
import sys
from uuid import UUID

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.agent import ask, stream_tokens,final_answer
from app.retrieval import warmup as warmup_retrieval


def _format_tool_calls(msg: AIMessage) -> str:
    """Render an assistant message's tool_calls compactly."""
    parts = []
    for call in msg.tool_calls or []:
        args = call.get("args") or {}
        parts.append(f"{call['name']}({', '.join(f'{k}={v!r}' for k, v in args.items())})")
    return " ; ".join(parts)


def _print_text_content(msg) -> None:
    """Anthropic content blocks come back as a list of dicts when there
    are tool calls alongside text. Pull just the text bits."""
    if isinstance(msg.content, str):
        print(msg.content)
        return
    for block in msg.content:
        if isinstance(block, dict) and block.get("type") == "text":
            print(block["text"])


def run(question: str, *, retrieval_mode: str = "vector", bundle_id: UUID | None = None) -> int:
    print(f"User: {question}\n")
    final = ask(question, retrieval_mode=retrieval_mode,bundle_id=bundle_id)

    # Walk the message log and pretty-print what the agent did.
    for i, msg in enumerate(final["messages"]):
        if isinstance(msg, HumanMessage):
            continue  # already printed
        if isinstance(msg, AIMessage):
            tcalls = _format_tool_calls(msg)
            if tcalls:
                print(f"  ► tool call: {tcalls}")
            else:
                if msg is final['messages'][-1]:
                    print('Assistant:')
                    print(final_answer(final) or '[incomplete answer]')
        elif isinstance(msg, ToolMessage):
            preview = (msg.content or "")[:300].replace("\n", " ")
            print(f"  ◀ tool result ({len(msg.content)} chars): {preview}…")
    print(f"\n[steps used: {final['step_count']}]")
    return 0 if final['completion_status'] == 'completed' else 1


def run_streaming(question: str, *, retrieval_mode: str = "vector", bundle_id: UUID | None = None) -> int:
    """Token-streamed mode.

    Tool calls and results print as structured single-line events.
    Assistant text is buffered until the shared quality guard completes.
    """
    print(f"User: {question}\n")
    answer_started = False

    completed = False
    for kind, payload in stream_tokens(question, retrieval_mode=retrieval_mode,bundle_id=bundle_id):
        if kind == "tool_call":
            args = payload["args"]
            args_str = ", ".join(f"{k}={v!r}" for k, v in args.items())
            print(f"  ► tool call: {payload['name']}({args_str})")
            answer_started = False
        elif kind == "tool_result":
            print(
                f"  ◀ tool result ({payload['length']} chars): {payload['preview']}…"
            )
            answer_started = False
        elif kind == "token":
            if not answer_started:
                print("Assistant: ", end="", flush=True)
                answer_started = True
            print(payload, end="", flush=True)
        elif kind == "done":
            completed = payload.get('status') == 'completed'
            if answer_started:
                print()  # final newline after streamed answer
            print('\nFinal answer:\n'+(payload.get('answer') or '[incomplete answer]'))
    return 0 if completed else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ask the docs agent a question.")
    parser.add_argument("question", type=str, help="What to ask the agent.")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Show live tool progress followed by the quality-checked answer.",
    )
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="Enable INFO logging."
    )
    parser.add_argument("--mode", choices=("vector", "graph", "hybrid"), default="vector",
                         help="Retrieval path; graph/hybrid currently use the bounded reviewed graph.")
    parser.add_argument('--bundle',type=UUID,help='Explicit inactive bundle for a local experiment.')
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # Quiet down httpx and the SDK's chatty INFO lines.
    logging.getLogger("httpx").setLevel(logging.WARNING)

    # Pre-load the reranker so the user's first query doesn't pay the
    # 5-10s model-load + JIT-warmup cost.
    warmup_retrieval()

    if args.stream:
        return run_streaming(args.question, retrieval_mode=args.mode,bundle_id=args.bundle)
    return run(args.question, retrieval_mode=args.mode,bundle_id=args.bundle)


if __name__ == "__main__":
    sys.exit(main())
