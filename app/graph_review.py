"""Bounded, explicitly model-based review of pending graph evidence."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field

from app.config import GENERATOR_MODEL as MODEL_NAME
from app.experiments import fingerprint
from app.graph import prose_from_chunk
from app.tracing import span
from app.config import settings
from app.runtime import invoke_model


REVIEW_PROMPT = (Path(__file__).parent / "prompts" / "review_graph.md").read_text(encoding="utf-8")


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")

    item: int = Field(ge=1, strict=True)
    decision: Literal["accept", "reject", "uncertain"]
    reason: str = Field(min_length=5, max_length=400)
    qualification: str = Field(default="", max_length=400)


class EvidenceReview(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decisions: list[ReviewDecision] = Field(max_length=8)


REVIEW_VERSION = fingerprint({
    "prompt": REVIEW_PROMPT, "schema": EvidenceReview.model_json_schema(),
    "model": MODEL_NAME, "temperature": 0.0, "max_tokens": 2048,
    "method": "function_calling", "timeout_s": 60, "max_retries": 0,
    "validation_version": 1,
})
REVIEWER_ID = f"llm-support-review/{MODEL_NAME}/{REVIEW_VERSION}"


def make_reviewer():
    model = ChatAnthropic(
        model=MODEL_NAME, api_key=os.environ["ANTHROPIC_API_KEY"],
        base_url=settings().anthropic_url, max_tokens=2048,
        temperature=0.0, timeout=60.0, max_retries=0,
    )
    return model.with_structured_output(EvidenceReview, method="function_calling", include_raw=True)


def review_relationships(text: str, evidence: list[dict], *, reviewer=None) -> EvidenceReview:
    if not 1 <= len(evidence) <= 8:
        raise ValueError("review requires 1-8 evidence items")
    if any(row["quote"] not in text for row in evidence):
        raise ValueError("review quote does not occur in its source")
    items = [
        {"item": index, **{key: row[key] for key in ("source", "source_kind", "kind", "target", "target_kind", "quote")}}
        for index, row in enumerate(evidence, start=1)
    ]
    with span("graph.review", metadata={"review_version": REVIEW_VERSION, "model": MODEL_NAME}) as observation:
        result = invoke_model(reviewer or make_reviewer(),[
            SystemMessage(REVIEW_PROMPT),
            HumanMessage(json.dumps({"source_chunk": prose_from_chunk(text), "items": items}, ensure_ascii=False)),
        ],max_tokens=2048,stage_name='review')
        raw = result["raw"]
        if result["parsing_error"] is not None or result["parsed"] is None:
            raise ValueError("review did not produce valid structured output")
        if raw.invalid_tool_calls or len(raw.tool_calls) != 1 or raw.response_metadata.get("stop_reason") in (
            "max_tokens", "pause_turn", "model_context_window_exceeded",
        ):
            raise ValueError("review output is incomplete or ambiguous")
        review = EvidenceReview.model_validate(result["parsed"])
        indices = [decision.item for decision in review.decisions]
        if len(indices) != len(evidence) or set(indices) != set(range(1, len(evidence) + 1)):
            raise ValueError("review must cover every item exactly once")
        observation.update(output={"decisions": review.model_dump()})
        return review
