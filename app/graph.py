"""Bounded, source-backed knowledge-graph extraction."""
from __future__ import annotations

import os
import re
import unicodedata
from pathlib import Path
from typing import Annotated, Literal

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.config import GENERATOR_MODEL as MODEL_NAME
from app.experiments import fingerprint
from app.tracing import span
from app.config import settings
from app.runtime import invoke_model


EntityKind = Literal["concept", "api", "model", "parameter", "value", "service"]
RelationKind = Literal[
    "uses", "supports", "requires", "has_parameter", "default_value",
    "returns", "limits", "alternative_to",
    "invalidates", "eligible_for", "is_estimate", "configures",
]
EntityName = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
GRAPH_PROMPT = (Path(__file__).parent / "prompts" / "extract_graph.md").read_text(encoding="utf-8")
GRAPH_MAX_TOKENS = 4096


class Entity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: EntityName
    kind: EntityKind


class Relationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Entity
    target: Entity
    kind: RelationKind
    evidence_quote: str = Field(min_length=10, max_length=600)


class GraphExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relationships: list[Relationship] = Field(default_factory=list, max_length=8)


class ProposedRelationship(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: Entity
    target: Entity
    kind: RelationKind
    evidence_start: int = Field(ge=1, strict=True)
    evidence_end: int = Field(ge=1, strict=True)


class ProposedExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relationships: list[ProposedRelationship] = Field(default_factory=list, max_length=8)


EXTRACTOR_VERSION = fingerprint({
    "prompt": GRAPH_PROMPT,
    "schema": GraphExtraction.model_json_schema(),
    "proposal_schema": ProposedExtraction.model_json_schema(),
    "model": MODEL_NAME,
    "max_tokens": GRAPH_MAX_TOKENS,
    "temperature": 0.0,
    "method": "function_calling",
    "validation_version": 6,
    "identity_version": 1,
    "input_projection_version": 2,
    "timeout_s": 60,
    "max_retries": 0,
})

# The reviewed pilot schema remains readable; new writes use the current signature.
READABLE_EXTRACTOR_VERSIONS = (
    EXTRACTOR_VERSION,
    "09b31b8a19cf7303e0f9756f4845babdff7b8df8ef6a736416f3f86393e97ed1",
    "ea3afdf905e6b907639e81b18389b80c7e69d115eab722d28973c9091101d6a1",
    "3e59a250f586d889aeaa56463c8958e40c682567c78fe6f9e03b9c0ba927587a",
)


def valid_relation_roles(kind: str, source_kind: str, target_kind: str) -> bool:
    actors = {"concept", "api", "model", "service"}
    if kind == "uses":
        return source_kind in actors
    if kind == "returns":
        return source_kind in {"api", "service"}
    if kind == "has_parameter":
        return source_kind in actors and target_kind == "parameter"
    if kind == "default_value":
        return source_kind == "parameter" and target_kind == "value"
    if kind == "alternative_to":
        return source_kind == target_kind
    if kind == "supports":
        return source_kind in actors
    if kind == "eligible_for":
        return source_kind in actors and target_kind == "concept"
    if kind == "configures":
        return source_kind == "parameter" and target_kind in actors
    if kind == "is_estimate":
        return source_kind in {"concept", "parameter", "value"} and target_kind == "value"
    if kind == "invalidates":
        return source_kind in actors | {"parameter"} and target_kind in actors
    if kind in {"requires", "limits"}:
        return source_kind in actors | {"parameter"} and target_kind in actors | {"parameter", "value"}
    return False


def normalized_name(name: str) -> str:
    return " ".join(unicodedata.normalize("NFC", name).split())


def entity_id(entity: Entity) -> str:
    name = normalized_name(entity.name)
    if entity.kind in ("concept", "service"):
        name = name.casefold()
    return fingerprint({"kind": entity.kind, "name": name})


def relationship_id(relationship: Relationship) -> str:
    return fingerprint({
        "source": entity_id(relationship.source),
        "kind": relationship.kind,
        "target": entity_id(relationship.target),
    })


def validate_evidence(extraction: GraphExtraction, text: str) -> None:
    normalized_text = normalized_name(text)
    for relationship in extraction.relationships:
        if not valid_relation_roles(relationship.kind, relationship.source.kind, relationship.target.kind):
            raise ValueError("relationship kind does not match its entity roles")
        if relationship.evidence_quote not in text:
            raise ValueError("extracted evidence quote does not occur in its source chunk")
        if entity_id(relationship.source) == entity_id(relationship.target):
            raise ValueError("self-relations are not accepted")
        if relationship.kind == "default_value":
            if relationship.source.kind != "parameter" or relationship.target.kind != "value":
                raise ValueError("default_value must link a parameter to a value")
            if not re.search(r"\bdefaults?\b", relationship.evidence_quote, re.IGNORECASE):
                raise ValueError("default_value requires explicit default wording in its evidence")
        for entity in (relationship.source, relationship.target):
            name = normalized_name(entity.name)
            haystack = normalized_text
            if entity.kind in ("concept", "service"):
                name, haystack = name.casefold(), haystack.casefold()
            if name not in haystack:
                raise ValueError("extracted entity name does not occur in its source chunk")


def prose_from_chunk(text: str) -> str:
    lines = []
    fence = None
    for line in text.splitlines(keepends=True):
        marker = re.match(r"^\s*(`{3,}|~{3,})", line)
        if marker:
            current = marker.group(1)
            if fence is None:
                fence = current
            elif current[0] == fence[0] and len(current) >= len(fence):
                fence = None
            continue
        if fence is None:
            lines.append(line)
    return "".join(lines)


def make_extractor():
    model = ChatAnthropic(
        model=MODEL_NAME,
        api_key=os.environ["ANTHROPIC_API_KEY"],
        base_url=settings().anthropic_url,
        max_tokens=GRAPH_MAX_TOKENS,
        temperature=0.0,
        timeout=60.0,
        max_retries=0,
    )
    return model.with_structured_output(
        ProposedExtraction, method="function_calling", include_raw=True,
    )


def extract_graph(text: str, *, extractor=None, diagnostics: list | None = None) -> GraphExtraction:
    with span("graph.extract", metadata={"extractor_version": EXTRACTOR_VERSION}) as observation:
        prose = prose_from_chunk(text)
        if not any(
            line.strip() and not line.startswith(("[Page:", "[Section:"))
            for line in prose.splitlines()
        ):
            observation.update(output={"n_relationships": 0, "reason": "no prose"})
            return GraphExtraction()
        lines = prose.splitlines(keepends=True)
        numbered = "".join(f"{index}: {line}" for index, line in enumerate(lines, start=1))
        result = invoke_model(extractor or make_extractor(),[
            SystemMessage(GRAPH_PROMPT), HumanMessage(numbered),
        ],max_tokens=GRAPH_MAX_TOKENS,stage_name='extraction')
        raw = result["raw"]
        if (result["parsing_error"] is not None or result["parsed"] is None) and diagnostics is None:
            raise ValueError("graph extraction did not produce valid structured output")
        if raw.response_metadata.get("stop_reason") in (
            "max_tokens", "pause_turn", "model_context_window_exceeded",
        ) or raw.invalid_tool_calls or len(raw.tool_calls) != 1:
            raise ValueError("graph extraction ended with incomplete or ambiguous output")
        payload = raw.tool_calls[0]['args']
        if diagnostics is not None:
            if set(payload) != {'relationships'} or not isinstance(payload['relationships'],list) or len(payload['relationships']) > 8:
                raise ValueError('invalid top-level extraction proposal contract')
            valid_items = []
            for item in payload['relationships']:
                try:
                    valid_items.append(ProposedRelationship.model_validate(item))
                except ValueError as error:
                    diagnostics.append({'proposal_item':item,'classification':'schema_rejected',
                                        'reason':str(error)[:600]})
            proposed = ProposedExtraction(relationships=valid_items)
        else:
            proposed = ProposedExtraction.model_validate(result["parsed"])
        if diagnostics is not None:
            diagnostics.append({'proposal':payload,'usage':raw.usage_metadata,
                                'classification':'parsed_proposals'})
        relationships = []
        for item in proposed.relationships:
            try:
                if not 1 <= item.evidence_start <= item.evidence_end <= len(lines):
                    raise ValueError("graph evidence line range is outside its source chunk")
                quote = "".join(lines[item.evidence_start - 1:item.evidence_end]).rstrip("\r\n")
                relationship = Relationship(source=item.source,target=item.target,kind=item.kind,evidence_quote=quote)
                validate_evidence(GraphExtraction(relationships=[relationship]),prose)
                relationships.append(relationship)
            except ValueError as error:
                if diagnostics is None:
                    raise
                diagnostics.append({'proposal_item':item.model_dump(),'classification':'validation_rejected',
                                    'error_kind':type(error).__name__,'reason':str(error)[:600]})
        extraction = GraphExtraction(relationships=relationships)
        validate_evidence(extraction, prose)
        validate_evidence(extraction, text)
        observation.update(output={"n_relationships": len(extraction.relationships)})
        return extraction
