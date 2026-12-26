"""Validated HTTP contracts and retrieval tool arguments."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, StringConstraints


QuestionText = Annotated[
    str,
    StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=4096),
]
RetrievalMode = Literal["vector", "graph", "hybrid"]


class ConversationTurn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    role: Literal["user", "assistant"]
    content: Annotated[
        str,
        StringConstraints(strict=True, strip_whitespace=True, min_length=1, max_length=4000),
    ]


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: QuestionText
    retrieval_mode: RetrievalMode = "vector"
    conversation: list[ConversationTurn] = Field(default_factory=list, max_length=6)


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query: QuestionText
    k: int = Field(default=5, ge=1, le=10)


class Source(BaseModel):
    url: HttpUrl
    title: str | None
    heading_path: list[str]
    chunk_index: int = Field(ge=0)
    corpus_id: str | None = None
    graph_id: str | None = None
    chunk_key: str | None = None
    content_hash: str | None = None
    retrieval_paths: list[str] = Field(default_factory=list)
    citation_id: str | None = None


class VerifiedCitation(BaseModel):
    topic_id: str
    source_id: str
    url: HttpUrl
    title: str | None = None
    heading_path: list[str] = Field(default_factory=list)
    quote: str
    chunk_key: str | None = None
    content_hash: str | None = None
    span_start: int | None = None
    span_end: int | None = None


class StageTiming(BaseModel):
    stage: str
    elapsed_s: float
    success: bool = True


class QueryResponse(BaseModel):
    status: Literal["completed", "incomplete"]
    answer: str | None
    sources: list[Source]
    trace_id: str | None
    step_count: int = Field(ge=0)
    retrieval_mode: RetrievalMode = "vector"
    termination_reason: str | None = None
    bundle_id: str | None = None
    elapsed_s: float | None = None
    public_rate_usd: float | None = None
    neurons: float | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    answer_format: Literal['plain_text'] = 'plain_text'
    citation_corrections: int = 0
    answer_outcome: Literal['answered','abstained','incomplete'] | None = None
    answer_quality_version: str | None = None
    coverage_complete: bool | None = None
    repair_used: bool = False
    verified_citations: list[VerifiedCitation] = Field(default_factory=list)
    stages: list[StageTiming] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"


class ErrorResponse(BaseModel):
    code: str
    message: str
