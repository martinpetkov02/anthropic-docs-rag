from __future__ import annotations

import json
import time
from hashlib import sha1

import pytest

from app.attributed_agent import (
    _strip_prose_links,
    parse_and_check_composition,
    render_attributed,
)
from app.grounding import ApprovedClaim, ApprovedEvidence, Topic, UnresolvedTopic, VerifiedSelection
from app.portable_agent import (
    PortableAuditWire,
    PortableCite,
    PortableCompositionWire,
    PortableInventoryWire,
    PortableTopicDraft,
    extract_portable_request,
    parse_and_check_portable_composition,
    resolve_verbatim_quote,
    strict_json_schema,
)
from app.request_inventory import OriginalRequest, QueryProposal, freeze_request
from app.table_footnotes import _strip_inline_code


def test_strict_json_schema_inlines_refs_and_locks_objects():
    for cls in (PortableInventoryWire, QueryProposal, PortableCompositionWire, PortableAuditWire):
        schema = strict_json_schema(cls)
        serialized = json.dumps(schema)
        assert '"$ref"' not in serialized
        assert '"$defs"' not in serialized
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == set(schema["properties"].keys())


def test_resolve_verbatim_quote_exact_and_whitespace_normalized():
    src = "Header\n\n| Field | Description |\n|---|---|\n| `allowed_callers` | Controls direct or code invocation. |\n"
    exact = resolve_verbatim_quote(src, "Controls direct or code invocation.")
    assert exact is not None
    assert src[exact[0] : exact[1]] == "Controls direct or code invocation."

    norm = resolve_verbatim_quote(src, "`allowed_callers` |   Controls direct\nor code invocation.")
    assert norm is not None
    assert src[norm[0] : norm[1]] == "`allowed_callers` | Controls direct or code invocation."

    assert resolve_verbatim_quote(src, "Controls indirect or code invocation.") is None
    assert resolve_verbatim_quote(src, "short") is None
    assert resolve_verbatim_quote(src, "---|---|\n|") is None


def test_parse_portable_composition_survives_secondary_cite_miss_and_rejects_invented():
    text = "The Files API is not supported on Amazon Bedrock. Zero Data Retention is not eligible."
    chunk = {
        "citation_id": "S1",
        "source_url": "https://platform.claude.com/docs/en/build-with-claude/files",
        "source_title": "Files API",
        "heading_path": ["Availability"],
        "text": text,
        "content_hash": sha1(text.encode()).hexdigest(),
        "corpus_id": "c1",
        "chunk_key": "k1",
    }
    topics = [Topic(id="F1", question="Bedrock?"), Topic(id="F2", question="Vertex?")]

    wire = PortableCompositionWire(
        topics=[
            PortableTopicDraft(
                topic_id="F1",
                status="answered",
                prose="The Files API is not supported on Amazon Bedrock. [raw link](https://platform.claude.com/docs)",
                citations=[
                    PortableCite(source_id="S1", verbatim_quote="nonexistent first span"),
                    PortableCite(source_id="S1", verbatim_quote="The Files API is not supported on Amazon Bedrock."),
                ],
            ),
            PortableTopicDraft(
                topic_id="F2",
                status="answered",
                prose="Unsupported claim with invented quote.",
                citations=[PortableCite(source_id="S1", verbatim_quote="Supported on Vertex AI.")],
            ),
        ]
    )

    proposals, errors = parse_and_check_portable_composition(wire, topics, [("S1", chunk)])
    assert proposals["F1"] is not None
    assert "https://" not in proposals["F1"].prose
    assert proposals["F1"].evidence[0].quote == "The Files API is not supported on Amazon Bedrock."
    assert proposals["F2"] is None
    assert any("F2:quote_not_verbatim" in e for e in errors)


def test_procedure_allows_documented_limitation_without_code_fence():
    text = "Only 5-minute and 1-hour cache TTLs are supported.\n```json\n{\"ttl\": \"1h\"}\n```"
    chunk = {
        "citation_id": "S1",
        "source_url": "https://platform.claude.com/docs/en/build-with-claude/prompt-caching",
        "source_title": "Prompt caching",
        "heading_path": ["TTL support"],
        "text": text,
        "content_hash": sha1(text.encode()).hexdigest(),
        "corpus_id": "c1",
        "chunk_key": "k1",
    }
    topics = [Topic(id="F1", question="enable (Subject: cache)", answer_kind="procedure")]
    limitation_prose = PortableCompositionWire(
        topics=[
            PortableTopicDraft(
                topic_id="F1",
                status="answered",
                prose="A seven-day TTL is not supported; only 5-minute and 1-hour cache TTLs are supported.",
                citations=[PortableCite(source_id="S1", verbatim_quote="Only 5-minute and 1-hour cache TTLs are supported.")],
            )
        ]
    )

    proposals, errors = parse_and_check_portable_composition(limitation_prose, topics, [("S1", chunk)])
    assert proposals["F1"] is not None
    assert not errors


def test_single_subject_either_or_comparison_coerces_to_lookup():
    from unittest.mock import patch
    from app import portable_agent
    from app.portable_agent import PortableSpanUnit, PortableSubjectSpan, PortableWordSpan

    wire = PortableInventoryWire(
        units=[
            PortableSpanUnit(
                kind="comparison",
                subject_spans=[PortableSubjectSpan(source_id="Q", first_word=3, last_word=4)],
                field_spans=[
                    PortableWordSpan(source_id="Q", first_word=6, last_word=6),
                    PortableWordSpan(source_id="Q", first_word=8, last_word=8),
                ],
                identifier_type="none",
            )
        ]
    )
    with patch.object(portable_agent, "invoke_portable_structured", return_value=(wire, {}, None)):
        res = extract_portable_request("Are the params objects validated synchronously or asynchronously?", model_name="m")
    assert res["status"] == "validated"
    assert res["inventory"]["units"][0]["kind"] == "lookup"


def test_rag01_rag02_rag03_inventory_edge_cases():
    # RAG-01: elliptical follow-up inherits field fragment from conversation context
    conv = [{"role": "user", "content": "What is the context window of Claude Sonnet 4.6?"}]
    inv_followup = OriginalRequest(
        units=[{"kind": "lookup", "subjects": ["Claude Haiku"], "property_fragments": ["context window"]}],
        reason="followup",
    )
    frozen_followup = freeze_request("What about Claude Haiku?", inv_followup, conversation=conv)
    assert frozen_followup.topics()[0].question == "context window (Subject: Claude Haiku)"

    # RAG-02: punctuation-only question short-circuits without calling provider
    res = extract_portable_request("??? !!! ...", model_name="unused")
    assert res["status"] == "invalid"
    assert res["repairable"] is False

    # RAG-03: open overview lookup allows empty property_fragments; procedures still require an explicit field
    inv_short = OriginalRequest(units=[{"kind": "lookup", "subjects": ["pricing"], "property_fragments": []}], reason="short")
    frozen_short = freeze_request("pricing", inv_short)
    assert "overview of pricing" in frozen_short.topics()[0].question

    inv_explain = OriginalRequest(units=[{"kind": "lookup", "subjects": ["extended thinking"], "property_fragments": []}], reason="explain")
    frozen_explain = freeze_request("what is extended thinking and how do I use it", inv_explain)
    assert "overview of extended thinking" in frozen_explain.topics()[0].question

    inv_proc_missing_field = OriginalRequest(units=[{"kind": "procedure", "subjects": ["extended thinking"], "property_fragments": []}], reason="proc")
    with pytest.raises(ValueError, match="explicit field"):
        freeze_request("how do I use extended thinking", inv_proc_missing_field)


def test_attributed_parser_rejects_cross_topic_cited_block():
    text = "Prompt caching supports 5m and 1h TTLs."
    chunk = {
        "citation_id": "S1",
        "source_url": "https://platform.claude.com/docs/en/build-with-claude/prompt-caching",
        "source_title": "Prompt caching",
        "heading_path": [],
        "text": text,
        "content_hash": sha1(text.encode()).hexdigest(),
    }
    blocks = [
        {
            "type": "text",
            "text": "[[F1]]\n5m TTL.\n[[F2]]\n1h TTL.",
            "citations": [
                {
                    "type": "char_location",
                    "document_index": 0,
                    "start_char_index": 0,
                    "end_char_index": len(text),
                    "cited_text": text,
                }
            ],
        }
    ]
    topics = [Topic(id="F1", question="5m?"), Topic(id="F2", question="1h?")]
    _, errors = parse_and_check_composition(blocks, topics, [("S1", chunk)])
    assert "single_cited_block_spans_multiple_topics" in errors


def test_render_attributed_deduplicates_root_badge_and_escapes_markdown():
    url = "https://platform.claude.com/docs/en/build-with-claude/prompt-caching(v2)"
    s1_text = "Default cache duration is 5 minutes."
    s2_text = "Extended cache duration is 1 hour via ttl='1h'."
    chunks = [
        {
            "citation_id": "S1",
            "source_url": url,
            "source_title": "Prompt [caching]",
            "heading_path": [],
            "text": s1_text,
            "content_hash": sha1(s1_text.encode()).hexdigest(),
            "corpus_id": "c1",
            "chunk_key": "k1",
        },
        {
            "citation_id": "S2",
            "source_url": url,
            "source_title": "Prompt [caching]",
            "heading_path": ["1-hour [TTL]"],
            "text": s2_text,
            "content_hash": sha1(s2_text.encode()).hexdigest(),
            "corpus_id": "c1",
            "chunk_key": "k2",
        },
    ]
    claim = ApprovedClaim(
        id="F1",
        text="Supported cache durations are 5 minutes and 1 hour.",
        evidence=(
            ApprovedEvidence("S1", s1_text, chunks[0]["content_hash"], url, "c1", "k1", span_start=0, span_end=len(s1_text)),
            ApprovedEvidence("S2", s2_text, chunks[1]["content_hash"], url, "c1", "k2", span_start=0, span_end=len(s2_text)),
        ),
    )
    rendered = render_attributed(VerifiedSelection((claim,), (UnresolvedTopic("F2", "7-day TTL"),)), chunks)
    assert r"[Prompt \[caching\] — 1-hour \[TTL\]](https://platform.claude.com/docs/en/build-with-claude/prompt-caching%28v2%29)" in rendered
    assert r"[Prompt \[caching\]](" not in rendered
    assert "Not verified from the retrieved evidence: 7-day TTL" in rendered


def test_strip_prose_links_removes_bare_urls_but_preserves_code_fences():
    raw = "See https://evil.example/x and [docs](https://evil.example/y).\n```bash\ncurl https://api.anthropic.com/v1/messages\n```"
    cleaned = _strip_prose_links(raw)
    assert "evil.example" not in cleaned
    assert "https://api.anthropic.com/v1/messages" in cleaned


def test_strip_inline_code_handles_many_unclosed_backticks_linearly():
    t0 = time.monotonic()
    out = _strip_inline_code("`" * 5000 + " trailing")
    assert time.monotonic() - t0 < 0.2
    assert out.endswith("trailing")
