from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from app import metrics, portable_agent
from app.config import Settings
from app.evidence_budget import pack_chunks
from app.graph_research import tokens as graph_tokens
from app.retrieval import RetrievedChunk
from app.source_scope import SourceScope


def test_source_scope_sql_trailing_slash_parity():
    ref = SourceScope(kind="reference")
    clauses, params = ref.sql()
    assert "%/en/api/python/%" in params
    assert "%/en/api/python" in params
    assert ref.includes("https://platform.claude.com/docs/en/api/messages") is True
    assert ref.includes("https://platform.claude.com/docs/en/api/python") is False
    assert ref.includes("https://platform.claude.com/docs/en/api/python/messages") is False

    sdk = SourceScope(kind="sdk", language="python")
    sdk_clauses, sdk_params = sdk.sql()
    assert sdk_params == ["%/en/api/python/%", "%/en/api/python"]
    assert sdk.includes("https://platform.claude.com/docs/en/api/python") is True
    assert sdk.includes("https://platform.claude.com/docs/en/api/python/messages") is True


def test_evidence_budget_pack_chunks_dedups_and_enforces_allowance():
    c1 = RetrievedChunk(
        source_url="https://platform.claude.com/docs/en/a",
        source_title="Doc A",
        heading_path=("Overview",),
        text="Alpha body " * 10,
        distance=0.1,
        chunk_index=0,
        corpus_id="c1",
        chunk_key="k1",
    )
    c1_dup = RetrievedChunk(
        source_url="https://platform.claude.com/docs/en/a",
        source_title="Doc A",
        heading_path=("Overview",),
        text="Alpha body " * 10,
        distance=0.1,
        chunk_index=0,
        corpus_id="c1",
        chunk_key="k1",
    )
    c2_huge = RetrievedChunk(
        source_url="https://platform.claude.com/docs/en/b",
        source_title="Doc B",
        heading_path=("Huge",),
        text="X" * 5000,
        distance=0.2,
        chunk_index=0,
        corpus_id="c1",
        chunk_key="k2",
    )
    registry = {}
    selected, text, _, meta = pack_chunks([c1, c1_dup, c2_huge], k=5, registry=registry, excluded=set(), allowance=600)
    assert len(selected) == 1
    assert selected[0].citation_id == "S1"
    assert meta["omitted_for_size"] == 1
    assert len(text) <= 600


def test_cloudflare_account_id_and_llm_base_url_validation():
    bad_cfg = Settings(llm_base_url="ftp://internal.local/v1")
    with pytest.raises(ValueError, match="invalid endpoint/origin"):
        bad_cfg.validate_exposure()

    cf_cfg = Settings(portable_provider="cloudflare")
    with patch.object(portable_agent, "settings", return_value=cf_cfg), patch.dict(
        os.environ, {"CLOUDFLARE_ACCOUNT_ID": "../bad", "CLOUDFLARE_API_TOKEN": "tok"}
    ):
        with pytest.raises(ValueError, match="32-character hex"):
            portable_agent.resolve_provider_endpoint()

    with patch.object(portable_agent, "settings", return_value=cf_cfg), patch.dict(
        os.environ, {"CLOUDFLARE_ACCOUNT_ID": "a" * 32, "CLOUDFLARE_API_TOKEN": "tok"}
    ):
        prov, url, tok = portable_agent.resolve_provider_endpoint()
        assert prov == "cloudflare"
        assert url.endswith(f"/accounts/{'a' * 32}/ai/v1")
        assert tok == "tok"


def test_metrics_records_neurons_tokens_and_request_latency():
    with metrics._lock:
        saved = list(metrics._records)
        metrics._records.clear()
    try:
        ctrl = SimpleNamespace(
            stages=[{"stage": "database_search", "elapsed_s": 0.008}],
            ledger=SimpleNamespace(
                spent_usd=0.0,
                events=[
                    {"stage": "compose", "neurons": 120.5, "usage": {"input_tokens": 1000, "output_tokens": 200}},
                    {"stage": "verify", "neurons": 80.25, "usage": {"input_tokens": 500, "output_tokens": 100}},
                ],
            ),
        )
        metrics.record(ctrl, True, elapsed_s=4.5)
        snap = metrics.summary()
        assert snap["n"] == 1
        assert snap["neurons"] == 200.75
        assert snap["input_tokens"] == 1500
        assert snap["output_tokens"] == 300
        assert snap["request_latency"]["p50_s"] == 4.5
        assert snap["stages"]["database_search"]["p50_s"] == 0.008
    finally:
        with metrics._lock:
            metrics._records.clear()
            metrics._records.extend(saved)


def test_graph_tokens_supports_unicode_and_identifiers():
    toks = graph_tokens("Café API_KEY_123 prompt_caching")
    assert "café" in toks
    assert "api_key_123" in toks
    assert "prompt_caching" in toks
