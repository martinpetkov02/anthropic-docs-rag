from __future__ import annotations

import asyncio
import os
import threading
import time
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient

from app import agent, api, loader, security
from app.config import Settings, settings


def test_trusted_proxy_peer_boundary():
    assert security._is_trusted_proxy_peer("127.0.0.1") is True
    assert security._is_trusted_proxy_peer("10.24.0.5") is True
    assert security._is_trusted_proxy_peer("100.64.1.9") is True
    assert security._is_trusted_proxy_peer("8.8.8.8") is False
    assert security._is_trusted_proxy_peer("not-an-ip") is False


def test_local_private_peer_flag_allows_container_bridge():
    denied = Settings(environment="local", allow_private_peers=False, allowed_hosts=("localhost", "testserver"))
    allowed = Settings(environment="local", allow_private_peers=True, allowed_hosts=("localhost", "testserver"))

    with patch.object(security, "settings", return_value=denied), patch.dict(os.environ, {"RAG_API_TOKEN": ""}):
        with TestClient(api.app, client=("10.89.0.1", 50000)) as client:
            r = client.get("/api/benchmark-summary")
            assert r.status_code == 403
            assert r.json()["code"] == "local_only"

    with patch.object(security, "settings", return_value=allowed), patch.dict(os.environ, {"RAG_API_TOKEN": ""}):
        with TestClient(api.app, client=("10.89.0.1", 50000)) as client:
            assert client.get("/api/benchmark-summary").status_code == 200
        with TestClient(api.app, client=("8.8.8.8", 50000)) as pub_client:
            assert pub_client.get("/api/benchmark-summary").status_code == 403


def test_split_csp_security_headers_head_and_assets():
    settings.cache_clear()
    with patch.dict(os.environ, {"RAG_API_TOKEN": ""}):
        with TestClient(api.app) as client:
            api_resp = client.get("/api/benchmark-summary")
            assert api_resp.status_code == 200
            assert "default-src 'none'" in api_resp.headers["content-security-policy"]
            assert api_resp.headers["x-content-type-options"] == "nosniff"
            assert api_resp.headers["referrer-policy"] == "no-referrer"
            assert "permissions-policy" in api_resp.headers
            data = api_resp.json()
            assert data["controllers"][0]["version"] == "portable-attributed-v1"
            assert data["controllers"][0]["critical_defects"] == 0

            ui_resp = client.get("/")
            if ui_resp.status_code == 200:
                csp = ui_resp.headers["content-security-policy"]
                assert "default-src 'self'" in csp
                assert "'unsafe-inline'" not in csp
                assert "object-src 'none'" in csp
                assert client.head("/").status_code == 200


def test_duplicate_authorization_and_uppercase_content_type():
    settings.cache_clear()
    with patch.dict(os.environ, {"RAG_API_TOKEN": ""}), patch.object(api, "_run_query", return_value={"status": "completed", "answer": "ok", "sources": [], "trace_id": None, "step_count": 1}):
        with TestClient(api.app) as client:
            dup = client.get(
                "/api/health",
                headers=[("Authorization", "Bearer a"), ("Authorization", "Bearer b")],
            )
            assert dup.status_code == 400
            assert dup.json()["code"] == "duplicate_header"
            assert dup.headers["x-content-type-options"] == "nosniff"

            upper = client.post(
                "/api/query",
                content=b'{"question":"pricing"}',
                headers={"Content-Type": "APPLICATION/JSON; CHARSET=UTF-8"},
            )
            assert upper.status_code == 200


def test_service_mode_https_and_bearer_enforcement():
    svc = Settings(
        environment="service",
        trust_proxy_headers=True,
        allowed_hosts=("localhost", "testserver"),
    )
    with patch.object(security, "settings", return_value=svc), patch.dict(os.environ, {"RAG_API_TOKEN": "t" * 32}):
        with TestClient(api.app, client=("8.8.8.8", 44300)) as untrusted_client:
            r_spoof = untrusted_client.get("/api/health", headers={"X-Forwarded-Proto": "https"})
            assert r_spoof.status_code == 403
            assert r_spoof.json()["code"] == "https_required"

        with TestClient(api.app, client=("10.0.1.5", 44300)) as proxy_client:
            health = proxy_client.get("/api/health", headers={"X-Forwarded-Proto": "https"})
            assert health.status_code == 200
            assert "strict-transport-security" in health.headers
            assert proxy_client.get("/api/benchmark-summary", headers={"X-Forwarded-Proto": "https"}).status_code == 401
            ok = proxy_client.get(
                "/api/benchmark-summary",
                headers={"X-Forwarded-Proto": "https", "Authorization": "Bearer " + "t" * 32},
            )
            assert ok.status_code == 200


def test_provider_429_maps_to_http_429():
    class FakeRateLimitError(Exception):
        status_code = 429

    with patch.dict(os.environ, {"RAG_API_TOKEN": ""}), patch.object(api, "_run_query", side_effect=FakeRateLimitError("quota")):
        with TestClient(api.app) as client:
            res = client.post("/api/query", json={"question": "What is prompt caching?"})
            assert res.status_code == 429
            assert res.json()["code"] == "provider_rate_limit"


def test_async_admission_wait_does_not_block_event_loop():
    async def scenario():
        orig_in_flight = api._in_flight
        orig_waiters = list(api._slot_waiters)
        try:
            with api._slot_lock:
                api._in_flight = 1
                api._slot_waiters.clear()
            waiter = asyncio.create_task(api._acquire_slot(1, 1.0))
            t0 = time.monotonic()
            await asyncio.sleep(0.02)
            loop_lag = time.monotonic() - t0
            assert loop_lag < 0.25
            assert not waiter.done()
            api._release_slot()
            assert await waiter is True
            api._release_slot()
        finally:
            with api._slot_lock:
                api._in_flight = orig_in_flight
                api._slot_waiters.clear()
                api._slot_waiters.extend(orig_waiters)

    asyncio.run(scenario())


def test_sse_cancel_joins_worker_before_returning():
    from app.runtime import CURRENT

    finished = threading.Event()
    saw_cancel = threading.Event()

    def slow_ask(question, **kwargs):
        ctrl = CURRENT.get()
        if ctrl and ctrl.stage_listener:
            ctrl.stage_listener({"stage": "request_inventory", "elapsed_s": 0.01, "success": True})
        if ctrl and ctrl.cancelled.wait(timeout=2.0):
            saw_cancel.set()
        time.sleep(0.05)
        finished.set()
        return {"messages": [], "completion_status": "incomplete"}

    with patch.object(agent, "ask", side_effect=slow_ask):
        gen = agent.stream_tokens("test")
        kind, _ = next(gen)
        assert kind == "stage"
        gen.close()
    assert saw_cancel.is_set()
    assert finished.is_set()


def test_loader_url_and_xml_dtd_hardening():
    assert loader._validate_doc_url("https://platform.claude.com/docs/en/intro") == "https://platform.claude.com/docs/en/intro"
    with pytest.raises(ValueError, match="disallowed"):
        loader._validate_doc_url("http://platform.claude.com/docs/en/intro")
    with pytest.raises(ValueError, match="disallowed"):
        loader._validate_doc_url("https://evil.example.com/sitemap.xml")

    def fake_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text='<!DOCTYPE foo [<!ENTITY xxe "bad">]><urlset/>')

    with httpx.Client(transport=httpx.MockTransport(fake_handler)) as client:
        with pytest.raises(ValueError, match="DTD or entity"):
            loader.fetch_sitemap(client, "https://platform.claude.com/sitemap.xml")
