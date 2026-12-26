"""Ragas judge adapters (Anthropic baseline + portable OpenAI-compatible Gemini/Cloudflare/Ollama + local Harrier embedder)."""
from __future__ import annotations

import asyncio
import os
import re
import time
from threading import Lock

from langchain_anthropic import ChatAnthropic
from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from pydantic import PrivateAttr
from ragas.llms.base import LangchainLLMWrapper

from app.config import settings
from app.judge_json import repair_apostrophe_escape

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*([\s\S]*?)\s*```\s*$", re.IGNORECASE)
_CF_ACCOUNT_RE = re.compile(r"^[0-9a-fA-F]{32}$")
_PACE_LOCK = Lock()
_LAST_CALL_TS = 0.0


def strip_markdown_json_fence(text: str) -> tuple[str, bool]:
    m = _FENCE_RE.match(text)
    if not m:
        return text, False
    inner = m.group(1).strip()
    if inner[:1] in ("{", "["):
        return inner, True
    return text, False


def _pace_sync(min_interval_s: float) -> None:
    global _LAST_CALL_TS
    if min_interval_s <= 0:
        return
    with _PACE_LOCK:
        now = time.monotonic()
        wait = max(0.0, (_LAST_CALL_TS + min_interval_s) - now)
        _LAST_CALL_TS = now + wait
    if wait > 0:
        time.sleep(wait)


async def _pace_async(min_interval_s: float) -> None:
    global _LAST_CALL_TS
    if min_interval_s <= 0:
        return
    with _PACE_LOCK:
        now = time.monotonic()
        wait = max(0.0, (_LAST_CALL_TS + min_interval_s) - now)
        _LAST_CALL_TS = now + wait
    if wait > 0:
        await asyncio.sleep(wait)


def resolve_portable_judge_config() -> dict:
    cfg = settings()
    prov = cfg.judge_provider if cfg.judge_provider != "anthropic" else "gemini"
    if prov == "gemini":
        tok = os.environ.get("GEMINI_API_KEY", "").strip()
        if not tok:
            raise ValueError("GEMINI_API_KEY is required when portable judge provider is gemini")
        model = cfg.judge_model or "gemini-3.5-flash-lite"
        interval = cfg.judge_min_interval_s if cfg.judge_min_interval_s > 0 else 4.2
        return {
            "provider": prov,
            "model": model,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
            "api_key": tok,
            "min_interval_s": interval,
        }
    if prov == "cloudflare":
        acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
        tok = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
        if not acct or not tok:
            raise ValueError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are required for cloudflare judge")
        if not _CF_ACCOUNT_RE.match(acct):
            raise ValueError("CLOUDFLARE_ACCOUNT_ID must be a 32-character hex identifier")
        model = cfg.judge_model or "@cf/google/gemma-4-26b-a4b-it"
        interval = cfg.judge_min_interval_s if cfg.judge_min_interval_s > 0 else 0.4
        return {
            "provider": prov,
            "model": model,
            "base_url": f"https://api.cloudflare.com/client/v4/accounts/{acct}/ai/v1",
            "api_key": tok,
            "min_interval_s": interval,
        }
    model = cfg.judge_model or cfg.portable_model or "gemma4:12b"
    base_url = cfg.llm_base_url.strip()
    tok = os.environ.get("RAG_LLM_API_KEY", "ollama").strip() or "ollama"
    return {
        "provider": prov,
        "model": model,
        "base_url": base_url,
        "api_key": tok,
        "min_interval_s": cfg.judge_min_interval_s,
    }


class SerializedEvaluationModel(ChatAnthropic):
    _evaluation_gate = PrivateAttr(default=None)

    async def _agenerate(self, *args, **kwargs):
        if self._evaluation_gate is None:
            return await super()._agenerate(*args, **kwargs)
        async with self._evaluation_gate:
            return await super()._agenerate(*args, **kwargs)


class SerializedPortableEvaluationModel(ChatOpenAI):
    _evaluation_gate = PrivateAttr(default=None)
    _min_interval_s = PrivateAttr(default=0.0)

    def _generate(self, *args, **kwargs):
        for attempt in range(3):
            _pace_sync(self._min_interval_s)
            try:
                return super()._generate(*args, **kwargs)
            except Exception as err:
                code = getattr(err, "status_code", None)
                is_timeout = "timeout" in type(err).__name__.lower() or "timed out" in str(err).lower()
                if attempt < 2 and (code in (429, 500, 502, 503, 504) or is_timeout):
                    time.sleep(3.5 * (attempt + 1))
                    continue
                raise

    async def _agenerate(self, *args, **kwargs):
        async def _call_with_retry():
            for attempt in range(3):
                await _pace_async(self._min_interval_s)
                try:
                    return await super(SerializedPortableEvaluationModel, self)._agenerate(*args, **kwargs)
                except Exception as err:
                    code = getattr(err, "status_code", None)
                    is_timeout = "timeout" in type(err).__name__.lower() or "timed out" in str(err).lower()
                    if attempt < 2 and (code in (429, 500, 502, 503, 504) or is_timeout):
                        await asyncio.sleep(3.5 * (attempt + 1))
                        continue
                    raise

        if self._evaluation_gate is None:
            return await _call_with_retry()
        async with self._evaluation_gate:
            return await _call_with_retry()


class LocalHarrierJudgeEmbeddings(Embeddings):
    model_name: str = "microsoft/harrier-oss-v1-0.6b"

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        from app.retrieval import _local_embed_lock, _local_embedder

        if not texts:
            return []
        # Ragas AnswerRelevancy passes synthetic questions into embed_documents(),
        # so both embed_documents() and embed_query() stay in symmetric query space.
        with _local_embed_lock:
            vecs = _local_embedder(self.model_name).encode(
                texts,
                prompt_name="web_search_query",
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        return [v.tolist() for v in vecs]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)


class JsonSafeJudge(LangchainLLMWrapper):
    def __init__(self, *args, allow_fence_strip: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.allow_fence_strip = allow_fence_strip

    def _normalize(self, result):
        repaired = 0
        for group in result.generations:
            for generation in group:
                raw_orig = generation.text
                candidate = raw_orig
                fence_changed = False
                if self.allow_fence_strip:
                    candidate, fence_changed = strip_markdown_json_fence(candidate)
                try:
                    normalized, apos_changed = repair_apostrophe_escape(candidate)
                except ValueError:
                    if fence_changed:
                        info = dict(generation.generation_info or {})
                        info.update(raw_judge_text=raw_orig, json_syntax_repair="markdown_fence_strip")
                        generation.generation_info = info
                        generation.text = candidate
                        repaired += 1
                    continue
                if fence_changed or apos_changed:
                    info = dict(generation.generation_info or {})
                    kind = (
                        "fence_and_apostrophe"
                        if (fence_changed and apos_changed)
                        else ("markdown_fence_strip" if fence_changed else "invalid_apostrophe_escape")
                    )
                    info.update(raw_judge_text=raw_orig, json_syntax_repair=kind)
                    generation.generation_info = info
                    generation.text = normalized
                    repaired += 1
        if repaired:
            result.llm_output = {**(result.llm_output or {}), "json_syntax_repairs": repaired}
        return result

    def generate_text(self, *args, **kwargs):
        return self._normalize(super().generate_text(*args, **kwargs))

    async def agenerate_text(self, *args, **kwargs):
        return self._normalize(await super().agenerate_text(*args, **kwargs))
