"""Environment configuration without exporting credential values."""
from __future__ import annotations

import os
from functools import lru_cache
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field
from typing import Literal


GENERATOR_MODEL = 'claude-sonnet-4-6'


class Settings(BaseModel):
    model_config = ConfigDict(frozen=True)

    environment: str = 'local'
    anthropic_url: str = 'https://api.anthropic.com'
    openai_url: str = 'https://api.openai.com/v1'
    llm_base_url: str = 'http://localhost:11434/v1'
    provider_timeout_s: float = Field(default=45, ge=1, le=180)
    request_timeout_s: float = Field(default=180, ge=1, le=600)
    request_budget_usd: float = Field(default=2, gt=0, le=20)
    max_context_chars: int = Field(default=64000, ge=4000, le=200000)
    concurrent_queries: int = Field(default=1, ge=1, le=4)
    admission_wait_s: float = Field(default=0.0, ge=0.0, le=30.0)
    trust_proxy_headers: bool = False
    allow_private_peers: bool = False
    rate_per_minute: int = Field(default=20, ge=1, le=1000)
    max_body_bytes: int = Field(default=16384, ge=1024, le=65536)
    minute_budget_usd: float = Field(default=5, gt=0, le=100)
    pool_size: int = Field(default=4, ge=1, le=16)
    trace_content: bool = False
    disable_tracing: bool = False
    prompt_cache: bool = False
    experimental_lexical: bool = True
    retrieval_k: int = Field(default=5,ge=1,le=10)
    answer_policy: Literal['grounded','attributed','portable']='portable'
    verifier_model: Literal['claude-sonnet-4-6','claude-opus-4-8']='claude-opus-4-8'
    portable_provider: Literal['cloudflare','gemini','openai_compat']='cloudflare'
    portable_model: str = '@cf/google/gemma-4-26b-a4b-it'
    portable_verifier_model: str = ''
    judge_provider: Literal['anthropic','gemini','cloudflare','openai_compat']='gemini'
    judge_model: str = ''
    judge_min_interval_s: float = Field(default=0.0, ge=0.0, le=30.0)
    cors_origins: tuple[str, ...] = ()
    allowed_hosts: tuple[str, ...] = ('localhost','127.0.0.1','[::1]','testserver')

    def validate_exposure(self) -> None:
        if self.environment not in ('local','service'):
            raise ValueError('RAG_ENV must be local or service')
        if self.environment == 'service' and self.retrieval_k!=5:
            raise ValueError('experimental retrieval settings are local-only until explicitly approved')
        if self.environment == 'service' and len(os.environ.get('RAG_API_TOKEN','')) < 32:
            raise ValueError('service mode requires a strong RAG_API_TOKEN')
        if '*' in self.cors_origins:
            raise ValueError('explicit CORS origins are required')
        if '*' in self.allowed_hosts:
            raise ValueError('explicit allowed hosts are required')
        for url in (self.anthropic_url,self.openai_url,self.llm_base_url,*self.cors_origins):
            parsed = urlsplit(url)
            if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment:
                raise ValueError('invalid endpoint/origin configuration')
            if parsed.scheme == 'http' and parsed.hostname not in ('localhost','127.0.0.1','::1'):
                raise ValueError('non-loopback endpoints require HTTPS')


@lru_cache(maxsize=1)
def settings() -> Settings:
    from dotenv import load_dotenv

    load_dotenv()
    values = {}
    names = {'anthropic_url':'RAG_ANTHROPIC_BASE_URL','openai_url':'RAG_OPENAI_BASE_URL',
             'environment':'RAG_ENV'}
    for field in Settings.model_fields:
        name = names.get(field,'RAG_'+field.upper())
        if name in os.environ:
            value = os.environ[name]
            if field in ('trace_content','prompt_cache','disable_tracing','experimental_lexical','trust_proxy_headers','allow_private_peers'):
                if value not in ('0','1'):
                    raise ValueError(f'{name} must be 0 or 1')
                value = value == '1'
            elif field in ('cors_origins','allowed_hosts'):
                value = tuple(item.strip() for item in value.split(',') if item.strip())
            values[field] = value
    if values.get('answer_policy')=='legacy':
        values['answer_policy']='grounded'
    if values.get('environment','local')=='local':
        values.setdefault('experimental_lexical',True)
        values.setdefault('admission_wait_s',4.0)
    result = Settings.model_validate(values)
    result.validate_exposure()
    return result


def openai_key() -> str:
    key = os.environ.get('OPENAI_API_KEY')
    if not key:
        raise ValueError('OPENAI_API_KEY is required for the configured embedding provider')
    return key
