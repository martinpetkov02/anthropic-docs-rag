"""Tracing helper — one source of truth for manual spans.

Wraps `langfuse.start_as_current_observation()` with two ergonomics:

1. No-op when Langfuse isn't configured. The `span()` context manager
   yields a stub that ignores `.update()` calls, so the same `with
   span(...) as s: s.update(...)` code runs in dev without env vars and
   in prod with Langfuse cloud — no branches at call sites.

2. Single import surface. Both `app/retrieval.py` and `app/agent.py`
   import from here instead of each conditionally importing langfuse.

Langfuse v4 is OpenTelemetry-native, so a manual span opened here will
nest automatically under the LangChain CallbackHandler's existing span
context (OTel propagates the current span via contextvars). No glue
required.
"""
from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Iterator

log = logging.getLogger(__name__)
from app.config import settings


class _SafeSpan:
    def __init__(self,wrapped):
        self.wrapped = wrapped
        self.trace_id = getattr(wrapped,'trace_id',None)

    def update(self,**values):
        if not settings().trace_content:
            values.pop('input',None)
            values.pop('output',None)
        self.wrapped.update(**values)

    def update_trace(self,**values):
        if not settings().trace_content:
            values.pop('input',None)
            values.pop('output',None)
        self.wrapped.update_trace(**values)


class _NoopSpan:
    """Stub yielded when Langfuse isn't configured. Mimics the subset of
    the langfuse span surface we actually call from app code."""

    trace_id: str | None = None

    def update(self, **_: Any) -> None:
        pass

    def update_trace(self, **_: Any) -> None:
        pass


def _enabled() -> bool:
    return (
        bool(os.environ.get("LANGFUSE_PUBLIC_KEY"))
        and bool(os.environ.get("LANGFUSE_SECRET_KEY"))
        and not settings().disable_tracing
    )


def flush() -> None:
    if not _enabled():
        return
    try:
        from langfuse import get_client
        get_client().flush()
    except Exception as exc:
        log.warning("langfuse flush failed (%s)", type(exc).__name__)


@contextmanager
def span(name: str, *, input: Any = None, metadata: dict | None = None) -> Iterator[Any]:
    if not _enabled():
        yield _NoopSpan()
        return

    try:
        from langfuse import get_client
        client = get_client()
        cm = client.start_as_current_observation(as_type="span", name=name)
        s = cm.__enter__()
    except Exception as exc:
        log.warning("langfuse span skipped (%s)", type(exc).__name__)
        yield _NoopSpan()
        return

    safe = _SafeSpan(s)
    try:
        if input is not None or metadata is not None:
            try:
                safe.update(input=input, metadata=metadata)
            except Exception:
                pass
        yield safe
    finally:
        try:
            cm.__exit__(None, None, None)
        except Exception:
            pass
