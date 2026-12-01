"""Request-scoped resource accounting, separate from persisted agent state.

Provider-reported usage is never replaced with a tokenizer estimate. Errors,
missing usage and SDK-internal retries remain explicit accounting boundaries.
Dollar estimates are calculated by the benchmark using a dated rate card.
"""

from __future__ import annotations

import functools
import inspect
import json
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any

from langchain_core.callbacks import BaseCallbackHandler

logger = logging.getLogger(__name__)


@dataclass
class QueryMeter:
    request_id: str
    started: float = field(default_factory=perf_counter)
    calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    cache_hit: bool | None = None

    def summary(self) -> dict:
        calls = list(self.calls.values())
        return {
            "schema": 1,
            "request_id": self.request_id,
            "server_elapsed_ms": (perf_counter() - self.started) * 1000,
            "cache_hit": self.cache_hit,
            "calls": calls,
            "usage_complete": bool(calls) and all(c["usage_known"] for c in calls),
            "accounting_scope": "provider-reported logical calls; SDK-internal retries may be hidden",
            "invoice_cost_usd": None,
        }


_CURRENT: ContextVar[QueryMeter | None] = ContextVar("query_meter", default=None)


@contextmanager
def measure_query(request_id: str):
    meter = QueryMeter(request_id)
    token = _CURRENT.set(meter)
    try:
        yield meter
    finally:
        _CURRENT.reset(token)


def begin_call(key: str, kind: str, model: str, node: str | None = None) -> None:
    meter = _CURRENT.get()
    if meter is None:
        return
    meter.calls[key] = {
        "id": key,
        "kind": kind,
        "model": model,
        "node": node,
        "status": "started",
        "input_tokens": None,
        "output_tokens": None,
        "cached_input_tokens": None,
        "usage_known": False,
    }


def finish_call(key: str, input_tokens=None, output_tokens=None, *, error=None, cached=None):
    meter = _CURRENT.get()
    if meter is None or key not in meter.calls:
        return
    call = meter.calls[key]
    valid = (
        isinstance(input_tokens, int)
        and not isinstance(input_tokens, bool)
        and isinstance(output_tokens, int)
        and not isinstance(output_tokens, bool)
        and input_tokens >= 0
        and output_tokens >= 0
    )
    call.update(status="error" if error else "completed", usage_known=valid)
    if valid:
        call.update(input_tokens=input_tokens, output_tokens=output_tokens)
    if isinstance(cached, int) and 0 <= cached <= (input_tokens or 0):
        call["cached_input_tokens"] = cached
    if error:
        call["error_type"] = type(error).__name__


def set_cache_hit(value: bool) -> None:
    meter = _CURRENT.get()
    if meter:
        meter.cache_hit = value


class UsageCallback(BaseCallbackHandler):
    # Inline execution preserves the request ContextVar for sync callbacks.
    run_inline = True

    def __init__(self, model: str):
        self.model = model

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        from app.observability.logging import node_var

        begin_call(str(run_id), "chat", self.model, node_var.get())

    def on_llm_end(self, response, *, run_id, **kwargs):
        usage = (response.llm_output or {}).get("token_usage") or {}
        raw = None
        if response.generations and response.generations[0]:
            raw = getattr(response.generations[0][0], "message", None)
        normal = getattr(raw, "usage_metadata", None) or {}
        detail = normal.get("input_token_details") or usage.get("prompt_tokens_details") or {}
        finish_call(
            str(run_id),
            normal.get("input_tokens", usage.get("prompt_tokens")),
            normal.get("output_tokens", usage.get("completion_tokens")),
            cached=detail.get("cache_read", detail.get("cached_tokens")),
        )

    def on_llm_error(self, error, *, run_id, **kwargs):
        finish_call(str(run_id), error=error)


def metered_query(fn):
    """Instrument sync JSON and streaming paths without retaining cross-turn data."""
    if inspect.isasyncgenfunction(fn):

        @functools.wraps(fn)
        async def streaming(initial, request_id, *args, **kwargs):
            expose = kwargs.pop("evaluation_metrics", False)
            with measure_query(request_id) as meter:
                try:
                    async for event in fn(initial, request_id, *args, **kwargs):
                        if expose and event.get("event") == "done":
                            payload = json.loads(event["data"])
                            payload["evaluation_metrics"] = meter.summary()
                            event = {**event, "data": json.dumps(payload)}
                        yield event
                finally:
                    logger.info("query.metrics", extra={"metrics": meter.summary()})

        return streaming

    @functools.wraps(fn)
    async def sync(initial, request_id, *args, **kwargs):
        expose = kwargs.pop("evaluation_metrics", False)
        with measure_query(request_id) as meter:
            try:
                response = await fn(initial, request_id, *args, **kwargs)
                if expose:
                    payload = json.loads(response.body)
                    payload["evaluation_metrics"] = meter.summary()
                    response.body = json.dumps(payload).encode()
                    response.headers["content-length"] = str(len(response.body))
                return response
            finally:
                logger.info("query.metrics", extra={"metrics": meter.summary()})

    return sync
