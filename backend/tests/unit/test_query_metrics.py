import asyncio
import json
import uuid

import pytest
from fastapi.responses import JSONResponse
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

from app.observability.query_metrics import (
    UsageCallback,
    begin_call,
    finish_call,
    measure_query,
    metered_query,
)


def test_callback_records_usage_from_actual_response_and_preserves_unknowns():
    handler = UsageCallback("model")
    with measure_query("request") as meter:
        run = uuid.uuid4()
        handler.on_chat_model_start({}, [], run_id=run)
        response = LLMResult(
            generations=[
                [
                    ChatGeneration(
                        message=AIMessage(
                            content="ok",
                            usage_metadata={
                                "input_tokens": 11,
                                "output_tokens": 7,
                                "total_tokens": 18,
                            },
                        )
                    )
                ]
            ]
        )
        handler.on_llm_end(response, run_id=run)
        assert meter.summary()["usage_complete"]
        assert meter.summary()["calls"][0]["input_tokens"] == 11
        begin_call("failed", "chat", "model")
        finish_call("failed", error=RuntimeError("hidden secret"))
        assert not meter.summary()["usage_complete"]
        assert "hidden secret" not in json.dumps(meter.summary())


async def test_two_concurrent_requests_cannot_charge_each_other():
    async def work(rid):
        with measure_query(rid) as meter:
            begin_call(rid, "embedding", "embedding-model")
            await asyncio.sleep(0)
            finish_call(rid, 3, 0)
            return meter.summary()

    a, b = await asyncio.gather(work("alice"), work("bob"))
    assert [c["id"] for c in a["calls"]] == ["alice"]
    assert [c["id"] for c in b["calls"]] == ["bob"]


async def test_json_diagnostics_are_only_added_when_explicitly_requested():
    @metered_query
    async def endpoint(initial, request_id):
        begin_call("x", "chat", "model")
        finish_call("x", 0, 0)
        return JSONResponse({"answer": "ok"})

    private = await endpoint(None, "r")
    exposed = await endpoint(None, "r", evaluation_metrics=True)
    assert "evaluation_metrics" not in json.loads(private.body)
    assert json.loads(exposed.body)["evaluation_metrics"]["usage_complete"]
    assert int(exposed.headers["content-length"]) == len(exposed.body)


async def test_stream_terminal_payload_has_usage_and_error_cleanup_is_safe():
    @metered_query
    async def events(initial, request_id):
        begin_call("x", "chat", "model")
        finish_call("x", 2, 1)
        yield {"event": "status", "data": "{}"}
        yield {"event": "done", "data": "{}"}

    result = [e async for e in events(None, "r", evaluation_metrics=True)]
    assert "evaluation_metrics" not in json.loads(result[0]["data"])
    assert json.loads(result[1]["data"])["evaluation_metrics"]["calls"][0]["output_tokens"] == 1


@pytest.mark.parametrize("input_tokens,output_tokens", [(None, 0), (1, None), (-1, 1), (True, 1)])
def test_invalid_or_partial_usage_is_not_a_known_zero(input_tokens, output_tokens):
    with measure_query("r") as meter:
        begin_call("x", "chat", "m")
        finish_call("x", input_tokens, output_tokens)
        assert not meter.summary()["usage_complete"]
