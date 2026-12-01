import asyncio
import time

import httpx
import pytest

from evals.benchmarks.__main__ import one_request, summarize_load


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "status,body", [(429, {"auth_required": True}), (503, {"detail": "unavailable"})]
)
async def test_failed_attempts_are_retained_without_automatic_retries(status, body):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(status, json=body, headers={"retry-after": "60"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        row = await one_request(
            client,
            "https://example.test/ask",
            {"id": "case", "kind": "numeric", "question": "Revenue?"},
            asyncio.Semaphore(1),
            0,
            1,
        )
    assert len(calls) == 1 and row["status"] == status
    result = summarize_load([row], {"models": {}}, 1)
    assert result["attempted"] == 1 and result["completed"] == 0
    assert result["mean_variable_cost_usd_per_attempt"] is None
    assert result["latency_completed"]["p50_ms"] is None


@pytest.mark.asyncio
async def test_generator_delay_is_included_and_non_object_json_is_a_protocol_failure():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=[]))
    ) as client:
        row = await one_request(
            client,
            "https://example.test/ask",
            {"id": "case", "kind": "numeric", "question": "Revenue?"},
            asyncio.Semaphore(1),
            0,
            1,
            origin=time.perf_counter() - 0.1,
        )
    assert row["elapsed_ms"] >= 100
    assert row["error"] == "json_response_not_object"
    assert summarize_load([row], {"models": {}}, 1)["completed"] == 0


def test_warmups_do_not_enter_latency_denominator_but_their_cost_is_retained():
    metrics = {
        "usage_complete": True,
        "calls": [
            {
                "id": "x",
                "model": "model",
                "usage_known": True,
                "input_tokens": 100,
                "output_tokens": 0,
            }
        ],
    }
    payload = {"refused": False, "evaluation_metrics": metrics}
    rows = [
        {"status": 200, "payload": payload, "elapsed_ms": ms, "warmup": warmup}
        for ms, warmup in [(99999, True), (100, False), (200, False)]
    ]
    result = summarize_load(
        rows,
        {"models": {"model": {"input_per_million": 1, "output_per_million": 0}}},
        1,
    )
    assert result["attempted"] == 2 and result["latency_completed"]["p50_ms"] == 150
    assert (
        result["warmup_attempts"] == 1 and result["warmup_observed_usage_usd"] == 0.0001
    )
    assert result["mean_variable_cost_usd_per_attempt"] == 0.0001
