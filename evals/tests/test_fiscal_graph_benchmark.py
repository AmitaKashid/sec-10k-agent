from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Request

from evals.benchmarks import fiscal_graph_benchmark as benchmark


def test_runtime_rejects_non_rehearsal_databases_and_forces_local(monkeypatch):
    monkeypatch.setattr(benchmark, "os", SimpleNamespace(environ={}))
    with pytest.raises(ValueError):
        benchmark.configure_local_runtime("sec_agent_test")
    with pytest.raises(ValueError):
        benchmark.configure_local_runtime("sec_agent_fiscal_rehearsal_../../prod")
    benchmark.configure_local_runtime("sec_agent_fiscal_rehearsal_012345abcdef")
    assert benchmark.os.environ["DATABASE_URL"].endswith(
        "@127.0.0.1:5433/sec_agent_fiscal_rehearsal_012345abcdef"
    )
    assert benchmark.os.environ["PLAN_MODEL"] == "openai/gpt-oss-20b"


def test_summary_separates_errors_and_unattempted_from_refusals():
    rows = [
        {"score": {"strict_correct": True, "displayed_value_correct": True}, "refused": False},
        {"score": {"strict_correct": False, "displayed_value_correct": False}, "refused": True},
        {"score": None, "error": "application_internal_error"},
    ]
    result = benchmark.summarize(rows, 60)
    assert result["attempted_cases"] == 3
    assert result["unattempted_cases"] == 57
    assert result["valid_responses"] == 2
    assert result["infrastructure_or_protocol_failures"] == 1
    assert result["refused_valid_responses"] == 1
    assert result["strict_correct"] == 1


@pytest.mark.asyncio
async def test_partial_run_stops_saves_and_resumes_without_losing_failure(monkeypatch, tmp_path):
    import sys

    from evals.benchmarks import core, fiscal_replay

    app = FastAPI()
    calls = []

    @app.post("/evaluation/ask")
    async def route(request: Request):
        question = (await request.json())["question"]
        calls.append(question)
        if question == "question-1":
            return {"refused": True, "refusal_code": "INTERNAL_ERROR"}
        return {"refused": False, "answer": "test", "evaluation_metrics": {"usage_complete": True}}

    cases = [{"id": f"id-{i}", "question": f"question-{i}", "kind": "numeric"} for i in range(60)]
    monkeypatch.setitem(sys.modules, "app.main", SimpleNamespace(app=app))
    monkeypatch.setattr(fiscal_replay, "load_bundle", lambda p: ({}, {"cases": cases}, [], {}))
    monkeypatch.setattr(core, "score_numeric_case", lambda c, p: {"strict_correct": True, "displayed_value_correct": True})
    monkeypatch.setenv("API_KEY", "a" * 32)

    async def preflight(*args):
        return {"facts": 0}

    pauses = []

    async def no_wait(seconds):
        pauses.append(seconds)

    monkeypatch.setattr(benchmark, "preflight", preflight)
    monkeypatch.setattr(benchmark.asyncio, "sleep", no_wait)
    bundle = tmp_path / "bundle.zip"
    bundle.write_bytes(b"fixture")
    args = SimpleNamespace(bundle=bundle, output=tmp_path / "report.json", database="sec_agent_fiscal_rehearsal_012345abcdef", resume=False, pause_seconds=10, timeout=30)
    first = await benchmark.run(args)
    assert len(first["rows"]) == 2 and first["stopped"]
    assert first["summary"]["infrastructure_or_protocol_failures"] == 1
    assert args.output.is_file()

    args.resume = True
    resumed = await benchmark.run(args)
    assert len(resumed["rows"]) == 60 and "stopped" not in resumed
    assert resumed["summary"]["valid_responses"] == 59
    assert resumed["summary"]["infrastructure_or_protocol_failures"] == 1
    assert len(calls) == 60 and len(set(calls)) == 60
    assert len(pauses) == 59
