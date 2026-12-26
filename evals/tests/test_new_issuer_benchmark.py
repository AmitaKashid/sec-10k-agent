from types import SimpleNamespace

import pytest

from evals.benchmarks import new_issuer_benchmark as benchmark


def test_runtime_cannot_use_an_app_or_remote_database(monkeypatch):
    monkeypatch.setattr(benchmark, "os", SimpleNamespace(environ={}))
    with pytest.raises(ValueError):
        benchmark.configure_runtime("sec_agent")
    benchmark.configure_runtime("sec_agent_fiscal_holdout_012345abcdef")
    assert benchmark.os.environ["DATABASE_URL"].endswith(
        "@127.0.0.1:5433/sec_agent_fiscal_holdout_012345abcdef"
    )
    assert benchmark.os.environ["OPENAI_API_KEY"] == ""
    assert benchmark.os.environ["GEMINI_API_KEY"] == ""


def test_summary_keeps_scope_challenges_and_infrastructure_errors_separate():
    cases = [{"id": "a", "category": "standard_candidate"},
             {"id": "b", "category": "standard_candidate"},
             {"id": "c", "category": "scope_challenge"}]
    rows = [
        {"case_id": "a", "score": {"strict_correct": True, "displayed_value_correct": True}, "refused": False},
        {"case_id": "b", "score": None, "error": "application_internal_error"},
        {"case_id": "c", "score": {"strict_correct": False, "displayed_value_correct": False}, "refused": True},
    ]
    summary = benchmark.summarize(rows, cases)
    assert summary["standard_candidate"]["planned"] == 2
    assert summary["standard_candidate"]["strict_correct"] == 1
    assert summary["standard_candidate"]["infrastructure_or_protocol_failures"] == 1
    assert summary["standard_candidate"]["refused"] == 0
    assert summary["scope_challenge"]["refused"] == 1
    assert summary["scope_challenge"]["strict_correct"] == 0


@pytest.mark.asyncio
async def test_partial_run_preserves_failure_and_resumes_with_categories(monkeypatch, tmp_path):
    import sys

    from fastapi import FastAPI, Request

    from evals.benchmarks import core

    app = FastAPI()
    calls = []

    @app.post("/evaluation/ask")
    async def route(request: Request):
        question = (await request.json())["question"]
        calls.append(question)
        if question == "question-1":
            return {"refused": True, "refusal_code": "INTERNAL_ERROR"}
        if question in {"question-20", "question-21"}:
            return {"refused": True, "refusal_code": "UNSUPPORTED_CONCEPT"}
        return {"refused": False, "answer": "test", "evaluation_metrics": {"usage_complete": True}}

    cases = [{"id": f"id-{i}", "question": f"question-{i}",
              "category": "standard_candidate" if i < 20 else "scope_challenge"} for i in range(22)]
    reviewed = {"cases": cases}
    monkeypatch.setitem(sys.modules, "app.main", SimpleNamespace(app=app))
    monkeypatch.setattr(core, "score_numeric_case", lambda c, p: {
        "strict_correct": not p["refused"], "displayed_value_correct": not p["refused"]})
    monkeypatch.setenv("API_KEY", "a" * 32)

    async def preflight(*args):
        return {"snapshot_sha256": "snapshot"}

    pauses = []

    async def no_wait(seconds):
        pauses.append(seconds)

    monkeypatch.setattr(benchmark, "preflight", preflight)
    monkeypatch.setattr(benchmark.asyncio, "sleep", no_wait)
    args = SimpleNamespace(output=tmp_path / "report.json", resume=False, pause_seconds=10, timeout=30)
    stage = {"database": "sec_agent_fiscal_holdout_012345abcdef", "snapshot_sha256": "snapshot"}
    first = await benchmark.run(args, reviewed, stage, "draft-hash", "workbook-hash")
    assert len(first["rows"]) == 2 and first["stopped"]
    args.resume = True
    result = await benchmark.run(args, reviewed, stage, "draft-hash", "workbook-hash")
    assert len(result["rows"]) == 22 and "stopped" not in result
    assert result["summary"]["standard_candidate"]["strict_correct"] == 19
    assert result["summary"]["standard_candidate"]["infrastructure_or_protocol_failures"] == 1
    assert result["summary"]["scope_challenge"]["refused"] == 2
    assert len(calls) == 22 and len(set(calls)) == 22 and len(pauses) == 21
