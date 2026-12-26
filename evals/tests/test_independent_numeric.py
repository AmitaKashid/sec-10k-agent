import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from evals.benchmarks import independent_numeric as holdout


DATASET = Path(__file__).parents[1] / "benchmarks" / "data" / "independent_numeric_v1.json"


def test_fresh_dataset_has_previously_unused_issuers_and_valid_periods():
    dataset, _ = holdout.read_dataset(DATASET)
    assert {case["ticker"] for case in dataset["cases"]} == {"KO", "PEP", "JNJ", "INTC"}
    assert all(not case["review"]["human_reviewed"] for case in dataset["cases"])
    assert len(dataset["cases"]) == 23


def test_dataset_rejects_duplicate_wrong_period_and_unexpected_issuer():
    dataset, _ = holdout.read_dataset(DATASET)
    dataset["cases"][0]["id"] = dataset["cases"][1]["id"]
    with pytest.raises(ValueError, match="distinct"):
        holdout.validate_dataset(dataset)
    dataset, _ = holdout.read_dataset(DATASET)
    dataset["cases"][0]["numeric"]["period_start"] = "2024-12-01"
    with pytest.raises(ValueError, match="full fiscal-year"):
        holdout.validate_dataset(dataset)
    dataset, _ = holdout.read_dataset(DATASET)
    dataset["cases"][0]["cik"] = "0000000000"
    with pytest.raises(ValueError, match="frozen manifest"):
        holdout.validate_dataset(dataset)


def test_human_review_requires_every_case_and_frozen_fingerprints(tmp_path):
    dataset, _ = holdout.read_dataset(DATASET)
    path = tmp_path / "review.csv"
    holdout.create_review_template(dataset, path)
    with pytest.raises(ValueError, match="APPROVED"):
        holdout.load_human_review(dataset, path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.update(human_decision="APPROVED", reviewer="Test reviewer", reviewed_date="2026-12-26")
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=holdout.REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    assert holdout.load_human_review(dataset, path)["approved_cases"] == 23
    rows[0]["expected_value"] = "1"
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=holdout.REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="displayed review fields changed"):
        holdout.load_human_review(dataset, path)
    rows[0]["expected_value"] = dataset["cases"][0]["numeric"]["value"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=holdout.REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    dataset["cases"][0]["numeric"]["value"] = "1"
    with pytest.raises(ValueError, match="fingerprint"):
        holdout.load_human_review(dataset, path)


def test_strict_scoring_distinguishes_negative_amounts_and_periods():
    from evals.benchmarks.core import score_numeric_case

    dataset, _ = holdout.read_dataset(DATASET)
    case = next(c for c in dataset["cases"] if c["id"] == "independent_intc_2024_net_income")
    n = case["numeric"]
    ref = {"cik": case["cik"], "concept_key": case["concept_key"], "fiscal_year": 2024,
           "period_start": n["period_start"], "period_end": n["period_end"], "unit": n["unit"],
           "value": n["value"], "accession_no": case["accession"], "form": "10-K", "fiscal_period": "FY"}
    payload = {"answer": "INTC's net income was $-18,756,000,000 [1].",
               "claims": [{"kind": "number", "source_ref": ref}]}
    assert score_numeric_case(case, payload)["strict_correct"]
    payload["answer"] = "INTC's net income was $18,756,000,000 [1]."
    assert not score_numeric_case(case, payload)["strict_correct"]
    payload["answer"] = "INTC's net income was $-18,756,000,000 [1]."
    ref["period_start"] = "2024-01-01"
    assert not score_numeric_case(case, payload)["strict_correct"]


def test_stage_does_not_run_without_explicit_execution(tmp_path):
    args = SimpleNamespace(execute=False, output=tmp_path / "stage.json", source_stage_report=None)
    with pytest.raises(ValueError, match="requires --execute"):
        holdout.create_stage(args, "fake-sha")
    assert not args.output.exists()


def test_staging_uses_only_generated_local_fixture_and_records_snapshot(monkeypatch, tmp_path):
    from evals.benchmarks import new_issuer_stage as stage

    events = []
    cache_dir = []
    monkeypatch.setattr(stage, "COMPANIES", stage.COMPANIES)
    monkeypatch.setattr(holdout.secrets, "token_hex", lambda length: "012345abcdef")
    monkeypatch.setenv("SEC_USER_AGENT", "Example Research contact@example.org")

    def configure(name, cache):
        assert name == "sec_agent_fiscal_holdout_012345abcdef"
        cache_dir.append(cache)
        events.append("configure")

    async def sources():
        assert stage.COMPANIES == holdout.COMPANIES
        events.append("sec-sources")
        for cik, _ in holdout.COMPANIES.values():
            for folder in ("facts", "submissions"):
                path = cache_dir[0] / folder / f"{cik}.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}", encoding="utf-8")
        return {"fixture": True}

    async def create(name):
        assert name == "sec_agent_fiscal_holdout_012345abcdef"
        events.append("create-local-db")

    def migrate():
        events.append("migrate")

    async def seed(data):
        assert data == {"fixture": True}
        events.append("seed")
        return {"KO": {}}, "snapshot-hash"

    monkeypatch.setattr(stage, "configure", configure)
    monkeypatch.setattr(stage, "fetch_sec_sources", sources)
    monkeypatch.setattr(stage, "create_new_database", create)
    monkeypatch.setattr(stage, "migrate", migrate)
    monkeypatch.setattr(stage, "seed", seed)
    args = SimpleNamespace(execute=True, output=tmp_path / "stage.json", source_stage_report=None)
    holdout.create_stage(args, "dataset-hash")
    report = json.loads(args.output.read_text(encoding="utf-8"))
    assert report["case_file_sha256"] == "dataset-hash"
    assert report["snapshot_sha256"] == "snapshot-hash"
    assert len(report["source_files"]) == 8
    assert events == ["configure", "sec-sources", "create-local-db", "migrate", "seed"]


def test_source_snapshot_freezes_companyfacts_and_filing_history(tmp_path):
    source, destination = tmp_path / "source", tmp_path / "destination"
    for cik, _ in holdout.COMPANIES.values():
        for folder in ("facts", "submissions"):
            path = source / folder / f"{cik}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(f'{{"cik":"{cik}"}}', encoding="utf-8")
    archive = source / "submissions" / "CIK0000021344-submissions-001.json"
    archive.write_text('{"filings":[]}', encoding="utf-8")
    files = holdout.source_file_hashes(source)
    previous = {"database": "sec_agent_fiscal_holdout_012345abcdef", "case_file_sha256": "dataset-hash",
                "companies": {ticker: {} for ticker in holdout.COMPANIES},
                "sec_cache_dir": str(source), "source_files": files}
    report = tmp_path / "stage.json"
    report.write_text(json.dumps(previous), encoding="utf-8")
    metadata, expected = holdout.copy_source_snapshot(report, "dataset-hash", destination)
    assert metadata["source_manifest_reused"] and expected == files
    assert holdout.source_file_hashes(destination) == files
    archive.write_text('{"filings":["changed"]}', encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot changed"):
        holdout.copy_source_snapshot(report, "dataset-hash", tmp_path / "bad")


def test_summary_counts_refusals_and_infrastructure_in_planned_denominators():
    cases = [{"id": "a", "category": "standard_candidate"},
             {"id": "b", "category": "standard_candidate"},
             {"id": "c", "category": "scope_challenge"}]
    rows = [{"case_id": "a", "refused": True, "score": {"strict_correct": False}},
            {"case_id": "b", "score": None, "error": "timeout"},
            {"case_id": "c", "refused": False, "score": {"strict_correct": False}}]
    summary = holdout.summarize(rows, cases)
    assert summary["standard_candidate"]["planned"] == 2
    assert summary["standard_candidate"]["refused"] == 1
    assert summary["standard_candidate"]["infrastructure_or_protocol_failures"] == 1
    assert summary["scope_challenge"]["answered_but_not_strict"] == 1


def stage_report(dataset_sha="dataset-hash"):
    return {"database": "sec_agent_fiscal_holdout_012345abcdef", "case_file_sha256": dataset_sha,
            "snapshot_sha256": "snapshot-hash",
            "companies": {ticker: {"cik": cik, "accession": accession}
                          for ticker, (cik, accession) in holdout.COMPANIES.items()}}


def test_stage_report_rejects_old_issuers_and_mismatched_filing(tmp_path):
    report = stage_report()
    path = tmp_path / "stage.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert holdout.read_stage_report(path, "dataset-hash") == report
    report["companies"]["KO"]["accession"] = "wrong-filing"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected issuer or filing"):
        holdout.read_stage_report(path, "dataset-hash")
    report = stage_report()
    report["companies"].pop("KO")
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError, match="Unexpected issuer inventory"):
        holdout.read_stage_report(path, "dataset-hash")


@pytest.mark.asyncio
async def test_real_preflight_uses_new_manifest_even_if_old_runner_is_already_imported(monkeypatch):
    from app.data import db
    from evals.benchmarks import new_issuer_benchmark, new_issuer_stage

    assert new_issuer_benchmark.COMPANIES != holdout.COMPANIES
    companies = [SimpleNamespace(ticker=ticker, cik=cik)
                 for ticker, (cik, _) in holdout.COMPANIES.items()]
    filings = [SimpleNamespace(accession_no=accession) for _, accession in holdout.COMPANIES.values()]
    seen = []

    class Result:
        def __init__(self, value):
            self.value = value

        def scalars(self):
            return self

        def all(self):
            return self.value

        def scalar_one(self):
            return self.value

    class Session:
        async def __aenter__(self):
            self.values = iter((companies, filings, 0))
            return self

        async def __aexit__(self, *args):
            pass

        async def execute(self, statement):
            seen.append(statement)
            return Result(next(self.values))

    async def fingerprint(session):
        return "snapshot-hash"

    monkeypatch.setattr(db, "async_session_factory", Session)
    monkeypatch.setattr(new_issuer_stage, "snapshot_fingerprint", fingerprint)
    assert await holdout.preflight(stage_report()) == {
        "snapshot_sha256": "snapshot-hash", "cache_entries_before": 0}
    companies[0].cik = "0000000000"
    with pytest.raises(ValueError, match="Unexpected company inventory"):
        await holdout.preflight(stage_report())
    companies[0].cik = holdout.COMPANIES[companies[0].ticker][0]
    filings[0].accession_no = "wrong-filing"
    with pytest.raises(ValueError, match="Unexpected filing inventory"):
        await holdout.preflight(stage_report())
    filings[0].accession_no = holdout.COMPANIES[companies[0].ticker][1]
    with pytest.raises(ValueError, match="facts changed"):
        await holdout.preflight({"snapshot_sha256": "wrong-snapshot"})
    assert seen


def test_preflight_command_requires_no_model_call_or_provider_key(monkeypatch, tmp_path, capsys):
    import sys

    from evals.benchmarks import new_issuer_benchmark

    _, dataset_sha = holdout.read_dataset(DATASET)
    path = tmp_path / "stage.json"
    path.write_text(json.dumps(stage_report(dataset_sha)), encoding="utf-8")
    configured = []

    async def preflight(stage):
        return {"snapshot_sha256": stage["snapshot_sha256"], "cache_entries_before": 0}

    monkeypatch.setattr(holdout, "preflight", preflight)
    monkeypatch.setattr(new_issuer_benchmark, "configure_runtime", configured.append)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(sys, "argv", ["independent_numeric", "preflight", "--dataset", str(DATASET),
                                     "--stage-report", str(path)])
    holdout.main()
    assert configured == ["sec_agent_fiscal_holdout_012345abcdef"]
    assert "No model calls were made." in capsys.readouterr().out


@pytest.mark.asyncio
async def test_partial_run_keeps_failure_and_does_not_retry_it(monkeypatch, tmp_path):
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
        return {"refused": False, "answer": "test", "evaluation_metrics": {"cache_hit": False}}

    cases = [{"id": f"id-{i}", "question": f"question-{i}",
              "category": "standard_candidate" if i < 2 else "scope_challenge"} for i in range(3)]
    dataset = {"cases": cases, "limitations": ["test"]}
    monkeypatch.setitem(sys.modules, "app.main", SimpleNamespace(app=app))
    monkeypatch.setattr(core, "score_numeric_case", lambda c, p: {"strict_correct": True})
    monkeypatch.setenv("API_KEY", "a" * 32)

    async def preflight(*args):
        return {"snapshot_sha256": "snapshot", "cache_entries_before": 0}

    async def no_wait(seconds):
        pass

    monkeypatch.setattr(holdout, "preflight", preflight)
    monkeypatch.setattr(holdout.asyncio, "sleep", no_wait)
    args = SimpleNamespace(output=tmp_path / "result.json", resume=False, pause_seconds=10, timeout=30)
    stage = {"database": "sec_agent_fiscal_holdout_012345abcdef", "snapshot_sha256": "snapshot"}
    first = await holdout.run_cases(args, dataset, "dataset-hash", stage, None)
    assert len(first["rows"]) == 2 and first["stopped"]
    args.resume = True
    result = await holdout.run_cases(args, dataset, "dataset-hash", stage, None)
    assert len(result["rows"]) == 3 and "stopped" not in result
    assert result["summary"]["standard_candidate"]["infrastructure_or_protocol_failures"] == 1
    assert calls == ["question-0", "question-1", "question-2"]
    assert json.loads(args.output.read_text(encoding="utf-8"))["rows"][1]["error"] == "application_internal_error"
