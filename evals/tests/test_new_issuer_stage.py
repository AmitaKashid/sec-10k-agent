from types import SimpleNamespace
import hashlib
import json

import pytest

from evals.benchmarks import new_issuer_stage as stage


def manifest():
    cases = []
    for ticker, (cik, accession) in stage.COMPANIES.items():
        for i in range(5):
            cases.append({"id": f"{ticker}-{i}", "ticker": ticker, "cik": cik,
                          "accession": accession, "category": "standard_candidate"})
    for ticker in ("TSLA", "WMT"):
        cik, accession = stage.COMPANIES[ticker]
        cases.append({"id": f"{ticker}-scope", "ticker": ticker, "cik": cik,
                      "accession": accession, "category": "scope_challenge"})
    return {"cases": cases}


def test_manifest_rejects_changed_issuer_or_duplicate_case():
    data = manifest()
    stage.validate_case_manifest(data)
    data["cases"][0]["cik"] = "0000000000"
    with pytest.raises(ValueError, match="issuer/filing manifest"):
        stage.validate_case_manifest(data)
    data = manifest()
    data["cases"][0]["id"] = data["cases"][1]["id"]
    with pytest.raises(ValueError, match="22-case"):
        stage.validate_case_manifest(data)


def test_configuration_cannot_target_an_existing_app_database(monkeypatch, tmp_path):
    monkeypatch.setattr(stage, "os", SimpleNamespace(environ={}))
    with pytest.raises(ValueError):
        stage.configure("sec_agent", tmp_path)
    with pytest.raises(ValueError):
        stage.configure("sec_agent_fiscal_holdout_../../production", tmp_path)
    stage.configure("sec_agent_fiscal_holdout_012345abcdef", tmp_path)
    assert stage.os.environ["DATABASE_URL"].endswith(
        "@127.0.0.1:5433/sec_agent_fiscal_holdout_012345abcdef"
    )
    assert all(stage.os.environ[key] == "" for key in ("OPENAI_API_KEY", "GROQ_API_KEY", "GEMINI_API_KEY"))


def test_manifest_checks_coverage_without_using_answers():
    data = manifest()
    for case in data["cases"]:
        case["numeric"] = {"value": "intentionally not used during staging"}
    stage.validate_case_manifest(data)


def test_frozen_sources_are_verified_and_copied_without_mutating_baseline(tmp_path):
    source = tmp_path / "old"
    destination = tmp_path / "new"
    companies = {}
    for ticker, (cik, accession) in stage.COMPANIES.items():
        facts = {"cik": int(cik), "facts": {"us-gaap": {}}}
        digest = hashlib.sha256(json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        companies[ticker] = {"cik": cik, "accession": accession, "companyfacts_canonical_sha256": digest}
        for folder, obj in (("facts", facts), ("submissions", {"cik": cik, "filings": {"recent": {}}})):
            path = source / folder / f"{cik}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(obj), encoding="utf-8")
    original = {"database": "sec_agent_fiscal_holdout_012345abcdef", "case_file_sha256": "case-sha",
                "sec_cache_dir": str(source), "companies": companies}
    stage_file = tmp_path / "previous.json"
    stage_file.write_text(json.dumps(original), encoding="utf-8")
    result = stage.copy_frozen_sources(stage_file, "case-sha", destination)
    assert result["companyfacts_reused"]
    assert (destination / "facts" / "0001318605.json").read_bytes() == (
        source / "facts" / "0001318605.json").read_bytes()
    with pytest.raises(ValueError, match="case file differ"):
        stage.copy_frozen_sources(stage_file, "different", tmp_path / "bad")
    (source / "facts" / "0001318605.json").write_text('{"cik": 1}', encoding="utf-8")
    with pytest.raises(ValueError, match="companyfacts changed"):
        stage.copy_frozen_sources(stage_file, "case-sha", tmp_path / "bad2")


@pytest.mark.asyncio
async def test_fetch_resolves_from_sec_filing_metadata_without_model_calls(monkeypatch):
    from datetime import date

    from app.data import edgar_client

    cik = "0000000001"
    previous = SimpleNamespace(accession_no="prior", fiscal_year=2023,
                               period_of_report=date(2023, 12, 31),
                               filing_date=date(2024, 2, 1), form_type="10-K")
    target = SimpleNamespace(accession_no="current", fiscal_year=2024,
                             period_of_report=date(2024, 12, 31),
                             filing_date=date(2025, 2, 1), form_type="10-K")
    document = {"cik": 1, "facts": {"us-gaap": {"Revenues": {"units": {"USD": [{
        "accn": "current", "start": "2024-01-01", "end": "2024-12-31",
        "filed": "2025-02-01", "form": "10-K", "fy": 2024, "fp": "FY", "val": 123,
    }]}}}}}

    async def submissions(requested_cik, form):
        assert requested_cik == cik and form == "10-K"
        return [target, previous]

    async def facts(requested_cik):
        assert requested_cik == cik
        return document

    monkeypatch.setattr(stage, "COMPANIES", {"TEST": (cik, "current")})
    monkeypatch.setattr(edgar_client, "get_submissions", submissions)
    monkeypatch.setattr(edgar_client, "get_company_facts", facts)
    result = await stage.fetch_sec_sources()
    assert result["TEST"]["resolved"] == 1
    assert result["TEST"]["counts"]["ok"] == 1
    assert len(result["TEST"]["companyfacts_canonical_sha256"]) == 64


@pytest.mark.asyncio
async def test_snapshot_fingerprint_changes_when_a_fact_changes():
    from datetime import date
    from decimal import Decimal

    from app.data.models import Company, Filing, XbrlFact

    company = SimpleNamespace(cik="0000000001", ticker="TEST", name="Test")
    filing = SimpleNamespace(accession_no="current", cik=company.cik, form_type="10-K", fiscal_year=2024,
                             period_of_report=date(2024, 12, 31), filing_date=date(2025, 2, 1), ingestion_status="embedded")
    fact = SimpleNamespace(cik=company.cik, concept="revenue", unit="USD", value=Decimal("123.0000"),
                           period_start=date(2024, 1, 1), period_end=date(2024, 12, 31), fiscal_year=2024,
                           fiscal_period="FY", accession_no="current", form="10-K", source_tag="Revenues",
                           period_anchor_accession="prior", provenance_verified=True)

    class Result:
        def __init__(self, value):
            self.value = value

        def scalars(self):
            return self

        def all(self):
            return self.value

    class Session:
        async def execute(self, stmt):
            entity = stmt.column_descriptions[0]["entity"]
            return Result({Company: [company], Filing: [filing], XbrlFact: [fact]}[entity])

    before = await stage.snapshot_fingerprint(Session())
    fact.value = Decimal("124.0000")
    after = await stage.snapshot_fingerprint(Session())
    assert before != after
