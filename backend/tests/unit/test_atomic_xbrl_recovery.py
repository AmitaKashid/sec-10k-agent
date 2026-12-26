from __future__ import annotations

import builtins
import hashlib
import json
import os
from collections import Counter
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy.engine.url import make_url

from scripts import reconcile_xbrl_atomic as recovery


@pytest.mark.parametrize("host", [recovery.DIRECT_HOST, recovery.POOLED_HOST])
@pytest.mark.parametrize("query", ["sslmode=verify-full&channel_binding=require", "ssl=require"])
def test_connection_pins_target_without_dropping_tls(monkeypatch, host, query):
    monkeypatch.setenv("DATABASE_URL", "original")
    raw = f"postgresql://test:secret@{host}/neondb?{query}"
    recovery.configure_connection(raw)
    url = make_url(os.environ["DATABASE_URL"])
    assert url.host == recovery.DIRECT_HOST and url.database == "neondb"
    assert url.drivername == "postgresql+psycopg"
    assert url.query["sslmode"] in {"require", "verify-full"}
    if "channel_binding" in query:
        assert url.query["channel_binding"] == "require"


@pytest.mark.parametrize("raw", [
    "postgresql://test:secret@other.example/neondb?sslmode=require",
    f"postgresql://test:secret@{recovery.DIRECT_HOST}/other?sslmode=require",
    f"postgresql://test:secret@{recovery.DIRECT_HOST}/neondb",
    f"postgresql://test:secret@{recovery.DIRECT_HOST}/neondb?ssl=require&sslmode=verify-full",
    f"postgresql://test:secret@{recovery.DIRECT_HOST}/neondb?sslmode=require&host=other.example",
    f"postgresql://test:secret@{recovery.DIRECT_HOST}/neondb?sslmode=require&dbname=other",
    f"mysql://test:secret@{recovery.DIRECT_HOST}/neondb?sslmode=require",
])
def test_connection_rejects_wrong_target_or_unsafe_tls(raw):
    with pytest.raises(recovery.SafetyError):
        recovery.configure_connection(raw)


def test_filing_snapshot_is_stable_across_row_order():
    def row(accession):
        return SimpleNamespace(accession_no=accession, cik="0000320193", form_type="10-K",
                               filing_date=date(2024, 11, 1), period_of_report=date(2024, 9, 28),
                               fiscal_year=2024)
    assert recovery._filing_snapshot([row("b"), row("a")]) == recovery._filing_snapshot([row("a"), row("b")])


def test_preview_is_saved_with_digest_and_no_connection_string():
    path, digest = recovery.save_preview({"AAPL": {"counts": {"update_existing": 1}}})
    try:
        raw = Path(path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == digest
        data = json.loads(raw)
        assert data["target"]["database"] == "neondb"
        assert "postgresql://" not in raw.decode()
    finally:
        Path(path).unlink()


async def test_cancelling_after_preview_does_not_open_a_write_session(monkeypatch, tmp_path):
    import app.data.db as db

    report_file = tmp_path / "plan.json"
    report_file.write_text("{}", encoding="utf-8")
    digest = hashlib.sha256(report_file.read_bytes()).hexdigest()
    monkeypatch.setattr(recovery, "prepare", AsyncMock(return_value=({}, {}, {})))
    monkeypatch.setattr(recovery, "save_preview", lambda report: (str(report_file), digest))
    monkeypatch.setattr(builtins, "input", lambda _: "")
    monkeypatch.setattr(db, "async_session_factory", lambda: pytest.fail("opened a write session"))
    monkeypatch.setattr(recovery, "WRITE_PHASE", False)
    await recovery.run(True)
    assert not recovery.WRITE_PHASE


async def test_modified_review_file_aborts_before_opening_a_write_session(monkeypatch, tmp_path):
    import app.data.db as db

    report_file = tmp_path / "plan.json"
    report_file.write_text("{}", encoding="utf-8")
    digest = hashlib.sha256(report_file.read_bytes()).hexdigest()
    monkeypatch.setattr(recovery, "prepare", AsyncMock(return_value=({}, {}, {})))
    monkeypatch.setattr(recovery, "save_preview", lambda report: (str(report_file), digest))
    monkeypatch.setattr(db, "async_session_factory", lambda: pytest.fail("opened a write session"))
    monkeypatch.setattr(recovery, "WRITE_PHASE", False)

    def approve_after_modification(_):
        report_file.write_text('{"changed": true}', encoding="utf-8")
        return recovery.CONFIRMATION

    monkeypatch.setattr(builtins, "input", approve_after_modification)
    with pytest.raises(recovery.SafetyError, match="preview file changed"):
        await recovery.run(True)
    assert not recovery.WRITE_PHASE


@pytest.mark.parametrize("stored_value,missing,should_fail", [(100, 0, False), (99, 0, True), (100, 1, True)])
async def test_prepare_uses_matching_sources_and_rejects_unsafe_plans(
    monkeypatch, stored_value, missing, should_fail
):
    import app.data.edgar_client as edgar
    import app.data.xbrl_periods as periods
    from app.data.xbrl_periods import ResolvedFact

    cik = "0000320193"
    monkeypatch.setattr(recovery, "EXPECTED", {"AAPL": cik})
    filing = SimpleNamespace(accession_no="current", cik=cik, form_type="10-K",
                             filing_date=date(2024, 11, 1), period_of_report=date(2024, 9, 28),
                             fiscal_year=2024)
    row = SimpleNamespace(id=1, cik=cik, concept="revenue", unit="USD",
                          value=Decimal(stored_value), period_start=None,
                          period_end=date(2024, 9, 28), fiscal_year=2024,
                          fiscal_period="FY", accession_no="current", form="10-K",
                          source_tag=None, period_anchor_accession=None, provenance_verified=False)
    fact = ResolvedFact(cik=cik, concept_key="revenue",
                        source_tag="RevenueFromContractWithCustomerExcludingAssessedTax",
                        unit="USD", value=Decimal("100"), period_start=date(2023, 10, 1),
                        period_end=date(2024, 9, 28), fiscal_year=2024,
                        accession_no="current", prior_accession_no="prior")

    class Result:
        def __init__(self, value):
            self.value = value
        def all(self):
            return self.value
        def scalars(self):
            return self

    class Session:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *args):
            return False
        async def execute(self, statement):
            query = str(statement)
            if "FROM companies" in query:
                return Result([("AAPL", cik)])
            if "FROM filings" in query:
                return Result([filing])
            if "FROM xbrl_facts" in query:
                return Result([row])
            pytest.fail("Unexpected database query")

    monkeypatch.setattr(edgar, "get_company_facts", AsyncMock(return_value={"cik": cik}))
    monkeypatch.setattr(edgar, "get_submissions", AsyncMock(return_value=[]))
    monkeypatch.setattr(edgar, "ensure_annual_anchors", AsyncMock(return_value=[]))
    monkeypatch.setattr(periods, "filing_periods", lambda *args: [])
    monkeypatch.setattr(periods, "resolve_filing_facts", lambda *args, **kwargs: (
        [fact], Counter({"ok": 1, "target_filings_missing_from_submissions": missing})
    ))
    if should_fail:
        with pytest.raises(recovery.SafetyError, match="conflicts or missing"):
            await recovery.prepare(Session)
    else:
        plans, snapshots, report = await recovery.prepare(Session)
        assert plans["AAPL"].counts == {"update_existing": 1}
        assert snapshots["AAPL"][0]["accession_no"] == "current"
        assert report["AAPL"]["counts"] == {"update_existing": 1}
