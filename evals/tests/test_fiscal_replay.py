from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from zipfile import ZipFile

import pytest

from app.agent.tools import get_xbrl_fact
from app.data.xbrl_periods import ResolvedFact
from evals.benchmarks import fiscal_replay as replay
from evals.benchmarks.fiscal_postgres_rehearsal import stage_database_name, stage_database_url


def stored(**changes):
    row = dict(
        id=1, cik="0000000001", concept="revenue", unit="USD", value=Decimal("100"),
        period_start=None, period_end=date(2025, 12, 31), fiscal_year=2025,
        fiscal_period="FY", accession_no="A2025", form="10-K", source_tag=None,
        period_anchor_accession=None, provenance_verified=False,
    )
    row.update(changes)
    return SimpleNamespace(**row)


def case():
    return {"id": "case", "cik": "0000000001", "concept_key": "revenue", "fiscal_year": 2025}


def test_legacy_replay_refuses_ambiguous_same_end_date():
    with pytest.raises(ValueError, match="Ambiguous legacy lookup"):
        replay.legacy_lookup([stored(), stored(id=2, accession_no="other")], case())


@pytest.mark.asyncio
async def test_replay_executes_retrieval_guards_and_filing_filters():
    row = stored(
        period_start=date(2025, 1, 1), source_tag="Revenues",
        period_anchor_accession="A2024", provenance_verified=True,
    )
    session = replay._MemorySession([row])
    args = (row.cik, row.concept, 2025, session)
    assert await get_xbrl_fact(*args, accession_no="A2025", period_end=row.period_end)
    assert await get_xbrl_fact(*args, accession_no="different", period_end=row.period_end) is None
    assert await get_xbrl_fact(*args, accession_no="A2025", period_end=date(2024, 12, 31)) is None
    row.provenance_verified = False
    assert await get_xbrl_fact(*args, accession_no="A2025", period_end=row.period_end) is None


def test_conflicting_company_does_not_apply_partial_updates(monkeypatch):
    row = stored()
    fact = ResolvedFact(
        cik=row.cik, concept_key=row.concept, source_tag="Revenues", unit="USD",
        value=Decimal("101"), period_start=date(2025, 1, 1), period_end=row.period_end,
        fiscal_year=2025, accession_no="A2025", prior_accession_no="A2024",
    )
    monkeypatch.setattr(replay, "resolve_filing_facts", lambda *a, **k: ([fact], {}))
    inputs = {
        "filings": {row.cik: [{"accession_no": "A2025", "fiscal_year": 2025,
                               "period_end": "2025-12-31", "filing_date": "2026-01-30"}]},
        "companyfacts": {row.cik: {}},
    }
    candidate, plan = replay.prepare_candidate([row], inputs)
    assert plan[row.cik]["plan"]["conflict"] == 1
    assert not plan[row.cik]["applied"]
    assert candidate[0].value == Decimal("100")
    assert candidate[0].provenance_verified is False
    assert row.provenance_verified is False


def test_bundle_rejects_tampered_content(tmp_path):
    import hashlib
    import json

    files = {"dataset.json": b"{}", "db_rows.json": b"[]", "filings.json": b"{}"}
    manifest = {"schema": 1, "company_ciks": [], "files": {
        name: hashlib.sha256(raw).hexdigest() for name, raw in files.items()
    }}
    path = tmp_path / "bundle.zip"
    with ZipFile(path, "w") as archive:
        archive.writestr("manifest.json", json.dumps(manifest))
        for name, raw in files.items():
            archive.writestr(name, b"tampered" if name == "dataset.json" else raw)
    with pytest.raises(ValueError, match="integrity check failed"):
        replay.load_bundle(path)


def test_rehearsal_database_target_is_local_and_generated():
    name = stage_database_name("abcdef123456")
    assert stage_database_url(name).endswith("@127.0.0.1:5433/" + name)
    with pytest.raises(ValueError):
        stage_database_name("../../sec_agent")
    with pytest.raises(ValueError):
        stage_database_url("sec_agent_test")
