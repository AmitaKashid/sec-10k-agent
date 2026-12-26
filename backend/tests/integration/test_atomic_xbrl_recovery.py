"""Exercise the complete transaction only against the isolated test database."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, update
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.data.chunker import Chunk as ChunkDTO
from app.data.edgar_client import FilingMeta
from app.data.ingestion import _bulk_insert_chunks, _insert_xbrl_facts
from app.data.models import EMBEDDING_DIM, Company, Filing, XbrlFact
from app.data.xbrl_periods import ResolvedFact
from app.data.xbrl_reconciliation import build_reconciliation_plan
from scripts import reconcile_xbrl_atomic as recovery
from tests.integration.conftest import SKIP_REASON, _resolve_test_url, db_reachable

pytestmark = pytest.mark.skipif(not db_reachable(), reason=SKIP_REASON)


@pytest_asyncio.fixture(params=["asyncpg", "psycopg"])
async def recovery_session(session, request):
    """Use the isolated test database with each driver, including production's."""
    url = make_url(_resolve_test_url()).set(drivername=f"postgresql+{request.param}")
    engine = create_async_engine(url)
    try:
        async with async_sessionmaker(engine, expire_on_commit=False)() as target:
            yield target
    finally:
        await engine.dispose()


async def _seed(session, monkeypatch):
    companies = {"AAPL": "0000320193", "MSFT": "0000789019"}
    monkeypatch.setattr(recovery, "EXPECTED", companies)
    session.add_all([Company(ticker=t, cik=c, name=t) for t, c in companies.items()])
    await session.flush()
    plans, snapshots, row_ids = {}, {}, {}
    for ticker, cik in sorted(companies.items()):
        accession = f"{ticker}-2024"
        filing = Filing(cik=cik, accession_no=accession, form_type="10-K",
                        filing_date=date(2024, 11, 1), period_of_report=date(2024, 9, 28),
                        fiscal_year=2024, primary_doc_url="https://www.sec.gov/example.htm",
                        ingestion_status="embedded")
        session.add(filing)
        await session.flush()
        row = XbrlFact(cik=cik, concept="revenue", unit="USD", value=Decimal("100"),
                       period_start=None, period_end=date(2024, 9, 28), fiscal_year=2024,
                       fiscal_period="FY", accession_no=accession, form="10-K")
        session.add(row)
        await session.flush()
        fact = ResolvedFact(cik=cik, concept_key="revenue",
                            source_tag="RevenueFromContractWithCustomerExcludingAssessedTax",
                            unit="USD", value=Decimal("100"), period_start=date(2023, 10, 1),
                            period_end=date(2024, 9, 28), fiscal_year=2024,
                            accession_no=accession, prior_accession_no=f"{ticker}-2023")
        plans[ticker] = build_reconciliation_plan([row], [fact])
        snapshots[ticker] = recovery._filing_snapshot([filing])
        row_ids[ticker] = row.id
    await session.commit()
    return plans, snapshots, row_ids


async def test_applies_all_companies_together(recovery_session, monkeypatch):
    session = recovery_session
    plans, snapshots, ids = await _seed(session, monkeypatch)
    result = await recovery.apply_atomically(session, plans, snapshots)
    assert result == {"AAPL": {"updated": 1, "inserted": 0},
                      "MSFT": {"updated": 1, "inserted": 0}}
    rows = (await session.execute(select(XbrlFact).where(XbrlFact.id.in_(ids.values())))).scalars().all()
    assert len(rows) == 2 and all(r.provenance_verified for r in rows)


async def test_stale_second_row_rolls_back_first_update(recovery_session, monkeypatch):
    session = recovery_session
    plans, snapshots, ids = await _seed(session, monkeypatch)
    await session.execute(update(XbrlFact).where(XbrlFact.id == ids["MSFT"]).values(value=200))
    await session.commit()
    with pytest.raises(RuntimeError, match="changed during reconciliation"):
        await recovery.apply_atomically(session, plans, snapshots)
    rows = (await session.execute(select(XbrlFact).order_by(XbrlFact.id))).scalars().all()
    assert not rows[0].provenance_verified and not rows[1].provenance_verified
    assert rows[0].value == 100 and rows[1].value == 200


async def test_conflicting_insert_rolls_back_first_update(recovery_session, monkeypatch):
    session = recovery_session
    plans, snapshots, _ = await _seed(session, monkeypatch)
    # Simulate a source fact whose row appeared after the plan was prepared.
    fact = plans["MSFT"].updates[0][1]
    plans["MSFT"] = build_reconciliation_plan([], [fact])
    with pytest.raises(RuntimeError, match="not inserted"):
        await recovery.apply_atomically(session, plans, snapshots)
    rows = (await session.execute(select(XbrlFact))).scalars().all()
    assert len(rows) == 2 and all(not row.provenance_verified for row in rows)


async def test_changed_filing_aborts_before_applying(recovery_session, monkeypatch):
    session = recovery_session
    plans, snapshots, _ = await _seed(session, monkeypatch)
    await session.execute(update(Filing).where(Filing.cik == recovery.EXPECTED["MSFT"]).values(fiscal_year=2025))
    await session.commit()
    with pytest.raises(recovery.SafetyError, match="filings changed"):
        await recovery.apply_atomically(session, plans, snapshots)
    rows = (await session.execute(select(XbrlFact))).scalars().all()
    assert all(not row.provenance_verified for row in rows)


async def test_successful_missing_insert_and_update_commit_together(recovery_session, monkeypatch):
    session = recovery_session
    plans, snapshots, ids = await _seed(session, monkeypatch)
    fact = plans["MSFT"].updates[0][1]
    await session.execute(delete(XbrlFact).where(XbrlFact.id == ids["MSFT"]))
    await session.commit()
    plans["MSFT"] = build_reconciliation_plan([], [fact])
    result = await recovery.apply_atomically(session, plans, snapshots)
    assert result == {"AAPL": {"updated": 1, "inserted": 0},
                      "MSFT": {"updated": 0, "inserted": 1}}
    rows = (await session.execute(select(XbrlFact).order_by(XbrlFact.cik))).scalars().all()
    assert len(rows) == 2 and all(r.provenance_verified and r.value == 100 for r in rows)


async def test_ingestion_counts_new_and_duplicate_rows(recovery_session, monkeypatch):
    session = recovery_session
    _, _, ids = await _seed(session, monkeypatch)
    await session.execute(delete(XbrlFact).where(XbrlFact.id == ids["AAPL"]))
    await session.commit()
    cik = recovery.EXPECTED["AAPL"]
    metas = [
        FilingMeta(accession_no="AAPL-2023", form_type="10-K", filing_date=date(2023, 11, 3),
                   period_of_report=date(2023, 9, 30), primary_doc="f.htm",
                   primary_doc_url="https://www.sec.gov/f.htm"),
        FilingMeta(accession_no="AAPL-2024", form_type="10-K", filing_date=date(2024, 11, 1),
                   period_of_report=date(2024, 9, 28), primary_doc="f.htm",
                   primary_doc_url="https://www.sec.gov/f.htm"),
    ]
    source = {"cik": int(cik), "facts": {"us-gaap": {"Revenues": {"units": {"USD": [{
        "start": "2023-10-01", "end": "2024-09-28", "accn": "AAPL-2024",
        "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01", "val": 100,
    }]}}}}}
    assert await _insert_xbrl_facts(session, cik=cik, facts_json=source, submissions=metas) == 1
    assert await _insert_xbrl_facts(session, cik=cik, facts_json=source, submissions=metas) == 0
    chunks = [ChunkDTO(item="1A", seq=i, text="test", token_count=1, char_start=0, char_end=4,
                       embedding=[0.0] * EMBEDDING_DIM) for i in range(2)]
    kwargs = {"cik": cik, "accession_no": "AAPL-2024", "ticker": "AAPL",
              "company_name": "Apple", "fiscal_year": 2024, "filing_date": date(2024, 11, 1),
              "chunks": chunks}
    assert await _bulk_insert_chunks(session, **kwargs) == 2
    assert await _bulk_insert_chunks(session, **kwargs) == 0
