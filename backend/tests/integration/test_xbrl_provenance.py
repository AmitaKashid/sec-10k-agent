"""Postgres rehearsal of XBRL ingestion, reconciliation and retrieval.

These tests use only the isolated *_test database, never the application's
development or deployed database.
"""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.tools import get_xbrl_fact
from app.data.edgar_client import FilingMeta
from app.data.ingestion import _insert_xbrl_facts
from app.data.models import Company, Filing, XbrlFact
from app.data.xbrl_periods import filing_periods, resolve_filing_facts
from app.data.xbrl_reconciliation import apply_reconciliation_plan, build_reconciliation_plan
from tests.integration.conftest import SKIP_REASON, db_reachable

pytestmark = pytest.mark.skipif(not db_reachable(), reason=SKIP_REASON)
CIK = "0000320193"


def _meta(accession: str, end: date, filed: date) -> FilingMeta:
    return FilingMeta(accession_no=accession, form_type="10-K", filing_date=filed,
                      period_of_report=end, primary_doc="filing.htm",
                      primary_doc_url="https://www.sec.gov/example.htm")


def _source() -> dict:
    return {"cik": 320193, "facts": {"us-gaap": {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [{
            "start": "2023-10-01", "end": "2024-09-28", "accn": "current",
            "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01",
            "val": 391035000000,
        }]}}
    }}}


async def _seed(session: AsyncSession):
    metas = [_meta("prior", date(2023, 9, 30), date(2023, 11, 3)),
             _meta("current", date(2024, 9, 28), date(2024, 11, 1))]
    session.add(Company(cik=CIK, ticker="AAPL", name="Apple"))
    await session.flush()
    for meta in metas:
        session.add(Filing(accession_no=meta.accession_no, cik=CIK, form_type="10-K",
                           filing_date=meta.filing_date, period_of_report=meta.period_of_report,
                           fiscal_year=meta.period_of_report.year, primary_doc_url=meta.primary_doc_url,
                           ingestion_status="embedded"))
    await session.commit()
    return metas


async def test_ingestion_records_source_and_only_returns_the_selected_filing(session: AsyncSession):
    metas = await _seed(session)
    assert await _insert_xbrl_facts(session, cik=CIK, facts_json=_source(), submissions=metas) == 1
    await session.commit()
    fact = await get_xbrl_fact(CIK, "revenue", 2024, session, accession_no="current",
                               period_end=date(2024, 9, 28))
    assert fact is not None
    assert fact.period_start == date(2023, 10, 1)
    assert fact.source_tag == "RevenueFromContractWithCustomerExcludingAssessedTax"
    assert fact.period_anchor_accession == "prior" and fact.provenance_verified
    assert await get_xbrl_fact(CIK, "revenue", 2024, session, accession_no="prior",
                               period_end=date(2024, 9, 28)) is None
    assert await _insert_xbrl_facts(session, cik=CIK, facts_json=_source(), submissions=metas) == 0


async def test_reconciliation_updates_missing_start_and_is_idempotent(session: AsyncSession):
    metas = await _seed(session)
    row = XbrlFact(cik=CIK, concept="revenue", unit="USD", value=Decimal("391035000000"),
                   period_start=None, period_end=date(2024, 9, 28), fiscal_year=2024,
                   fiscal_period="FY", accession_no="current", form="10-K")
    session.add(row)
    await session.commit()
    assert await get_xbrl_fact(CIK, "revenue", 2024, session, accession_no="current",
                               period_end=date(2024, 9, 28)) is None
    facts, _ = resolve_filing_facts(_source(), cik=CIK, filings=filing_periods(CIK, metas),
                                    target_accessions={"current"})
    plan = build_reconciliation_plan([row], facts)
    assert plan.counts == {"update_existing": 1}
    assert await apply_reconciliation_plan(session, plan) == (1, 0)
    await session.commit()
    await session.refresh(row)
    assert row.period_start == date(2023, 10, 1) and row.provenance_verified
    assert build_reconciliation_plan([row], facts).counts == {"already_verified": 1}


async def test_reconciliation_inserts_a_missing_source_fact(session: AsyncSession):
    metas = await _seed(session)
    facts, _ = resolve_filing_facts(_source(), cik=CIK, filings=filing_periods(CIK, metas),
                                    target_accessions={"current"})
    plan = build_reconciliation_plan([], facts)
    assert plan.counts == {"insert_missing": 1}
    assert await apply_reconciliation_plan(session, plan) == (0, 1)
    await session.commit()
    fact = await get_xbrl_fact(CIK, "revenue", 2024, session, accession_no="current",
                               period_end=date(2024, 9, 28))
    assert fact is not None and fact.value == Decimal("391035000000")
    rows = (await session.execute(select(XbrlFact))).scalars().all()
    assert build_reconciliation_plan(rows, facts).counts == {"already_verified": 1}


async def test_reconciliation_refuses_a_stale_plan(session: AsyncSession):
    metas = await _seed(session)
    row = XbrlFact(cik=CIK, concept="revenue", unit="USD", value=Decimal("391035000000"),
                   period_start=None, period_end=date(2024, 9, 28), fiscal_year=2024,
                   fiscal_period="FY", accession_no="current", form="10-K")
    session.add(row)
    await session.commit()
    row_id = row.id
    facts, _ = resolve_filing_facts(_source(), cik=CIK, filings=filing_periods(CIK, metas),
                                    target_accessions={"current"})
    plan = build_reconciliation_plan([row], facts)
    await session.execute(update(XbrlFact).where(XbrlFact.id == row_id)
                          .values(value=1).execution_options(synchronize_session=False))
    with pytest.raises(RuntimeError, match="changed during reconciliation"):
        await apply_reconciliation_plan(session, plan)
    await session.rollback()
    unchanged = (await session.execute(select(XbrlFact).where(XbrlFact.id == row_id))).scalar_one()
    assert unchanged.value == Decimal("391035000000") and not unchanged.provenance_verified
