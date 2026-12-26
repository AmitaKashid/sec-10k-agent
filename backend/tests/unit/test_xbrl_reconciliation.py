"""Reconciliation decisions must preserve conflicts and be repeatable."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.data.xbrl_periods import ResolvedFact
from app.data.xbrl_reconciliation import apply_reconciliation_plan, build_reconciliation_plan


def _fact(**changes):
    fact = ResolvedFact(
        cik="0000320193", concept_key="revenue", source_tag="Revenues", unit="USD",
        value=Decimal("391035000000"), period_start=date(2023, 10, 1),
        period_end=date(2024, 9, 28), fiscal_year=2024, accession_no="acc",
        prior_accession_no="prior",
    )
    return replace(fact, **changes)


def _stored(**changes):
    row = {
        "id": 1, "cik": "0000320193", "concept": "revenue", "unit": "USD",
        "value": Decimal("391035000000"), "period_start": None,
        "period_end": date(2024, 9, 28), "fiscal_year": 2024,
        "fiscal_period": "FY", "accession_no": "acc", "form": "10-K",
        "source_tag": None, "period_anchor_accession": None,
        "provenance_verified": False,
    }
    row.update(changes)
    return SimpleNamespace(**row)


def test_missing_start_is_planned_without_mutating_the_row():
    row = _stored()
    plan = build_reconciliation_plan([row], [_fact()])
    assert plan.counts == {"update_existing": 1}
    assert plan.updates[0][0].id == row.id
    assert plan.updates[0][1] == _fact()
    assert row.period_start is None and not row.provenance_verified
    row.value = Decimal("1")
    assert plan.updates[0][0].value == Decimal("391035000000")


@pytest.mark.parametrize("changes", [
    {"value": Decimal("1")}, {"unit": "shares"},
    {"period_start": date(2023, 10, 31)}, {"source_tag": "OtherTag"},
    {"period_anchor_accession": "different"}, {"fiscal_year": 2023},
])
def test_conflicting_existing_fact_is_never_overwritten(changes):
    plan = build_reconciliation_plan([_stored(**changes)], [_fact()])
    assert plan.counts == {"conflict": 1}
    assert not plan.updates and not plan.inserts


def test_missing_fact_is_planned_and_an_already_verified_fact_is_not_rewritten():
    assert build_reconciliation_plan([], [_fact()]).counts == {"insert_missing": 1}
    row = _stored(period_start=date(2023, 10, 1), source_tag="Revenues",
                  period_anchor_accession="prior", provenance_verified=True)
    assert build_reconciliation_plan([row], [_fact()]).counts == {"already_verified": 1}


def test_duplicate_candidates_fail_instead_of_silently_overwriting():
    with pytest.raises(ValueError, match="Duplicate resolved"):
        build_reconciliation_plan([], [_fact(), _fact()])


@pytest.mark.asyncio
async def test_concurrent_database_change_aborts_the_plan():
    plan = build_reconciliation_plan([_stored()], [_fact()])
    session = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        scalar_one_or_none=lambda: None, rowcount=0
    )))
    with pytest.raises(RuntimeError, match="transaction must roll back"):
        await apply_reconciliation_plan(session, plan)


@pytest.mark.asyncio
async def test_successful_insert_uses_returned_id_even_if_driver_rowcount_is_unknown():
    plan = build_reconciliation_plan([], [_fact()])
    session = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        scalar_one_or_none=lambda: 42, rowcount=-1
    )))
    assert await apply_reconciliation_plan(session, plan) == (0, 1)


@pytest.mark.asyncio
async def test_conflicting_insert_with_no_returned_id_aborts():
    plan = build_reconciliation_plan([], [_fact()])
    session = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        scalar_one_or_none=lambda: None, rowcount=-1
    )))
    with pytest.raises(RuntimeError, match="not inserted"):
        await apply_reconciliation_plan(session, plan)


@pytest.mark.asyncio
async def test_successful_update_uses_returned_id_even_if_rowcount_is_unknown():
    plan = build_reconciliation_plan([_stored()], [_fact()])
    session = SimpleNamespace(execute=AsyncMock(return_value=SimpleNamespace(
        scalar_one_or_none=lambda: 1, rowcount=-1
    )))
    assert await apply_reconciliation_plan(session, plan) == (1, 0)
