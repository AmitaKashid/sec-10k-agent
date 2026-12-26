"""Build a conservative, repeatable plan to reconcile stored facts with SEC data."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy import update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from app.data.models import XbrlFact as StoredFact
from app.data.xbrl_periods import ResolvedFact


@dataclass(frozen=True)
class StoredFactSnapshot:
    id: int
    cik: str
    concept: str
    unit: str
    value: Decimal
    period_start: date | None
    period_end: date
    fiscal_year: int
    fiscal_period: str
    accession_no: str
    form: str
    source_tag: str | None
    period_anchor_accession: str | None
    provenance_verified: bool


@dataclass(frozen=True)
class ReconciliationPlan:
    updates: tuple[tuple[StoredFactSnapshot, ResolvedFact], ...]
    inserts: tuple[ResolvedFact, ...]
    counts: dict[str, int]


def build_reconciliation_plan(
    stored_rows: Iterable[Any], source_facts: Iterable[ResolvedFact]
) -> ReconciliationPlan:
    """Never infer or overwrite a conflicting amount, unit, period, or tag."""
    rows_by_key = {}
    for original in stored_rows:
        row = StoredFactSnapshot(**{
            name: getattr(original, name) for name in StoredFactSnapshot.__dataclass_fields__
        })
        key = (row.cik, row.concept, row.accession_no, row.period_end)
        if key in rows_by_key:
            raise ValueError(f"Duplicate stored fact for {key}")
        rows_by_key[key] = row

    updates: list[tuple[StoredFactSnapshot, ResolvedFact]] = []
    inserts: list[ResolvedFact] = []
    counts: Counter[str] = Counter()
    seen = set()
    for fact in source_facts:
        key = (fact.cik, fact.concept_key, fact.accession_no, fact.period_end)
        if key in seen:
            raise ValueError(f"Duplicate resolved source fact for {key}")
        seen.add(key)
        row = rows_by_key.get(key)
        if row is None:
            inserts.append(fact)
            counts["insert_missing"] += 1
            continue
        if (
            row.value != fact.value
            or row.unit != fact.unit
            or row.fiscal_year != fact.fiscal_year
            or row.fiscal_period != "FY"
            or row.form != "10-K"
            or (row.period_start is not None and row.period_start != fact.period_start)
            or (row.source_tag is not None and row.source_tag != fact.source_tag)
            or (
                row.period_anchor_accession is not None
                and row.period_anchor_accession != fact.prior_accession_no
            )
        ):
            counts["conflict"] += 1
            continue
        if (
            row.provenance_verified
            and row.period_start == fact.period_start
            and row.source_tag == fact.source_tag
            and row.period_anchor_accession == fact.prior_accession_no
        ):
            counts["already_verified"] += 1
            continue
        updates.append((row, fact))
        counts["update_existing"] += 1
    return ReconciliationPlan(tuple(updates), tuple(inserts), dict(counts))


def _row_values(fact: ResolvedFact) -> dict:
    return {
        "cik": fact.cik, "concept": fact.concept_key, "unit": fact.unit,
        "value": fact.value, "period_start": fact.period_start, "period_end": fact.period_end,
        "fiscal_year": fact.fiscal_year, "fiscal_period": "FY", "form": "10-K",
        "accession_no": fact.accession_no, "source_tag": fact.source_tag,
        "period_anchor_accession": fact.prior_accession_no, "provenance_verified": True,
    }


async def apply_reconciliation_plan(session: AsyncSession, plan: ReconciliationPlan) -> tuple[int, int]:
    """Apply within the caller's transaction; concurrent changes abort it."""
    applied_updates = applied_inserts = 0
    for row, fact in plan.updates:
        conditions = [StoredFact.id == row.id]
        for name in StoredFactSnapshot.__dataclass_fields__:
            if name == "id":
                continue
            column, value = getattr(StoredFact, name), getattr(row, name)
            conditions.append(column.is_(None) if value is None else column == value)
        result = await session.execute(
            update(StoredFact).where(*conditions).values(
                period_start=fact.period_start, source_tag=fact.source_tag,
                period_anchor_accession=fact.prior_accession_no, provenance_verified=True,
            ).returning(StoredFact.id)
        )
        if result.scalar_one_or_none() != row.id:
            raise RuntimeError("Stored fact changed during reconciliation; transaction must roll back")
        applied_updates += 1
    for fact in plan.inserts:
        statement = (
            pg_insert(StoredFact)
            .values(_row_values(fact))
            .on_conflict_do_nothing(index_elements=["cik", "concept", "period_end", "accession_no"])
            .returning(StoredFact.id)
        )
        result = await session.execute(statement)
        if result.scalar_one_or_none() is None:
            raise RuntimeError("A missing fact was not inserted; transaction must roll back")
        applied_inserts += 1
    return applied_updates, applied_inserts
