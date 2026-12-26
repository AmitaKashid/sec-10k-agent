"""Resolve financial facts against source filing and fiscal-period evidence.

This module contains no database writes or network calls. The SEC companyfacts
``fy`` field identifies the filing's focus year; it does not identify which
comparative period a particular fact covers. A duration is accepted only when
its exact start and end match the current and preceding 10-K report dates.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any, Literal

from app.data.xbrl import CONCEPT_WHITELIST

DURATION_CONCEPTS = frozenset(
    {"revenue", "net_income", "consolidated_net_income_including_noncontrolling",
     "rnd", "opex", "gross_profit", "eps_diluted"}
)
INSTANT_CONCEPTS = frozenset({"total_assets", "cash", "shares_out"})

# LongTermDebt alone does not establish total debt, so it is intentionally
# excluded until the financial definition and source mapping are reviewed.
SUPPORTED_CONCEPTS = DURATION_CONCEPTS | INSTANT_CONCEPTS


@dataclass(frozen=True)
class FilingPeriod:
    accession_no: str
    fiscal_year: int
    period_end: date
    filing_date: date
    cik: str


@dataclass(frozen=True)
class ResolvedFact:
    cik: str
    concept_key: str
    source_tag: str
    unit: str
    value: Decimal
    period_start: date | None
    period_end: date
    fiscal_year: int
    accession_no: str
    prior_accession_no: str | None


@dataclass(frozen=True)
class Resolution:
    fact: ResolvedFact | None
    status: Literal[
        "ok",
        "unsupported_concept",
        "issuer_mismatch",
        "target_filing_unavailable",
        "prior_period_unavailable",
        "prior_period_ambiguous",
        "source_fact_missing",
        "source_fact_ambiguous",
        "unsupported_precision",
    ]
    method: Literal["revenue_component_reconciliation"] | None = None


def filing_periods(cik: str, submissions: Iterable[Any]) -> list[FilingPeriod]:
    """Convert SEC 10-K submission metadata into period anchors for this issuer."""
    periods = [
        FilingPeriod(
            accession_no=f.accession_no,
            fiscal_year=f.period_of_report.year,
            period_end=f.period_of_report,
            filing_date=f.filing_date,
            cik=cik.zfill(10),
        )
        for f in submissions
        if f.form_type == "10-K"
    ]
    if len({f.accession_no for f in periods}) != len(periods):
        raise ValueError("SEC submissions contain a duplicate 10-K accession")
    return periods


def resolve_filing_facts(
    company_facts: dict[str, Any],
    *,
    cik: str,
    filings: list[FilingPeriod],
    target_accessions: set[str],
) -> tuple[list[ResolvedFact], Counter[str]]:
    """Resolve each supported concept for the requested known filing rows."""
    selected = [f for f in filings if f.accession_no in target_accessions]
    facts: list[ResolvedFact] = []
    counts: Counter[str] = Counter()
    for target in selected:
        for concept in sorted(SUPPORTED_CONCEPTS):
            resolution = resolve_filing_fact(
                company_facts, cik=cik, concept_key=concept, target=target, filings=filings
            )
            counts[resolution.status] += 1
            if resolution.method:
                # This is a diagnostic subset of the ok count, not a second fact.
                counts[resolution.method] += 1
            if resolution.fact is not None:
                facts.append(resolution.fact)
    counts["target_filings_missing_from_submissions"] = len(
        target_accessions - {f.accession_no for f in selected}
    )
    return facts, counts


def expected_unit(concept_key: str) -> str:
    return {"eps_diluted": "USD/shares", "shares_out": "shares"}.get(concept_key, "USD")


def _fits_numeric_28_4(value: Decimal) -> bool:
    """Avoid silent rounding or overflow in the existing NUMERIC(28, 4) column."""
    if not value.is_finite():
        return False
    _, raw_digits, exponent = value.as_tuple()
    digits = list(raw_digits)
    while exponent < 0 and digits and digits[-1] == 0:
        digits.pop()
        exponent += 1
    if not digits:
        return True
    integer_digits = max(len(digits) + exponent, 0)
    fraction_digits = max(-exponent, 0)
    return integer_digits <= 24 and fraction_digits <= 4


def _previous_period(
    target: FilingPeriod, filings: list[FilingPeriod]
) -> tuple[FilingPeriod | None, str | None]:
    """Find a unique preceding annual report date, without guessing a start.

    The length bounds are only a plausibility screen; the fact must also
    match the exact day after the report date from a preceding 10-K.
    Transition years and unavailable prior filings are deliberately unverified.
    """
    possible = [
        f for f in filings
        if f.cik == target.cik
        and f.accession_no != target.accession_no
        and f.filing_date < target.filing_date
        and 350 <= (target.period_end - f.period_end).days <= 380
    ]
    if not possible:
        return None, "prior_period_unavailable"
    if len({f.period_end for f in possible}) != 1:
        return None, "prior_period_ambiguous"
    return min(possible, key=lambda f: (f.filing_date, f.accession_no)), None


def resolve_filing_fact(
    company_facts: dict[str, Any],
    *,
    cik: str,
    concept_key: str,
    target: FilingPeriod,
    filings: list[FilingPeriod],
) -> Resolution:
    """Select a consolidated SEC fact for one specific 10-K and fiscal period.

    Companyfacts does not expose inline XBRL context IDs. We preserve only the
    provenance it actually supplies and never construct a missing context ID.
    If matching tags disagree, the function refuses rather than choosing a
    more convenient number. The caller must supply filing metadata from SEC.
    """
    if concept_key not in SUPPORTED_CONCEPTS:
        return Resolution(None, "unsupported_concept")
    try:
        if int(company_facts["cik"]) != int(cik) or int(target.cik) != int(cik):
            return Resolution(None, "issuer_mismatch")
    except (KeyError, TypeError, ValueError):
        return Resolution(None, "issuer_mismatch")
    target_matches = [f for f in filings if f.accession_no == target.accession_no]
    if target_matches != [target]:
        return Resolution(None, "target_filing_unavailable")

    prior = None
    start = None
    if concept_key in DURATION_CONCEPTS:
        prior, problem = _previous_period(target, filings)
        if problem:
            return Resolution(None, problem)
        assert prior is not None
        start = prior.period_end + timedelta(days=1)

    gaap = company_facts.get("facts", {}).get("us-gaap", {})
    unit = expected_unit(concept_key)
    def matching_values(tag: str) -> list[Decimal]:
        found: list[Decimal] = []
        rows = gaap.get(tag, {}).get("units", {}).get(unit, [])
        for row in rows:
            if (
                row.get("accn") != target.accession_no
                or row.get("end") != target.period_end.isoformat()
                or row.get("fy") != target.fiscal_year
                or row.get("fp") != "FY"
                or row.get("form") != "10-K"
                or row.get("filed") != target.filing_date.isoformat()
                or row.get("start") != (start.isoformat() if start else None)
            ):
                continue
            try:
                value = Decimal(str(row["val"]))
            except (KeyError, InvalidOperation, ValueError):
                continue
            if value.is_finite():
                found.append(value)
        return found

    candidates = [(tag, value) for tag in CONCEPT_WHITELIST[concept_key]
                  for value in matching_values(tag)]

    if not candidates:
        return Resolution(None, "source_fact_missing")
    method = None
    if len({value for _, value in candidates}) != 1:
        # Contract revenue can be a component of total Revenues, not a
        # synonym. Accept the broader tagged total only when the filing's
        # separately tagged exact-period OtherIncome reconciles the difference.
        # This is intentionally narrower than choosing the largest number.
        totals = {value for tag, value in candidates if tag == "Revenues"}
        contracts = {value for tag, value in candidates
                     if tag == "RevenueFromContractWithCustomerExcludingAssessedTax"}
        other = set(matching_values("OtherIncome")) if concept_key == "revenue" else set()
        if (concept_key != "revenue" or len(totals) != 1 or len(contracts) != 1
                or len(other) != 1 or next(iter(totals)) != next(iter(contracts)) + next(iter(other))):
            return Resolution(None, "source_fact_ambiguous")
        tag, value = "Revenues", next(iter(totals))
        method = "revenue_component_reconciliation"
    else:
        tag, value = candidates[0]
    if not _fits_numeric_28_4(value):
        return Resolution(None, "unsupported_precision")
    return Resolution(
        ResolvedFact(
            cik=cik.zfill(10), concept_key=concept_key, source_tag=tag, unit=unit,
            value=value, period_start=start, period_end=target.period_end,
            fiscal_year=target.fiscal_year, accession_no=target.accession_no,
            prior_accession_no=prior.accession_no if prior else None,
        ),
        "ok",
        method=method,
    )
