"""Fiscal-period source resolution; no database or provider required."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pytest

from app.data.xbrl_periods import FilingPeriod, resolve_filing_fact

CIK = "0000320193"
PRIOR = FilingPeriod("prior", 2023, date(2023, 9, 30), date(2023, 11, 3), CIK)
CURRENT = FilingPeriod("current", 2024, date(2024, 9, 28), date(2024, 11, 1), CIK)


def _row(**overrides):
    row = {
        "start": "2023-10-01", "end": "2024-09-28", "accn": "current",
        "fy": 2024, "fp": "FY", "form": "10-K", "val": 391035000000,
        "filed": "2024-11-01",
    }
    row.update(overrides)
    return row


def _document(*, preferred=None, fallback=None):
    tags = {}
    if preferred is not None:
        tags["Revenues"] = {"units": {"USD": preferred}}
    if fallback is not None:
        tags["RevenueFromContractWithCustomerExcludingAssessedTax"] = {
            "units": {"USD": fallback}
        }
    return {"cik": 320193, "facts": {"us-gaap": tags}}


def _resolve(document, *, filings=None, concept="revenue"):
    return resolve_filing_fact(
        document, cik=CIK, concept_key=concept, target=CURRENT,
        filings=[PRIOR, CURRENT] if filings is None else filings,
    )


def test_current_annual_fact_retains_original_source_period_and_tag():
    result = _resolve(_document(preferred=[_row()]))
    assert result.status == "ok"
    assert result.fact is not None
    assert result.fact.value == Decimal("391035000000")
    assert result.fact.period_start == date(2023, 10, 1)
    assert result.fact.period_end == date(2024, 9, 28)
    assert result.fact.source_tag == "Revenues"
    assert result.fact.prior_accession_no == "prior"


def test_almost_one_year_is_not_proof_of_the_actual_fiscal_start():
    result = _resolve(_document(preferred=[_row(start="2023-10-31")]))
    assert result.status == "source_fact_missing"


def test_previous_and_current_filings_are_both_required_for_duration():
    document = _document(preferred=[_row()])
    assert _resolve(document, filings=[CURRENT]).status == "prior_period_unavailable"
    assert _resolve(document, filings=[PRIOR]).status == "target_filing_unavailable"


def test_ambiguous_previous_filing_dates_fail_closed():
    competing = FilingPeriod("competing", 2023, date(2023, 9, 29), date(2023, 10, 30), CIK)
    assert _resolve(_document(preferred=[_row()]), filings=[PRIOR, competing, CURRENT]).status == (
        "prior_period_ambiguous"
    )


@pytest.mark.parametrize("field,value", [
    ("accn", "other"), ("end", "2023-09-30"), ("fy", 2023),
    ("fp", "Q3"), ("form", "10-Q"), ("filed", "2024-10-30"),
])
def test_fact_must_match_the_selected_filing_and_period(field, value):
    result = _resolve(_document(preferred=[_row(**{field: value})]))
    assert result.status == "source_fact_missing"


def test_tag_fallback_is_selected_per_filing_and_period():
    document = _document(
        preferred=[_row(accn="different-filing")],
        fallback=[_row()],
    )
    result = _resolve(document)
    assert result.status == "ok"
    assert result.fact is not None
    assert result.fact.source_tag == "RevenueFromContractWithCustomerExcludingAssessedTax"


def test_conflicting_matching_tags_are_not_silently_preferred():
    document = _document(preferred=[_row(val=1)], fallback=[_row(val=2)])
    assert _resolve(document).status == "source_fact_ambiguous"


def test_distinct_revenue_tags_reconcile_only_with_same_period_other_income():
    document = _document(preferred=[_row(val=100)], fallback=[_row(val=90)])
    document["facts"]["us-gaap"]["OtherIncome"] = {"units": {"USD": [_row(val=10)]}}
    result = _resolve(document)
    assert result.status == "ok"
    assert result.fact is not None
    assert result.fact.source_tag == "Revenues" and result.fact.value == Decimal("100")
    assert result.method == "revenue_component_reconciliation"


@pytest.mark.parametrize("other", [
    [_row(val=9)], [_row(val=10, accn="other-filing")],
    [_row(val=10, start="2024-01-01")], [_row(val=10), _row(val=11)],
])
def test_revenue_components_that_do_not_reconcile_fail_closed(other):
    document = _document(preferred=[_row(val=100)], fallback=[_row(val=90)])
    document["facts"]["us-gaap"]["OtherIncome"] = {"units": {"USD": other}}
    assert _resolve(document).status == "source_fact_ambiguous"


def test_revenue_with_conflicting_total_values_remains_ambiguous():
    document = _document(preferred=[_row(val=100), _row(val=101)], fallback=[_row(val=90)])
    document["facts"]["us-gaap"]["OtherIncome"] = {"units": {"USD": [_row(val=10)]}}
    assert _resolve(document).status == "source_fact_ambiguous"


def test_walmart_2025_tagged_revenue_components_remain_distinct():
    # SEC 2025 10-K: net sales plus membership/other income equals total.
    # This is now a regression case, not an unseen holdout.
    cik = "0000104169"
    previous = FilingPeriod("0000104169-24-000056", 2024, date(2024, 1, 31), date(2024, 3, 15), cik)
    target = FilingPeriod("0000104169-25-000021", 2025, date(2025, 1, 31), date(2025, 3, 14), cik)
    def tagged(value):
        return {"start": "2024-02-01", "end": "2025-01-31", "accn": target.accession_no,
                "fy": 2025, "fp": "FY", "form": "10-K", "filed": "2025-03-14", "val": value}
    document = {"cik": int(cik), "facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [tagged(680985000000)]}},
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [tagged(674538000000)]}},
        "OtherIncome": {"units": {"USD": [tagged(6447000000)]}},
    }}}
    result = resolve_filing_fact(document, cik=cik, concept_key="revenue", target=target,
                                 filings=[previous, target])
    assert result.fact is not None
    assert result.fact.source_tag == "Revenues"
    assert result.fact.value == Decimal("680985000000")
    assert result.fact.period_start == date(2024, 2, 1)


def test_instant_fact_does_not_require_a_prior_filing():
    doc = {"cik": 320193, "facts": {"us-gaap": {
        "Assets": {"units": {"USD": [{
            "end": "2024-09-28", "accn": "current", "fy": 2024,
            "fp": "FY", "form": "10-K", "val": 100,
            "filed": "2024-11-01",
        }]}}
    }}}
    result = _resolve(doc, filings=[CURRENT], concept="total_assets")
    assert result.status == "ok"
    assert result.fact is not None and result.fact.period_start is None


def test_53_week_period_is_supported_using_exact_filing_dates():
    prior = FilingPeriod("prev", 2023, date(2023, 1, 28), date(2023, 3, 1), CIK)
    target = FilingPeriod("this", 2024, date(2024, 2, 3), date(2024, 3, 1), CIK)
    doc = _document(preferred=[_row(
        start="2023-01-29", end="2024-02-03", accn="this", fy=2024,
        filed="2024-03-01",
    )])
    result = resolve_filing_fact(doc, cik=CIK, concept_key="revenue", target=target,
                                 filings=[prior, target])
    assert result.status == "ok"
    assert result.fact is not None and result.fact.period_start == date(2023, 1, 29)


def test_wrong_issuer_and_unreviewed_debt_concept_are_rejected():
    assert _resolve({"cik": 1}, filings=[PRIOR, CURRENT]).status == "issuer_mismatch"
    assert _resolve(_document(), concept="total_debt").status == "unsupported_concept"


def test_source_amount_must_fit_the_database_without_rounding():
    assert _resolve(_document(preferred=[_row(val="0.00001")])).status == "unsupported_precision"
    assert _resolve(_document(preferred=[_row(val="1.00000")])).status == "ok"


def test_a_different_companys_annual_filing_is_not_used_as_anchor():
    unrelated = FilingPeriod("other", 2023, date(2023, 9, 30), date(2023, 11, 3), "0000000001")
    assert _resolve(_document(preferred=[_row()]), filings=[unrelated, CURRENT]).status == (
        "prior_period_unavailable"
    )


def test_distinct_matching_values_within_one_tag_are_ambiguous():
    assert _resolve(_document(preferred=[_row(val=1), _row(val=2)])).status == (
        "source_fact_ambiguous"
    )


def test_parent_and_consolidated_income_use_distinct_sec_tags():
    document = {"cik": 320193, "facts": {"us-gaap": {
        "NetIncomeLoss": {"units": {"USD": [_row(val=7091)]}},
        "ProfitLoss": {"units": {"USD": [_row(val=7153)]}},
    }}}
    parent = _resolve(document, concept="net_income")
    consolidated = _resolve(document, concept="consolidated_net_income_including_noncontrolling")
    assert parent.fact is not None and parent.fact.value == Decimal("7091")
    assert parent.fact.source_tag == "NetIncomeLoss"
    assert consolidated.fact is not None and consolidated.fact.value == Decimal("7153")
    assert consolidated.fact.source_tag == "ProfitLoss"
    del document["facts"]["us-gaap"]["ProfitLoss"]
    assert _resolve(document, concept="consolidated_net_income_including_noncontrolling").status == "source_fact_missing"


@pytest.mark.asyncio
async def test_ingestion_inserts_the_resolved_period_and_source_tag(monkeypatch):
    from sqlalchemy.dialects import postgresql

    from app.data import ingestion
    from app.data.edgar_client import FilingMeta

    async def known(_session, _cik):
        return {"current"}

    class Session:
        statement = None

        async def execute(self, statement):
            self.statement = statement
            return type("Result", (), {"rowcount": -1, "scalars": lambda self: iter([1])})()

    monkeypatch.setattr(ingestion, "_known_accession_nos", known)
    metas = [
        FilingMeta(accession_no=f.accession_no, form_type="10-K", filing_date=f.filing_date,
                   period_of_report=f.period_end, primary_doc="f.htm",
                   primary_doc_url="https://www.sec.gov/f.htm")
        for f in [PRIOR, CURRENT]
    ]
    session = Session()
    assert await ingestion._insert_xbrl_facts(
        session, cik=CIK, facts_json=_document(preferred=[_row()]), submissions=metas
    ) == 1
    params = session.statement.compile(dialect=postgresql.dialect()).params
    assert date(2023, 10, 1) in params.values()
    assert "Revenues" in params.values()
    assert "prior" in params.values()
    assert True in params.values()


def test_serialized_source_period_is_usable_by_the_strict_benchmark():
    from evals.benchmarks.core import score_numeric_case

    from app.agent.state import Claim, XbrlFact
    from app.api.schemas import AskResponse

    resolved = _resolve(_document(preferred=[_row()])).fact
    assert resolved is not None
    source = XbrlFact(
        cik=CIK, concept="revenue", concept_key="revenue", unit=resolved.unit,
        value=resolved.value, period_start=resolved.period_start, period_end=resolved.period_end,
        fiscal_year=resolved.fiscal_year, fiscal_period="FY", accession_no=resolved.accession_no,
        form="10-K", source_tag=resolved.source_tag,
        period_anchor_accession=resolved.prior_accession_no, provenance_verified=True,
    )
    answer = "Revenue was $391,035,000,000."
    response = AskResponse(request_id="r", answer=answer,
                           claims=[Claim(text=answer, kind="number", source_ref=source)])
    payload = response.model_dump(mode="json")
    case = {
        "id": "example", "question": "Revenue?", "concept_key": "revenue", "cik": CIK,
        "fiscal_year": 2024, "accepted_accessions": ["current"], "numeric": {
            "value": "391035000000", "unit": "USD", "period_kind": "duration",
            "period_start": "2023-10-01", "period_end": "2024-09-28",
        },
    }
    assert score_numeric_case(case, payload)["strict_correct"]
    payload["claims"][0]["source_ref"]["period_start"] = None
    assert not score_numeric_case(case, payload)["strict_correct"]
