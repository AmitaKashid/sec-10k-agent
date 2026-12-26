"""Explicit ownership scope must survive planner and retrieval mistakes."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from app.agent.financial_scope import AMBIGUOUS, CONSOLIDATED, PARENT, explicit_income_scope
from app.agent.nodes import plan as plan_module
from app.agent.nodes import retrieve as retrieve_module
from app.agent.state import AgentState, FilingRef, PlanResult, XbrlFact


@pytest.mark.parametrize("question, expected", [
    ("What was net income including noncontrolling interests?", CONSOLIDATED),
    ("Net earnings including non-controlling interest?", CONSOLIDATED),
    ("Net income inclusive of minority interests?", CONSOLIDATED),
    ("Net income excluding non-controlling interests?", PARENT),
    ("Net income not including minority interests?", PARENT),
    ("Net income attributable to the company's shareholders?", PARENT),
    ("Net income attributable to noncontrolling interests?", AMBIGUOUS),
    ("Net income adjusted for minority interests?", AMBIGUOUS),
    ("Net income not excluding noncontrolling interests?", AMBIGUOUS),
    ("Net income including minority interests and excluding minority interests?", AMBIGUOUS),
    ("What was revenue including minority interests?", None),
    ("What was net income?", None),
])
def test_explicit_scope(question, expected):
    assert explicit_income_scope(question) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize("question, model_concept, expected", [
    ("What was net income including noncontrolling interests?", PARENT, CONSOLIDATED),
    ("What was net income excluding minority interests?", CONSOLIDATED, PARENT),
])
async def test_planner_cannot_override_explicit_scope(monkeypatch, question, model_concept, expected):
    async def fake_invoke(*args, **kwargs):
        return PlanResult(question_type="A_numerical", ticker="TSLA", fiscal_year=2024,
                          concept_key=model_concept)

    monkeypatch.setattr(plan_module.settings, "PLAN_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(plan_module, "get_chat_model", lambda *a, **k: object())
    monkeypatch.setattr(plan_module, "invoke_strict", fake_invoke)
    result = await plan_module.plan(AgentState(question=question, request_id="test"))
    assert result["concept_key"] == expected
    assert result["question_type"] == "A_numerical"


@pytest.mark.asyncio
async def test_planner_refuses_unspecified_noncontrolling_scope(monkeypatch):
    async def fake_invoke(*args, **kwargs):
        return PlanResult(question_type="A_numerical", ticker="TSLA", concept_key=PARENT)

    monkeypatch.setattr(plan_module.settings, "PLAN_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(plan_module, "get_chat_model", lambda *a, **k: object())
    monkeypatch.setattr(plan_module, "invoke_strict", fake_invoke)
    result = await plan_module.plan(AgentState(question="Net income related to minority interests?", request_id="r"))
    assert result["question_type"] == "REFUSE"
    assert result["refusal_code"] == "UNSUPPORTED_CONCEPT"


@pytest.mark.asyncio
async def test_retrieval_rejects_parent_fact_for_consolidated_question(monkeypatch):
    async def should_not_query(**kwargs):
        pytest.fail("Wrong-scope fact lookup must not run")

    monkeypatch.setattr(retrieve_module, "get_xbrl_fact", should_not_query)
    state = AgentState(
        question="What was net income including noncontrolling interests?", request_id="r",
        question_type="A_numerical", ticker="TSLA", cik="0001318605", fiscal_year=2024,
        concept_key=PARENT, filing=FilingRef(accession_no="acc", fiscal_year=2024,
            period_of_report=date(2024, 12, 31), filing_date=date(2025, 1, 29)),
    )
    result = await retrieve_module.retrieve(state)
    assert result["question_type"] == "REFUSE"
    assert result["refusal_code"] == "UNSUPPORTED_CONCEPT"


@pytest.mark.asyncio
@pytest.mark.parametrize("consolidated_available", [True, False])
async def test_graph_uses_consolidated_fact_or_refuses(monkeypatch, consolidated_available):
    """Exercise the real graph with a mistaken planner and source-backed mock data."""
    from app.agent import graph as graph_module
    from app.agent.nodes import cite_check as cite_module
    from app.agent.nodes import validate as validate_module

    seen = []

    async def fake_invoke(*args, **kwargs):
        return PlanResult(question_type="A_numerical", ticker="TSLA", fiscal_year=2024,
                          concept_key=PARENT)

    async def fake_fetch(state):
        return {"cik": "0001318605", "filing": FilingRef(
            accession_no="acc", fiscal_year=2024, period_of_report=date(2024, 12, 31),
            filing_date=date(2025, 1, 29))}

    async def fake_lookup(**kwargs):
        seen.append(kwargs["concept_key"])
        if not consolidated_available:
            return None
        return XbrlFact(
            cik="0001318605", concept=CONSOLIDATED, concept_key=CONSOLIDATED,
            unit="USD", value=Decimal("7153000000"), period_start=date(2024, 1, 1),
            period_end=date(2024, 12, 31), fiscal_year=2024, fiscal_period="FY",
            accession_no="acc", form="10-K", source_tag="ProfitLoss",
            period_anchor_accession="prior", provenance_verified=True,
        )

    @asynccontextmanager
    async def fake_session():
        class Session:
            async def execute(self, stmt):
                return SimpleNamespace(scalar_one_or_none=lambda: None)
        yield Session()

    async def no_write(*args, **kwargs):
        pass

    async def fake_refusal(state):
        return {"refusal_message": state.refusal_reason or "Unavailable"}

    monkeypatch.setattr(plan_module.settings, "PLAN_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setattr(plan_module.settings, "VALIDATE_MODEL", "openai/gpt-oss-120b")
    monkeypatch.setattr(plan_module, "get_chat_model", lambda *a, **k: object())
    monkeypatch.setattr(plan_module, "invoke_strict", fake_invoke)
    monkeypatch.setattr(graph_module, "fetch", fake_fetch)
    monkeypatch.setattr(graph_module, "refusal_composer", fake_refusal)
    monkeypatch.setattr(retrieve_module, "async_session_factory", fake_session)
    monkeypatch.setattr(retrieve_module, "get_xbrl_fact", fake_lookup)
    monkeypatch.setattr(validate_module, "async_session_factory", fake_session)
    monkeypatch.setattr(cite_module, "write_to_cache", no_write)
    graph = graph_module.build_graph()
    result = await graph.ainvoke(AgentState(
        question="What was Tesla net income including noncontrolling interests?", request_id="r"))
    result = AgentState.model_validate(result)
    assert seen == [CONSOLIDATED]
    if consolidated_available:
        assert result.verified
        assert "$7,153,000,000" in result.final_answer
        assert result.claims[0].source_ref.concept_key == CONSOLIDATED
    else:
        assert result.question_type == "REFUSE"
        assert result.refusal_code == "NO_RETRIEVAL_MATCH"
        assert not result.final_answer
