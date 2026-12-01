from unittest.mock import AsyncMock

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from app.api import evaluation
from app.data.db import get_session
from app.main import create_app
from app.settings import settings


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "operator-test-key-" + "x" * 32)
    app = create_app()

    async def session():
        yield object()

    app.dependency_overrides[get_session] = session
    return TestClient(app)


def test_evaluation_never_accepts_anonymous_requests(client):
    assert client.get("/evaluation/capabilities").status_code == 401
    assert client.post("/evaluation/ask", json={"question": "Revenue?"}).status_code == 401


def test_evaluation_requires_a_strong_operator_key_even_in_development(client, monkeypatch):
    monkeypatch.setattr(settings, "API_KEY", "dev-local-key")
    r = client.get("/evaluation/capabilities", headers={"X-API-Key": "dev-local-key"})
    assert r.status_code == 503


def test_capabilities_never_return_credentials(client):
    r = client.get("/evaluation/capabilities", headers={"X-API-Key": settings.API_KEY})
    assert r.status_code == 200 and r.json()["retrieval_context_k"] == 4
    assert settings.API_KEY not in r.text


def test_operator_benchmark_calls_the_normal_ask_implementation(client, monkeypatch):
    normal = AsyncMock(return_value=JSONResponse({"answer": "test fixture"}))
    monkeypatch.setattr(evaluation, "ask", normal)
    r = client.post(
        "/evaluation/ask",
        headers={"X-API-Key": settings.API_KEY},
        json={"question": "AAPL revenue in FY2024?", "thread_id": "old-thread"},
    )
    assert r.status_code == 200
    assert normal.call_args.kwargs["identity"].tier == "user"
    assert normal.call_args.args[0].thread_id is None
    assert normal.call_args.kwargs["accept"] == "application/json"


def test_retrieval_corpus_hash_ignores_row_order_but_not_text_changes():
    rows = [{"chunk_id": 2, "text": "b"}, {"chunk_id": 1, "text": "a"}]
    assert evaluation.corpus_hash(rows) == evaluation.corpus_hash(list(reversed(rows)))
    changed = [{"chunk_id": 2, "text": "edited"}, rows[1]]
    assert evaluation.corpus_hash(rows) != evaluation.corpus_hash(changed)


async def test_ranker_arms_share_one_embedding_and_identical_filters(monkeypatch):
    from types import SimpleNamespace

    from app.agent.state import ChunkHit

    body = evaluation.RetrievalTrial(
        question="Cybersecurity risks at Microsoft?",
        cik="0000789019",
        accession="0000950170-25-100235",
        item="1A",
        expected_corpus_hash="a" * 64,
    )

    def hit(i):
        return ChunkHit(
            chunk_id=i,
            accession_no=body.accession,
            item="1A",
            seq=i,
            text="evidence",
            score=0.1,
            char_start=0,
            char_end=8,
        )

    embedding = AsyncMock(return_value=[[0.1, 0.2]])
    semantic = AsyncMock(return_value=[hit(1), hit(2)])
    monkeypatch.setattr(evaluation, "embed_texts", embedding)
    monkeypatch.setattr(evaluation, "_semantic_search", semantic)
    calls = []

    class Session:
        async def execute(self, sql, params):
            calls.append((str(sql), params))
            return [object()] if "websearch_to_tsquery" in str(sql) else []

    monkeypatch.setattr(evaluation, "_chunk_from_row", lambda r: hit(2))
    result = await evaluation._rank_query(
        body,
        body.question,
        Session(),
        SimpleNamespace(name="Microsoft Corporation", ticker="MSFT"),
        17,
    )
    embedding.assert_awaited_once_with([body.question])
    assert semantic.call_args.kwargs["query_vector"] == [0.1, 0.2]
    assert all(p["accession_no"] == body.accession and p["k"] == 15 for _, p in calls)
    assert [h.chunk_id for h in result["rankings"]["dense"]] == [1, 2]
    assert [h.chunk_id for h in result["rankings"]["hybrid_current"]] == [1, 2]
    assert result["rankings"]["hybrid_or_candidate"][0].chunk_id == 2
