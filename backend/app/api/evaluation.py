"""Operator-only, read-only retrieval experiments. Does not change production ranking."""

from __future__ import annotations

import hashlib
import json
import os
import random
from time import perf_counter
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.nodes.retrieve import _decompose_question
from app.agent.tools import (
    _SQL_KEYWORD_FILTERED,
    _chunk_from_row,
    _semantic_search,
    rrf_merge,
)
from app.api.auth import Identity
from app.api.routes import ask, require_api_key
from app.api.schemas import AskRequest
from app.data.db import async_session_factory, get_session
from app.data.embedder import embed_texts
from app.data.lexical_query import build_or_query
from app.observability.logging import request_id_var
from app.observability.query_metrics import measure_query
from app.settings import settings

router = APIRouter(prefix="/evaluation", dependencies=[Depends(require_api_key)])


def _configured():
    if len(settings.API_KEY) < 32 or settings.API_KEY == "dev-local-key":
        raise HTTPException(
            503, "Evaluation requires a non-default operator key of at least 32 characters"
        )


@router.get("/capabilities")
async def capabilities():
    _configured()
    return {
        "schema": 1,
        "revision": os.getenv("RENDER_GIT_COMMIT"),
        "plan_model": settings.PLAN_MODEL,
        "validate_model": settings.VALIDATE_MODEL,
        "embedding_provider": settings.EMBEDDING_PROVIDER,
        "embedding_model": settings.GEMINI_EMBEDDING_MODEL
        if settings.EMBEDDING_PROVIDER == "gemini"
        else settings.EMBEDDING_MODEL,
        "retrieval_context_k": 4,
        "cache": "natural; no bypass",
        "operator_ask": "normal ask pipeline and user budgets; excludes Clerk JWT verification",
    }


@router.post("/ask")
async def evaluation_ask(
    body: AskRequest, request: Request, session: Annotated[AsyncSession, Depends(get_session)]
):
    """Use the normal /ask implementation with an explicit operator principal.

    This avoids short-lived browser JWTs in unattended load tests. It retains
    all user-tier request/token budgets and the actual graph/database/model
    path. The measured scope excludes Clerk JWT verification and the UI proxy.
    """
    _configured()
    identity = Identity(tier="user", key="operator-evaluation")
    request.state.identity = identity
    return await ask(
        body.model_copy(update={"thread_id": None}),
        request,
        identity=identity,
        session=session,
        accept="application/json",
    )


def corpus_hash(rows: list[dict]) -> str:
    content = [
        {"chunk_id": int(r["chunk_id"]), "text": r["text"]}
        for r in sorted(rows, key=lambda x: int(x["chunk_id"]))
    ]
    return hashlib.sha256(
        json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


async def _corpus(session, accession: str, item: str):
    result = await session.execute(
        text(
            "SELECT id AS chunk_id,text FROM chunks "
            "WHERE accession_no=:accession AND item=:item ORDER BY id LIMIT 2001"
        ),
        {"accession": accession, "item": item},
    )
    rows = [dict(r._mapping) for r in result]
    if not rows:
        raise HTTPException(404, "No chunks in this filing section")
    if len(rows) > 2000:
        raise HTTPException(413, "Section exceeds the evaluation export limit")
    return rows


@router.get("/corpus")
async def export_corpus(
    accession: Annotated[str, Query(pattern=r"^\d{10}-\d{2}-\d{6}$")],
    item: Annotated[str, Query(pattern=r"^(1A|7|8)$")],
):
    _configured()
    async with async_session_factory() as session:
        rows = await _corpus(session, accession, item)
    return {"accession": accession, "item": item, "corpus_hash": corpus_hash(rows), "chunks": rows}


class RetrievalTrial(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    cik: str = Field(pattern=r"^\d{10}$")
    accession: str = Field(pattern=r"^\d{10}-\d{2}-\d{6}$")
    item: str = Field(pattern=r"^(1A|7|8)$")
    expected_corpus_hash: str = Field(pattern=r"^[0-9a-f]{64}$")
    seed: int = 17
    decompose: bool = True


async def _rank_query(body, query, session, issuer, seed):
    started = perf_counter()
    [vector] = await embed_texts([query])
    embedding_ms = (perf_counter() - started) * 1000
    queries = {
        "current_and": query[:500],
        "candidate_or": build_or_query(query, company_name=issuer.name, ticker=issuer.ticker),
    }
    sql = str(_SQL_KEYWORD_FILTERED)
    rankings, timings = {}, {}
    order = ["dense", "current_and", "candidate_or"]
    random.Random(seed).shuffle(order)
    for arm in order:
        t = perf_counter()
        if arm == "dense":
            hits = await _semantic_search(
                body.cik,
                body.item,
                query,
                session,
                k=15,
                accession_no=body.accession,
                query_vector=vector,
            )
        else:
            statement = (
                sql
                if arm == "current_and"
                else sql.replace("plainto_tsquery", "websearch_to_tsquery")
            )
            result = await session.execute(
                text(statement),
                {
                    "cik": body.cik,
                    "item": body.item,
                    "accession_no": body.accession,
                    "k": 15,
                    "keywords": queries[arm],
                },
            )
            hits = [_chunk_from_row(r) for r in result]
        rankings[arm] = hits
        timings[arm] = (perf_counter() - t) * 1000
    dense = rankings["dense"]
    return {
        "rankings": {
            "dense": dense,
            "hybrid_current": rrf_merge([dense, rankings["current_and"]])[:15],
            "hybrid_or_candidate": rrf_merge([dense, rankings["candidate_or"]])[:15],
        },
        "diagnostics": {
            "query": query,
            "sql_order": order,
            "lexical_hit_counts": {k: len(rankings[k]) for k in queries},
            "timings_ms": {"shared_embedding": embedding_ms, **timings},
        },
    }


@router.post("/retrieval")
async def retrieval_trial(body: RetrievalTrial):
    _configured()
    with measure_query(request_id_var.get() or "retrieval") as meter:
        async with async_session_factory() as session:
            rows = await _corpus(session, body.accession, body.item)
            frozen = corpus_hash(rows)
            if frozen != body.expected_corpus_hash:
                raise HTTPException(
                    409, "Corpus changed; labels must be reviewed against the new snapshot"
                )
            issuer = (
                await session.execute(
                    text(
                        "SELECT f.cik,c.ticker,c.name FROM filings f JOIN companies c USING(cik) WHERE f.accession_no=:a"
                    ),
                    {"a": body.accession},
                )
            ).one()
            if issuer.cik != body.cik:
                raise HTTPException(422, "CIK and filing do not match")
            # Decompose once and share the exact same subqueries across every arm.
            subqueries = (
                await _decompose_question(body.question, track_budget=False)
                if body.decompose
                else [body.question]
            )
            runs = []
            for i, query in enumerate(subqueries):
                runs.append(await _rank_query(body, query, session, issuer, body.seed + i))
            output = {
                arm: rrf_merge([r["rankings"][arm] for r in runs])[:4]
                for arm in ["dense", "hybrid_current", "hybrid_or_candidate"]
            }
        return {
            "corpus_hash": frozen,
            "corpus_ids": [r["chunk_id"] for r in rows],
            "seed": body.seed,
            "decomposition_requested": body.decompose,
            "subquery_diagnostics": [r["diagnostics"] for r in runs],
            "rankings": {k: [h.chunk_id for h in v] for k, v in output.items()},
            "timing_scope": "shared components, not independent end-to-end arm latency",
            "evaluation_metrics": meter.summary(),
        }
