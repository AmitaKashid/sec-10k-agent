"""Rehearse fiscal reconciliation in a new local-only PostgreSQL database.

Uses a frozen benchmark bundle and source snapshot. It never uses the app's
configured DATABASE_URL, calls SEC/model providers or changes an existing DB.
It does not run the LLM planner, HTTP endpoint or full production graph.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import secrets
import sys
from datetime import date
from pathlib import Path

LOCAL_HOST = "127.0.0.1"
LOCAL_PORT = 5433
LOCAL_USER = "sec_agent"
LOCAL_PASSWORD = "dev_only"
DATABASE_PREFIX = "sec_agent_fiscal_rehearsal_"


def stage_database_name(suffix: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{12}", suffix):
        raise ValueError("Invalid rehearsal database suffix")
    return DATABASE_PREFIX + suffix


def stage_database_url(name: str) -> str:
    if not re.fullmatch(DATABASE_PREFIX + r"[0-9a-f]{12}", name):
        raise ValueError("Invalid rehearsal database name")
    return f"postgresql+asyncpg://{LOCAL_USER}:{LOCAL_PASSWORD}@{LOCAL_HOST}:{LOCAL_PORT}/{name}"


async def create_new_local_database(name: str) -> None:
    import asyncpg

    # Identifier is fixed-prefix plus validated hex. No URL/host argument is accepted.
    stage_database_url(name)
    conn = await asyncpg.connect(
        host=LOCAL_HOST, port=LOCAL_PORT, user=LOCAL_USER, password=LOCAL_PASSWORD,
        database="postgres", timeout=10,
    )
    try:
        exists = await conn.fetchval("SELECT 1 FROM pg_database WHERE datname=$1", name)
        if exists:
            raise RuntimeError("Rehearsal database already exists; refusing to change it")
        await conn.execute(f'CREATE DATABASE "{name}"')
    finally:
        await conn.close()


def migrate_new_database() -> None:
    from alembic import command
    from alembic.config import Config

    backend = Path(__file__).resolve().parents[2] / "backend"
    config = Config(str(backend / "alembic.ini"))
    config.set_main_option("script_location", str(backend / "alembic"))
    command.upgrade(config, "head")


async def run_database_rehearsal(manifest: dict, dataset: dict, data: list, inputs: dict) -> dict:
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.agent.tools import get_xbrl_fact
    from app.data.models import Company, Filing, XbrlFact as Row
    from app.data.xbrl_periods import FilingPeriod, resolve_filing_facts
    from app.data.xbrl_reconciliation import apply_reconciliation_plan, build_reconciliation_plan
    from evals.benchmarks.core import fingerprint, score_numeric_case
    from evals.benchmarks.fiscal_replay import _legacy_fact, _payload, legacy_lookup, normalize_stored

    if {r["cik"] for r in data} != set(inputs["filings"]) or set(inputs["filings"]) != set(inputs["companyfacts"]):
        raise ValueError("Snapshot company sets disagree")
    cases = [c for c in dataset["cases"] if c.get("kind") == "numeric"]
    if not cases or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Numeric cases must be nonempty and unique")
    engine = create_async_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    plans, results = {}, []
    try:
        async with factory() as session:
            for cik, filings in inputs["filings"].items():
                session.add(Company(cik=cik, ticker=filings[0]["ticker"], name=filings[0]["ticker"]))
            await session.flush()
            for cik, filings in inputs["filings"].items():
                for f in filings:
                    session.add(Filing(
                        accession_no=f["accession_no"], cik=cik, form_type="10-K",
                        filing_date=date.fromisoformat(f["filing_date"]),
                        period_of_report=date.fromisoformat(f["period_end"]),
                        fiscal_year=f["fiscal_year"], primary_doc_url=f["sec_index_url"],
                        # Numeric-only fixture; no chunks/embeddings are asserted here.
                        ingestion_status="embedded",
                    ))
            await session.flush()
            for raw in data:
                old = normalize_stored(raw)
                session.add(Row(
                    cik=old.cik, concept=old.concept, unit=old.unit, value=old.value,
                    period_start=old.period_start, period_end=old.period_end,
                    fiscal_year=old.fiscal_year, fiscal_period=old.fiscal_period,
                    accession_no=old.accession_no, form=old.form, provenance_verified=False,
                ))
            await session.commit()

        # Former query, executed on real PostgreSQL, before reconciliation.
        async with factory() as session:
            for case in cases:
                candidates = (await session.execute(select(Row).where(
                    Row.cik == case["cik"], Row.concept == case["concept_key"],
                    Row.fiscal_year == case["fiscal_year"], Row.fiscal_period == "FY",
                ).order_by(Row.period_end.desc()))).scalars().all()
                row = legacy_lookup(candidates, case)  # refuses tied latest rows
                payload = _payload(case["ticker"], _legacy_fact(row), old=True)
                results.append({"case_id": case["id"], "before": {
                    "refused": payload["refused"], **score_numeric_case(case, payload)}})

        # Resolve all companies before any write. Any conflict aborts the rehearsal.
        async with factory() as session:
            to_apply = []
            for cik, records in inputs["filings"].items():
                filings = [FilingPeriod(
                    accession_no=f["accession_no"], fiscal_year=f["fiscal_year"],
                    period_end=date.fromisoformat(f["period_end"]),
                    filing_date=date.fromisoformat(f["filing_date"]), cik=cik,
                ) for f in records]
                facts, resolution = resolve_filing_facts(
                    inputs["companyfacts"][cik], cik=cik, filings=filings,
                    target_accessions={f.accession_no for f in filings},
                )
                rows = (await session.execute(select(Row).where(Row.cik == cik))).scalars().all()
                plan = build_reconciliation_plan(rows, facts)
                plans[cik] = {"source_resolution": dict(resolution), "plan": plan.counts}
                if plan.counts.get("conflict", 0):
                    raise RuntimeError(f"Source conflict for {cik}; no reconciliation applied")
                to_apply.append((cik, plan))
            for cik, plan in to_apply:
                updates, inserts = await apply_reconciliation_plan(session, plan)
                plans[cik]["applied_updates"] = updates
                plans[cik]["applied_inserts"] = inserts
            await session.commit()

        async with factory() as session:
            for result, case in zip(results, cases, strict=True):
                fact = await get_xbrl_fact(
                    case["cik"], case["concept_key"], case["fiscal_year"], session,
                    accession_no=case["accession"],
                    period_end=date.fromisoformat(case["numeric"]["period_end"]),
                )
                payload = _payload(case["ticker"], fact, old=False)
                result["after"] = {"refused": payload["refused"], **score_numeric_case(case, payload)}
    finally:
        await engine.dispose()

    def summary(arm: str) -> dict:
        keys = ("displayed_value_correct", "displayed_unit_correct", "source_context_correct", "strict_correct", "refused")
        return {"cases": len(results), **{key: sum(bool(row[arm][key]) for row in results) for key in keys}}

    return {
        "schema": 1,
        "scope": "Local PostgreSQL component rehearsal on a dated snapshot. Original lookup reconstructed; benchmark provides ticker, concept, year and filing. No planner, provider, HTTP or deployed system.",
        "limitations": ["The snapshot is not the current production database.",
                        "The source-derived labels are not an independent holdout; human source review is not established.",
                        "The fixture supplies only 15 filing records; unavailable prior-period anchors do not establish production coverage."],
        "dataset_hash": fingerprint(dataset), "snapshot": manifest["snapshot"],
        "reconciliation": plans, "before": summary("before"), "after": summary("after"),
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.bundle.is_file():
        raise SystemExit("Bundle file not found")
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    name = stage_database_name(secrets.token_hex(6))
    # Must be set before importing any application modules/settings.
    os.environ["DATABASE_URL"] = stage_database_url(name)
    os.environ["TEST_DATABASE_URL"] = stage_database_url(name)
    os.environ["SEC_USER_AGENT"] = "ci-tests@example.com"
    from evals.benchmarks.fiscal_replay import load_bundle

    manifest, dataset, rows, inputs = load_bundle(args.bundle)
    print(f"Creating new local rehearsal database: {name}", flush=True)
    asyncio.run(create_new_local_database(name))
    print("Applying migrations to the new database only", flush=True)
    migrate_new_database()
    result = asyncio.run(run_database_rehearsal(manifest, dataset, rows, inputs))
    result["rehearsal_database"] = name
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("scope", "before", "after", "reconciliation")}, indent=2))
    print(f"Report: {args.output}\nRehearsal database retained: {name}")


if __name__ == "__main__":
    main()
