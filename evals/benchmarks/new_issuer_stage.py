"""Seed a new local-only numeric holdout DB from SEC data, without model calls.

This stages only the issuer, filing and numerical facts. Filing rows are
marked embedded solely so the numeric graph path can be exercised; no prose,
embeddings, deployed services or production databases are involved.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

PREFIX = "sec_agent_fiscal_holdout_"
COMPANIES = {
    "TSLA": ("0001318605", "0001628280-25-003063"),
    "META": ("0001326801", "0001326801-25-000017"),
    "COST": ("0000909832", "0000909832-24-000049"),
    "WMT": ("0000104169", "0000104169-25-000021"),
}


def stage_url(name: str) -> str:
    if not re.fullmatch(PREFIX + r"[0-9a-f]{12}", name):
        raise ValueError("Only generated local holdout database names are allowed")
    return f"postgresql+asyncpg://sec_agent:dev_only@127.0.0.1:5433/{name}"


def validate_case_manifest(data: dict) -> None:
    cases = data.get("cases", [])
    if len(cases) != 22 or len({c.get("id") for c in cases}) != 22:
        raise ValueError("Expected the frozen 22-case review draft")
    actual = {(c.get("ticker"), c.get("cik"), c.get("accession")) for c in cases}
    expected = {(ticker, cik, accession) for ticker, (cik, accession) in COMPANIES.items()}
    if actual != expected:
        raise ValueError("The issuer/filing manifest differs from the preselected set")
    if sum(c.get("category") == "standard_candidate" for c in cases) != 20:
        raise ValueError("Expected 20 standard cases")
    if sum(c.get("category") == "scope_challenge" for c in cases) != 2:
        raise ValueError("Expected two separate scope challenges")


def configure(name: str, cache_dir: Path) -> None:
    # Never use the caller's DATABASE_URL or unrelated paid-provider keys.
    url = stage_url(name)
    os.environ["DATABASE_URL"] = url
    os.environ["TEST_DATABASE_URL"] = url
    os.environ["DATA_CACHE_DIR"] = str(cache_dir.resolve())
    os.environ["LANGGRAPH_CHECKPOINTER_ENABLED"] = "false"
    os.environ["ANON_LIFETIME_ENABLED"] = "false"
    os.environ["STRICT_API_KEY"] = "false"
    os.environ["API_KEY"] = "dev-local-key"
    for key in ("OPENAI_API_KEY", "GROQ_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        os.environ[key] = ""


def copy_frozen_sources(stage_path: Path, case_sha: str, destination: Path) -> dict:
    """Copy the earlier SEC source cache without changing the prior snapshot.

    Companyfacts content is checked against the baseline report. The original
    report did not hash submissions, so this preserves the local file but
    cannot independently prove it was unchanged since the baseline.
    """
    stage_bytes = stage_path.read_bytes()
    previous = json.loads(stage_bytes.decode("utf-8-sig"))
    stage_url(previous["database"])
    if previous.get("case_file_sha256") != case_sha:
        raise ValueError("The baseline report and selected case file differ")
    source = Path(previous["sec_cache_dir"])
    if source.resolve() == destination.resolve():
        raise ValueError("The baseline source cache must not be modified")
    companies = previous.get("companies", {})
    if set(companies) != set(COMPANIES):
        raise ValueError("Unexpected baseline issuer inventory")
    roots = {}
    for ticker, (cik, accession) in COMPANIES.items():
        company = companies[ticker]
        if company.get("cik") != cik or company.get("accession") != accession:
            raise ValueError(f"Baseline issuer/filing mismatch: {ticker}")
        facts_bytes = (source / "facts" / f"{cik}.json").read_bytes()
        facts = json.loads(facts_bytes.decode("utf-8-sig"))
        digest = hashlib.sha256(json.dumps(facts, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        if int(facts.get("cik", -1)) != int(cik) or digest != company.get("companyfacts_canonical_sha256"):
            raise ValueError(f"Baseline companyfacts changed: {ticker}")
        submissions_bytes = (source / "submissions" / f"{cik}.json").read_bytes()
        roots[ticker] = hashlib.sha256(submissions_bytes).hexdigest()
        for folder, data in (("facts", facts_bytes), ("submissions", submissions_bytes)):
            target = destination / folder / f"{cik}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return {"baseline_stage_sha256": hashlib.sha256(stage_bytes).hexdigest(),
            "baseline_database": previous["database"], "companyfacts_reused": True,
            "submissions_sha256": roots,
            "limitation": "Baseline report did not fingerprint submissions metadata."}


async def fetch_sec_sources() -> dict:
    from app.data.edgar_client import ensure_annual_anchors, get_company_facts, get_submissions
    from app.data.xbrl_periods import filing_periods, resolve_filing_facts

    result = {}
    for ticker, (cik, accession) in COMPANIES.items():
        print(f"Reading SEC submissions and companyfacts for {ticker}", flush=True)
        submissions = await get_submissions(cik, "10-K")
        submissions = await ensure_annual_anchors(cik, submissions, {accession})
        document = await get_company_facts(cik)
        targets = [f for f in submissions if f.accession_no == accession]
        if len(targets) != 1 or int(document.get("cik", -1)) != int(cik):
            raise ValueError(f"SEC issuer or selected filing unavailable for {ticker}")
        periods = filing_periods(cik, submissions)
        facts, counts = resolve_filing_facts(
            document, cik=cik, filings=periods, target_accessions={accession}
        )
        if counts.get("target_filings_missing_from_submissions"):
            raise ValueError(f"SEC filing metadata missing for {ticker}")
        digest = hashlib.sha256(json.dumps(document, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        result[ticker] = {"cik": cik, "target": targets[0], "submissions": submissions,
                          "document": document, "resolved": len(facts),
                          "counts": dict(counts), "companyfacts_canonical_sha256": digest}
    return result


async def create_new_database(name: str) -> None:
    import asyncpg

    stage_url(name)  # fixed host/user/port and validated identifier
    conn = await asyncpg.connect(host="127.0.0.1", port=5433, user="sec_agent", password="dev_only", database="postgres", timeout=10)
    try:
        if await conn.fetchval("SELECT 1 FROM pg_database WHERE datname=$1", name):
            raise RuntimeError("The holdout database already exists; refusing to change it")
        await conn.execute(f'CREATE DATABASE "{name}"')
    finally:
        await conn.close()


async def snapshot_fingerprint(session) -> str:
    """Hash the staged issuer, filing and fact content, excluding caches/logs."""
    from sqlalchemy import select

    from app.data.models import Company, Filing, XbrlFact

    companies = (await session.execute(select(Company))).scalars().all()
    filings = (await session.execute(select(Filing))).scalars().all()
    facts = (await session.execute(select(XbrlFact))).scalars().all()
    payload = {
        "companies": sorted((r.cik, r.ticker, r.name) for r in companies),
        "filings": sorted((r.accession_no, r.cik, r.form_type, r.fiscal_year,
                            r.period_of_report.isoformat(), r.filing_date.isoformat(), r.ingestion_status)
                           for r in filings),
        "facts": sorted((r.cik, r.concept, r.unit, str(r.value),
                          r.period_start.isoformat() if r.period_start else "", r.period_end.isoformat(),
                          r.fiscal_year, r.fiscal_period, r.accession_no, r.form,
                          r.source_tag or "", r.period_anchor_accession or "", r.provenance_verified)
                         for r in facts),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def migrate() -> None:
    from alembic import command
    from alembic.config import Config

    backend = Path(__file__).resolve().parents[2] / "backend"
    config = Config(str(backend / "alembic.ini"))
    config.set_main_option("script_location", str(backend / "alembic"))
    command.upgrade(config, "head")


async def seed(sources: dict) -> tuple[dict, str]:
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.data.ingestion import _insert_xbrl_facts
    from app.data.models import Company, Filing

    engine = create_async_engine(os.environ["DATABASE_URL"], pool_pre_ping=True)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    report = {}
    try:
        async with factory() as session:
            for ticker, item in sources.items():
                session.add(Company(cik=item["cik"], ticker=ticker, name=item["document"].get("entityName") or ticker))
            await session.flush()
            for ticker, item in sources.items():
                f = item["target"]
                session.add(Filing(
                    accession_no=f.accession_no, cik=item["cik"], form_type="10-K",
                    filing_date=f.filing_date, period_of_report=f.period_of_report,
                    fiscal_year=f.period_of_report.year, primary_doc_url=f.primary_doc_url,
                    # This numeric-only fixture has no prose chunks or embeddings.
                    ingestion_status="embedded",
                ))
            await session.flush()
            for ticker, item in sources.items():
                inserted = await _insert_xbrl_facts(session, cik=item["cik"],
                                                    facts_json=item["document"], submissions=item["submissions"])
                if inserted != item["resolved"]:
                    raise RuntimeError(f"Unexpected insert count for {ticker}; rolling back")
                report[ticker] = {"cik": item["cik"], "accession": item["target"].accession_no,
                                  "period_end": item["target"].period_of_report.isoformat(),
                                  "resolution": item["counts"], "inserted": inserted,
                                  "companyfacts_canonical_sha256": item["companyfacts_canonical_sha256"]}
            await session.commit()
            snapshot_hash = await snapshot_fingerprint(session)
    finally:
        await engine.dispose()
    return report, snapshot_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-stage-report", type=Path,
                        help="copy and validate the earlier run's cached SEC sources")
    parser.add_argument("--execute", action="store_true", help="fetch SEC data and create a new local database")
    args = parser.parse_args()
    if not args.execute:
        parser.error("--execute is required to fetch SEC data and create the local database")
    if args.output.exists():
        parser.error("Output already exists; choose a new output file")
    if not args.cases.is_file():
        parser.error("Case file not found")
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in ua or ua.lower() == "ci-tests@example.com":
        parser.error("Set SEC_USER_AGENT to a real application name and contact email for SEC access")
    data = json.loads(args.cases.read_text(encoding="utf-8-sig"))
    validate_case_manifest(data)
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    name = PREFIX + secrets.token_hex(6)
    cache_dir = args.output.resolve().parent / (name + "_sec_cache")
    case_sha = hashlib.sha256(args.cases.read_bytes()).hexdigest()
    source_reuse = None
    if args.source_stage_report:
        source_reuse = copy_frozen_sources(args.source_stage_report, case_sha, cache_dir)
    configure(name, cache_dir)
    print("Preparing SEC sources; no model calls will be made", flush=True)
    sources = asyncio.run(fetch_sec_sources())
    print(f"Creating new local database: {name}", flush=True)
    asyncio.run(create_new_database(name))
    migrate()
    results, snapshot_hash = asyncio.run(seed(sources))
    report = {"schema": 1, "database": name, "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "New local numeric-only fixture from SEC data. No prose chunks, embeddings, LLM calls, label scoring or production changes.",
              "case_file_sha256": case_sha, "snapshot_sha256": snapshot_hash,
              "source_reuse": source_reuse,
              "sec_cache_dir": str(cache_dir), "companies": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Report: {args.output}\nHoldout database retained: {name}")


if __name__ == "__main__":
    main()
