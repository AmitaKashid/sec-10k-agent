"""Reconcile stored XBRL provenance against SEC sources; dry-run by default.

Run the schema migration first. Rehearse on an isolated database before any
live rollout. Conflicts are reported and never overwritten.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from sqlalchemy import select

from app.data.db import async_session_factory
from app.data.edgar_client import ensure_annual_anchors, get_company_facts, get_submissions
from app.data.models import Company, Filing
from app.data.models import XbrlFact as StoredFact
from app.data.xbrl_periods import filing_periods, resolve_filing_facts
from app.data.xbrl_reconciliation import apply_reconciliation_plan, build_reconciliation_plan


async def run(tickers: list[str] | None, *, apply: bool = False) -> dict:
    async with async_session_factory() as session:
        query = select(Company.cik, Company.ticker).order_by(Company.ticker)
        if tickers:
            query = query.where(Company.ticker.in_(tickers))
        companies = (await session.execute(query)).all()
    if not companies or (tickers and {ticker for _, ticker in companies} != set(tickers)):
        raise ValueError("Requested companies were not found in the selected database")

    report = {"mode": "apply" if apply else "dry-run", "companies": {}}
    for cik, ticker in companies:
        facts_json = await get_company_facts(cik)
        submissions = await get_submissions(cik, "10-K")
        async with async_session_factory() as session:
            accession_rows = await session.execute(select(Filing.accession_no).where(Filing.cik == cik))
            accessions = {row[0] for row in accession_rows}
        # Do not keep a DB session open while downloading SEC history.
        submissions = await ensure_annual_anchors(cik, submissions, accessions)
        periods = filing_periods(cik, submissions)
        facts, resolution = resolve_filing_facts(
            facts_json, cik=cik, filings=periods, target_accessions=accessions
        )
        async with async_session_factory() as session:
            stored = (
                await session.execute(select(StoredFact).where(StoredFact.cik == cik))
            ).scalars().all()
            unverified_before = sum(not row.provenance_verified for row in stored)
            plan = build_reconciliation_plan(stored, facts)
            applied_updates = applied_inserts = 0
            if apply:
                if plan.counts.get("conflict", 0):
                    raise RuntimeError(f"{ticker}: source conflicts require review before applying")
                try:
                    applied_updates, applied_inserts = await apply_reconciliation_plan(session, plan)
                    await session.commit()
                except Exception:
                    await session.rollback()
                    raise
            report["companies"][ticker] = {
                "source_resolution": dict(resolution), "plan": plan.counts,
                "stored_rows": len(stored),
                "stored_unverified_before": unverified_before,
                "applied_updates": applied_updates, "applied_inserts": applied_inserts,
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--all", action="store_true", help="select all stored companies")
    group.add_argument("--tickers", nargs="+", help="select stored company tickers")
    parser.add_argument("--apply", action="store_true", help="apply the source-matched plan")
    parser.add_argument("--output", help="write a JSON report to this file")
    args = parser.parse_args()
    tickers = sorted(set(t.upper() for t in args.tickers)) if args.tickers else None
    result = asyncio.run(run(tickers, apply=args.apply))
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
