"""Review SEC-backed XBRL reconciliation and optionally apply it atomically.

Run from the backend directory with a real SEC_USER_AGENT configured. This
incident-specific utility targets only the named production database. By
default it produces a preview and performs no database writes. The optional
interactive mode requires a second, explicit confirmation after preview.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import hashlib
import json
import os
import shlex
import sys
import tempfile
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.engine.url import make_url

DIRECT_HOST = "ep-proud-sun-b96m4s99.c-7.eu-central-1.aws.neon.tech"
POOLED_HOST = "ep-proud-sun-b96m4s99-pooler.c-7.eu-central-1.aws.neon.tech"
DATABASE = "neondb"
EXPECTED = {
    "AAPL": "0000320193",
    "AMZN": "0001018724",
    "GOOGL": "0001652044",
    "MSFT": "0000789019",
    "NVDA": "0001045810",
}
CONFIRMATION = "APPLY PRODUCTION"
WRITE_PHASE = False


class SafetyError(RuntimeError):
    """A check failed before or during a safely rolled-back reconciliation."""


def configure_connection(raw: str) -> None:
    """Pin the known production target while preserving TLS parameters."""
    raw = raw.strip()
    raw = shlex.split(raw)[1] if raw.startswith("psql ") else raw.strip(chr(34) + chr(39))
    url = make_url(raw)
    if url.drivername not in {"postgres", "postgresql", "postgresql+asyncpg", "postgresql+psycopg"}:
        raise SafetyError("Use a PostgreSQL connection string")
    a, b = url.query.get("sslmode"), url.query.get("ssl")
    mode = a or b
    if url.host not in (DIRECT_HOST, POOLED_HOST) or url.database != DATABASE:
        raise SafetyError("The connection is not the expected production database")
    if set(url.query) - {"sslmode", "ssl", "channel_binding"}:
        raise SafetyError("The connection contains unsupported options; use the standard Neon URI")
    if mode not in ("require", "verify-ca", "verify-full") or (a and b and a != b):
        raise SafetyError("The connection must specify a supported TLS mode")
    url = url.difference_update_query(["ssl"]).update_query_dict({"sslmode": mode})
    url = url.set(drivername="postgresql+psycopg", host=DIRECT_HOST)
    os.environ["DATABASE_URL"] = url.render_as_string(hide_password=False)


def _filing_snapshot(rows) -> list[dict]:
    """Keep the source-relevant database fields, independent of row order."""
    return sorted(
        [{"accession_no": r.accession_no, "cik": r.cik, "form_type": r.form_type,
          "filing_date": r.filing_date.isoformat(),
          "period_of_report": r.period_of_report.isoformat(), "fiscal_year": r.fiscal_year}
         for r in rows],
        key=lambda r: r["accession_no"],
    )


def _fingerprint(value) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


async def prepare(factory):
    """Build all plans before opening the write transaction."""
    from app.data.edgar_client import ensure_annual_anchors, get_company_facts, get_submissions
    from app.data.models import Company, Filing
    from app.data.models import XbrlFact as StoredFact
    from app.data.xbrl_periods import filing_periods, resolve_filing_facts
    from app.data.xbrl_reconciliation import build_reconciliation_plan

    async with factory() as session:
        found = (await session.execute(select(Company.ticker, Company.cik))).all()
        if dict(found) != EXPECTED:
            raise SafetyError("The production company inventory changed; no writes were attempted")

    plans, snapshots, report = {}, {}, {}
    for ticker, cik in sorted(EXPECTED.items()):
        async with factory() as session:
            filings = (await session.execute(select(Filing).where(Filing.cik == cik))).scalars().all()
            snapshots[ticker] = _filing_snapshot(filings)
            accessions = {f.accession_no for f in filings}
        if not accessions:
            raise SafetyError(f"{ticker} has no selected filings; no writes were attempted")
        facts_json = await get_company_facts(cik)
        submissions = await get_submissions(cik, "10-K")
        submissions = await ensure_annual_anchors(cik, submissions, accessions)
        periods = filing_periods(cik, submissions)
        facts, resolution = resolve_filing_facts(
            facts_json, cik=cik, filings=periods, target_accessions=accessions
        )
        async with factory() as session:
            stored = (await session.execute(select(StoredFact).where(StoredFact.cik == cik))).scalars().all()
            plan = build_reconciliation_plan(stored, facts)
            stored_count = len(stored)
        if plan.counts.get("conflict", 0) or resolution.get("target_filings_missing_from_submissions", 0):
            raise SafetyError(f"{ticker} has source conflicts or missing target filings; no writes were attempted")
        plans[ticker] = plan
        report[ticker] = {
            "cik": cik,
            "stored_rows": stored_count,
            "source_resolution": dict(resolution),
            "counts": plan.counts,
            "companyfacts_sha256": _fingerprint(facts_json),
            "sec_filing_periods_sha256": _fingerprint([asdict(p) for p in periods]),
            "updates": [{"before": asdict(row), "source": asdict(fact)} for row, fact in plan.updates],
            "inserts": [asdict(fact) for fact in plan.inserts],
            "filings": snapshots[ticker],
        }
    return plans, snapshots, report


async def apply_atomically(session, plans, snapshots):
    """Apply this in-memory preview in one transaction; any mismatch rolls back all."""
    from app.data.models import Company, Filing
    from app.data.xbrl_reconciliation import apply_reconciliation_plan

    results = {}
    async with session.begin():
        current = (await session.execute(select(Company.ticker, Company.cik).with_for_update())).all()
        if dict(current) != EXPECTED:
            raise SafetyError("The company inventory changed after preview; transaction rolled back")
        for ticker, cik in sorted(EXPECTED.items()):
            rows = (await session.execute(
                select(Filing).where(Filing.cik == cik).with_for_update()
            )).scalars().all()
            if _filing_snapshot(rows) != snapshots[ticker]:
                raise SafetyError(f"{ticker} filings changed after preview; transaction rolled back")
        for ticker, plan in sorted(plans.items()):
            try:
                updated, inserted = await apply_reconciliation_plan(session, plan)
            except RuntimeError as exc:
                reason = str(exc)
                allowed = {
                    "Stored fact changed during reconciliation; transaction must roll back",
                    "A missing fact was not inserted; transaction must roll back",
                }
                if reason in allowed:
                    raise SafetyError(f"{ticker}: {reason}") from exc
                raise
            results[ticker] = {"updated": updated, "inserted": inserted}
    return results


def save_preview(report: dict) -> tuple[str, str]:
    payload = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "scope": "Source-matched plan; the amount of an existing row is not changed.",
        "target": {"host": DIRECT_HOST, "database": DATABASE},
        "companies": report,
    }
    encoded = (json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    with tempfile.NamedTemporaryFile(prefix="sec-10k-reconciliation-", suffix=".json", delete=False) as out:
        out.write(encoded)
        return out.name, hashlib.sha256(encoded).hexdigest()


async def run(interactive_apply: bool) -> None:
    global WRITE_PHASE
    from app.data.db import async_session_factory

    plans, snapshots, report = await prepare(async_session_factory)
    path, digest = save_preview(report)
    summary = {k: {"counts": v["counts"], "source_resolution": v["source_resolution"]}
               for k, v in report.items()}
    print(json.dumps({"mode": "preview", "companies": summary, "plan_file": path,
                      "plan_sha256": digest}, indent=2), flush=True)
    if not interactive_apply:
        print("Preview only. No database changes were made.")
        return
    print("\nReview the plan file above. The next step changes the production database.")
    print("Existing amounts are not overwritten. The full batch commits or rolls back together.")
    if input(f"Type {CONFIRMATION} to apply this exact preview, or press Enter to cancel: ").strip() != CONFIRMATION:
        print("Cancelled. No database changes were made.")
        return
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise SafetyError("The preview file changed; no writes were attempted")
    WRITE_PHASE = True
    async with async_session_factory() as session:
        result = await apply_atomically(session, plans, snapshots)
    WRITE_PHASE = False
    print(json.dumps({"mode": "applied", "companies": result, "plan_sha256": digest}, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interactive-apply", action="store_true", help="ask for approval after preview")
    args = parser.parse_args()
    ua = os.environ.get("SEC_USER_AGENT", "")
    if "@" not in ua or "ci-tests@example.com" in ua:
        print("Configure a real SEC_USER_AGENT contact before running this utility.")
        return 2
    try:
        configure_connection(getpass.getpass("Paste Neon connection string (hidden): "))
        if sys.platform == "win32":
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
        asyncio.run(run(args.interactive_apply))
        return 0
    except SafetyError as exc:
        print(f"Stopped: {exc}")
        if WRITE_PHASE:
            print("Inspect the database before retrying.")
        return 1
    except (Exception, KeyboardInterrupt) as exc:
        # Never echo exception strings: a driver may include connection details.
        if WRITE_PHASE:
            print(f"Stopped ({type(exc).__name__}) during the write phase. The commit outcome may be unknown; inspect the database before retrying.")
        else:
            print(f"Stopped ({type(exc).__name__}). No database changes were made by this run.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
