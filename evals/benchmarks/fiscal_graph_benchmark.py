"""Evaluate numeric questions through the real local ASGI/LangGraph pipeline.

Only a previously created local fiscal-rehearsal DB is accepted. The fixed
fixture is checked before any provider call. Live Groq calls are made only
with --execute; provider failures are reported separately and never hidden.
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
from time import perf_counter


def configure_local_runtime(database: str) -> None:
    if not re.fullmatch(r"sec_agent_fiscal_rehearsal_[0-9a-f]{12}", database):
        raise ValueError("Only a generated local fiscal-rehearsal database is allowed")
    os.environ["DATABASE_URL"] = (
        f"postgresql+asyncpg://sec_agent:dev_only@127.0.0.1:5433/{database}"
    )
    os.environ["TEST_DATABASE_URL"] = os.environ["DATABASE_URL"]
    os.environ["SEC_USER_AGENT"] = "ci-tests@example.com"
    os.environ["API_KEY"] = secrets.token_urlsafe(32)
    os.environ["STRICT_API_KEY"] = "true"
    os.environ["PLAN_MODEL"] = "openai/gpt-oss-20b"
    os.environ["VALIDATE_MODEL"] = "openai/gpt-oss-120b"
    os.environ["REFUSAL_MODEL"] = "openai/gpt-oss-20b"
    os.environ["LANGGRAPH_CHECKPOINTER_ENABLED"] = "false"
    os.environ["ANON_LIFETIME_ENABLED"] = "false"
    os.environ["ASK_TOKEN_LIMITER_ENABLED"] = "true"
    os.environ["LANGFUSE_PUBLIC_KEY"] = ""
    os.environ["LANGFUSE_SECRET_KEY"] = ""
    os.environ["EXPOSE_TRACE_URLS"] = "false"
    # A classification mistake must not charge a different provider.
    os.environ["OPENAI_API_KEY"] = ""
    os.environ["ANTHROPIC_API_KEY"] = ""
    os.environ["GEMINI_API_KEY"] = ""


def summarize(rows: list[dict], expected: int) -> dict:
    evaluated = [row for row in rows if row.get("score") is not None]
    return {
        "planned_cases": expected,
        "attempted_cases": len(rows),
        "unattempted_cases": expected - len(rows),
        "valid_responses": len(evaluated),
        "infrastructure_or_protocol_failures": len(rows) - len(evaluated),
        "refused_valid_responses": sum(bool(row["refused"]) for row in evaluated),
        "strict_correct": sum(bool(row["score"]["strict_correct"]) for row in evaluated),
        "displayed_value_correct": sum(bool(row["score"]["displayed_value_correct"]) for row in evaluated),
        "usage_complete": sum(bool(row.get("usage_complete")) for row in evaluated),
        "cache_hits": sum(row.get("cache_hit") is True for row in evaluated),
        "denominator_note": "Unattempted cases and infrastructure failures are not counted as correct; provider failures are not classified as domain refusals.",
    }


def save(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _fact_key(row):
    return (row.cik, row.concept, row.accession_no, row.period_end)


def _fact_fields(row):
    names = ("unit", "value", "period_start", "fiscal_year", "fiscal_period", "form", "source_tag", "period_anchor_accession", "provenance_verified")
    return tuple(getattr(row, name) for name in names)


async def preflight(database: str, rows: list, inputs: dict) -> dict:
    from sqlalchemy import func, select

    from app.data.db import async_session_factory
    from app.data.models import AnswerCache, Company, Filing, XbrlFact
    from evals.benchmarks.fiscal_replay import normalize_stored, prepare_candidate

    if {r["cik"] for r in rows} != set(inputs["filings"]) or set(inputs["filings"]) != set(inputs["companyfacts"]):
        raise ValueError("Snapshot company sets disagree")
    candidate, plans = prepare_candidate([normalize_stored(r) for r in rows], inputs)
    if any(not entry["applied"] for entry in plans.values()):
        raise ValueError("The source fixture contains reconciliation conflicts")
    expected = {_fact_key(r): _fact_fields(r) for r in candidate}
    if len(expected) != len(candidate):
        raise ValueError("Duplicate fact keys in fixture")
    async with async_session_factory() as session:
        actual_rows = (await session.execute(select(XbrlFact))).scalars().all()
        actual = {_fact_key(r): _fact_fields(r) for r in actual_rows}
        if actual != expected or len(actual_rows) != len(candidate):
            raise ValueError("Rehearsal facts differ from the reconciled snapshot; refusing provider calls")
        filings = (await session.execute(select(Filing))).scalars().all()
        expected_filings = {
            f["accession_no"]: (cik, f["fiscal_year"], f["period_end"])
            for cik, records in inputs["filings"].items() for f in records
        }
        actual_filings = {
            f.accession_no: (f.cik, f.fiscal_year, f.period_of_report.isoformat())
            for f in filings if f.form_type == "10-K" and f.ingestion_status == "embedded"
        }
        if actual_filings != expected_filings or len(filings) != len(expected_filings):
            raise ValueError("Rehearsal filing inventory differs from the fixture")
        companies = (await session.execute(select(Company))).scalars().all()
        expected_companies = {cik: records[0]["ticker"] for cik, records in inputs["filings"].items()}
        if {c.cik: c.ticker for c in companies} != expected_companies:
            raise ValueError("Rehearsal company inventory differs from the fixture")
        cache_entries = (await session.execute(select(func.count()).select_from(AnswerCache))).scalar_one()
    return {"database": database, "facts": len(actual_rows), "filings": len(filings), "cache_entries_before": cache_entries}


async def run(args) -> dict:
    from httpx import ASGITransport, AsyncClient

    from app.main import app
    from evals.benchmarks.core import fingerprint, score_numeric_case
    from evals.benchmarks.fiscal_replay import load_bundle

    manifest, dataset, rows, inputs = load_bundle(args.bundle)
    cases = [c for c in dataset["cases"] if c.get("kind") == "numeric"]
    if len(cases) != 60 or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Expected the frozen 60 unique numeric questions")
    case_ids = [case["id"] for case in cases]
    bundle_hash = hashlib.sha256(args.bundle.read_bytes()).hexdigest()
    dataset_hash = fingerprint(dataset)
    if args.resume:
        if not args.output.is_file():
            raise ValueError("No existing report to resume")
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if (report.get("dataset_hash") != dataset_hash or report.get("bundle_hash") != bundle_hash
                or report.get("database") != args.database or report.get("case_ids") != case_ids
                or report.get("plan_model") != "openai/gpt-oss-20b"):
            raise ValueError("Cannot resume: fixture, database, cases, or model changed")
        attempted = [row["case_id"] for row in report["rows"]]
        if len(set(attempted)) != len(attempted) or attempted != case_ids[:len(attempted)]:
            raise ValueError("Cannot resume: results are duplicated or out of order")
    else:
        if args.output.exists():
            raise ValueError("Output already exists; use --resume or choose a new output file")
        report = {
            "schema": 1, "suite": "local-fiscal-graph-numeric", "database": args.database,
            "dataset_hash": dataset_hash, "bundle_hash": bundle_hash, "case_ids": case_ids,
            "plan_model": "openai/gpt-oss-20b", "started_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Actual ASGI operator route and local LangGraph with live Groq planning on a frozen local Postgres fixture. No Clerk, browser, network-to-backend, deployed environment or independent holdout.",
            "review_note": "Source-derived labels have conflicting human-review metadata; human review is not established.",
            "rows": [],
        }
    async with app.router.lifespan_context(app):
        check = await preflight(args.database, rows, inputs)
        report.setdefault("preflight", check)
        save(args.output, report)
        transport = ASGITransport(app=app, raise_app_exceptions=False)
        async with AsyncClient(transport=transport, base_url="http://local-rehearsal") as client:
            for i in range(len(report["rows"]), len(cases)):
                if i:
                    await asyncio.sleep(args.pause_seconds)
                case = cases[i]
                started = perf_counter()
                entry = {"case_id": case["id"], "status": None, "score": None}
                try:
                    response = await asyncio.wait_for(client.post(
                        "/evaluation/ask", json={"question": case["question"]},
                        headers={"X-API-Key": os.environ["API_KEY"], "Accept": "application/json", "X-Evaluation-Metrics": "1"},
                    ), timeout=args.timeout)
                    entry["status"] = response.status_code
                    payload = response.json()
                    if not isinstance(payload, dict) or response.status_code != 200 or "refused" not in payload:
                        entry["error"] = "invalid_http_response"
                    elif payload.get("refusal_code") == "INTERNAL_ERROR":
                        entry["error"] = "application_internal_error"
                        entry["refusal_code"] = payload.get("refusal_code")
                    else:
                        metrics = payload.get("evaluation_metrics") or {}
                        entry.update(
                            refused=bool(payload["refused"]), refusal_code=payload.get("refusal_code"),
                            answer=payload.get("answer"), score=score_numeric_case(case, payload),
                            cache_hit=metrics.get("cache_hit"), usage_complete=metrics.get("usage_complete", False),
                            calls=metrics.get("calls", []),
                        )
                except Exception as exc:
                    entry["error"] = type(exc).__name__
                entry["local_asgi_ms"] = (perf_counter() - started) * 1000
                report["rows"].append(entry)
                report["summary"] = summarize(report["rows"], len(cases))
                report["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
                save(args.output, report)
                print(f"{i + 1}/{len(cases)} {case['id']}: " + (entry.get("error") or ("refused" if entry.get("refused") else "strict=" + str(entry["score"]["strict_correct"]))), flush=True)
                if entry.get("error"):
                    report["stopped"] = "Infrastructure or protocol failure; partial report retained"
                    save(args.output, report)
                    break
    if len(report["rows"]) == len(cases):
        report.pop("stopped", None)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save(args.output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pause-seconds", type=float, default=10.0)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if not args.execute:
        parser.error("--execute is required for live Groq model calls")
    if args.pause_seconds < 3 or args.timeout <= 0:
        parser.error("Use a pause of at least 3 seconds and positive timeout")
    if not os.environ.get("GROQ_API_KEY", "").strip():
        parser.error("GROQ_API_KEY is missing from the environment")
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    configure_local_runtime(args.database)
    result = asyncio.run(run(args))
    print(json.dumps(result.get("summary", {}), indent=2))
    print(f"Report: {args.output}")
    if result.get("stopped"):
        print(result["stopped"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
