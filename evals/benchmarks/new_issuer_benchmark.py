"""Run reviewed new-issuer numeric cases through the local app and live Groq.

No model call is made unless every label is reviewed, the input and staging
hashes match, and the database is a local new-issuer rehearsal. Scores for
the two income-scope challenges are separate from the 20 standard cases.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from evals.benchmarks.new_issuer_review import load_review_workbook
from evals.benchmarks.new_issuer_stage import COMPANIES, stage_url, validate_case_manifest


def configure_runtime(name: str) -> None:
    # stage_url fixes host, port, user and database-name format.
    os.environ["DATABASE_URL"] = stage_url(name)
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
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"):
        os.environ[key] = ""
    os.environ["EXPOSE_TRACE_URLS"] = "false"


def summarize(rows: list[dict], cases: list[dict]) -> dict:
    by_id = {c["id"]: c for c in cases}
    summary = {}
    for category in ("standard_candidate", "scope_challenge"):
        planned = sum(c["category"] == category for c in cases)
        observed = [r for r in rows if by_id[r["case_id"]]["category"] == category]
        valid = [r for r in observed if r.get("score") is not None]
        summary[category] = {
            "planned": planned, "attempted": len(observed), "valid_responses": len(valid),
            "infrastructure_or_protocol_failures": len(observed) - len(valid),
            "unattempted": planned - len(observed),
            "strict_correct": sum(bool(r["score"]["strict_correct"]) for r in valid),
            "displayed_value_correct": sum(bool(r["score"]["displayed_value_correct"]) for r in valid),
            "refused": sum(bool(r["refused"]) for r in valid),
            "cache_hits": sum(r.get("cache_hit") is True for r in valid),
        }
    return summary


def save(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


async def preflight(stage: dict) -> dict:
    from sqlalchemy import func, select

    from app.data.db import async_session_factory
    from app.data.models import AnswerCache, Company, Filing
    from evals.benchmarks.new_issuer_stage import snapshot_fingerprint

    async with async_session_factory() as session:
        actual = await snapshot_fingerprint(session)
        if actual != stage.get("snapshot_sha256"):
            raise ValueError("The staged SEC facts changed since preparation")
        companies = (await session.execute(select(Company))).scalars().all()
        filings = (await session.execute(select(Filing))).scalars().all()
        if {c.ticker: c.cik for c in companies} != {t: v[0] for t, v in COMPANIES.items()}:
            raise ValueError("Unexpected company inventory")
        if {f.accession_no for f in filings} != {v[1] for v in COMPANIES.values()}:
            raise ValueError("Unexpected filing inventory")
        cache_count = (await session.execute(select(func.count()).select_from(AnswerCache))).scalar_one()
    return {"snapshot_sha256": actual, "cache_entries_before": cache_count}


async def run(args, reviewed: dict, stage: dict, draft_sha: str, workbook_sha: str) -> dict:
    from httpx import ASGITransport, AsyncClient

    from app.main import app
    from evals.benchmarks.core import fingerprint, score_numeric_case

    cases = reviewed["cases"]
    reviewed_hash = fingerprint(reviewed)
    case_ids = [case["id"] for case in cases]
    if args.resume:
        if not args.output.is_file():
            raise ValueError("No existing report to resume")
        report = json.loads(args.output.read_text(encoding="utf-8"))
        if (report.get("draft_sha256") != draft_sha or report.get("workbook_sha256") != workbook_sha
                or report.get("reviewed_hash") != reviewed_hash or report.get("case_ids") != case_ids
                or report.get("database") != stage["database"] or report.get("snapshot_sha256") != stage["snapshot_sha256"]):
            raise ValueError("Cannot resume: dataset, review, database or source snapshot changed")
        attempted = [r["case_id"] for r in report["rows"]]
        if len(set(attempted)) != len(attempted) or attempted != case_ids[:len(attempted)]:
            raise ValueError("Cannot resume: results are duplicated or out of order")
    else:
        if args.output.exists():
            raise ValueError("Output exists; use --resume or choose a new output file")
        report = {
            "schema": 1, "suite": "new-issuer-numeric", "database": stage["database"],
            "draft_sha256": draft_sha, "workbook_sha256": workbook_sha, "reviewed_hash": reviewed_hash,
            "snapshot_sha256": stage["snapshot_sha256"], "case_ids": case_ids,
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Actual local ASGI operator route and LangGraph, live Groq planner, source-frozen local Postgres. New issuers; no Clerk, browser, deployed backend, qualitative RAG or independent accounting audit.",
            "review_scope": "Each source label carries the reviewer's attestation. This small, nonrepresentative set was drafted after development and is not a blind randomized test.",
            "rows": [],
        }
    async with app.router.lifespan_context(app):
        report.setdefault("preflight", await preflight(stage))
        save(args.output, report)
        async with AsyncClient(transport=ASGITransport(app=app, raise_app_exceptions=False), base_url="http://local-holdout") as client:
            for i in range(len(report["rows"]), len(cases)):
                if i:
                    await asyncio.sleep(args.pause_seconds)
                case = cases[i]
                started = perf_counter()
                row = {"case_id": case["id"], "status": None, "score": None}
                try:
                    response = await asyncio.wait_for(client.post(
                        "/evaluation/ask", json={"question": case["question"]},
                        headers={"X-API-Key": os.environ["API_KEY"], "Accept": "application/json", "X-Evaluation-Metrics": "1"},
                    ), timeout=args.timeout)
                    row["status"] = response.status_code
                    payload = response.json()
                    if not isinstance(payload, dict) or response.status_code != 200 or "refused" not in payload:
                        row["error"] = "invalid_http_response"
                    elif payload.get("refusal_code") == "INTERNAL_ERROR":
                        row["error"] = "application_internal_error"
                    else:
                        metrics = payload.get("evaluation_metrics") or {}
                        row.update(refused=bool(payload["refused"]), refusal_code=payload.get("refusal_code"),
                                   answer=payload.get("answer"), score=score_numeric_case(case, payload),
                                   cache_hit=metrics.get("cache_hit"), usage_complete=metrics.get("usage_complete", False),
                                   calls=metrics.get("calls", []))
                except Exception as exc:
                    row["error"] = type(exc).__name__
                row["local_asgi_ms"] = (perf_counter() - started) * 1000
                report["rows"].append(row)
                report["summary"] = summarize(report["rows"], cases)
                report["last_updated_utc"] = datetime.now(timezone.utc).isoformat()
                save(args.output, report)
                status = row.get("error") or ("refused" if row.get("refused") else "strict=" + str(row["score"]["strict_correct"]))
                print(f"{i + 1}/{len(cases)} {case['id']}: {status}", flush=True)
                if row.get("error"):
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
    parser.add_argument("--draft", type=Path, required=True)
    parser.add_argument("--reviewed", type=Path, required=True)
    parser.add_argument("--stage-report", type=Path, required=True)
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
    draft_bytes = args.draft.read_bytes()
    draft = json.loads(draft_bytes.decode("utf-8-sig"))
    validate_case_manifest(draft)
    stage = json.loads(args.stage_report.read_text(encoding="utf-8-sig"))
    draft_sha = hashlib.sha256(draft_bytes).hexdigest()
    if stage.get("case_file_sha256") != draft_sha or not stage.get("snapshot_sha256"):
        parser.error("Stage report and frozen draft do not match")
    reviewed = load_review_workbook(args.draft, args.reviewed)
    workbook_sha = hashlib.sha256(args.reviewed.read_bytes()).hexdigest()
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    configure_runtime(stage["database"])
    report = asyncio.run(run(args, reviewed, stage, draft_sha, workbook_sha))
    print(json.dumps(report.get("summary", {}), indent=2))
    print(f"Report: {args.output}")
    if report.get("stopped"):
        print(report["stopped"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
