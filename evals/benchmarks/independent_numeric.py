"""Stage and evaluate a fresh-issuer numeric set in an isolated local database.

Labels are SEC-source-checked AI drafts unless an actual person approves every
case. No provider calls occur without the ``run --execute`` subcommand. The
database is always a newly generated local rehearsal database.
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import os
import re
import secrets
import sys
from collections import Counter
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path, PurePosixPath
from time import perf_counter

COMPANIES = {
    "KO": ("0000021344", "0000021344-25-000011"),
    "PEP": ("0000077476", "0000077476-25-000007"),
    "JNJ": ("0000200406", "0000200406-25-000038"),
    "INTC": ("0000050863", "0000050863-25-000009"),
}
STANDARD = {"revenue", "net_income", "eps_diluted", "cash", "total_assets"}
SCOPE = "consolidated_net_income_including_noncontrolling"
REVIEW_FIELDS = ("case_id", "case_sha256", "question", "expected_value", "unit",
                 "period_start", "period_end", "source_url", "source_locator",
                 "filing_viewer_url", "human_decision", "reviewer", "reviewed_date", "comment")


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def case_hash(case: dict) -> str:
    return sha_bytes(json.dumps(case, sort_keys=True, separators=(",", ":"),
                                ensure_ascii=False).encode("utf-8"))


def read_dataset(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    dataset = json.loads(raw.decode("utf-8-sig"))
    validate_dataset(dataset)
    return dataset, sha_bytes(raw)


def validate_dataset(data: dict) -> None:
    cases = data.get("cases", [])
    if data.get("schema") != 1 or data.get("label_status") != "ai_source_checked_not_human_reviewed":
        raise ValueError("Expected the source-checked AI draft; human review is recorded separately")
    if len(cases) != 23 or len({c.get("id") for c in cases}) != 23:
        raise ValueError("Expected 23 distinct cases")
    if Counter(c.get("category") for c in cases) != {"standard_candidate": 20, "scope_challenge": 3}:
        raise ValueError("Expected 20 standard cases and 3 separate scope challenges")
    seen = set()
    for case in cases:
        ticker = case.get("ticker")
        if ticker not in COMPANIES or (case.get("cik"), case.get("accession")) != COMPANIES[ticker]:
            raise ValueError("Issuer or 10-K accession is outside the frozen manifest")
        if case.get("fiscal_year") != 2024 or case.get("accepted_accessions") != [case["accession"]]:
            raise ValueError(f"{case.get('id')}: unexpected fiscal year or accession")
        if (not case.get("question")
                or not case.get("source_url", "").startswith("https://www.sec.gov/Archives/edgar/data/")
                or not case.get("filing_viewer_url", "").startswith("https://www.sec.gov/ixviewer/ix.html?doc=")):
            raise ValueError(f"{case.get('id')}: question and SEC source are required")
        n = case.get("numeric", {})
        key = case.get("concept_key")
        expected_category = "scope_challenge" if key == SCOPE else "standard_candidate"
        if case.get("category") != expected_category or key not in STANDARD | {SCOPE}:
            raise ValueError(f"{case.get('id')}: concept or category mismatch")
        if (ticker, key) in seen:
            raise ValueError("A company/concept combination is duplicated")
        seen.add((ticker, key))
        try:
            value = Decimal(str(n["value"]))
            end = date.fromisoformat(n["period_end"])
        except (InvalidOperation, ValueError, KeyError) as exc:
            raise ValueError(f"{case.get('id')}: invalid numeric value or date") from exc
        if not value.is_finite() or end.year != 2024:
            raise ValueError(f"{case.get('id')}: invalid amount or period end")
        instant = key in {"cash", "total_assets"}
        if n.get("unit") != ("USD/shares" if key == "eps_diluted" else "USD"):
            raise ValueError(f"{case.get('id')}: incorrect unit")
        if instant:
            if n.get("period_kind") != "instant" or n.get("period_start") is not None:
                raise ValueError(f"{case.get('id')}: invalid instant period")
        else:
            try:
                start = date.fromisoformat(n["period_start"])
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"{case.get('id')}: invalid period start") from exc
            if n.get("period_kind") != "duration" or not 300 <= (end - start).days <= 380:
                raise ValueError(f"{case.get('id')}: expected full fiscal-year period")
    if any((ticker, key) not in seen for ticker in COMPANIES for key in STANDARD):
        raise ValueError("Every issuer requires the five standard concepts")
    if {t for t, key in seen if key == SCOPE} != {"KO", "PEP", "INTC"}:
        raise ValueError("Unexpected income-scope challenge inventory")


def create_review_template(dataset: dict, output: Path) -> None:
    if output.exists():
        raise ValueError("Review output already exists; choose a different file")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        for case in dataset["cases"]:
            n = case["numeric"]
            writer.writerow({"case_id": case["id"], "case_sha256": case_hash(case),
                             "question": case["question"], "expected_value": n["value"],
                             "unit": n["unit"], "period_start": n.get("period_start") or "",
                             "period_end": n["period_end"], "source_url": case["source_url"],
                             "source_locator": n["source_locator"],
                             "filing_viewer_url": case["filing_viewer_url"]})


def load_human_review(dataset: dict, path: Path) -> dict:
    raw = path.read_bytes()
    rows = list(csv.DictReader(raw.decode("utf-8-sig").splitlines()))
    expected = {c["id"]: c for c in dataset["cases"]}
    if len(rows) != len(expected) or len({r.get("case_id") for r in rows}) != len(expected):
        raise ValueError("Human review must include every case exactly once")
    reviewers = set()
    for row in rows:
        case = expected.get(row.get("case_id"))
        if case is None or row.get("case_sha256") != case_hash(case):
            raise ValueError("Review case fingerprint differs from the frozen dataset")
        n = case["numeric"]
        displayed = {"question": case["question"], "expected_value": n["value"],
                     "unit": n["unit"], "period_start": n.get("period_start") or "",
                     "period_end": n["period_end"], "source_url": case["source_url"],
                     "source_locator": n["source_locator"], "filing_viewer_url": case["filing_viewer_url"]}
        if any((row.get(field) or "") != value for field, value in displayed.items()):
            raise ValueError(f"{case['id']}: displayed review fields changed; revise the dataset and regenerate the review")
        reviewer = (row.get("reviewer") or "").strip()
        if (row.get("human_decision") or "").strip().upper() != "APPROVED" or len(reviewer) < 2:
            raise ValueError(f"{case['id']}: human APPROVED decision and reviewer are required")
        try:
            date.fromisoformat((row.get("reviewed_date") or "").strip())
        except ValueError as exc:
            raise ValueError(f"{case['id']}: reviewed_date must be YYYY-MM-DD") from exc
        reviewers.add(reviewer)
    return {"scope": "Self-attested human source review; reviewer identity was not independently authenticated.",
            "approved_cases": len(rows), "reviewers": sorted(reviewers), "sha256": sha_bytes(raw)}


def atomic_save(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def source_file_hashes(cache_dir: Path) -> dict[str, str]:
    """Fingerprint all source JSON used during staging, including SEC archives."""
    found = {}
    for folder in ("facts", "submissions"):
        root = cache_dir / folder
        for path in sorted(root.glob("*.json")):
            if not path.is_file() or path.is_symlink():
                raise ValueError("SEC source cache contains an unsupported file")
            found[path.relative_to(cache_dir).as_posix()] = sha_bytes(path.read_bytes())
    required = {f"{folder}/{cik}.json" for cik, _ in COMPANIES.values()
                for folder in ("facts", "submissions")}
    if not required.issubset(found):
        raise ValueError("SEC source cache is missing issuer facts or submissions")
    for name in found:
        parts = PurePosixPath(name).parts
        archive = re.fullmatch(r"CIK(\d{10})-submissions-\d+\.json", parts[1]) if len(parts) == 2 else None
        if name not in required and not (parts[0] == "submissions" and archive
                                         and archive.group(1) in {v[0] for v in COMPANIES.values()}):
            raise ValueError("Unexpected SEC source file in cache")
    return found


def copy_source_snapshot(report_path: Path, dataset_sha: str, destination: Path) -> tuple[dict, dict]:
    """Copy and verify a previously fingerprinted set without modifying it."""
    from evals.benchmarks.new_issuer_stage import stage_url

    raw = report_path.read_bytes()
    previous = json.loads(raw.decode("utf-8-sig"))
    stage_url(previous["database"])
    if previous.get("case_file_sha256") != dataset_sha or set(previous.get("companies", {})) != set(COMPANIES):
        raise ValueError("Previous stage does not match the dataset or issuer manifest")
    source = Path(previous["sec_cache_dir"])
    expected = previous.get("source_files")
    if not isinstance(expected, dict) or source.resolve() == destination.resolve():
        raise ValueError("A separate previously fingerprinted source snapshot is required")
    actual = source_file_hashes(source)
    if actual != expected:
        raise ValueError("SEC source snapshot changed after staging")
    for relative in expected:
        parts = PurePosixPath(relative).parts
        if len(parts) != 2 or any(part in {".", ".."} for part in parts):
            raise ValueError("Invalid source-cache path")
        target = destination.joinpath(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(source.joinpath(*parts).read_bytes())
    return ({"source_stage_sha256": sha_bytes(raw), "source_manifest_reused": True}, expected)


def summarize(rows: list[dict], cases: list[dict]) -> dict:
    by_id = {c["id"]: c for c in cases}
    result = {}
    for category in ("standard_candidate", "scope_challenge"):
        planned = sum(c["category"] == category for c in cases)
        selected = [r for r in rows if by_id[r["case_id"]]["category"] == category]
        valid = [r for r in selected if isinstance(r.get("score"), dict)]
        result[category] = {
            "planned": planned, "attempted": len(selected), "unattempted": planned - len(selected),
            "strict_correct": sum(not r["refused"] and bool(r["score"]["strict_correct"]) for r in valid),
            "refused": sum(bool(r["refused"]) for r in valid),
            "answered_but_not_strict": sum(not r["refused"] and not r["score"]["strict_correct"] for r in valid),
            "infrastructure_or_protocol_failures": len(selected) - len(valid),
        }
    return result


def select_manifest() -> None:
    from evals.benchmarks import new_issuer_stage as stage

    # This process-scoped setting affects only the existing local fixture helper.
    stage.COMPANIES = COMPANIES.copy()


def create_stage(args, dataset_sha: str) -> None:
    from evals.benchmarks import new_issuer_stage as stage

    if not args.execute:
        raise ValueError("stage requires --execute to download SEC data and create a local database")
    if args.output.exists():
        raise ValueError("Output already exists; choose a new output file")
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in ua or ua.lower() == "ci-tests@example.com":
        raise ValueError("SEC_USER_AGENT must include a real application name and contact email")
    select_manifest()
    name = stage.PREFIX + secrets.token_hex(6)
    cache_dir = args.output.resolve().parent / (name + "_sec_cache")
    source_reuse = None
    previous_files = None
    if args.source_stage_report:
        source_reuse, previous_files = copy_source_snapshot(args.source_stage_report, dataset_sha, cache_dir)
    stage.configure(name, cache_dir)
    print("Preparing SEC sources; no model calls will be made", flush=True)
    sources = asyncio.run(stage.fetch_sec_sources())
    source_files = source_file_hashes(cache_dir)
    if previous_files is not None and source_files != previous_files:
        raise ValueError("SEC sources changed while reusing the previous stage")
    print(f"Creating new local database: {name}", flush=True)
    asyncio.run(stage.create_new_database(name))
    stage.migrate()
    companies, snapshot = asyncio.run(stage.seed(sources))
    report = {"schema": 1, "database": name, "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Isolated local numeric fixture; no model calls, prose, embeddings, or production changes.",
              "case_file_sha256": dataset_sha, "snapshot_sha256": snapshot,
              "source_reuse": source_reuse, "source_files": source_files,
              "sec_cache_dir": str(cache_dir), "companies": companies}
    atomic_save(args.output, report)
    print(json.dumps({"database": name, "companies": companies}, indent=2))
    print(f"Stage report: {args.output}")


def read_stage_report(path: Path, dataset_sha: str) -> dict:
    """Check that this dataset, not an earlier experiment, owns the fixture."""
    from evals.benchmarks.new_issuer_stage import stage_url

    stage = json.loads(path.read_text(encoding="utf-8-sig"))
    stage_url(stage["database"])
    if stage.get("case_file_sha256") != dataset_sha or not stage.get("snapshot_sha256"):
        raise ValueError("Stage report and frozen dataset do not match")
    companies = stage.get("companies", {})
    if set(companies) != set(COMPANIES):
        raise ValueError("Unexpected issuer inventory in stage report")
    for ticker, (cik, accession) in COMPANIES.items():
        if (companies[ticker].get("cik"), companies[ticker].get("accession")) != (cik, accession):
            raise ValueError(f"Unexpected issuer or filing in stage report: {ticker}")
    return stage


async def preflight(stage: dict) -> dict:
    """Verify the actual local fixture against this experiment's own manifest."""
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
        if {c.ticker: c.cik for c in companies} != {ticker: entry[0] for ticker, entry in COMPANIES.items()}:
            raise ValueError("Unexpected company inventory")
        if {f.accession_no for f in filings} != {entry[1] for entry in COMPANIES.values()}:
            raise ValueError("Unexpected filing inventory")
        cache_count = (await session.execute(select(func.count()).select_from(AnswerCache))).scalar_one()
    return {"snapshot_sha256": actual, "cache_entries_before": cache_count}


async def run_cases(args, dataset: dict, dataset_sha: str, stage: dict, review: dict | None) -> dict:
    from httpx import ASGITransport, AsyncClient

    from app.main import app
    from evals.benchmarks.core import score_numeric_case

    cases = dataset["cases"]
    ids = [c["id"] for c in cases]
    review_hash = review["sha256"] if review else None
    if args.resume:
        report = json.loads(args.output.read_text(encoding="utf-8-sig"))
        if (report.get("dataset_sha256") != dataset_sha or report.get("review_sha256") != review_hash
                or report.get("database") != stage["database"]
                or report.get("snapshot_sha256") != stage["snapshot_sha256"]
                or report.get("case_ids") != ids):
            raise ValueError("Cannot resume: dataset, review or staged snapshot changed")
        attempted = [r["case_id"] for r in report["rows"]]
        if len(set(attempted)) != len(attempted) or attempted != ids[:len(attempted)]:
            raise ValueError("Cannot resume: duplicate or out-of-order results")
    else:
        if args.output.exists():
            raise ValueError("Output exists; use --resume or choose a new path")
        report = {
            "schema": 1, "suite": "independent-issuer-numeric", "case_ids": ids,
            "dataset_sha256": dataset_sha, "review_sha256": review_hash,
            "label_scope": review if review else {"scope": "AI-source-checked draft; human review not recorded"},
            "database": stage["database"], "snapshot_sha256": stage["snapshot_sha256"],
            "started_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "Single local ASGI/LangGraph run with live Groq planning and a source-frozen local Postgres fixture. Not production, browser, Clerk, a load test or qualitative RAG.",
            "limitations": [limit for limit in dataset["limitations"]
                            if not review or "no human review has been recorded" not in limit.lower()],
            "rows": [],
        }
    async with app.router.lifespan_context(app):
        check = await preflight(stage)
        if not args.resume and check["cache_entries_before"] != 0:
            raise ValueError("The staged database contains answer-cache entries; create a fresh stage")
        report.setdefault("preflight", check)
        atomic_save(args.output, report)
        async with AsyncClient(transport=ASGITransport(app=app, raise_app_exceptions=False),
                               base_url="http://local-independent") as client:
            for index in range(len(report["rows"]), len(cases)):
                if index:
                    await asyncio.sleep(args.pause_seconds)
                case = cases[index]
                started = perf_counter()
                row = {"case_id": case["id"], "status": None, "score": None}
                try:
                    response = await asyncio.wait_for(client.post(
                        "/evaluation/ask", json={"question": case["question"]},
                        headers={"X-API-Key": os.environ["API_KEY"], "Accept": "application/json",
                                 "X-Evaluation-Metrics": "1"}), timeout=args.timeout)
                    row["status"] = response.status_code
                    payload = response.json()
                    if (not isinstance(payload, dict) or response.status_code != 200
                            or not isinstance(payload.get("refused"), bool)):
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
                if row.get("error"):
                    report["stopped"] = "Infrastructure or protocol failure; partial report retained"
                atomic_save(args.output, report)
                status = row.get("error") or ("refused" if row.get("refused") else "strict=" + str(row["score"]["strict_correct"]))
                print(f"{index + 1}/{len(cases)} {case['id']}: {status}", flush=True)
                if row.get("error"):
                    break
    if len(report["rows"]) == len(cases) and not report["rows"][-1].get("error"):
        report.pop("stopped", None)
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        atomic_save(args.output, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd in ("validate", "review-template", "stage", "preflight", "run"):
        child = commands.add_parser(cmd)
        child.add_argument("--dataset", type=Path, required=True)
        if cmd in {"review-template", "stage", "run"}:
            child.add_argument("--output", type=Path, required=True)
        if cmd == "stage":
            child.add_argument("--source-stage-report", type=Path)
            child.add_argument("--execute", action="store_true")
        if cmd in {"preflight", "run"}:
            child.add_argument("--stage-report", type=Path, required=True)
        if cmd == "run":
            child.add_argument("--review", type=Path)
            child.add_argument("--pause-seconds", type=float, default=10.0)
            child.add_argument("--timeout", type=float, default=120.0)
            child.add_argument("--resume", action="store_true")
            child.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    dataset, dataset_sha = read_dataset(args.dataset)
    if args.command == "validate":
        print(f"Validated {len(dataset['cases'])} AI-source-checked draft cases; no human review asserted")
        print(f"Dataset SHA-256: {dataset_sha}")
        return
    if args.command == "review-template":
        create_review_template(dataset, args.output)
        print(f"Blank human review template: {args.output}")
        return
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    if args.command == "stage":
        create_stage(args, dataset_sha)
        return
    if args.command == "preflight":
        from evals.benchmarks.new_issuer_benchmark import configure_runtime

        staged = read_stage_report(args.stage_report, dataset_sha)
        configure_runtime(staged["database"])
        check = asyncio.run(preflight(staged))
        if check["cache_entries_before"] != 0:
            raise ValueError("The staged database contains answer-cache entries; create a fresh stage")
        print(json.dumps({"status": "ready", "database": staged["database"], **check}, indent=2))
        print("No model calls were made.")
        return
    if not args.execute:
        parser.error("run requires --execute for live model calls")
    if args.pause_seconds < 3 or args.timeout <= 0:
        parser.error("Use a pause of at least 3 seconds and positive timeout")
    if not os.environ.get("GROQ_API_KEY", "").strip():
        parser.error("GROQ_API_KEY is missing from the environment")
    from evals.benchmarks.new_issuer_benchmark import configure_runtime

    staged = read_stage_report(args.stage_report, dataset_sha)
    review = load_human_review(dataset, args.review) if args.review else None
    print("Label status: " + ("self-attested human review" if review else "AI-source-checked; human review not recorded"), flush=True)
    configure_runtime(staged["database"])
    report = asyncio.run(run_cases(args, dataset, dataset_sha, staged, review))
    print(json.dumps(report.get("summary", {}), indent=2))
    print(f"Result report: {args.output}")
    if report.get("stopped"):
        print(report["stopped"])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
