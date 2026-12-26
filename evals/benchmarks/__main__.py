"""CLI: validate human labels, measure deployed requests, and compare retrieval."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import random
import time
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .core import (
    fingerprint,
    inspect_retrieval_rows,
    paired_cluster_ci,
    quote_cost,
    retrieval_score,
    score_answers,
    timing,
    validate_dataset,
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, data):
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(dest.suffix + ".tmp")
    temp.write_text(
        json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    temp.replace(dest)


def headers():
    h = {"Accept": "application/json", "X-Evaluation-Metrics": "1"}
    if os.getenv("SEC_BENCHMARK_BEARER"):
        h["Authorization"] = "Bearer " + os.environ["SEC_BENCHMARK_BEARER"]
    if os.getenv("API_KEY"):
        h["X-API-Key"] = os.environ["API_KEY"]
    return h


def check_url(url):
    parsed = urlparse(url)
    if parsed.scheme != "https" and parsed.hostname not in {"localhost", "127.0.0.1"}:
        raise ValueError("Use HTTPS for remote benchmarks")
    if parsed.username or parsed.password:
        raise ValueError("Do not embed credentials in URLs")


async def one_request(
    client, url, case, semaphore, scheduled, phase, warmup=False, origin=None
):
    queued = time.perf_counter()
    intended_start = queued if origin is None else origin + scheduled
    async with semaphore:
        started = time.perf_counter()
        row = {
            "case_id": case["id"],
            "kind": case["kind"],
            "phase": phase,
            "warmup": warmup,
            "scheduled_offset_s": scheduled,
            "client_queue_ms": (started - queued) * 1000,
            "scheduler_delay_ms": max(0, queued - intended_start) * 1000,
            "client_request_id": str(uuid.uuid4()),
            "status": None,
        }
        try:
            async with client.stream(
                "POST",
                url,
                json={"question": case["question"]},
                headers={"X-Request-ID": row["client_request_id"]},
            ) as response:
                row["headers_ms"] = (time.perf_counter() - started) * 1000
                row["status"] = response.status_code
                raw = await response.aread()
                row["response_request_id"] = response.headers.get("x-request-id")
                row["retry_after"] = response.headers.get("retry-after")
            try:
                decoded = json.loads(raw)
                if isinstance(decoded, dict):
                    row["payload"] = decoded
                    row["payload_hash"] = fingerprint(decoded)
                else:
                    row["error"] = "json_response_not_object"
            except (ValueError, UnicodeDecodeError):
                row["error"] = "non_json_response"
        except httpx.HTTPError as error:
            # Preserve type; exception strings may include URLs or credentials.
            row["error"] = type(error).__name__
        row["service_roundtrip_ms"] = (time.perf_counter() - started) * 1000
        row["elapsed_ms"] = (time.perf_counter() - intended_start) * 1000
        return row


def summarize_load(rows, prices, duration_s):
    measured = [r for r in rows if not r["warmup"]]
    completed = [
        r
        for r in measured
        if r["status"] == 200
        and isinstance(r.get("payload"), dict)
        and "refused" in r["payload"]
    ]
    costs = [
        quote_cost(r.get("payload", {}).get("evaluation_metrics"), prices)
        for r in measured
    ]
    known = sum(c["known_usage_usd"] or 0 for c in costs)
    all_priced = bool(costs) and all(c["complete"] for c in costs)
    return {
        "attempted": len(measured),
        "completed": len(completed),
        "status_counts": dict(Counter(str(r["status"]) for r in measured)),
        "transport_or_protocol_errors": len(measured) - len(completed),
        "latency_all_attempts": timing([r["elapsed_ms"] for r in measured]),
        "latency_completed": timing([r["elapsed_ms"] for r in completed]),
        "achieved_completed_queries_per_second": len(completed) / duration_s
        if duration_s
        else None,
        "cost_telemetry_complete_queries": sum(c["complete"] for c in costs),
        "observed_usage_list_price_usd": known
        if any(c["known_usage_usd"] is not None for c in costs)
        else None,
        "mean_variable_cost_usd_per_attempt": known / len(costs)
        if all_priced
        else None,
        "mean_variable_cost_usd_per_completed_query": known / len(completed)
        if all_priced and completed
        else None,
        "all_attempt_observed_usage_priceable": all_priced,
        "cost_scope": "dated uncached list-price estimate, not invoiced cost; hosting, ingestion and hidden SDK retries excluded",
        "warmup_attempts": sum(r["warmup"] for r in rows),
        "warmup_observed_usage_usd": sum(
            quote_cost(r.get("payload", {}).get("evaluation_metrics"), prices)[
                "known_usage_usd"
            ]
            or 0
            for r in rows
            if r["warmup"]
        ),
    }


async def load(args, *, quality=False):
    dataset, prices = read(args.dataset), read(args.prices)
    if quality:
        validate_dataset(dataset)
    cases = dataset["cases"]
    if not cases or any(
        not c.get("id") or not c.get("question") or not c.get("kind") for c in cases
    ):
        raise ValueError("A load workload requires case IDs, questions and kinds")
    if not args.execute:
        raise ValueError("Use --execute for real traffic")
    if args.smoke and args.requests > 6:
        raise ValueError("Anonymous smoke tests are limited to six requests")
    if not args.smoke and (
        not os.getenv("API_KEY")
        or (
            not args.url.rstrip("/").endswith("/evaluation/ask")
            and not os.getenv("SEC_BENCHMARK_BEARER")
        )
    ):
        raise ValueError(
            "Set API_KEY locally for /evaluation/ask; normal /ask also requires a valid SEC_BENCHMARK_BEARER"
        )
    if quality and args.smoke:
        raise ValueError(
            "Quality scoring requires reviewed labels and authenticated requests"
        )
    check_url(args.url)
    result = {
        "schema": 1,
        "suite": "answers" if quality else "load",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "target": args.url,
        "target_scope": "deployed backend HTTP roundtrip; operator route excludes Clerk verification; browser/Vercel proxy excluded",
        "dataset_hash": fingerprint(dataset),
        "prices_hash": fingerprint(prices),
        "python": platform.python_version(),
        "client_retries": 0,
        "cache_policy": "natural cache state; measured and stratified, never silently bypassed",
        "smoke_only": args.smoke,
        "rows": [],
        "phases": [],
    }
    async with httpx.AsyncClient(
        headers=headers(),
        timeout=httpx.Timeout(args.timeout),
        follow_redirects=False,
        trust_env=True,
    ) as client:
        if not args.smoke:
            base = (
                args.url.split("/evaluation/")[0]
                if "/evaluation/" in args.url
                else args.url.rsplit("/", 1)[0]
            )
            preflight = await client.get(base + "/evaluation/capabilities")
            if preflight.status_code != 200:
                result["stopped"] = "Evaluation deployment/auth preflight failed"
                result["preflight_status"] = preflight.status_code
                write(args.output, result)
                raise ValueError(
                    f"Evaluation preflight returned HTTP {preflight.status_code}; no load requests sent"
                )
            result["deployment"] = preflight.json()
        concurrency_levels = [1] if quality else args.concurrency
        selected = (
            cases if quality else random.Random(args.seed).sample(cases, len(cases))
        )
        for concurrency in concurrency_levels:
            phase_start = time.perf_counter()
            semaphore = asyncio.Semaphore(concurrency)
            phase_rows = []
            warmup_rows = []
            if not quality:
                for i in range(args.warmup):
                    row = await one_request(
                        client,
                        args.url,
                        selected[i % len(selected)],
                        semaphore,
                        0,
                        concurrency,
                        True,
                    )
                    result["rows"].append(row)
                    warmup_rows.append(row)
                    if row["status"] in {401, 403} or (
                        row["status"] == 429
                        and (row.get("payload") or {}).get("auth_required")
                    ):
                        result["stopped"] = (
                            "Warmup reached an authentication/access boundary"
                        )
                        write(args.output, result)
                        return result
            phase_start = time.perf_counter()
            planned = len(selected) if quality else args.requests
            pending = set()
            stop = False
            for i in range(planned):
                if i:
                    await asyncio.sleep(
                        max(0, phase_start + i / args.rps - time.perf_counter())
                    )
                finished = {t for t in pending if t.done()}
                for t in finished:
                    row = t.result()
                    phase_rows.append(row)
                    result["rows"].append(row)
                    payload = row.get("payload") or {}
                    if row["status"] in {401, 403} or (
                        row["status"] == 429 and payload.get("auth_required")
                    ):
                        stop = True
                pending -= finished
                write(args.output, result)
                if stop:
                    break
                pending.add(
                    asyncio.create_task(
                        one_request(
                            client,
                            args.url,
                            selected[i % len(selected)],
                            semaphore,
                            i / args.rps,
                            concurrency,
                            origin=phase_start,
                        )
                    )
                )
            for task in asyncio.as_completed(pending):
                row = await task
                phase_rows.append(row)
                result["rows"].append(row)
                write(args.output, result)
            elapsed = time.perf_counter() - phase_start
            result["phases"].append(
                {
                    "concurrency": concurrency,
                    "offered_rps": args.rps,
                    "planned": planned,
                    "kind_counts": dict(Counter(r["kind"] for r in phase_rows)),
                    "elapsed_s": elapsed,
                    **summarize_load(warmup_rows + phase_rows, prices, elapsed),
                }
            )
            if stop:
                result["stopped"] = (
                    "Authentication/access boundary encountered; limits were not bypassed"
                )
                break
            print(json.dumps(result["phases"][-1]), flush=True)
    # Overall and per kind/cache distributions remain available, including failed attempts.
    result["strata"] = {}
    for kind in sorted({r["kind"] for r in result["rows"]}):
        result["strata"][kind] = summarize_load(
            [r for r in result["rows"] if r["kind"] == kind], prices, 0
        )
    result["cache_strata"] = {}
    for hit in [True, False, None]:
        subset = [
            r
            for r in result["rows"]
            if r.get("payload", {}).get("evaluation_metrics", {}).get("cache_hit")
            is hit
        ]
        result["cache_strata"][str(hit)] = summarize_load(subset, prices, 0)
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write(args.output, result)
    return result


async def retrieval(args):
    dataset = read(args.dataset)
    cases = [c for c in validate_dataset(dataset) if c["kind"] == "prose"]
    if not os.getenv("API_KEY") or not args.execute:
        raise ValueError("Operator API_KEY and --execute are required")
    check_url(args.url)
    result = {
        "schema": 1,
        "suite": "retrieval",
        "dataset_hash": fingerprint(dataset),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "rows": [],
        "errors": [],
    }
    async with httpx.AsyncClient(
        headers=headers(), timeout=args.timeout, follow_redirects=False
    ) as client:
        for i, case in enumerate(random.Random(args.seed).sample(cases, len(cases))):
            if i:
                await asyncio.sleep(1 / args.rps)
            try:
                response = await client.post(
                    args.url.rstrip("/") + "/evaluation/retrieval",
                    json={
                        "question": case["question"],
                        "cik": case["cik"],
                        "accession": case["accession"],
                        "item": case["item"],
                        "expected_corpus_hash": case["corpus_hash"],
                        "seed": args.seed + i,
                        "decompose": not args.single_query,
                    },
                )
                response.raise_for_status()
                data = response.json()
                if not set(case["relevant_chunk_ids"]).issubset(data["corpus_ids"]):
                    raise ValueError(
                        "Relevant label IDs do not belong to the frozen filing section"
                    )
                data.update(
                    case_id=case["id"],
                    accession=case["accession"],
                    scores={
                        k: retrieval_score(v, case["relevant_chunk_ids"])
                        for k, v in data["rankings"].items()
                    },
                )
                result["rows"].append(data)
            except httpx.HTTPError as exc:
                result["errors"].append(
                    {
                        "case_id": case["id"],
                        "type": type(exc).__name__,
                        "status": getattr(
                            getattr(exc, "response", None), "status_code", None
                        ),
                    }
                )
            write(args.output, result)
    result["comparisons"] = {
        candidate: {
            metric: paired_cluster_ci(
                result["rows"], candidate=candidate, metric=metric
            )
            for metric in ["recall", "mrr", "ndcg"]
        }
        for candidate in ["hybrid_current", "hybrid_or_candidate"]
    }
    result["complete"] = len(result["rows"]) == len(cases)
    result["promotion_decision"] = (
        "No automatic promotion. Inspect paired CI, completeness and per-question regressions."
    )
    write(args.output, result)
    print(
        json.dumps(
            {"complete": result["complete"], "comparisons": result["comparisons"]},
            indent=2,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate")
    v.add_argument("--dataset", required=True)
    for name in ["load", "answers", "retrieval"]:
        p = sub.add_parser(name)
        p.add_argument("--dataset", required=True)
        p.add_argument("--url", required=True)
        p.add_argument("--output", required=True)
        p.add_argument("--execute", action="store_true")
        p.add_argument("--rps", type=float, default=0.05)
        p.add_argument("--timeout", type=float, default=90)
        p.add_argument("--seed", type=int, default=17)
        if name == "retrieval":
            p.add_argument(
                "--single-query",
                action="store_true",
                help="Omit decomposition in every arm",
            )
        if name != "retrieval":
            p.add_argument("--prices", default="evals/benchmarks/prices.json")
            p.add_argument("--requests", type=int, default=30)
            p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2])
            p.add_argument("--warmup", type=int, default=2)
            p.add_argument("--smoke", action="store_true")
    s = sub.add_parser("score")
    for name in ["dataset", "results", "output"]:
        s.add_argument("--" + name, required=True)
    s.add_argument("--reviews")
    inspect = sub.add_parser("inspect-retrieval")
    for name in ["dataset", "results", "output"]:
        inspect.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if args.command == "validate":
        cases = validate_dataset(read(args.dataset))
        print(f"Validated {len(cases)} human-reviewed questions")
    elif args.command == "score":
        result = score_answers(
            read(args.dataset),
            read(args.results),
            read(args.reviews) if args.reviews else None,
        )
        write(args.output, result)
        print(json.dumps(result, indent=2))
    elif args.command == "inspect-retrieval":
        dataset = read(args.dataset)
        cases = validate_dataset(dataset)
        stored = read(args.results)
        if stored.get("suite") != "retrieval" or stored.get("dataset_hash") != fingerprint(dataset):
            raise ValueError("Retrieval results and dataset fingerprint must match")
        result = inspect_retrieval_rows(cases, stored)
        result["dataset_hash"] = stored["dataset_hash"]
        result["retrieval_started_utc"] = stored.get("started_utc")
        write(args.output, result)
        print(json.dumps(result, indent=2))
    else:
        if args.rps <= 0 or args.timeout <= 0:
            parser.error("rps and timeout must be positive")
        if args.command == "retrieval":
            asyncio.run(retrieval(args))
        else:
            if (
                not 1 <= args.requests <= 100
                or args.warmup < 0
                or any(c < 1 or c > 4 for c in args.concurrency)
            ):
                parser.error("Use positive request counts and concurrency from 1 to 4")
            asyncio.run(load(args, quality=args.command == "answers"))


if __name__ == "__main__":
    main()
