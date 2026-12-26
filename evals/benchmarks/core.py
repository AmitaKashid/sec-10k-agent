"""Pure benchmark contracts. Missing reviews and observations never score as success."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from datetime import date, datetime
from decimal import Decimal, InvalidOperation


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":")
        ).encode()
    ).hexdigest()


def label_hash(case: dict) -> str:
    return fingerprint({k: v for k, v in case.items() if k != "review"})


def validate_case(case: dict, require_review: bool = True) -> None:
    if not case.get("id") or not case.get("question"):
        raise ValueError("Every case requires an ID and a question")
    if case.get("kind") not in {"numeric", "prose", "refusal"}:
        raise ValueError("Invalid case kind")
    if require_review:
        review = case.get("review") or {}
        if (
            review.get("status") != "approved"
            or not review.get("source_checked")
            or len(review.get("reviewer", "").strip()) < 2
        ):
            raise ValueError(f"{case['id']}: human source review is required")
        reviewed = datetime.fromisoformat(review.get("reviewed_at", ""))
        if reviewed.tzinfo is None:
            raise ValueError("Review timestamps require a timezone")
        if review.get("label_hash") != label_hash(case):
            raise ValueError(f"{case['id']}: label edited after review")
    if not case.get("source_url", "").startswith("https://www.sec.gov/"):
        raise ValueError("Original SEC source URL is required")
    if case["kind"] == "numeric":
        n = case.get("numeric") or {}
        if not Decimal(str(n.get("value"))).is_finite():
            raise ValueError("Numeric value must be finite")
        end = date.fromisoformat(n["period_end"])
        if n["period_kind"] == "duration":
            start = date.fromisoformat(n["period_start"])
            if not 300 <= (end - start).days <= 380:
                raise ValueError(
                    "A full fiscal-year duration is required, not a quarter or YTD"
                )
        elif n["period_kind"] != "instant" or n.get("period_start"):
            raise ValueError("Instant labels must not have a period start")
        if not n.get("unit") or not n.get("source_locator"):
            raise ValueError(
                "Units and original-source table/context locator are required"
            )
    elif case["kind"] == "prose":
        if not case.get("corpus_hash") or not case.get("relevant_chunk_ids"):
            raise ValueError(
                "Prose labels require a frozen corpus and relevant chunk IDs"
            )
        if any(
            type(chunk_id) is not int or chunk_id <= 0
            for chunk_id in case["relevant_chunk_ids"]
        ):
            raise ValueError("Relevant chunk IDs must be positive integers")
        if len(set(case["relevant_chunk_ids"])) != len(case["relevant_chunk_ids"]):
            raise ValueError("Duplicate relevant chunk ID")
        points = case.get("required_points") or []
        if not points or any(
            not p.get("id") or not p.get("text") or not p.get("source_quote")
            for p in points
        ):
            raise ValueError(
                "Define required answer points with source quotations before running the model"
            )
        if len({p["id"] for p in points}) != len(points):
            raise ValueError("Duplicate required point ID")
    elif not case.get("expected_refusal_codes") or not case.get("rationale"):
        raise ValueError(
            "Refusals require allowed codes and a source/corpus-based rationale"
        )


def validate_dataset(dataset: dict, minimum: int = 100) -> list[dict]:
    cases = dataset["cases"]
    if len(cases) < minimum:
        raise ValueError(f"At least {minimum} human-reviewed questions required")
    if len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Duplicate question IDs")
    if len({c["question"].strip().lower() for c in cases}) != len(cases):
        raise ValueError("Duplicate questions")
    for case in cases:
        validate_case(case)
    # Prevent a hundred numeric paraphrases from becoming a retrieval benchmark.
    for kind, floor in [("numeric", 40), ("prose", 30), ("refusal", 10)]:
        if sum(c["kind"] == kind for c in cases) < floor:
            raise ValueError(f"Need at least {floor} reviewed {kind} cases")
    return cases


def percentile(values: list[float], q: float):
    """Hyndman-Fan type 7, matching common linear interpolation implementations."""
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def timing(values):
    return {
        "n": len(values),
        "p50_ms": percentile(values, 0.5),
        "p95_ms": percentile(values, 0.95),
        "max_ms": max(values) if values else None,
    }


def rate(numerator: int, denominator: int):
    if denominator == 0:
        return {
            "numerator": numerator,
            "denominator": 0,
            "rate": None,
            "wilson_95": None,
        }
    p = numerator / denominator
    z = 1.959963984540054
    mid = (p + z * z / (2 * denominator)) / (1 + z * z / denominator)
    half = (
        z
        * math.sqrt(p * (1 - p) / denominator + z * z / (4 * denominator**2))
        / (1 + z * z / denominator)
    )
    return {
        "numerator": numerator,
        "denominator": denominator,
        "rate": p,
        "wilson_95": [max(0, mid - half), min(1, mid + half)],
    }


def retrieval_score(ranking: list[int], relevant: list[int], k: int = 4):
    if not relevant:
        raise ValueError("No relevant labels; recall is undefined")
    if len(ranking) != len(set(ranking)):
        raise ValueError("Duplicate IDs in a ranking")
    wanted = set(relevant)
    top = ranking[:k]
    hits = [i + 1 for i, x in enumerate(top) if x in wanted]
    dcg = sum(1 / math.log2(i + 2) for i, x in enumerate(top) if x in wanted)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(k, len(wanted))))
    return {
        "recall": len(set(top) & wanted) / len(wanted),
        "hit": bool(hits),
        "mrr": 1 / hits[0] if hits else 0.0,
        "ndcg": dcg / ideal,
    }


def inspect_retrieval_rows(cases: list[dict], result: dict, k: int = 4) -> dict:
    """Explain retrieval coverage, including the ceiling imposed by the context limit.

    Results use the observed questions as the denominator; missing questions
    and recorded errors remain visible. Labels represent relevant chunks, not
    necessarily independent facts or evidence points.
    """
    if k != 4:
        raise ValueError("The archived benchmark contains top-four rankings only")
    expected = {c["id"]: c for c in cases if c["kind"] == "prose"}
    if len(expected) != sum(c["kind"] == "prose" for c in cases):
        raise ValueError("Duplicate prose case IDs")
    seen: set[str] = set()
    rows_by_arm: dict[str, list[dict]] = {}
    expected_arms: set[str] | None = None
    limited = 0
    ceiling_sum = 0.0
    for row in result.get("rows", []):
        case_id = row["case_id"]
        if case_id not in expected or case_id in seen:
            raise ValueError(f"Unknown or duplicate result case: {case_id}")
        seen.add(case_id)
        case = expected[case_id]
        if row.get("corpus_hash") != case.get("corpus_hash"):
            raise ValueError(f"{case_id}: corpus hash does not match labels")
        if row.get("accession") != case.get("accession"):
            raise ValueError(f"{case_id}: filing does not match labels")
        relevant = case["relevant_chunk_ids"]
        if not relevant or len(set(relevant)) != len(relevant):
            raise ValueError(f"{case_id}: missing or duplicate relevance labels")
        if not set(relevant).issubset(set(row["corpus_ids"])):
            raise ValueError(f"{case_id}: labeled chunk absent from corpus")
        ceiling = min(k, len(relevant)) / len(relevant)
        limited += len(relevant) > k
        ceiling_sum += ceiling
        rankings = row.get("rankings") or {}
        if not {"dense", "hybrid_current"}.issubset(rankings):
            raise ValueError(f"{case_id}: dense and current hybrid rankings required")
        if expected_arms is None:
            expected_arms = set(rankings)
        elif set(rankings) != expected_arms:
            raise ValueError(f"{case_id}: ranking arms differ between questions")
        for arm, ranking in rankings.items():
            if len(ranking) > k or not set(ranking).issubset(set(row["corpus_ids"])):
                raise ValueError(f"{case_id}: invalid stored top-four ranking")
            score = retrieval_score(ranking, relevant, k=k)
            rows_by_arm.setdefault(arm, []).append(
                {"case_id": case_id, "recall": score["recall"], "hit": score["hit"],
                 "ceiling": ceiling}
            )

    observed = len(seen)
    arms = {}
    for arm, rows in rows_by_arm.items():
        n = len(rows)
        arms[arm] = {
            "observed": n,
            "mean_recall_at_4": sum(row["recall"] for row in rows) / n,
            "hit_at_4_count": sum(row["hit"] for row in rows),
            "all_labeled_chunks_count": sum(row["recall"] == 1 for row in rows),
            "best_possible_recall_reached_count": sum(
                abs(row["recall"] - row["ceiling"]) < 1e-12 for row in rows
            ),
        }
    errors = result.get("errors", [])
    missing = sorted(set(expected) - seen)
    return {
        "expected_prose_questions": len(expected),
        "observed_prose_questions": observed,
        "missing_case_ids": missing,
        "error_count": len(errors),
        "complete": not missing and not errors and result.get("complete") is not False,
        "more_than_four_labeled_chunks": limited,
        "mean_best_possible_recall_at_4": ceiling_sum / observed if observed else None,
        "arms": arms,
        "interpretation": (
            "The top-four ceiling assumes all labeled chunks are correct and relevant; "
            "chunk recall does not establish answer completeness or semantic support."
        ),
    }


def paired_cluster_ci(
    rows: list[dict],
    baseline="dense",
    candidate="hybrid_current",
    metric="recall",
    repeats: int = 2000,
    seed: int = 17,
):
    # Resample filing groups so nearby questions are not treated as independent documents.
    grouped = {}
    for row in rows:
        grouped.setdefault(row["accession"], []).append(
            row["scores"][candidate][metric] - row["scores"][baseline][metric]
        )
    if not grouped:
        return {"questions": 0, "filings": 0, "mean_delta": None, "cluster_95": None}
    groups = list(grouped.values())
    rng = random.Random(seed)
    samples = []
    for _ in range(repeats):
        draw = [x for g in rng.choices(groups, k=len(groups)) for x in g]
        samples.append(sum(draw) / len(draw))
    all_deltas = [x for g in groups for x in g]
    return {
        "questions": len(all_deltas),
        "filings": len(groups),
        "mean_delta": sum(all_deltas) / len(all_deltas),
        "cluster_95": [percentile(samples, 0.025), percentile(samples, 0.975)],
        "wins": sum(x > 0 for x in all_deltas),
        "ties": sum(x == 0 for x in all_deltas),
        "losses": sum(x < 0 for x in all_deltas),
    }


def quote_cost(metrics: dict | None, prices: dict) -> dict:
    """Uncached list-price estimate for observed provider usage, not an invoice."""
    if metrics is None:
        return {
            "complete": False,
            "known_usage_usd": None,
            "missing": ["server telemetry"],
        }
    known, missing = Decimal(0), []
    for call in metrics.get("calls", []):
        price = prices.get("models", {}).get(call["model"])
        if not call.get("usage_known") or price is None:
            missing.append(call["id"])
            continue
        known += (
            Decimal(str(call["input_tokens"]))
            * Decimal(str(price["input_per_million"]))
            + Decimal(str(call["output_tokens"]))
            * Decimal(str(price["output_per_million"]))
        ) / 1000000
    complete = metrics.get("usage_complete", False) and not missing
    return {
        "complete": complete,
        "known_usage_usd": float(known),
        "missing": missing,
        "scope": "uncached list-price estimate of observed calls; excludes hosting and unobserved retries",
    }


def score_numeric_case(case: dict, payload: dict) -> dict:
    from evals.metrics import Expected, score_numeric

    n = case["numeric"]
    answer = payload.get("answer") or ""
    per_share = bool(re.search(r"per\s+share|/shares?", answer, re.I))
    dollar = "$" in answer or bool(re.search(r"\bUSD\b", answer, re.I))
    displayed_unit = (
        dollar and per_share
        if n["unit"] == "USD/shares"
        else dollar and not per_share
        if n["unit"] == "USD"
        else bool(re.search(r"\bshares\b", answer, re.I)) and not dollar
    )

    def same_value(value):
        try:
            return Decimal(str(value)) == Decimal(n["value"])
        except (InvalidOperation, ValueError, TypeError):
            return False

    amount, note = score_numeric(
        Expected(
            id=case["id"],
            question=case["question"],
            pipeline="xbrl",
            value=Decimal(n["value"]),
            tolerance_pct=0,
        ),
        {"final_answer": payload.get("answer")},
    )
    refs = [
        c.get("source_ref") or {}
        for c in payload.get("claims", [])
        if c.get("kind") == "number"
    ]
    matching = [
        r
        for r in refs
        if r.get("concept_key", r.get("concept")) == case["concept_key"]
        and r.get("cik") == case["cik"]
        and r.get("fiscal_year") == case["fiscal_year"]
        and r.get("period_end") == n["period_end"]
        and r.get("unit") == n["unit"]
        and r.get("accession_no") in case["accepted_accessions"]
        and r.get("form") == "10-K"
        and r.get("fiscal_period") == "FY"
        and same_value(r.get("value"))
    ]
    start_verified = any(
        r.get("period_start") == n.get("period_start") for r in matching
    )
    return {
        "displayed_value_correct": amount,
        "displayed_unit_correct": bool(displayed_unit),
        "source_context_correct": bool(matching),
        "period_start_verified": start_verified
        if n["period_kind"] == "duration"
        else None,
        "strict_correct": amount
        and bool(displayed_unit)
        and bool(matching)
        and (n["period_kind"] == "instant" or start_verified),
        "note": note,
    }


def score_answers(dataset: dict, results: dict, reviews: dict | None = None):
    cases = validate_dataset(dataset)
    if results.get("dataset_hash") != fingerprint(dataset):
        raise ValueError("Results and reviewed dataset hashes do not match")
    rows = {r["case_id"]: r for r in results["rows"] if not r.get("warmup")}
    if len(rows) != len(results["rows"]):
        raise ValueError(
            "Quality scoring needs one non-warmup result per case, without duplicate attempts"
        )
    review_rows = {r["case_id"]: r for r in (reviews or {}).get("rows", [])}
    eligible = [c for c in cases if c["kind"] != "refusal"]
    refused, transport, numeric, prose_coverage, missing_reviews = 0, 0, [], [], []
    decisions, refusal_right, refusal_outcome = [], 0, 0
    answerable_refusal_codes = {}
    for c in cases:
        row = rows.get(c["id"])
        if (
            row is None
            or row.get("status") != 200
            or not isinstance(row.get("payload"), dict)
        ):
            transport += 1
            if c["kind"] == "prose":
                prose_coverage.append(0.0)
            continue
        payload = row["payload"]
        is_refused = bool(payload.get("refused"))
        if c["kind"] == "refusal":
            refusal_outcome += is_refused
            refusal_right += bool(
                is_refused
                and payload.get("refusal_code") in c["expected_refusal_codes"]
            )
        else:
            decisions.append(c["id"])
            refused += is_refused
            if is_refused:
                code = payload.get("refusal_code") or "UNSPECIFIED"
                answerable_refusal_codes[code] = (
                    answerable_refusal_codes.get(code, 0) + 1
                )
            if c["kind"] == "numeric":
                numeric.append({"case_id": c["id"], **score_numeric_case(c, payload)})
            elif is_refused:
                prose_coverage.append(0.0)
            else:
                review = review_rows.get(c["id"]) or {}
                if (
                    not review.get("reviewer")
                    or review.get("response_hash") != fingerprint(payload)
                    or review.get("label_hash") != label_hash(c)
                    or not review.get("reviewed_at")
                ):
                    missing_reviews.append(c["id"])
                    continue
                marks = review.get("points") or {}
                required = {p["id"] for p in c["required_points"]}
                if set(marks) != required or any(
                    x not in {0, 0.5, 1} for x in marks.values()
                ):
                    raise ValueError(
                        "Completeness review must score every pre-specified answer point"
                    )
                prose_coverage.append(sum(marks.values()) / len(required))
    refusal_cases = [c for c in cases if c["kind"] == "refusal"]
    numeric_cases = [c for c in cases if c["kind"] == "numeric"]
    prose_cases = [c for c in cases if c["kind"] == "prose"]
    return {
        "cases": len(cases),
        "transport_failures_or_missing": transport,
        "false_refusals_on_observed_answerable_responses": rate(
            refused, len(decisions)
        ),
        "answerable_response_coverage": rate(len(decisions), len(eligible)),
        "expected_refusal_success_all_cases": rate(refusal_right, len(refusal_cases)),
        "expected_refusal_outcome_all_cases": rate(refusal_outcome, len(refusal_cases)),
        "answerable_refusal_codes": answerable_refusal_codes,
        "displayed_numeric_success_all_cases": rate(
            sum(n["displayed_value_correct"] for n in numeric), len(numeric_cases)
        ),
        "strict_numeric_success_all_cases": rate(
            sum(n["strict_correct"] for n in numeric), len(numeric_cases)
        ),
        "numeric_details": numeric,
        "prose_cases": len(prose_cases),
        "completeness_scored": len(prose_coverage),
        "prose_completeness_macro": (sum(prose_coverage) / len(prose_coverage))
        if prose_coverage and len(prose_coverage) == len(prose_cases)
        else None,
        "prose_completeness_observed_subset": (
            sum(prose_coverage) / len(prose_coverage)
        )
        if prose_coverage
        else None,
        "completeness_complete": len(prose_coverage) == len(prose_cases),
        "missing_human_answer_reviews": missing_reviews,
    }
