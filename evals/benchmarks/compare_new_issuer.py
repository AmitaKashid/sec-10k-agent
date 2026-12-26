"""Compare complete pre/post local runs without conflating refusals and errors."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def compare(draft: dict, baseline: dict, after: dict, baseline_stage: dict, after_stage: dict,
            *, draft_sha: str, workbook_sha: str, baseline_stage_sha: str) -> dict:
    cases = draft.get("cases", [])
    ids = [case["id"] for case in cases]
    if len(ids) != 22 or len(set(ids)) != 22:
        raise ValueError("Expected the frozen 22 distinct cases")
    if Counter(case.get("category") for case in cases) != {"standard_candidate": 20, "scope_challenge": 2}:
        raise ValueError("Expected 20 standard and 2 scope-challenge cases")
    for label, run, stage in (("baseline", baseline, baseline_stage), ("after", after, after_stage)):
        if (run.get("draft_sha256") != draft_sha or run.get("workbook_sha256") != workbook_sha
                or stage.get("case_file_sha256") != draft_sha
                or run.get("database") != stage.get("database")
                or run.get("snapshot_sha256") != stage.get("snapshot_sha256")
                or run.get("case_ids") != ids):
            raise ValueError(f"{label}: dataset, review or staging fingerprint mismatch")
        if [row.get("case_id") for row in run.get("rows", [])] != ids:
            raise ValueError(f"{label}: run is incomplete, duplicated or out of order")
    reuse = after_stage.get("source_reuse") or {}
    if not reuse.get("companyfacts_reused") or reuse.get("baseline_stage_sha256") != baseline_stage_sha:
        raise ValueError("After-stage report does not reference the frozen baseline sources")
    old_companies, new_companies = baseline_stage.get("companies", {}), after_stage.get("companies", {})
    if not old_companies or set(old_companies) != set(new_companies):
        raise ValueError("Company inventory differs between stages")
    for ticker, old in old_companies.items():
        if old.get("companyfacts_canonical_sha256") != new_companies[ticker].get("companyfacts_canonical_sha256"):
            raise ValueError(f"Companyfacts changed for {ticker}")

    def summarize(run: dict, category: str) -> dict:
        selected = [(case, row) for case, row in zip(cases, run["rows"], strict=True)
                    if case.get("category") == category]
        counts = Counter()
        for _, row in selected:
            score = row.get("score")
            if not isinstance(score, dict):
                counts["infrastructure_or_protocol_failures"] += 1
            elif row.get("refused"):
                counts["refused"] += 1
            elif score.get("strict_correct"):
                counts["strict_correct"] += 1
            else:
                counts["answered_but_not_strict"] += 1
        return {"cases": len(selected), **{key: counts[key] for key in (
            "strict_correct", "refused", "answered_but_not_strict", "infrastructure_or_protocol_failures")}}

    summary = {}
    for category in ("standard_candidate", "scope_challenge"):
        old, new = summarize(baseline, category), summarize(after, category)
        if not old["cases"] or old["cases"] != new["cases"]:
            raise ValueError(f"Invalid category count: {category}")
        summary[category] = {"baseline": old, "after": new,
                             "strict_correct_change_percentage_points": round(
                                 100 * (new["strict_correct"] - old["strict_correct"]) / old["cases"], 2)}

    def result(row):
        return {"answer": row.get("answer"), "refused": row.get("refused"),
                "refusal_code": row.get("refusal_code"), "score": row.get("score"),
                "error": row.get("error")}

    return {
        "scope": "Paired local ASGI/LangGraph runs on the same 22 AI-reviewed cases and reused companyfacts. The cases guided fixes and are regression cases, not a blind holdout.",
        "limitations": ["No production deployment, browser, Clerk, qualitative RAG, load test, or human label review was evaluated.",
                        "The baseline report did not hash submissions metadata; new archive data may be fetched to recover missing prior filings.",
                        "Live planner calls are nondeterministic; this is one run per version."],
        "summary": summary,
        "cases": [{"id": case["id"], "category": case["category"],
                   "baseline": result(old), "after": result(new)}
                  for case, old, new in zip(cases, baseline["rows"], after["rows"], strict=True)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("draft", "reviewed", "baseline", "after", "baseline-stage", "after-stage", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a different path")
    result = compare(read(args.draft), read(args.baseline), read(args.after), read(args.baseline_stage),
                     read(args.after_stage), draft_sha=sha(args.draft), workbook_sha=sha(args.reviewed),
                     baseline_stage_sha=sha(args.baseline_stage))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], indent=2))
    print(f"Detailed comparison: {args.output}")


if __name__ == "__main__":
    main()
