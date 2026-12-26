"""Replay a frozen numerical benchmark in memory; no DB or provider calls.

This compares a reconstruction of the former lookup with the proposed SEC
reconciliation and actual source-aware retrieval code. The benchmark supplies
the company, concept, year and filing to both arms, so it is not an end-to-end
test of the running service or its planner. Source labels still need review.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from sqlalchemy.sql import operators
from sqlalchemy.sql.elements import BindParameter, False_, True_

from app.agent.nodes.cite_check import _check_number
from app.agent.nodes.validate import format_numeric_fact
from app.agent.state import Claim, XbrlFact
from app.agent.tools import get_xbrl_fact
from app.data.xbrl_periods import FilingPeriod, resolve_filing_facts
from app.data.xbrl_reconciliation import build_reconciliation_plan
from evals.benchmarks.core import fingerprint, score_numeric_case


def load_bundle(path: Path) -> tuple[dict, dict, list, dict]:
    """Read only the named members; verify integrity and never extract files."""
    with ZipFile(path) as archive:
        names = archive.namelist()
        if len(set(names)) != len(names):
            raise ValueError("Bundle contains duplicate paths")
        manifest = json.loads(archive.read("manifest.json"))
        files = manifest["files"]
        if manifest.get("schema") != 1 or not isinstance(files, dict):
            raise ValueError("Unsupported bundle manifest")
        required = {"dataset.json", "db_rows.json", "filings.json"} | {
            f"companyfacts/{cik}.json" for cik in manifest["company_ciks"]
        }
        if set(files) != required:
            raise ValueError("Unexpected or missing bundle inputs")
        content = {}
        for name in sorted(required):
            info = archive.getinfo(name)
            if info.file_size > 10_000_000:
                raise ValueError("Bundle member too large")
            raw = archive.read(name)
            if hashlib.sha256(raw).hexdigest() != files[name]:
                raise ValueError(f"Bundle integrity check failed for {name}")
            content[name] = json.loads(raw)
    return (
        manifest,
        content["dataset.json"],
        content["db_rows.json"],
        {
            "filings": content["filings.json"],
            "companyfacts": {
                cik: content[f"companyfacts/{cik}.json"]
                for cik in manifest["company_ciks"]
            },
        },
    )


def normalize_stored(row: dict) -> SimpleNamespace:
    row = dict(row)
    row["id"] = int(row["id"])
    row["value"] = Decimal(str(row["value"]))
    row["period_start"] = date.fromisoformat(row["period_start"]) if row.get("period_start") else None
    row["period_end"] = date.fromisoformat(row["period_end"])
    row.update(source_tag=None, period_anchor_accession=None, provenance_verified=False)
    return SimpleNamespace(**row)


def legacy_lookup(rows: list[SimpleNamespace], case: dict) -> SimpleNamespace | None:
    """Mirror the former year/concept lookup; report tied latest rows as ambiguous."""
    matches = [
        row for row in rows
        if row.cik == case["cik"] and row.concept == case["concept_key"]
        and row.fiscal_year == case["fiscal_year"] and row.fiscal_period == "FY"
    ]
    if not matches:
        return None
    latest = max(row.period_end for row in matches)
    selected = [row for row in matches if row.period_end == latest]
    if len(selected) != 1:
        raise ValueError(f"Ambiguous legacy lookup for {case['id']}")
    return selected[0]


class _MemoryResult:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value


class _MemorySession:
    """Evaluate only the equality predicates used by the numeric SELECT.

    An unsupported predicate raises instead of silently returning a match.
    This calls the application's retrieval function, but is not a SQL/DB test.
    """

    def __init__(self, rows):
        self.rows = rows

    async def execute(self, statement):
        rows = list(self.rows)
        for predicate in statement._where_criteria:
            if predicate.operator not in (operators.eq, operators.is_):
                raise ValueError("Unsupported retrieval predicate in replay")
            if isinstance(predicate.right, BindParameter):
                expected = predicate.right.value
            elif isinstance(predicate.right, True_):
                expected = True
            elif isinstance(predicate.right, False_):
                expected = False
            else:
                raise ValueError("Unsupported retrieval value in replay")
            column = predicate.left.key
            rows = [row for row in rows if getattr(row, column) == expected]
        rows.sort(key=lambda row: row.period_end, reverse=True)
        if len(rows) > 1 and rows[0].period_end == rows[1].period_end:
            raise ValueError("Ambiguous source-aware retrieval")
        return _MemoryResult(rows[0] if rows else None)


def _payload(ticker: str, fact: XbrlFact | None, *, old: bool) -> dict:
    if fact is None:
        return {"answer": "", "claims": [], "refused": True}
    text = format_numeric_fact(ticker, fact)
    if not old:
        passed, reason, _ = _check_number(Claim(text=text, kind="number", source_ref=fact))
        if not passed:
            return {"answer": "", "claims": [], "refused": True, "error": reason}
    source = fact.model_dump(mode="json")
    if old:
        for field in ("period_start", "source_tag", "period_anchor_accession", "provenance_verified"):
            source.pop(field, None)
    return {"answer": text, "claims": [{"kind": "number", "source_ref": source}], "refused": False}


def _legacy_fact(row: SimpleNamespace | None) -> XbrlFact | None:
    if row is None:
        return None
    return XbrlFact(
        cik=row.cik, concept=row.concept, concept_key=row.concept, unit=row.unit,
        value=row.value, period_end=row.period_end, fiscal_year=row.fiscal_year,
        fiscal_period="FY", accession_no=row.accession_no, form=row.form,
    )


def prepare_candidate(rows: list[SimpleNamespace], inputs: dict) -> tuple[list[SimpleNamespace], dict]:
    candidate = [SimpleNamespace(**vars(row)) for row in rows]
    companies = {}
    for cik, records in inputs["filings"].items():
        filings = [
            FilingPeriod(
                accession_no=x["accession_no"], fiscal_year=x["fiscal_year"],
                period_end=date.fromisoformat(x["period_end"]),
                filing_date=date.fromisoformat(x["filing_date"]), cik=cik,
            ) for x in records
        ]
        facts, resolution = resolve_filing_facts(
            inputs["companyfacts"][cik], cik=cik, filings=filings,
            target_accessions={x.accession_no for x in filings},
        )
        plan = build_reconciliation_plan((x for x in candidate if x.cik == cik), facts)
        entry = {"source_resolution": dict(resolution), "plan": plan.counts, "applied": False}
        if plan.counts.get("conflict", 0):
            companies[cik] = entry
            continue
        by_id = {row.id: row for row in candidate}
        for previous, fact in plan.updates:
            row = by_id[previous.id]
            row.period_start = fact.period_start
            row.source_tag = fact.source_tag
            row.period_anchor_accession = fact.prior_accession_no
            row.provenance_verified = True
        for fact in plan.inserts:
            candidate.append(SimpleNamespace(
                id=-(len(candidate) + 1), cik=fact.cik, concept=fact.concept_key,
                unit=fact.unit, value=fact.value, period_start=fact.period_start,
                period_end=fact.period_end, fiscal_year=fact.fiscal_year,
                fiscal_period="FY", accession_no=fact.accession_no, form="10-K",
                source_tag=fact.source_tag, period_anchor_accession=fact.prior_accession_no,
                provenance_verified=True,
            ))
        entry["applied"] = True
        companies[cik] = entry
    return candidate, companies


async def run_replay(manifest: dict, dataset: dict, source_rows: list, inputs: dict) -> dict:
    cases = [case for case in dataset["cases"] if case.get("kind") == "numeric"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("Numeric cases must be nonempty and unique")
    rows = [normalize_stored(row) for row in source_rows]
    if {r.cik for r in rows} != set(inputs["filings"]) or set(inputs["filings"]) != set(inputs["companyfacts"]):
        raise ValueError("Snapshot company sets disagree")
    candidate, plans = prepare_candidate(rows, inputs)
    session = _MemorySession(candidate)
    results = []
    for case in cases:
        old_fact = _legacy_fact(legacy_lookup(rows, case))
        new_fact = await get_xbrl_fact(
            case["cik"], case["concept_key"], case["fiscal_year"], session,
            accession_no=case["accession"], period_end=date.fromisoformat(case["numeric"]["period_end"]),
        )
        old_payload = _payload(case["ticker"], old_fact, old=True)
        new_payload = _payload(case["ticker"], new_fact, old=False)
        results.append({
            "case_id": case["id"],
            "before": {"refused": old_payload["refused"], **score_numeric_case(case, old_payload)},
            "after": {"refused": new_payload["refused"], **score_numeric_case(case, new_payload)},
        })

    def summarize(arm: str) -> dict:
        keys = ("displayed_value_correct", "displayed_unit_correct", "source_context_correct", "strict_correct", "refused")
        return {"cases": len(results), **{key: sum(bool(row[arm][key]) for row in results) for key in keys}}

    return {
        "schema": 1,
        "scope": "In-memory component replay, not an end-to-end deployed benchmark; benchmark supplies company, concept, fiscal year and filing. Former lookup is reconstructed. No DB or provider calls.",
        "limitations": [
            "The data is a dated snapshot, not the current production database.",
            "The numeric labels and SEC-derived source facts are not an independent holdout; human source review is not established.",
            "The database, real SQL, natural-language planner, cache, HTTP, latency and production rollout are not exercised.",
        ],
        "dataset_hash": fingerprint(dataset), "snapshot": manifest["snapshot"],
        "source_snapshot_sha256": manifest["original_sec_sha256"],
        "reconciliation": plans, "before": summarize("before"), "after": summarize("after"),
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest, dataset, rows, inputs = load_bundle(args.bundle)
    result = asyncio.run(run_replay(manifest, dataset, rows, inputs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: result[key] for key in ("scope", "before", "after", "reconciliation")}, indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
