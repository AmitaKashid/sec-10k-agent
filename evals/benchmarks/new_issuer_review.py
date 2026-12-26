"""Validate a completed new-issuer workbook without inventing approvals."""

from __future__ import annotations

import copy
import json
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from pathlib import Path


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (date, datetime)):
        return value.date().isoformat() if isinstance(value, datetime) else value.isoformat()
    return str(value).strip()


def _number(value) -> Decimal:
    try:
        result = Decimal(_text(value).replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError("Invalid numeric value") from exc
    if not result.is_finite():
        raise ValueError("Numeric value must be finite")
    return result


def compile_review(draft: dict, rows: list[tuple]) -> dict:
    original = {c["id"]: c for c in draft.get("cases", [])}
    if (len(original) != 22 or len(draft.get("cases", [])) != 22
            or draft.get("status") != "draft_unreviewed"
            or any(c.get("review", {}).get("status") != "unreviewed" for c in original.values())):
        raise ValueError("Expected the frozen 22-case unreviewed draft")
    seen = set()
    output = []
    for row in rows:
        row = tuple(row) + (None,) * max(0, 23 - len(row))
        case_id = _text(row[0])
        if not case_id:
            continue
        if case_id not in original or case_id in seen:
            raise ValueError("Unknown or duplicate case ID in review")
        seen.add(case_id)
        case = copy.deepcopy(original[case_id])
        n = case["numeric"]
        fixed = [
            (row[1], case["category"]), (row[2], case["question"]),
            (row[3], case["ticker"]), (row[4], case["fiscal_year"]),
            (row[5], case["concept_key"]), (row[7], n["unit"]),
            (row[8], n["period_kind"]), (row[9], n.get("period_start") or ""),
            (row[10], n["period_end"]), (row[11], case["accession"]),
        ]
        if any(_text(actual) != _text(expected) for actual, expected in fixed) or _number(row[6]) != _number(n["value"]):
            raise ValueError(f"{case_id}: original label changed; use correction columns")
        status = _text(row[15]).upper()
        reviewer = _text(row[21])
        reviewed_date = _text(row[22])
        if status not in {"VERIFIED", "NEEDS CORRECTION"} or len(reviewer) < 2:
            raise ValueError(f"{case_id}: source review and reviewer name are required")
        try:
            date.fromisoformat(reviewed_date)
        except ValueError as exc:
            raise ValueError(f"{case_id}: reviewed date must be YYYY-MM-DD") from exc
        corrections = [_text(value) for value in row[16:20]]
        if status == "VERIFIED" and any(corrections):
            raise ValueError(f"{case_id}: use NEEDS CORRECTION for correction fields")
        if status == "NEEDS CORRECTION" and (not any(corrections) or not _text(row[20])):
            raise ValueError(f"{case_id}: corrections require a field and explanation")
        if corrections[0]:
            n["value"] = str(_number(corrections[0]))
        if corrections[1]:
            if corrections[1] not in {"USD", "USD/shares", "shares"}:
                raise ValueError(f"{case_id}: unsupported corrected unit")
            n["unit"] = corrections[1]
        if corrections[2]:
            n["period_start"] = None if corrections[2].upper() == "NONE" else date.fromisoformat(corrections[2]).isoformat()
        if corrections[3]:
            n["period_end"] = date.fromisoformat(corrections[3]).isoformat()
        end = date.fromisoformat(n["period_end"])
        if n["period_kind"] == "duration":
            start = date.fromisoformat(n["period_start"])
            if not 300 <= (end - start).days <= 380:
                raise ValueError(f"{case_id}: expected full fiscal-year period")
        elif n["period_kind"] != "instant" or n.get("period_start"):
            raise ValueError(f"{case_id}: instant fact must not have a period start")
        case["review"] = {"status": "approved", "reviewer": reviewer, "reviewed_date": reviewed_date,
                          "source_checked": True, "correction_note": _text(row[20])}
        output.append(case)
    if seen != set(original):
        raise ValueError("All 22 preselected cases must be reviewed before scoring")
    by_id = {c["id"]: c for c in output}
    return {**draft, "status": "single_reviewer_source_checked", "cases": [by_id[c["id"]] for c in draft["cases"]]}


def load_review_workbook(draft_path: Path, workbook_path: Path) -> dict:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise RuntimeError("Run with the temporary openpyxl dependency") from exc
    draft = json.loads(draft_path.read_text(encoding="utf-8-sig"))
    workbook = load_workbook(workbook_path, read_only=True, data_only=False)
    try:
        sheet = workbook["Case review"]
        rows = []
        for cells in sheet.iter_rows(min_row=2, max_col=23):
            if any(cell.data_type == "f" for cell in cells):
                raise ValueError("Formula cells are not allowed in review fields")
            rows.append(tuple(cell.value for cell in cells))
        return compile_review(draft, rows)
    finally:
        workbook.close()
