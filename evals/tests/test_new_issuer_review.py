import copy
from datetime import datetime

import pytest

from evals.benchmarks.new_issuer_review import compile_review


def draft_and_rows():
    cases, rows = [], []
    for i in range(22):
        case = {"id": f"case-{i}", "category": "standard_candidate", "question": f"Question {i}?",
                "ticker": "ABCD", "fiscal_year": 2024, "concept_key": "revenue",
                "accession": "2024-filing", "review": {"status": "unreviewed"},
                "numeric": {"value": "123", "unit": "USD", "period_kind": "duration",
                            "period_start": "2024-01-01", "period_end": "2024-12-31"}}
        cases.append(case)
        rows.append((case["id"], case["category"], case["question"], case["ticker"], 2024,
                     "revenue", "123", "USD", "duration", "2024-01-01", "2024-12-31",
                     "2024-filing", "Open source", "Open prior", "notes", "VERIFIED",
                     "", "", "", "", "", "Reviewer", "2026-12-25"))
    return {"status": "draft_unreviewed", "cases": cases}, rows


def test_review_requires_every_case_and_explicit_attestation():
    draft, rows = draft_and_rows()
    with pytest.raises(ValueError, match="All 22"):
        compile_review(draft, rows[:-1])
    modified = list(rows[0])
    modified[15] = "UNREVIEWED"
    rows[0] = tuple(modified)
    with pytest.raises(ValueError, match="source review"):
        compile_review(draft, rows)


def test_review_rejects_silent_label_edits_and_duplicates():
    draft, rows = draft_and_rows()
    bad = list(rows[0])
    bad[6] = "999"
    rows[0] = tuple(bad)
    with pytest.raises(ValueError, match="original label changed"):
        compile_review(draft, rows)
    draft, rows = draft_and_rows()
    rows[1] = rows[0]
    with pytest.raises(ValueError, match="duplicate"):
        compile_review(draft, rows)


def test_explicit_correction_is_preserved_and_draft_unchanged():
    draft, rows = draft_and_rows()
    before = copy.deepcopy(draft)
    corrected = list(rows[0])
    corrected[15] = "NEEDS CORRECTION"
    corrected[16] = "124"
    corrected[20] = "Checked source table"
    corrected[22] = datetime(2026, 12, 25)
    rows[0] = tuple(corrected)
    reviewed = compile_review(draft, rows)
    assert reviewed["cases"][0]["numeric"]["value"] == "124"
    assert reviewed["cases"][0]["review"]["source_checked"] is True
    assert reviewed["cases"][0]["review"]["reviewed_date"] == "2026-12-25"
    assert draft == before
