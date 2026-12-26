"""A regression comparison must retain its denominator and source identity."""

import copy

import pytest

from evals.benchmarks.compare_new_issuer import compare


def examples():
    cases = [{"id": f"case-{i}", "category": "standard_candidate" if i < 20 else "scope_challenge"}
             for i in range(22)]
    ids = [case["id"] for case in cases]
    old_rows = [{"case_id": case["id"], "score": {"strict_correct": i < 16},
                 "refused": 16 <= i < 20} for i, case in enumerate(cases)]
    new_rows = copy.deepcopy(old_rows)
    new_rows[16].update(refused=False, score={"strict_correct": True})
    new_rows[20].update(refused=True, score={"strict_correct": False})
    old = {"draft_sha256": "d", "workbook_sha256": "w", "database": "old",
           "snapshot_sha256": "s1", "case_ids": ids, "rows": old_rows}
    new = {**old, "database": "new", "snapshot_sha256": "s2", "rows": new_rows}
    old_stage = {"database": "old", "case_file_sha256": "d", "snapshot_sha256": "s1",
                 "companies": {"A": {"companyfacts_canonical_sha256": "f"}}}
    new_stage = {"database": "new", "case_file_sha256": "d", "snapshot_sha256": "s2",
                 "companies": {"A": {"companyfacts_canonical_sha256": "f"}},
                 "source_reuse": {"companyfacts_reused": True, "baseline_stage_sha256": "b"}}
    return {"cases": cases}, old, new, old_stage, new_stage


def run(data):
    return compare(*data, draft_sha="d", workbook_sha="w", baseline_stage_sha="b")


def test_comparison_separates_wrong_answers_refusals_and_denominators():
    result = run(examples())
    standard = result["summary"]["standard_candidate"]
    assert standard["baseline"]["strict_correct"] == 16
    assert standard["after"]["strict_correct"] == 17
    assert standard["strict_correct_change_percentage_points"] == 5
    scope = result["summary"]["scope_challenge"]
    assert scope["baseline"]["answered_but_not_strict"] == 2
    assert scope["after"]["answered_but_not_strict"] == 1
    assert scope["after"]["refused"] == 1


def test_infrastructure_errors_are_not_counted_as_refusals():
    data = examples()
    data[2]["rows"][0].update(score=None, error="TimeoutError", refused=None)
    result = run(data)["summary"]["standard_candidate"]["after"]
    assert result["infrastructure_or_protocol_failures"] == 1
    assert result["cases"] == 20


@pytest.mark.parametrize("mutation", ["draft", "workbook", "snapshot", "companyfacts", "incomplete"])
def test_unmatched_inputs_or_incomplete_runs_are_rejected(mutation):
    data = examples()
    if mutation == "draft":
        data[2]["draft_sha256"] = "other"
    elif mutation == "workbook":
        data[2]["workbook_sha256"] = "other"
    elif mutation == "snapshot":
        data[2]["snapshot_sha256"] = "other"
    elif mutation == "companyfacts":
        data[4]["companies"]["A"]["companyfacts_canonical_sha256"] = "changed"
    else:
        data[2]["rows"].pop()
    with pytest.raises(ValueError):
        run(data)
