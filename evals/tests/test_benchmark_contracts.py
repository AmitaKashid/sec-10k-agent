from copy import deepcopy
from datetime import datetime, timezone

import pytest

from evals.benchmarks.core import (
    fingerprint,
    inspect_retrieval_rows,
    label_hash,
    paired_cluster_ci,
    percentile,
    quote_cost,
    rate,
    retrieval_score,
    score_numeric_case,
    validate_case,
    validate_dataset,
)


def reviewed_numeric():
    case = {
        "id": "example",
        "question": "Revenue in FY2024?",
        "kind": "numeric",
        "source_url": "https://www.sec.gov/Archives/example",
        "cik": "0000320193",
        "concept_key": "revenue",
        "fiscal_year": 2024,
        "accepted_accessions": ["filing"],
        "numeric": {
            "value": "100",
            "unit": "USD",
            "period_kind": "duration",
            "period_start": "2023-10-01",
            "period_end": "2024-09-28",
            "source_locator": "FY2024 column",
        },
    }
    case["review"] = {
        "status": "approved",
        "reviewer": "Test reviewer",
        "source_checked": True,
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
        "label_hash": label_hash(case),
    }
    return case


def test_draft_labels_cannot_be_used_as_human_ground_truth():
    c = reviewed_numeric()
    c["review"]["status"] = "unreviewed"
    with pytest.raises(ValueError, match="human source review"):
        validate_case(c)


def test_editing_a_reviewed_period_invalidates_attestation():
    c = reviewed_numeric()
    c["numeric"]["period_end"] = "2023-09-30"
    with pytest.raises(ValueError, match="edited after review"):
        validate_case(c)


def test_full_year_not_quarter_or_ytd():
    c = reviewed_numeric()
    validate_case(c)
    c["numeric"]["period_start"] = "2024-07-01"
    c["review"]["label_hash"] = label_hash(c)
    with pytest.raises(ValueError, match="fiscal-year duration"):
        validate_case(c)


def test_instant_period_has_no_start():
    c = reviewed_numeric()
    c["numeric"]["period_kind"] = "instant"
    c["review"]["label_hash"] = label_hash(c)
    with pytest.raises(ValueError, match="Instant"):
        validate_case(c)


def test_hundred_duplicate_questions_do_not_make_a_benchmark():
    c = reviewed_numeric()
    with pytest.raises(ValueError, match="Duplicate"):
        validate_dataset({"cases": [deepcopy(c) for _ in range(100)]})


def test_percentile_interpolation_and_empty_denominator():
    assert percentile([1, 2, 3, 4], 0.5) == 2.5
    assert percentile([1, 2, 3, 4], 0.95) == pytest.approx(3.85)
    assert percentile([], 0.95) is None
    assert rate(0, 0)["rate"] is None
    assert rate(0, 10)["wilson_95"][1] > 0


def test_retrieval_duplicate_labels_do_not_inflate_recall():
    assert retrieval_score([3, 2, 1, 4], [3, 3, 5])["recall"] == 0.5
    with pytest.raises(ValueError, match="Duplicate"):
        retrieval_score([3, 3], [3])
    with pytest.raises(ValueError, match="undefined"):
        retrieval_score([3], [])


def test_retrieval_inspection_reports_context_ceiling_and_missing_cases():
    cases = [
        {"id": "a", "kind": "prose", "corpus_hash": "hash-a", "accession": "filing-a",
         "relevant_chunk_ids": [1, 2, 3, 4, 5]},
        {"id": "b", "kind": "prose", "corpus_hash": "hash-b", "accession": "filing-b",
         "relevant_chunk_ids": [10]},
    ]
    result = {"rows": [{
        "case_id": "a", "corpus_hash": "hash-a", "accession": "filing-a",
        "corpus_ids": [1, 2, 3, 4, 5, 6],
        "rankings": {"dense": [1, 2, 3, 6], "hybrid_current": [1, 2, 3, 4]},
    }], "errors": [{"case_id": "b", "type": "Timeout"}]}

    report = inspect_retrieval_rows(cases, result)

    assert report["expected_prose_questions"] == 2
    assert report["observed_prose_questions"] == 1
    assert report["missing_case_ids"] == ["b"] and not report["complete"]
    assert report["more_than_four_labeled_chunks"] == 1
    assert report["mean_best_possible_recall_at_4"] == pytest.approx(0.8)
    assert report["arms"]["dense"]["mean_recall_at_4"] == pytest.approx(0.6)
    assert report["arms"]["hybrid_current"]["mean_recall_at_4"] == pytest.approx(0.8)
    assert report["arms"]["hybrid_current"]["best_possible_recall_reached_count"] == 1
    assert report["arms"]["hybrid_current"]["all_labeled_chunks_count"] == 0


def test_retrieval_inspection_refuses_mismatched_corpus():
    cases = [{"id": "a", "kind": "prose", "corpus_hash": "expected", "accession": "filing",
              "relevant_chunk_ids": [1]}]
    result = {"rows": [{"case_id": "a", "corpus_hash": "changed", "accession": "filing"}]}

    with pytest.raises(ValueError, match="corpus hash"):
        inspect_retrieval_rows(cases, result)


def test_retrieval_inspection_refuses_unequal_arm_coverage():
    cases = [
        {"id": case_id, "kind": "prose", "corpus_hash": "hash", "accession": "filing",
         "relevant_chunk_ids": [1]}
        for case_id in ["a", "b"]
    ]
    base = {"corpus_hash": "hash", "accession": "filing", "corpus_ids": [1]}
    result = {"rows": [
        {**base, "case_id": "a", "rankings": {"dense": [1], "hybrid_current": [1], "extra": [1]}},
        {**base, "case_id": "b", "rankings": {"dense": [1], "hybrid_current": [1]}},
    ]}

    with pytest.raises(ValueError, match="ranking arms differ"):
        inspect_retrieval_rows(cases, result)


def test_retrieval_ties_are_reported_as_ties_with_zero_delta():
    rows = [
        {
            "accession": str(i // 2),
            "scores": {"dense": {"recall": 0.5}, "hybrid_current": {"recall": 0.5}},
        }
        for i in range(8)
    ]
    summary = paired_cluster_ci(rows)
    assert summary["questions"] == 8 and summary["filings"] == 4
    assert summary["cluster_95"] == [0, 0]
    assert summary["ties"] == 8 and summary["wins"] == 0


@pytest.mark.parametrize(
    "metrics",
    [
        None,
        {
            "calls": [{"id": "x", "model": "missing", "usage_known": False}],
            "usage_complete": False,
        },
    ],
)
def test_missing_usage_or_prices_never_becomes_a_complete_zero_cost(metrics):
    assert not quote_cost(metrics, {"models": {}})["complete"]


def test_pricing_counts_provider_usage_without_double_counting_original_question():
    m = {
        "calls": [
            {
                "id": "x",
                "model": "m",
                "usage_known": True,
                "input_tokens": 100,
                "output_tokens": 200,
            }
        ],
        "usage_complete": True,
    }
    q = quote_cost(
        m, {"models": {"m": {"input_per_million": 1, "output_per_million": 2}}}
    )
    assert q["complete"] and q["known_usage_usd"] == 0.0005


def test_equal_amount_in_wrong_fiscal_period_fails_source_context():
    c = reviewed_numeric()
    source = {
        "cik": c["cik"],
        "concept_key": "revenue",
        "fiscal_year": 2024,
        "period_start": "2023-10-01",
        "period_end": "2023-09-30",
        "unit": "USD",
        "accession_no": "filing",
        "form": "10-K",
        "fiscal_period": "FY",
        "value": "100",
    }
    payload = {
        "answer": "Revenue was $100.",
        "claims": [{"kind": "number", "source_ref": source}],
    }
    scored = score_numeric_case(c, payload)
    assert scored["displayed_value_correct"] and not scored["strict_correct"]
    source["period_end"] = c["numeric"]["period_end"]
    assert score_numeric_case(c, payload)["strict_correct"]
    source["period_start"] = None
    assert not score_numeric_case(c, payload)["strict_correct"]


def test_a_correct_displayed_amount_cannot_hide_a_different_cited_fact_value():
    c = reviewed_numeric()
    r = {
        "cik": c["cik"],
        "concept_key": "revenue",
        "fiscal_year": 2024,
        "period_start": "2023-10-01",
        "period_end": "2024-09-28",
        "unit": "USD",
        "accession_no": "filing",
        "form": "10-K",
        "fiscal_period": "FY",
        "value": "999",
    }
    assert not score_numeric_case(
        c, {"answer": "$100", "claims": [{"kind": "number", "source_ref": r}]}
    )["strict_correct"]


def test_case_hash_is_canonical_and_does_not_depend_on_review_metadata():
    c = reviewed_numeric()
    original = label_hash(c)
    c["review"]["reviewer"] = "Another test reviewer"
    assert label_hash(c) == original
    assert fingerprint({"b": 2, "a": 1}) == fingerprint({"a": 1, "b": 2})


def test_completeness_requires_every_human_review_and_separates_transport_errors(
    monkeypatch,
):
    from evals.benchmarks import core

    points = [{"id": "p1", "text": "First fact", "source_quote": "First fact"}]
    cases = [
        {"id": "a", "kind": "prose", "required_points": points},
        {"id": "b", "kind": "prose", "required_points": points},
        {"id": "c", "kind": "numeric"},
        {"id": "r", "kind": "refusal", "expected_refusal_codes": ["OFF_TOPIC"]},
    ]
    dataset = {"cases": cases}
    monkeypatch.setattr(core, "validate_dataset", lambda d: d["cases"])
    answered = {"answer": "First fact", "refused": False}
    results = {
        "dataset_hash": fingerprint(dataset),
        "rows": [
            {"case_id": "a", "status": 200, "payload": {"refused": True}},
            {"case_id": "b", "status": 200, "payload": answered},
            {"case_id": "c", "status": None, "error": "ReadTimeout"},
            {
                "case_id": "r",
                "status": 200,
                "payload": {"refused": True, "refusal_code": "WRONG_CODE"},
            },
        ],
    }
    partial = core.score_answers(dataset, results)
    assert partial["prose_completeness_macro"] is None
    assert (
        partial["false_refusals_on_observed_answerable_responses"]["denominator"] == 2
    )
    assert partial["transport_failures_or_missing"] == 1
    assert partial["expected_refusal_outcome_all_cases"]["rate"] == 1
    assert partial["expected_refusal_success_all_cases"]["rate"] == 0
    reviews = {
        "rows": [
            {
                "case_id": "b",
                "reviewer": "Test reviewer",
                "reviewed_at": "2026-12-01T00:00:00Z",
                "response_hash": fingerprint(answered),
                "label_hash": label_hash(cases[1]),
                "points": {"p1": 1},
            }
        ]
    }
    full = core.score_answers(dataset, results, reviews)
    assert full["completeness_complete"] and full["prose_completeness_macro"] == 0.5


def test_quality_results_cannot_be_scored_against_a_different_dataset(monkeypatch):
    from evals.benchmarks import core

    monkeypatch.setattr(core, "validate_dataset", lambda d: [])
    with pytest.raises(ValueError, match="hashes do not match"):
        core.score_answers({"cases": []}, {"dataset_hash": "different", "rows": []})
