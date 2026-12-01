"""Prefilled annotations stay reviewable without becoming approved ground truth."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from evals.benchmarks.core import validate_case, validate_dataset
from evals.benchmarks.prepare_review import build


DATA = Path(__file__).parents[1] / "benchmarks/data/questions.draft.json"


def test_source_labeled_draft_is_complete_but_requires_human_review():
    dataset = json.loads(DATA.read_text(encoding="utf-8"))
    cases = dataset["cases"]
    assert len(cases) == 120
    assert {
        k: sum(c["kind"] == k for c in cases) for k in ("numeric", "prose", "refusal")
    } == {"numeric": 60, "prose": 40, "refusal": 20}
    for case in cases:
        validate_case(case, require_review=False)
        assert case["review"]["status"] == "unreviewed"
        assert not case["review"]["source_checked"]
        assert not case["review"]["reviewer"] and case["review"]["label_hash"] is None
    with pytest.raises(ValueError, match="human source review"):
        validate_dataset(dataset)


@pytest.mark.parametrize("bad", [["7"], [True], [-1], [1, 1]])
def test_prose_relevance_labels_reject_incompatible_or_duplicate_ids(bad):
    dataset = json.loads(DATA.read_text(encoding="utf-8"))
    case = deepcopy(next(c for c in dataset["cases"] if c["kind"] == "prose"))
    case["relevant_chunk_ids"] = bad
    with pytest.raises(ValueError, match="chunk ID"):
        validate_case(case, require_review=False)


def test_review_builder_normalizes_postgres_bigint_ids_and_escapes_payload(tmp_path):
    draft, corpus, output = (
        tmp_path / name for name in ("draft.json", "corpus.json", "review.html")
    )
    draft.write_text(json.dumps({"cases": [], "source_revision": "test"}))
    corpus.write_text(
        json.dumps({"chunks": [{"chunk_id": "42", "text": "</script>&"}]})
    )
    build(draft, corpus, output)
    content = output.read_text(encoding="utf-8")
    payload = content.split('<script id="payload" type="application/json">', 1)[
        1
    ].split("</script>", 1)[0]
    parsed = json.loads(payload)
    assert parsed["corpus"]["chunks"][0]["chunk_id"] == 42
    assert "</script>" not in payload and "\\u003c" in payload


@pytest.mark.parametrize("bad", [True, -1, "abc", 1.5, 2**53])
def test_review_builder_rejects_ids_that_javascript_cannot_select_safely(tmp_path, bad):
    draft, corpus, output = (
        tmp_path / name for name in ("draft.json", "corpus.json", "review.html")
    )
    draft.write_text('{"cases": []}')
    corpus.write_text(json.dumps({"chunks": [{"chunk_id": bad}]}))
    with pytest.raises(ValueError, match="safe integers"):
        build(draft, corpus, output)


@pytest.mark.parametrize(
    "mode", ["numeric_order", "lexicographic_order", "changed_text"]
)
def test_review_builder_enforces_the_deployed_corpus_hash_contract(tmp_path, mode):
    from evals.benchmarks.core import fingerprint

    chunks = [
        {"chunk_id": "10", "text": "Ten", "accession_no": "test", "item": "7"},
        {"chunk_id": "2", "text": "Two", "accession_no": "test", "item": "7"},
    ]
    ordered = sorted(chunks, key=lambda x: int(x["chunk_id"]))
    if mode == "lexicographic_order":
        ordered = sorted(chunks, key=lambda x: x["chunk_id"])
    expected = fingerprint(
        [{"chunk_id": int(c["chunk_id"]), "text": c["text"]} for c in ordered]
    )
    if mode == "changed_text":
        chunks[0]["text"] = "Different source content"
    draft, corpus, output = (
        tmp_path / name for name in ("draft.json", "corpus.json", "review.html")
    )
    draft.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "id": "example",
                        "kind": "prose",
                        "accession": "test",
                        "item": "7",
                        "corpus_hash": expected,
                    }
                ]
            }
        )
    )
    corpus.write_text(json.dumps({"chunks": chunks}))
    if mode == "numeric_order":
        build(draft, corpus, output)
        assert output.exists()
    else:
        with pytest.raises(ValueError, match="corpus hash mismatch"):
            build(draft, corpus, output)
