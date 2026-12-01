"""Build an offline review page. No web server or provider keys are needed to review."""

import argparse
import hashlib
import json
from pathlib import Path


def build(dataset_path, corpus_path, output_path):
    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    corpus = json.loads(Path(corpus_path).read_text(encoding="utf-8"))
    # Postgres bigint IDs in a JSON snapshot may be strings. Keep UI selections
    # in the same integer domain as the retrieval endpoint and scorer.
    for chunk in corpus["chunks"]:
        raw_id = chunk["chunk_id"]
        if type(raw_id) is not int and not (
            isinstance(raw_id, str) and raw_id.isascii() and raw_id.isdecimal()
        ):
            raise ValueError("Corpus chunk IDs must be positive safe integers")
        chunk_id = int(raw_id)
        if not 0 < chunk_id <= 2**53 - 1:
            raise ValueError("Corpus chunk IDs must be positive safe integers")
        chunk["chunk_id"] = chunk_id
    for case in dataset["cases"]:
        if case["kind"] != "prose":
            continue
        section = sorted(
            (
                ch
                for ch in corpus["chunks"]
                if ch["accession_no"] == case["accession"]
                and ch["item"] == case["item"]
            ),
            key=lambda ch: ch["chunk_id"],
        )
        canonical = json.dumps(
            [{"chunk_id": ch["chunk_id"], "text": ch["text"]} for ch in section],
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        actual = hashlib.sha256(canonical.encode()).hexdigest()
        if case["corpus_hash"] != actual:
            raise ValueError(f"{case['id']}: frozen corpus hash mismatch")
    payload = json.dumps({"dataset": dataset, "corpus": corpus}, ensure_ascii=False)
    # Prevent any filing text from closing the JSON script element.
    payload = payload.replace("<", "\\u003c").replace("&", "\\u0026")
    template = (
        Path(__file__).with_name("review_template.html").read_text(encoding="utf-8")
    )
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        template.replace("__BENCHMARK_PAYLOAD__", payload), encoding="utf-8"
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["dataset", "corpus", "output"]:
        p.add_argument("--" + k, required=True)
    a = p.parse_args()
    print(build(a.dataset, a.corpus, a.output))
