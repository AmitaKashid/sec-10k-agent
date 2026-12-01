from app.data.lexical_query import build_or_query


def test_experimental_query_removes_identity_and_question_boilerplate():
    q = build_or_query(
        "What cybersecurity and competition risks did Microsoft disclose in fiscal year 2025?",
        company_name="Microsoft Corporation",
        ticker="MSFT",
    )
    assert q == "cybersecurity OR competition OR risks"


def test_empty_content_query_does_not_invent_terms():
    assert not build_or_query(
        "What did MSFT say?", company_name="Microsoft Corporation", ticker="MSFT"
    )


def test_input_is_bounded_and_punctuation_cannot_create_query_syntax():
    q = build_or_query(
        "risk'); DROP TABLE chunks; --" * 100, company_name="Microsoft", ticker="MSFT"
    )
    assert len(q.split(" OR ")) <= 16
    assert ";" not in q and "'" not in q
