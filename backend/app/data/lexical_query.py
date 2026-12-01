"""Deterministic content-term query for an experimental retrieval arm only."""

import re

_BOILERPLATE = frozenset(
    """
    what how which where when why did does do in its the a an and or of for to
    about was were as by at from fiscal fy year 10k filing filings sec reported
    report annual company companies corporation corp inc com disclose disclosed
    describe described explain explained say says include included
""".split()
)


def build_or_query(question: str, *, company_name: str, ticker: str) -> str:
    """Keep up to 16 content terms; Postgres performs English stemming/stopword removal.

    Identity/year constraints remain SQL filters. Including them as mandatory
    prose terms makes otherwise relevant chunks disappear. This candidate uses
    OR over content terms and is not promoted without a labeled comparison.
    """
    identity = set(re.findall(r"[a-z]{2,}", company_name.lower())) | {ticker.lower()}
    terms = [
        t
        for t in re.findall(r"[a-z]{2,}", question[:500].lower())
        if t not in _BOILERPLATE and t not in identity
    ]
    return " OR ".join(list(dict.fromkeys(terms))[:16])
