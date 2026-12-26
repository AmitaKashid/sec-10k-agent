"""Conservative handling of explicitly requested net-income ownership scope.

This is a guard for explicit wording, not a general natural-language parser.
When noncontrolling interests are mentioned without a recognizable inclusion
or exclusion relationship, callers should refuse rather than guess.
"""

from __future__ import annotations

import re
from typing import Literal

PARENT = "net_income"
CONSOLIDATED = "consolidated_net_income_including_noncontrolling"
AMBIGUOUS = "ambiguous"
IncomeScope = Literal["net_income", "consolidated_net_income_including_noncontrolling", "ambiguous"]

_INCOME = re.compile(r"\bnet\s+(?:income|earnings|loss)\b", re.I)
_NCI = re.compile(r"\b(?:non[\s-]*controlling|minority)\b", re.I)
_NCI_OBJECT = r"(?:the\s+)?(?:non[\s-]*controlling|minority)(?:\s+interests?)?"
_INCLUDES = re.compile(rf"\b(?:including|inclusive\s+of|with)\s+{_NCI_OBJECT}\b", re.I)
_EXCLUDES = re.compile(rf"\b(?:excluding|exclusive\s+of|without|less)\s+{_NCI_OBJECT}\b", re.I)
_NEGATED_INCLUDES = re.compile(rf"\bnot\s+including\s+{_NCI_OBJECT}\b", re.I)
_NEGATED_EXCLUDES = re.compile(rf"\bnot\s+excluding\s+{_NCI_OBJECT}\b", re.I)
_PARENT = re.compile(
    r"\battributable\s+to\s+(?:the\s+)?(?:parent|(?:the\s+)?company(?:'s)?\s+shareholders|"
    r"(?:common\s+)?(?:stockholders|shareholders))\b", re.I
)


def explicit_income_scope(text: str, *, income_context: bool = False) -> IncomeScope | None:
    """Return the requested scope when the text gives one; otherwise None.

    `income_context` allows a follow-up such as "including minority interests"
    only when the caller already knows that the requested concept is income.
    """
    if not (_INCOME.search(text) or income_context):
        return None
    has_nci = bool(_NCI.search(text))
    negated_includes = bool(_NEGATED_INCLUDES.search(text))
    if _NEGATED_EXCLUDES.search(text):
        return AMBIGUOUS
    includes = bool(_INCLUDES.search(_NEGATED_INCLUDES.sub("", text)))
    excludes = bool(_EXCLUDES.search(text)) or negated_includes
    parent = bool(_PARENT.search(text))
    if has_nci:
        if includes and not (excludes or parent):
            return CONSOLIDATED
        if (excludes or parent) and not includes:
            return PARENT
        return AMBIGUOUS
    return PARENT if parent else None
