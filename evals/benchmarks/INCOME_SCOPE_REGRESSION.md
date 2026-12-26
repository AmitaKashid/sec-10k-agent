# Numeric scope and source-history regression

## Observed local baseline

The 22-case local ASGI/LangGraph run used four issuers, AI-checked labels,
and source-frozen local PostgreSQL. It did not use the deployed service or
the browser. The original source review was by an AI, not a human.

| Group | Cases | Strictly correct | Refused | Incorrect answers |
| --- | ---: | ---: | ---: | ---: |
| Standard numeric | 20 | 16 | 4 | 0 |
| Income-scope challenges | 2 | 0 | 0 | 2 |

The standard refusals were META FY2024 revenue, parent net income and
diluted EPS, and WMT FY2025 total revenue. The old META stage reported
`prior_period_unavailable`; this does not establish that the required
archived filing is actually available until the new stage is run.

Both scope challenges asked for consolidated income including noncontrolling
interests. The old graph returned the shareholder-attributable amounts:

- Tesla FY2024: $7,091 million instead of $7,153 million.
- Walmart FY2025: $19,436 million instead of $20,157 million.

The amounts and distinct concepts are visible in the SEC's tagged income
statements: [Tesla 2024](https://www.sec.gov/Archives/edgar/data/1318605/000162828025003063/R5.htm)
and [Walmart 2025](https://www.sec.gov/Archives/edgar/data/104169/000010416925000021/R3.htm).

## Changes to test

1. Load relevant SEC submissions archive pages when a selected annual filing
   lacks its previous filing. Period starts still require a matching source
   fact and an exact prior-year reporting date. Missing or ambiguous evidence
   remains a refusal.
2. Resolve consolidated income including noncontrolling interests using the
   distinct `ProfitLoss` tag, while parent income uses `NetIncomeLoss`.
   Explicit scope is checked at planning, retrieval and citation time.
   Unrecognized wording can still be missed: this is not a general-purpose
   financial semantic parser.
3. If two same-period revenue tags disagree, accept the `Revenues` total only
   when one unique, same-period `OtherIncome` value exactly reconciles it to
   contract revenue. Otherwise retain the ambiguity refusal. Arithmetic and
   tags do not establish presentation semantics for every possible issuer;
   review additional cases before generalizing this rule.

The Walmart source distinguishes $680,985 million of total revenue from
$674,538 million of contract revenue; the same filing tags $6,447 million as
other income. The rule does not simply select the larger value.

## Evaluation boundaries

The 22 cases were used to diagnose and design the changes. They are now a
**regression set**, not an untouched holdout. A before/after comparison should
use the original case file, the same review workbook and the cached
companyfacts verified against the original stage report. A newly fetched
SEC archive can add missing period anchors; the original report did not hash
its submissions metadata. Live planning is nondeterministic. These results
do not establish production latency, cost, deployment correctness or
performance on independent companies. Build and review a new holdout after
the fixes, and record actual human review before claiming human labels.

Do not roll these changes directly into an auto-deployed environment until
the fiscal-provenance schema and existing-data reconciliation have been
rehearsed and a reversible rollout has been prepared.
