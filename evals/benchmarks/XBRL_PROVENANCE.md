# XBRL provenance: staged verification

This change carries the SEC-reported duration start and the matched `us-gaap`
tag into the answer source. A duration is accepted only when its start is the
day after the preceding 10-K report end, its end is the selected 10-K report
end, and its issuer, accession, filing date, fiscal focus, unit and amount
match SEC companyfacts. The length check is only a plausibility screen; it is
not proof of the start. Instant facts have no start date.

Companyfacts does not provide inline XBRL context IDs, so none are fabricated.
Matching companyfacts does not constitute an independent accounting audit.
Transition filings, amended 10-Ks and issuers whose fiscal focus differs from
the app's existing report-end-year convention are outside this first version;
unsupported or ambiguous cases remain unverified. `total_debt` is deliberately
not verified from `LongTermDebt` alone.

## Rollout dependency

**Do not deploy the strict reader against an unreconciled database.** Migration
`0006` marks existing rows unverified. The new reader refuses unverified facts,
so deploying it before reconciliation can make numeric answers unavailable.
The source reconciliation needs real SEC companyfacts and submission metadata;
it must be rehearsed on an isolated copy before any live database action.

`scripts/reconcile_xbrl_periods.py` is dry-run by default. It builds a plan from
fresh SEC sources, never overwrites a conflicting amount, unit, period or
source tag, and records missing facts as candidate inserts. `--apply` writes
one transaction per company and checks each original row for concurrent
changes. A failure on a later company does not undo earlier company commits.
Apply stops for a company with any source conflicts; examine its dry-run report.
Its dry-run and apply are separate source fetches and are not a signed or
locked plan. Review the report and rehearse before using `--apply`.

The numeric cache key includes the fiscal context and source tag, so old
answers without provenance are not reused after a successful reconciliation.
No cache rows are deleted automatically.

## Required tests

Unit tests and evaluation tests require no provider calls. The DB suite
creates/migrates and **truncates the designated `sec_agent_test` database**;
never set `TEST_DATABASE_URL` to a database containing wanted data. Its existing
tripwire requires a separate database whose name ends with `_test`.

```bat
cd /d C:\Users\User\sec-10k-agent-evidence\backend
set "SEC_USER_AGENT=ci-tests@example.com"
uv run --extra dev python scripts/run_tests.py --suite unit
uv run --extra dev python scripts/run_tests.py --suite database
```

The database suite must report zero skipped checks. A future live SEC dry run
must use a real contact in `SEC_USER_AGENT`, follow SEC access rules, and point
to an isolated database. Do not copy secrets into results or commit them.

After staged reconciliation and deployment, re-run the frozen original
benchmark. Report displayed values, strict period-aware accuracy, missing
responses and false refusals separately. A source-only comparison is not an
end-to-end application result. Use a separate frozen holdout for generalization.
