# Deployed performance and human-reviewed quality benchmarks

This package measures three separate questions:

1. What are deployed backend p50/p95 latency, failure rate, and observed-usage cost per query?
2. Does the current hybrid ranker improve top-four evidence retrieval over dense search? Does a content-term OR query help?
3. On at least 100 human-reviewed questions, are numerical answers correct for the requested period, are answers complete, and how often does the application refuse answerable requests?

`data/questions.draft.json` contains AI-prefilled, unapproved labels. `data/questions.reviewed.json` contains 120 labels marked as source-checked and approved by Amita; the reviewer confirmed checking all 120. They comprise 60 numerical questions, 40 prose questions, and 20 expected refusals across five issuers and ten filings. The numerical subset covers six concepts (revenue, net income, diluted EPS, shares outstanding, cash and total assets), with 30 duration and 30 instant contexts. It does not establish accuracy on every supported concept. The prose cases contain 125 required answer points and source quotations. SEC companyfacts is another representation of the issuer’s XBRL, not an independent accountant.

Each approved case has a `review` record with a reviewer, timestamp, source-check attestation and hash. The `annotation` and `review_notes` fields retain text from the original AI draft, including the phrase "awaiting human review"; the review tool does not update those fields on approval. The `review` record is the approval record. Do not edit the historical annotation fields merely to remove the inconsistency: doing so changes the label hash and invalidates the approval. Validation verifies the recorded attestation and hash; it cannot independently prove how the review was conducted. This is a single-reviewer set, not a blinded, independently adjudicated holdout.

## Deploy and check the operator route

The backend adds `/evaluation/capabilities`, `/evaluation/ask`, `/evaluation/corpus`, and `/evaluation/retrieval`. They require the existing `X-API-Key`, reject the default development key, and require at least 32 characters. Keep the key in the private environment file, matching the Render configuration. No new provider or database credentials are required by the client runner.

`/evaluation/ask` calls the normal `/ask` implementation using a distinct operator principal with the existing **user-tier request and token limits**. It uses a fresh conversation for each request. It does not weaken Clerk authentication on `/ask` or bypass any existing user budget. Its measurement scope includes backend network roundtrip, database, graph, model calls, verification, tracing and response completion. It excludes Clerk JWT verification, the Vercel proxy and browser rendering. Do not describe the result as browser page latency.

The new code must be deployed before running the measurements. The client checks capabilities first and stops before generating load if deployment/authentication fails. `/health` alone does not establish that the evaluation code is deployed. The capability response records the Render revision and configured models when available.

## 1. Measure performance independently of label review

Run these commands from the repository root in Windows CMD. Use forward slashes in the private environment path, as in the earlier working uv commands.

```bat
set "SEC_ENV=C:/Users/User/sec-10k-agent/.env"
uv run --project backend --env-file "%SEC_ENV%" python -m evals.benchmarks load --dataset evals/benchmarks/data/questions.draft.json --url https://sec-10k-backend.onrender.com/evaluation/ask --requests 30 --concurrency 1 2 --warmup 2 --rps 0.05 --timeout 90 --output evals/results/deployed/load.json --execute
```

This is 60 measured requests plus four warmups, with three planned starts per minute in each phase. It takes approximately 20 minutes plus tail completion, not a few seconds. Adjust offered load only within the actual provider/account quotas. Concurrency is capped at four and each phase at 100 requests. The workload and all attempts are recorded. There are **no automatic HTTP retries**. Authentication/lifetime boundaries stop the run; no proxy headers are forged and no limits are disabled.

Results retain all-attempt and completed-response p50/p95, status counts, client queuing/scheduling delay, throughput, question type, and natural cache-hit/miss strata. Warmups have separate accounting. Percentiles use linear interpolation (Hyndman-Fan type 7). Thirty observations per phase are exploratory; they are not a production SLO or capacity guarantee. Natural cache state may differ between phases, so differences cannot automatically be attributed to concurrency.

### Cost definition

Every logical chat invocation is observed through a request-scoped LangChain callback, including decomposition. Gemini embedding retry attempts and OpenAI embedding batches are also observed. Usage is not stored in persistent conversation state and concurrent requests cannot charge one another. The original budgeting code remains separate and now also records decomposition usage.

The benchmark prices **provider-reported input/output usage**, using the dated rate card in `prices.json`. It does not price the original question a second time. Missing usage, failed calls, or an unknown model rate prevent a complete per-query estimate; they never become a fabricated zero. The provided rates are standard uncached list-price estimates verified on 1 December 2026 against the linked official pages. Reverify them for the actual model, tier and date before running.

This is a variable inference/embedding estimate, **not an invoice**. It excludes hosting, ingestion amortization, discounts/free credits, and SDK-internal retries that providers do not expose. Cached tokens are recorded when surfaced, but the default rate card uses the uncached rate. If the provider omits embedding token usage, the query cost remains incomplete. The deployment does not expose a total monthly operating-cost measurement.

## 2. Review and freeze the quality set

Open the provided `SEC_10K_Benchmark_Review.html` in Chrome or Edge. It contains the draft questions, original SEC links and the complete frozen chunk sections used by the prose cases. No keys are needed to review. The case source metadata came from a read-only deployed-corpus snapshot; it must still be checked in the original filing. The new label-draft revision has a separate browser-storage key so an old empty draft cannot silently overwrite the prefilled labels. Saved exports must match this label revision; keep old exports as backups.

For numerical cases, review or correct the prefilled exact base-unit value, unit, original table/year-column/context locator, and actual start/end dates. Expand the source-evidence panel to see the original table row, raw value, scale, context and fact identifiers. Annual duration and instant facts have different contracts. Do not use a quarterly/YTD context or mistake a comparative column for the filing's reporting year. For shares, distinguish outstanding shares from weighted-average shares. Reported scale and US GAAP tag fields support your audit trail.

For prose, review the prefilled requirements and quotations **before seeing model answers**, and check all draft relevant chunk selections across the frozen section. Expand each requirement to inspect additional table/context evidence. Correct missing or excessive relevance labels before approval. The supplied IDs are AI judgments, not a pooled or exhaustive human gold set. Do not label only the candidate passages returned by one retrieval method. If the draft question or metadata is unsuitable, revise it before approval. Metadata corrections can also be made in a saved work-in-progress JSON and reloaded. Any changed label must be approved again.

For refusals, verify the application contract, source type and actual corpus availability. Do not copy the current model response as the label. Record the allowed reason codes and a rationale. Use “Save work” regularly: browser storage is convenient, not a durable backup.

Approving a label records your name, timestamp, source-check attestation and a content hash. Editing it invalidates approval. “Export approved labels” requires at least 100 questions, including at least 40 numeric, 30 prose and 10 refusal cases. This is a **single-reviewer human benchmark**; it is not an independent panel or inter-rater agreement study.

Save `questions.reviewed.json` under `evals/benchmarks/data/`, then validate:

```bat
uv run --project backend python -m evals.benchmarks validate --dataset evals/benchmarks/data/questions.reviewed.json
```

The unreviewed draft is expected to fail this command. Do not edit the status field to bypass review. Preserve labels before running models and do not tune the candidate repeatedly on this same set. These are regression/ablation questions; some topics overlap with earlier pilots. Do not describe the set as untouched held-out evaluation. A generalization claim needs a separate development split and a new held-out sample.

## 3. Run retrieval and answer quality in one batch

After deploying the backend and exporting reviewed labels:

```bat
evals\benchmarks\run_quality.cmd
```

The command file validates the labels, runs the paired retrieval comparison, and collects one deployed answer per reviewed case. `API_KEY` is read from the same private environment file by uv. The script does not print it. All results are under `evals/results/deployed/`. Request pacing is explicit; a failed attempt is retained rather than quietly replaced by a retry.

### Retrieval comparison

All three arms use the **same generated subqueries and query embeddings**, issuer, filing, section, candidate depth (15 per query) and final context budget (four). Decomposition runs once, matching the current production policy; its subqueries are then shared across all arms. `--single-query` disables it in every arm for a separate, explicitly named ablation. The experiment fixes the issuer/filing/section from the labels and does not evaluate planner accuracy. SQL component order is randomized by a fixed seed. The arms are dense search; the current full-question AND lexical search fused with dense using RRF; and an **experimental content-term OR lexical query**, also RRF-fused. The experimental arm does not alter production ranking.

The endpoint checks the corpus content hash before using labels. A changed corpus produces HTTP 409. It returns component timings, not independent arm end-to-end latency: shared embedding/SQL work must not be interpreted as a full-system speedup. It reports empty lexical match lists separately from relevance.

The client computes Recall@4, Hit@4, MRR@4 and binary nDCG@4, wins/ties/losses, and a paired 95% bootstrap interval clustered by filing. Questions from one filing are correlated. An interval crossing zero does not establish a general advantage. Incomplete runs retain errors and are marked incomplete. A corpus-hash failure must trigger a fresh review rather than silently accepting old labels.

To inspect an existing retrieval result without calling any models or the deployed API:

```bat
uv run --project backend python -m evals.benchmarks inspect-retrieval --dataset evals/benchmarks/data/questions.reviewed.json --results evals/results/deployed/retrieval.json --output evals/results/deployed/retrieval-diagnostics.json
```

The diagnostic checks dataset and corpus fingerprints, counts missing results, and reports the number of cases with more labeled relevant chunks than fit in four positions. For each observed question its maximum possible Recall@4 is `min(4, relevant_chunks) / relevant_chunks`. This ceiling assumes relevance labels are correct; missing a labeled chunk is not necessarily the same as missing an essential answer point. Neither this diagnostic nor a high retrieval score establishes answer completeness or citation support. It does not choose a larger context automatically.

### Numerical quality and false refusals

Scoring checks the displayed value against the reviewed label and separately checks issuer, concept, unit, fiscal year, accession, form and period end in the cited source. The strict duration check additionally requires the period start. The original deployed benchmark identified missing period-start provenance; the revised backend records and checks it for source-verified facts. Component and local-graph results do not establish the post-change deployed score: rerun the deployed benchmark to measure it. Amount correctness and complete period provenance are reported separately.

False refusals are reported on observed responses to human-labeled answerable requests, with a Wilson interval and an explicit response-coverage denominator. Timeouts/HTTP failures remain separate from refusal responses. Refusal codes, including internal errors, remain visible. Expected-refusal outcome and exact allowed-code success are distinct metrics.

## 4. Review answer completeness

In the same review page, load `answers.json`. For each delivered prose answer, mark every pre-specified point as missing (0), partly covered (0.5), or fully covered (1). Labels remain frozen; answer judgments bind to the exact response hash and label hash. A refusal or transport failure receives zero completeness for that prose case. An unreviewed delivered answer remains **unknown**, not perfect and not silently dropped from the final full-set score.

Export `human-answer-reviews.json` and score:

```bat
uv run --project backend python -m evals.benchmarks score --dataset evals/benchmarks/data/questions.reviewed.json --results evals/results/deployed/answers.json --reviews evals/benchmarks/data/human-answer-reviews.json --output evals/results/deployed/quality-summary.json
```

Macro completeness gives every prose question equal weight, averaging point coverage within each question first. The complete-set figure remains null until all delivered prose answers have been reviewed. The observed subset and review coverage remain separate. This does not substitute for a calibrated claim-support/hallucination evaluation.

## Verification

```bat
set "SEC_USER_AGENT=ci-tests@example.com"
uv run --project backend --extra dev python -m pytest evals/tests/test_benchmark_contracts.py evals/tests/test_benchmark_http.py backend/tests/unit/test_query_metrics.py backend/tests/unit/test_evaluation_routes.py backend/tests/unit/test_lexical_query.py -q
```

The core benchmark tests cover empty denominators, missing usage, wrong periods, edited labels, incomplete completeness reviews, request isolation, operator authentication, failed attempts, and warmup exclusion. The fiscal-provenance changes include a database migration and a separate source reconciliation step; see [XBRL_PROVENANCE.md](XBRL_PROVENANCE.md). The migration alone leaves existing facts unverified, and the numerical lookup excludes unverified facts. Rehearse and review reconciliation before applying it to a live database.
