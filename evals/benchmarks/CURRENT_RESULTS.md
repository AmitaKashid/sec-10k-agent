# Measurement status — 1 December 2026

## Completed work and observed results

The implementation adds request-level model/embedding usage accounting, an authenticated operator route using the normal query implementation, a paced load generator, a paired retrieval comparison, period-aware numerical scoring, and a human annotation/completeness workflow. It introduces no dependency upgrade or database migration.

The current offline verification passed **418 tests**, with **two corpus-dependent tests skipped** and nine existing parser/pandas deprecation warnings. This was the unit/evaluation suite, not a fresh database-integration run or a live LLM quality pass. Changed Python files passed Ruff checks.

The live deployed backend answered three anonymous smoke questions successfully: AAPL FY2024 revenue, MSFT FY2025 revenue, and AAPL FY2024 supply-chain risks. Their measured curl-process HTTP roundtrips were 13,767.061 ms, 4,146.476 ms, and 7,483.918 ms. The resulting sample p50 was **7,483.918 ms** and interpolated p95 **13,138.747 ms**. There were no HTTP retries. **Three requests are not a sustained load test, an SLO, or a reliable tail-latency characterization.** The current deployed response does not supply cost/cache telemetry, so cost per query remains unmeasured in this smoke run.

A read-only SQL diagnostic used 40 unreviewed draft prose questions and the frozen deployed filing sections. The current **full-question** `plainto_tsquery` branch had no matches in **40/40** cases. The experimental content-term OR query found matches in **40/40**. This diagnoses match availability, not relevant top-four evidence. It omits decomposition, while the actual production retrieval workflow can also search decomposed queries. It therefore does not prove that the entire hybrid workflow fails or that the candidate improves answer quality.

The new paired experiment generates subqueries once and shares them and their embeddings across all ranking arms. Production ranking is unchanged until a labeled result supports a separate promotion decision.

The annotation package contains **120 draft questions: 60 numerical, 40 prose and 20 refusal cases**, covering five issuers and ten filings. It includes the full frozen prose sections and original SEC links. **Zero labels are human-approved at delivery.** All labels are now AI-prefilled from source evidence rather than application answers. All 60 numerical values and periods match original inline XBRL and SEC companyfacts; all 125 main prose quotations match the frozen passages and the original HTML after punctuation/whitespace normalization. Seven supplemental table/context quotations were also checked. The refusal cases use the application contract and corpus manifest. These checks do not measure model quality or substitute for human approval. Synthetic approvals used in unit/UI logic tests are not included in the delivered data.

The offline review-page logic was checked for prefilled values, stale-blank-draft isolation, approval/hash generation, invalidation on edits, source-check reset, integer chunk selections, preserved supplemental evidence, complete-section display and fabricated-quotation rejection. JavaScript/Python label hashes also match. A full browser-rendering check could not be completed because the local Chromium executable was unavailable; the review page should be opened in Chrome or Edge for the human review.

## Remaining steps that require external state

1. Deploy this backend revision and use the existing private operator API key locally. The provided capability check prevents generating load against an old or unauthorized deployment. The load command can run before label review because latency measurement does not require ground-truth labels.
2. Independently verify and approve at least 100 labels, including the minimum case mix. Save the source references, actual financial periods and required prose answer points.
3. Run the paired retrieval and 100-plus-question answer collection against the deployed revision. The source-content hash must still match the reviewed corpus.
4. Human-score all delivered prose answers against the frozen required points, then run the final scorer. Missing judgments leave the full-set completeness result unknown. Refusals, transport failures and observation coverage remain separately visible.

The final outputs will be p50/p95 and scoped variable-cost estimates under a specified workload; a paired dense-versus-hybrid result with uncertainty; period-aware numeric correctness; complete-set prose completeness; and false-refusal rates with denominators and intervals. These results have not yet been manufactured or inferred from the passing code tests.
