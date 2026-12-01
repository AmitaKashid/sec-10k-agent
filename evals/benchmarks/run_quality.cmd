@echo off
setlocal
if not defined SEC_ENV set "SEC_ENV=C:/Users/User/sec-10k-agent/.env"
set "REVIEWED=evals/benchmarks/data/questions.reviewed.json"
uv run --project backend python -m evals.benchmarks validate --dataset "%REVIEWED%" || exit /b 1
uv run --project backend --env-file "%SEC_ENV%" python -m evals.benchmarks retrieval --dataset "%REVIEWED%" --url https://sec-10k-backend.onrender.com --rps 0.05 --output evals/results/deployed/retrieval.json --execute || exit /b 1
uv run --project backend --env-file "%SEC_ENV%" python -m evals.benchmarks answers --dataset "%REVIEWED%" --url https://sec-10k-backend.onrender.com/evaluation/ask --rps 0.05 --timeout 90 --output evals/results/deployed/answers.json --execute || exit /b 1
echo Review answer completeness, export human-answer-reviews.json, and run the score command in evals/benchmarks/README.md.
endlocal
