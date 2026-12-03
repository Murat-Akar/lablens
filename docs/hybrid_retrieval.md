# M4.3 — E04 hybrid retrieval (RRF)

## Decision before experiment

Use fixed_v1 for E04 and E05. On the same 25 gold development cases, E02 fixed dense achieved 0.956 macro recall and 0.92 complete coverage versus E03 heading dense 0.928 and 0.88. Heading dense had better MRR (0.8746667 vs 0.7933333), but prioritize complete evidence. Retain both indexes. E01 BM25 achieved 0.8866667 recall, 0.84 complete coverage and 0.768 MRR. No holdout evaluation or parameter tuning. Reported timings from different runtime conditions are not controlled latency comparisons.

## Ranking and safety

- Reuse existing dense and lexical retrievers over the same verified SQLite snapshot and fixed_v1 vector collection. Both independently apply the original metadata allowlist before ranking. The hybrid wrapper independently checks eligibility, request identity, index identity, rank sequence, duplicate IDs and authoritative document/chunk identity. Empty allowlists skip both branches. A branch error fails the query rather than silently falling back; a legitimate empty branch is allowed.
- Each branch requests up to 15 hits. Deduplicate by exact chunk ID. Equal weights, RRF constant 60: sum 1/(60+rank) for each branch containing the chunk, with one-based ranks. Sort descending by fused score and ascending chunk ID for ties. Do not combine raw cosine and BM25 scores or interpret RRF as calibrated confidence.
- Keep the top 15 fused candidates, and return the first 5 for E04. The same 15-candidate interface is available to E05 via search(request, top_k=15). No second retrieval pass is needed for candidate-pool metrics. No metadata boosts, query rewriting or table expansion.
- HybridHit and HybridResult preserve raw branch ranks/scores and separate RRF score; dense/BM25 contracts and generation are unchanged. E04 is retrieval-only. Adapt generation/replay explicitly for the selected ranker in a later step; do not relabel RRF as cosine.

## Commands

```powershell
uv run pytest tests/test_hybrid_retrieval.py -v
uv run pytest -v
uv run python -m lablens.hybrid_retrieval --question "Which fields are required on FORM-EQ-12? List all of them." --workspace novacell --as-of 2026-11-28
uv run python -m lablens.retrieval_evaluation --method hybrid --strategy fixed_v1 --split development --top-k 5
```

## Results

The runner retains the existing span_union_v1 metrics for final top-k. Its `candidate_pool` block reports the same metric definitions over the fused top 15 (the nested `recall_at_k` etc. therefore refer to k=15). `results.jsonl` records final evidence provenance, branch ranks/scores, candidate IDs/ranks/scores, per-case candidate metrics, and fusion counts/timing. The `retrieval_config` records all fixed parameters. The pool metric is a diagnostic upper bound on evidence coverage available from that pool, not a prediction of reranking performance. Search wall time includes both sequential branch calls and fusion, not initial session validation or metric computation. Fusion time includes validation and hit construction. No paid calls or new index build.

The regression suite uses mocked dense and BM25 results for rank fusion and benchmark integration. Run the live E04 benchmark on the owner's local environment. Compare actual candidate coverage with final coverage; do not assume a reranker can recover evidence that was absent from the candidate pool. Keep E01/E02/E03 and E04 run artifacts for final comparison. Holdout remains reserved.
