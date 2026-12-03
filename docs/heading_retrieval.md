# E03: Heading-aware dense retrieval

M4.2 isolates the effect of the chunking strategy. Use the saved heading_v1
snapshot (1,078 chunks) and the same pinned BGE-small embedding configuration,
cosine distance, metadata eligibility rules and development top-5 benchmark
as E02 (fixed_v1, 487 chunks). No new dependencies or hosted calls.

Run from the repository root:

```powershell
uv run python -m lablens.indexing --strategy fixed_v1 --inspect
uv run python -m lablens.indexing --strategy heading_v1
uv run python -m lablens.indexing --strategy heading_v1 --inspect
uv run python -m lablens.indexing --strategy fixed_v1 --inspect
uv run python -m lablens.retrieval_evaluation --method dense --strategy heading_v1 --split development --top-k 5
```

The fixed index build ID must remain
`85ee841a4c60580bf31ed737ea64c386aa466f11c63f5c83f5df4f312283330e`.
Compare model hash, tokenizer hash, model revision, query prefix, corpus snapshot,
dataset fingerprint and metric version with E02. The heading index should have
24 documents, 1,078 chunks, 384 dimensions, cosine distance and a different
build ID. Both indexes share the existing SQLite database but use separate
strategy keys and distinct Qdrant collections. Rebuilding heading_v1 replaces
only the heading collection and its SQL rows. A failed build remains unready
until retried; never query an unready index.

Default CLI behavior remains fixed_v1. Do not regenerate parsed documents or
chunks, rebuild fixed_v1, change the LLM prompt, run paid generation, or use
holdout for this experiment. Keep the original E01 and E02 reports. E03 quality
and latency are to be measured locally, not assumed. Mean latency is not a
controlled hardware benchmark and includes lazy model initialization in the
first nonempty query. Record dirty Git status honestly.
