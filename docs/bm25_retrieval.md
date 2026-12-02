# M4.1 — E01 lexical retrieval (BM25)

## Experiment

Compare E01 (BM25 on fixed_v1) with E02 (dense on fixed_v1), keeping the corpus, chunk text, eligibility, development dataset, span-union metrics and final k=5 constant. The existing dense index build ID identifies the shared SQLite snapshot; it does not imply vector inference is used for E01. E01 is retrieval-only: the current generation and replay contracts still expect dense cosine scores.

## Ranking configuration

- Standard positive-IDF BM25 variant implemented using the Python standard library, no new dependency.
- k1=1.5, b=0.75; IDF = log(1 + (N - df + 0.5)/(df + 0.5)). Each unique query term contributes IDF * tf * (k1+1) / (tf + k1*(1-b+b*dl/avgdl)). N, df and avgdl are computed over eligible chunks, not the entire corpus.
- Tokenization unicode_hyphen_v1: NFKC normalization, casefold, normalize selected Unicode dashes, preserve hyphenated identifiers and emit their components too. Retain numbers and all words (including common words). No stemming, metadata boosts, query expansion, or special treatment of benchmark questions. Length is the resulting lexical token count, not the embedding token count.
- Return only chunks with at least one matching token (positive score under this IDF). Sort by descending raw BM25 score and ascending chunk ID on ties. Raw scores are not cosine similarities and must not be added to cosine scores.
- Reuse the current document eligibility rule before term statistics or ranking. An empty allowlist produces no results. Read-only SQLite session validates metadata, source spans, chunk snapshot and build fingerprint before searching. No Qdrant access or model initialization.
- For this small corpus, pre-tokenize all chunks once and scan the eligible subset per query. This is an intentionally simple in-memory baseline, not a large-scale inverted-index service.

## Commands

```powershell
uv run pytest tests/test_lexical_retrieval.py -v
uv run pytest -v
uv run python -m lablens.retrieval_evaluation --method bm25 --split development --strategy fixed_v1 --top-k 5
```

The benchmark runner writes the same result and summary formats as E02, plus method=bm25 and retrieval_config. The dense default is unchanged. The summary index field describes the shared persisted SQLite/vector build identity, while retrieval_config describes the lexical algorithm actually executed. No paid calls. Keep holdout reserved. Do not overwrite the E02 run.

## Interpretation

Compare Recall@5, Hit@5, MRR@5, complete coverage, error counts and individual missing evidence groups. Timing is machine-dependent; the lexical search time includes eligibility and scoring, excludes initial snapshot validation/pre-tokenization, and should be compared only with measurements from the same machine (dense first-query initialization may affect wall time). Neither raw lexical nor cosine scores are calibrated confidence. Short table rows without the queried identifier may be difficult for this lexical configuration. A hybrid ranker can help recover candidates from either branch, but cannot guarantee complete evidence at k=5. Do not tune the benchmark labels or rerun holdout during development.
