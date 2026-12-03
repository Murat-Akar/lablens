# LabLens M4 retrieval experiments

**Decision frozen before holdout retrieval (December 2, 2026, Toronto time).**

## Scope and protocol

All development runs used the same 24-document corpus, 28 questions (25 with gold evidence, three without), explicit eligibility rules, top-5 final evidence budget and `span_union_v1` metrics. Recall is the macro mean of evidence-group recall across gold-bearing cases; MRR is based on the earliest prefix covering a complete evidence group. The two fixed and heading indexes contain 487 and 1,078 chunks respectively (mean lengths from M1: 225.3 and 97.9 tokens). Heading build duration and measured disk sizes were not supplied for this report. All five runs report 28 successful queries, zero execution errors, one empty-scope pass out of one, and no hosted calls. No holdout performance was used to select a configuration.

- Corpus snapshot: `1ac17c7ac84bcccbea309aa44b7da67a391e562380a7cd37f92f3f90ff01ea79`
- Development dataset SHA-256: `bc732e52eeb414fbc72cd8ab7985b4a1ef171f35f8a36d9bb85a865b9feffb8c`
- Fixed build: `85ee841a4c60580bf31ed737ea64c386aa466f11c63f5c83f5df4f312283330e`
- Heading build: `c958222e755c26b597ca70c37446f27fbcc712ec8237e7eb8053662d4cae92dc`

## Development results

| Experiment | Method / strategy | Recall@5 | Hit@5 | MRR@5 | Complete coverage | Mean search wall ms | Run wall ms |
|---|---|---:|---:|---:|---:|---:|---:|
| E01 | BM25 / fixed_v1 | 88.67% | 92% | 0.7680 | 84% (21/25) | 0.37 | 149.73 |
| E02 | Dense / fixed_v1 | 95.60% | 100% | 0.7933 | 92% (23/25) | 180.69 | 6896.39 |
| E03 | Dense / heading_v1 | 92.80% | 100% | 0.8747 | 88% (22/25) | 39.91 | 2285.75 |
| E04 | RRF / fixed_v1 | 94.80% | 100% | 0.8513 | 92% (23/25) | 112.26 | 5055.66 |
| E05 | Cross-encoder / fixed_v1 | 82.80% | 88% | 0.7980 | 80% (20/25) | 837.10 | 25271.93 |

| Experiment | Run ID | Recorded commit | Dirty tree |
|---|---|---|---|
| E01 | 20261202T214548Z-d60e7ba6 | 1915d60586cdb1bf115b54e273a70608bd1c5b57 | yes |
| E02 | 20261202T200313Z-0738718f | ff7e8c28a39521ad7d628c2f1e1db533873374fe | no |
| E03 | 20261203T002018Z-fe70c155 | be951445bad95e165762e385b1316f403698402a | yes |
| E04 | 20261203T004929Z-318d8e9d | 1391e80b6b69f3f0c51d1a817115c0c79fa5ad84 | yes |
| E05 | 20261203T015059Z-8330fcdc | 70d3926f62fa7ebe9b9539b6d4d6ab2592b1b39e | yes |

Source: owner-provided saved run summaries. Latencies include different machine/runtime conditions and first-query initialization; the Python distribution changed after E02. They are observed timings, not a controlled speedup claim. Dirty-tree causes were not established from the summaries.

## Failure analysis

| Category (gold cases) | E01 recall | E02 recall | E03 recall | E04 recall | E05 recall |
|---|---:|---:|---:|---:|---:|
| Form fields (1) | 0% | 40% | 20% | 20% | 20% |
| Register (1) | 50% | 50% | 50% | 50% | 50% |
| Document review (5) | 80% | 100% | 100% | 100% | 60% |
| Multi-document (1) | 66.67% | 100% | 100% | 100% | 100% |
| Injection (1) | 100% | 100% | 50% | 100% | 100% |
| External reference (3) | 100% | 100% | 100% | 100% | 66.67% |

- DEV-03 remains incomplete in every method. Fixed dense retrieves two of five required FORM-EQ-12 field groups. Singleton table-row chunks separate the exact form identifier from the field evidence. This structural weakness is not solved by adding ranking stages.
- DEV-27 remains at half evidence coverage for all methods. Do not infer the missing draft-tracking fact from an approved register row alone.
- Heading-aware dense improves first-hit ranking (document review MRR 1.0 vs 0.6 for E02), but loses evidence completeness on other questions.
- RRF ranks equipment-policy evidence first in all three cases (MRR 1.0 vs E02 0.3889), but loses one additional form-field group and does not improve overall complete coverage.
- E04 and E05 report identical aggregate top-15 candidate metrics: 98% recall, 100% hit rate, 0.8513 MRR, 96% complete coverage (24/25). E05 loses 12 percentage points of final recall and complete coverage relative to E04, with 734.75 ms mean reranking time. Per-case ordered candidate equality still requires verification against the two results.jsonl files. Equal aggregate metrics do not prove equal candidate sets.
- E05 relevance scores are not calibrated probabilities. General-domain relevance versus exact policy evidence is a possible explanation for its ranking losses, not an established causal finding.

## Frozen selection

Select **E02: fixed_v1 dense, top_k=5**. Prioritize evidence recall and complete coverage, followed by implementation simplicity. E02 leads recall and ties E04 on complete coverage. E03 has higher MRR but lower coverage. E04 has better MRR and equipment-policy ranking but does not improve complete coverage; E05 adds compute while reducing coverage. Preserve all experimental methods without enabling them by default. No adaptive selection or tuning on the holdout split.

- Collection: `lablens_fixed_v1`; 487 chunks; 384-dimensional cosine search.
- Embedding: `BAAI/bge-small-en-v1.5`, revision `aa8f8b060edb00e03bfdd08813a2949946c8ba55`.
- Model SHA-256: `51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431`.
- Tokenizer SHA-256: `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66`.
- Query prefix: `Represent this sentence for searching relevant passages: ` (including trailing space).
- Existing metadata prefilter and original generation interface remain unchanged. The generator is `gpt-5.4-mini-2026-03-17`, prompt `grounded_v1`. This is not a new end-to-end generation evaluation. M3's 72% full end-to-end development success (18/25 attempted) remains the measured baseline, with AI-assisted grading, one technical error and rubric limitations.

The selected method and original baseline are identical, so only one holdout retrieval run is needed for both; it is not an independent before/after improvement comparison.

## Final verification pending

1. Check the full local regression suite (expected 204 passing tests if all previously added tests are present).
2. Compare E04 and E05 per-case ordered candidate IDs; report any mismatch rather than treating the comparison as controlled.
3. Record the Git status and preserve all run artifacts.
4. Execute `uv run python -m lablens.retrieval_evaluation --method dense --strategy fixed_v1 --split holdout --top-k 5 --allow-holdout` once, after committing this selection.
5. Append actual holdout run identity, dataset fingerprint, denominator, retrieval quality, empty-scope checks, errors, timings and failures. Do not tune using holdout results.

Holdout status: **not yet measured in this report**. M4 exit is pending verification. No M5 implementation is included.

## Limitations and release considerations

Small shared-corpus benchmark, not independent generalization to other labs. The holdout labels are reserved procedurally, not cryptographically sealed. No statistically significant improvement is claimed. Retrieval exposure to injection is not evidence of generator resistance. External documents are retrieval-only pending rights review; keep corpus, evaluation artifacts, and this development report local until release review. Workspace selection is simulated filtering, not production authorization. No claim of improved generation quality from M4.
