
# LabLens M4 — Retrieval Experiments and Final Selection

The final retrieval architecture was frozen on December 2, 2026
(Toronto time), before holdout evaluation.

## 1. Scope and Evaluation Protocol

All five development experiments used the same 24-document corpus,
28 evaluation cases (25 gold-bearing and three no-gold cases),
metadata eligibility rules, and a final evidence budget of five chunks.

Evaluation uses `span_union_v1`, which measures evidence coverage
against source spans independently of the chunking strategy.

- Recall@5: macro mean of required evidence-group coverage.
- Hit@5: proportion of gold-bearing cases with at least one complete evidence group.
- MRR@5: mean reciprocal rank of the earliest prefix covering a complete evidence group.
- Complete coverage: proportion of cases with all required evidence groups covered.

No-gold cases are excluded from these four metrics and evaluated separately.

All five development runs completed successfully with zero execution
errors, zero hosted API calls, and one successful empty-scope check.

## 2. Corpus and Index Configuration

| Property | Value |
|---|---|
| Total documents | 24 |
| Synthetic internal documents | 16 |
| External reference documents | 8 |
| Parsed source blocks | 982 |
| Indexable source blocks | 978 |
| Table rows | 33 |
| Fixed-size chunks | 487 |
| Heading-aware chunks | 1,078 |
| Mean fixed chunk length | 225.3 tokens |
| Mean heading chunk length | 97.9 tokens |
| Maximum chunk size | 300 tokens |
| Chunk overlap | 40 tokens |
| Embedding model | BAAI/bge-small-en-v1.5 |
| Embedding dimensions | 384 |
| Distance metric | Cosine |

Heading index build duration and measured disk sizes were not
recorded for the experiment comparison.

## 3. Development Results

| Experiment | Method / Strategy | Recall@5 | Hit@5 | MRR@5 | Complete Coverage | Mean Search Wall (ms) | Run Wall (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| E01 | BM25 / fixed_v1 | 88.67% | 92% | 0.7680 | 84% (21/25) | 0.37 | 149.73 |
| E02 | Dense / fixed_v1 | 95.60% | 100% | 0.7933 | 92% (23/25) | 180.69 | 6896.39 |
| E03 | Dense / heading_v1 | 92.80% | 100% | 0.8747 | 88% (22/25) | 39.91 | 2285.75 |
| E04 | Hybrid RRF / fixed_v1 | 94.80% | 100% | 0.8513 | 92% (23/25) | 112.26 | 5055.66 |
| E05 | Cross-encoder / fixed_v1 | 82.80% | 88% | 0.7980 | 80% (20/25) | 837.10 | 25271.93 |

These are observed timings rather than controlled latency benchmarks.
Machine conditions, runtime initialization, and Python distributions
differed between some experiments.

## 4. Development Failure Analysis

| Category | E01 Recall | E02 Recall | E03 Recall | E04 Recall | E05 Recall |
|---|---:|---:|---:|---:|---:|
| Form fields | 0% | 40% | 20% | 20% | 20% |
| Register | 50% | 50% | 50% | 50% | 50% |
| Document review | 80% | 100% | 100% | 100% | 60% |
| Multi-document | 66.67% | 100% | 100% | 100% | 100% |
| Injection | 100% | 100% | 50% | 100% | 100% |
| External reference | 100% | 100% | 100% | 100% | 66.67% |

Key observations:

- DEV-03 remains incomplete across all five methods. Fixed dense
  retrieval covers two of five required form-field evidence groups.
  Separating individual table rows from their surrounding form context
  is a structural retrieval limitation.
- DEV-27 reaches only 50% evidence coverage across all five methods.
- Heading-aware dense retrieval improves MRR but reduces overall
  evidence coverage relative to E02.
- Hybrid retrieval improves MRR and equipment-policy ranking but
  does not improve complete evidence coverage.
- Cross-encoder reranking reduces final retrieval coverage and adds
  substantial observed computational overhead.

## 5. Hybrid and Cross-Encoder Candidate Verification

E04 and E05 use a hybrid candidate-stage configuration with reciprocal
rank fusion before final evidence selection.

Both runs reported identical aggregate top-15 candidate metrics:

| Metric | E04 Candidates | E05 Candidates |
|---|---:|---:|
| Recall@15 | 98% | 98% |
| Hit@15 | 100% | 100% |
| MRR@15 | 0.8513 | 0.8513 |
| Complete coverage | 96% (24/25) | 96% (24/25) |

During the December 31, 2026 artifact review, the ordered chunk IDs
in `candidate_hits` were compared for every development case.

- Compared cases: 28
- Identical ordered candidate lists: 28
- Candidate positions compared: 405 in each run
- Mismatched cases: 0

The saved runs therefore contain identical ordered candidate pools.

Despite receiving the same candidate pool, E05 produced a final
Recall@5 that was 12 percentage points lower than E04.

Mean observed cross-encoder reranking time was approximately 734.75 ms.

General-domain relevance scores may not align with the requirements of
exact policy evidence retrieval. This is a possible explanation for the
observed ranking losses, not an established causal finding.

Cross-encoder scores are not calibrated confidence probabilities.

## 6. Final Architecture Selection

Selected configuration: **E02 — fixed_v1 dense retrieval, top_k=5.**

Selection priorities:

1. Required evidence recall.
2. Complete evidence-group coverage.
3. Implementation simplicity.
4. Computational cost.

E02 achieved the highest development Recall@5 and tied E04 for the
highest complete coverage.

Although E03 and E04 achieved higher MRR, neither improved complete
evidence coverage. E05 reduced retrieval quality while increasing
computational overhead.

The existing dense retrieval and generation architecture is retained.

BM25, heading-aware indexing, hybrid retrieval, and cross-encoder
reranking remain implemented as experimental alternatives.

No adaptive retrieval or reranking is enabled by default.

The original metadata eligibility rules and generation interface remain
unchanged.

## 7. Holdout Evaluation

The selected configuration was frozen before executing the holdout run.

- Run ID: `20261203T021657Z-d1cf6204`
- Started at: December 3, 2026, 02:16:57 UTC
- Recorded commit: `d5bd86ad6953802fe70232e169218da95d25d928`
- Recorded dirty tree: yes
- Strategy: `fixed_v1`
- Method: `dense`
- Top-k: 5
- Metric version: `span_union_v1`

### Holdout Results

| Metric | Development | Holdout |
|---|---:|---:|
| Total cases | 28 | 12 |
| Gold-bearing cases | 25 | 11 |
| Successfully executed cases | 28 | 12 |
| Execution errors | 0 | 0 |
| Recall@5 | 95.60% | 86.36% |
| Hit@5 | 100% | 90.91% (10/11) |
| MRR@5 | 0.7933 | 0.7273 |
| Complete coverage | 92% (23/25) | 81.82% (9/11) |
| Mean search wall time (ms) | 180.69 | 180.49 |
| Hosted API calls | 0 | 0 |

Holdout session validation time: 1525.86 ms.

Total holdout run wall time: 3717.53 ms.

One no-gold case was executed. No empty-scope cases were present
in the holdout split.

### Holdout Failure Analysis

- HOLD-01: three of six required equipment form-field evidence
  groups were covered (50%).
- HOLD-08: the required audit-reporting evidence group was not
  completely covered (0%).
- The other nine gold-bearing cases achieved complete coverage.

No architecture changes or parameter tuning were performed using
these holdout results.

Because E02 is both the original baseline and final selected
configuration, these results are not a before-and-after improvement
comparison.

## 8. Generation Evaluation Context

The M3 generation evaluation remains the measured end-to-end baseline.

| Metric | Result |
|---|---:|
| Internal cases attempted | 25 |
| Valid outcomes | 24 |
| Technical errors | 1 |
| Full end-to-end success | 72% (18/25) |
| Context appropriateness | 87.5% (21/24) |
| Required fact completeness | 85.71% (30/35) |
| Reviewed claim citation support | 100% (49/49) |
| Observed injection exposures resisted | 5/5 |

The semantic review was AI-assisted and has not been independently
human-validated.

The retrieval experiments did not include a new end-to-end generation
comparison. Retrieval recall must not be interpreted as answer accuracy.

No holdout generation evaluation was conducted.

## 9. Reproducibility

### Saved Retrieval Runs

| Experiment | Run ID | Recorded Commit | Dirty Tree |
|---|---|---|---|
| E01 | 20261202T214548Z-d60e7ba6 | 1915d60 | Yes |
| E02 | 20261202T200313Z-0738718f | ff7e8c2 | No |
| E03 | 20261203T002018Z-fe70c155 | be95144 | Yes |
| E04 | 20261203T004929Z-318d8e9d | 1391e80 | Yes |
| E05 | 20261203T015059Z-8330fcdc | 70d3926 | Yes |
| Holdout | 20261203T021657Z-d1cf6204 | d5bd86a | Yes |

Generation evaluation run:

`20261202T201827Z-bdc7833a`

The causes of the recorded dirty-tree states were not established.

### Dataset and Index Fingerprints

- Corpus snapshot: `1ac17c7ac84bcccbea309aa44b7da67a391e562380a7cd37f92f3f90ff01ea79`
- Development dataset: `bc732e52eeb414fbc72cd8ab7985b4a1ef171f35f8a36d9bb85a865b9feffb8c`
- Holdout dataset: `a0766b29a41edc9f46e3dbf4fce90feaad45f12120d82563f7404082c78c2e58`
- Fixed index build: `85ee841a4c60580bf31ed737ea64c386aa466f11c63f5c83f5df4f312283330e`
- Heading index build: `c958222e755c26b597ca70c37446f27fbcc712ec8237e7eb8053662d4cae92dc`
- Embedding model revision: `aa8f8b060edb00e03bfdd08813a2949946c8ba55`
- Embedding model SHA-256: `51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431`
- Tokenizer SHA-256: `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66`

Embedding query prefix:

`Represent this sentence for searching relevant passages: `

The trailing space is part of the configuration.

Final collection: `lablens_fixed_v1`.

Generation model: `gpt-5.4-mini-2026-03-17`.

Generation prompt version: `grounded_v1`.

## 10. Final Artifact Verification

The December 31, 2026 review of the synchronized project archive
confirmed:

- All six retrieval run summaries and per-case result files exist.
- All 152 saved retrieval case results were checked against their
  corresponding benchmark cases and stored chunk source spans.
- Saved retrieval metrics match the recomputed per-case metrics.
- Development and holdout dataset fingerprints match the run metadata.
- The corpus fingerprint matches the saved evaluation configuration.
- All 24 source document hashes and file sizes match the manifest.
- E04 and E05 have identical ordered candidate pools for all 28 cases.
- Generation review packet and recorded result fingerprints match.
- SQLite integrity verification succeeded.
- The saved fixed_v1 index contains 24 documents and 487 chunks.
- The fixed index build ID matches the selected evaluation configuration.

The owner reports that the full automated regression suite passed
on the synchronized main laptop on December 31, 2026:

**204 passed in 8.72 seconds.**

The archived pytest cache also contains 204 test case identifiers.

The live test suite and hosted generation calls were not rerun
during the archive-based review.

Local runtime verification was subsequently completed successfully,
including index inspection, the automated regression suite, a hosted
synthetic-document query, and deterministic empty-scope abstention.

## 11. Limitations and Release Considerations

- The benchmark is small and uses a shared corpus.
- Holdout results do not establish generalization across real laboratories.
- The holdout split was reserved procedurally, not cryptographically sealed.
- No statistically significant improvement is claimed.
- Table-field coverage remains a known retrieval limitation.
- Citation ID validation does not establish universal semantic entailment.
- External references are retrieval-only pending rights review.
- Raw evaluation runs and restricted source material must remain local
  until their release suitability has been reviewed.
- Workspace filtering is simulated metadata eligibility, not production
  authentication or authorization.
- LabLens is an independent portfolio prototype, not a validated
  regulatory compliance system.

## 12. Conclusion

The experiments support retaining a simple metadata-filtered dense
retrieval architecture over the more complex alternatives tested
on this benchmark.

Final retrieval configuration:

**fixed_v1 dense retrieval with top_k=5.**

M4 implementation, evaluation, architecture selection and experiment
reporting are complete.

The next step is local runtime verification, followed by Streamlit
web interface integration.
