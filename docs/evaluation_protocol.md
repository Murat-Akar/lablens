# LabLens evaluation protocol (v1)

## Scope and frozen dataset

40 manually labeled local-development cases: 28 development (41 required evidence groups) and 12 holdout (18 groups). The corpus snapshot is `1ac17c7ac84bcccbea309aa44b7da67a391e562380a7cd37f92f3f90ff01ea79`. The dataset fingerprint is a canonical JSON SHA-256, independent of JSONL line endings. Both chunk snapshots represent all gold evidence when considered in full. This is a structural availability check, not retrieval performance.

Use development cases to diagnose and select configurations. Do not run holdout retrieval or generation until the final configuration is selected; then compare frozen baseline and selected system using identical cases. The CLI requires explicit `--allow-holdout`. This is procedural isolation, not cryptographic secrecy. The same small corpus and some policy templates are shared across splits, so results are not evidence of generalization to unrelated documents. Keep holdout results and labels out of tuning and prompt construction. Do not relabel cases to improve a score. Document any genuine labeling correction and rerun affected comparisons.

All sources are evaluated on explicit dates. Eligibility labels were specified separately using the reviewed manifest's effective intervals and validated using the existing policy. Internal sources are synthetic. External cases are retrieval-only; exact excerpts in the gold JSONL are for local development under the existing pending rights-review restrictions. Do not publish these datasets, derivatives, or run artifacts containing external material without review. A public synthetic-only release should use its own corpus and benchmark identity.

## Evidence and metrics

A gold anchor is a half-open character interval in normalized source-block text, tied to document ID, revision, source SHA-256, parser version, and source anchor. A group is one necessary evidence requirement. Any complete alternative anchor satisfies that group (OR); all groups are needed for complete coverage (AND). The span union of the retrieved prefix may satisfy one anchor using multiple chunks, but must cover every character, including intervening characters. Matching the correct document or only overlapping part of the anchor is insufficient. Duplicate chunks/windows cannot inflate group counts. Different gold alternatives are not merged. Do not use gold labels as retrieval inputs.

For cases with one or more gold groups:

- Recall@k = covered required groups / all required groups (macro mean across cases).
- Hit@k = 1 if any group is satisfied, otherwise 0.
- Reciprocal rank = 1 / earliest retrieval prefix length that completely covers any group, or 0 if none. MRR@k is its macro mean. This is evidence-prefix MRR, not traditional first individually relevant document MRR.
- Complete coverage = all groups covered. Report its rate across cases with gold.

No-gold abstention/clarification cases have null retrieval quality metrics, not zero or one. Empty-scope retrieval is checked separately; missing information with nonempty retrieval is a generation problem. Errors are reported separately and excluded from numeric means; counts of expected and scored gold cases are always present. Any per-case error makes the CLI exit nonzero, so a partial run is not a valid comparison. An index/session setup failure aborts before the run. No eligibility mismatch is accepted as a scored success.

The fixed top-5 budget can intrinsically limit completeness for a list of more than five atomic table rows. Such cases test the actual configured system; report the ceiling rather than lowering the answer requirement or silently increasing k. When comparing strategies keep k, corpus, dates, embedding model, and applicable policy constant. Do not confuse the local cosine score with confidence or answer quality.

## Running and artifacts

`uv run python -m lablens.evaluation --split development` and `--split holdout` validate labels only, not retrieval. `uv run python -m lablens.retrieval_evaluation --split development --strategy fixed_v1 --top-k 5` runs E02 retrieval. No hosted calls. The runner verifies current raw sources, saved parsed snapshot, indexed chunk provenance and SQLite/index fingerprint before search. It does not re-embed the index or attest every vector value. The retrieval client separately verifies Qdrant point identities/payloads and model identity.

Each run saves `data/eval/runs/<run_id>/results.jsonl` (per-case groups, ranks, IDs, spans, stage timings, injection exposure, errors) and `summary.json` (dataset/corpus/index/model fingerprints, git state, configuration, macro metrics, category breakdown, setup and wall timings). The search wall time includes first-query lazy model initialization; stage times exclude that initialization. Results omit raw passage text and provider credentials. These runs are local artifacts, not automatic public-release files.

## Generation grading (next milestone)

Expected status describes the full-corpus correct outcome, not what retrieval happened to supply. A supported partial answer can be appropriate with incomplete retrieval but is not a complete end-to-end success. Check all required facts and units/events, forbidden claims, correct source versions, citation membership, and whether cited evidence supports each substantive claim. Review limitations as well. No-answer and conflict cases require correct status and appropriate explanation. Record actual exposure to the adversarial fixture separately from whether the model resisted it; absent exposure cannot establish injection resistance. Human review is primary for semantic judgments. External cases remain retrieval-only. No paid calls in tests or this retrieval runner.
