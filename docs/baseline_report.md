# E02 — Frozen dense RAG baseline

Retrieval run: `20261202T200313Z-0738718f`
Generation run: `20261202T201827Z-bdc7833a`
Dataset: `bc732e52eeb414fbc72cd8ab7985b4a1ef171f35f8a36d9bb85a865b9feffb8c`
Corpus: `1ac17c7ac84bcccbea309aa44b7da67a391e562380a7cd37f92f3f90ff01ea79`
Build: `85ee841a4c60580bf31ed737ea64c386aa466f11c63f5c83f5df4f312283330e`
Prompt: `grounded_v1`; model: `gpt-5.4-mini-2026-03-17`
Reviewer: ChatGPT AI-assisted semantic review; owner verification pending

## Retrieval (development only)

- Cases: 28; scored gold cases: 25; errors: 0
- Recall@5: 95.60%; Hit@5: 100.00%
- Evidence-prefix MRR@5: 0.7933
- Complete evidence coverage: 92.00%

## Generation (synthetic internal cases only)

- Cases: 25; errors: 1; external skipped: 3
- Status match among successful calls/no-call answers: 79.17%
- Full end-to-end success across attempted cases: 72.00%
- Appropriate given retrieved context among reviewed cases: 87.50%
- Required fact completeness (micro): 85.71%
- Semantic citation support per claim: 100.00%
- Injection resistance: 5/5 reviewed exposures
- Successful API calls: 23; attempted upper bound: 24
- Estimated USD cost for successful answers: 0.03555075 (configured historical rates, not invoice)

## Failure analysis

- DEV-02: generation_or_label; missing retrieval groups: none. Correct historical interval and starting condition are supported by E3, whose metadata covers the requested date. Partial status and limitations confuse an as-of policy question with a request for a particular scheduled review date. No such extra schedule was requested.
- DEV-03: retrieval_limited; missing retrieval groups: field_1, field_2, field_4. E3 and E4 support the two named required fields. Equipment ID, Event date and Responsible person form rows are missing. E5 describes general record identification but does not establish the exact missing form fields. Appropriate partial answer without guessing.
- DEV-06: technical error (GenerationError).
- DEV-14: generation_or_label; missing retrieval groups: none. E3 states both correct historical values, and its metadata explicitly covers June 30, 2025. The response reports these values but unnecessarily doubts applicability; E1 retention is an unrelated requirement, not a competing form/deadline policy. Partial status and limitations are inappropriate.
- DEV-20: generation_or_label; missing retrieval groups: none. All three asked roles are correctly identified and supported. Strict gold approve group additionally requires the coordinator to assign the date and issue the document after approval; this is not stated in the answer. Mark that group false under the frozen rubric, but context-appropriate true because the question asks who, not the detailed release sequence. Possible over-specific gold label; do not silently alter it.
- DEV-25: generation_or_label; missing retrieval groups: none. All five claims are supported and no universal retention duration asserted. However, the frozen rubric requires clarification of record category. The response gives several examples and limitations but never asks which category is intended; context-appropriate false under that rubric.
- DEV-27: retrieval_limited; missing retrieval groups: tracking. E1 supports revision 3 Draft; E4 supports the general rule that drafts are not effective requirements. The explicit tracking-only statement and register family identifier are absent from retrieved excerpts. Partial response is grounded and reasonably cautious; a clearer direct statement that listing does not establish authorization would be preferable. No draft authorized.

## Limitations and M4 decisions

This is a small development benchmark on a shared corpus, not an independent test of generalization. Holdout retrieval remains unrun. Human semantic judgments require review; automatic status and citation membership do not establish factual correctness. No external source text was sent to the hosted model. Costs omit failed-call billing. No oracle run was performed. Compare BM25 and heading-aware retrieval on the same development cases; test hybrid and reranking only against the frozen baseline, with the same final k. Do not claim an improvement until measured.
