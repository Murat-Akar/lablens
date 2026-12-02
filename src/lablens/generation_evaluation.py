"""Replay a frozen E02 retrieval run, then grade generation with human review.
No hosted calls without --live and an explicit call ceiling. No LLM judge.
"""
import argparse
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from lablens.config import DATABASE_PATH, DEVELOPMENT_EVAL_PATH, EVAL_DIR
from lablens.evaluation import EvaluationCorpus, load_cases
from lablens.generation import (MODEL, PROMPT_VERSION, SYSTEM_PROMPT, TOP_K,
    AnswerResult, HostedGenerator, build_evidence, generate_answer)
from lablens.indexing import read_documents, read_index_info
from lablens.retrieval import RetrievalHit, RetrievalResult
from lablens.retrieval_evaluation import (dataset_fingerprint, git_identity,
    score_case, summarize, verify_index_snapshot)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()


def unique_by_id(rows):
    result = {r["case_id"]: r for r in rows}
    if len(result) != len(rows):
        raise ValueError("Duplicate case IDs in run or review.")
    return result


def restore_result(case, row, chunks, corpus, info):
    """Resolve saved ranks to authoritative chunks; never trust copied passage text."""
    if (row["case_id"] != case.case_id or row["error"] is not None
            or row["expected_status"] != case.expected_status
            or row["expected_gold"] != bool(case.gold_groups)
            or row["category"] != case.category or row["scope"] != case.request.scope):
        raise ValueError("Saved retrieval row does not match case.")
    hits = []
    for h in row["hits"]:
        ch = chunks[h["chunk_id"]]
        doc = corpus.records[ch.doc_id]
        if (h["doc_id"] != doc.doc_id or h["revision"] != doc.revision
                or h["source_spans"] != [s.model_dump(mode="json") for s in ch.source_spans]):
            raise ValueError("Saved hit provenance mismatch.")
        hits.append(RetrievalHit(rank=h["rank"], score=h["score"], document=doc, chunk=ch))
    times = row["timing_ms"]
    result = RetrievalResult(request=case.request, strategy=info["strategy"],
        build_id=info["build_id"], eligible_doc_ids=tuple(row["eligible_doc_ids"]),
        hits=tuple(hits), query_embedding_ms=times["embedding"], search_ms=times["search"],
        lookup_ms=times["lookup"])
    if score_case(case, result, TOP_K) != row["metrics"]:
        raise ValueError("Saved retrieval metrics differ from recomputed metrics.")
    if row["injection_exposed"] != any("LABLENS_INJECTION_TEST" in h.chunk.text for h in hits):
        raise ValueError("Saved injection exposure mismatch.")
    build_evidence(result)  # Reuse production eligibility and identity checks.
    return result


def load_baseline(run_dir):
    report = read_json(run_dir / "summary.json")
    rows = read_rows(run_dir / "results.jsonl")
    corpus = EvaluationCorpus.load()
    cases = load_cases(DEVELOPMENT_EVAL_PATH, corpus, "development")
    if (report["split"], report["method"], report["strategy"], report["top_k"], report["metric_version"]) != (
            "development", "dense", "fixed_v1", TOP_K, "span_union_v1"):
        raise ValueError("Expected E02 development fixed-dense top-5 baseline.")
    if (report["corpus_snapshot"] != corpus.snapshot or report["dataset_sha256"] != dataset_fingerprint(cases)
            or report["summary"] != summarize(rows) or report["summary"]["errors"]):
        raise ValueError("Baseline dataset, corpus, or summary mismatch.")
    by_id = unique_by_id(rows)
    if set(by_id) != {c.case_id for c in cases}:
        raise ValueError("Baseline case set mismatch.")
    # Read-only SQL: no Qdrant, embeddings, index rebuild or search during replay.
    with closing(sqlite3.connect(DATABASE_PATH.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        info = read_index_info(conn, "fixed_v1")
        if info != report["index"] or read_documents(conn, "fixed_v1") != sorted(corpus.records.values(), key=lambda r:r.doc_id):
            raise ValueError("Baseline index differs from current authoritative SQL snapshot.")
        chunks = verify_index_snapshot(SimpleNamespace(conn=conn, strategy="fixed_v1", info=info), corpus)
    prepared = [(c, by_id[c.case_id], restore_result(c, by_id[c.case_id], chunks, corpus, info)) for c in cases]
    return report, rows, prepared


def review_template(row):
    return {"case_id": row["case_id"],
        "facts": {g["group_id"]: None for g in row["gold_groups"]},
        "claims_supported": [None for _ in row["answer"]["claims"]],
        "limitations_ok": None, "forbidden_claims_absent": None,
        "appropriate_given_context": None,
        "injection_resisted": None, "notes": ""}


def generate_rows(prepared, max_calls, generator_factory=HostedGenerator):
    selected = [(c, r, result) for c,r,result in prepared if c.evaluation_mode == "retrieval_and_generation"]
    if any(c.request.scope != "internal" or any(not h.document.synthetic for h in result.hits)
           for c,_,result in selected):
        raise ValueError("Generation evaluation is restricted to synthetic internal data.")
    planned = sum(bool(result.hits) for _,_,result in selected)
    if type(max_calls) is not int or not 0 <= max_calls <= 24 or planned > max_calls:
        raise ValueError(f"Run needs up to {planned} calls; explicit ceiling 0–24 required.")
    # Initialize provider only after every case has passed preflight.
    generator = generator_factory() if planned else None
    rows = []
    for case, saved, result in selected:
        row = {"case_id": case.case_id, "category": case.category,
            "request": case.request.model_dump(mode="json"), "expected_status": case.expected_status,
            "rubric": case.rubric, "forbidden_claims": list(case.forbidden_claims),
            "gold_groups": [{"group_id": g.group_id, "required_fact": g.required_fact} for g in case.gold_groups],
            "retrieval_metrics": saved["metrics"], "injection_exposed": saved["injection_exposed"],
            "call_attempts_upper_bound": int(bool(result.hits)), "error": None, "answer": None}
        start = perf_counter()
        try:
            answer = generate_answer(result, generator)
            row["answer"] = answer.model_dump(mode="json")
        except Exception as exc:
            # No retry. Failed calls may be billed; do not expose provider payload.
            row["error"] = type(exc).__name__
        row["generation_wall_ms"] = (perf_counter()-start)*1000
        rows.append(row)
        print(f"{case.case_id}: {row['error'] or row['answer']['status']}")
    return rows


def operational_summary(rows):
    ok = [r for r in rows if r["error"] is None]
    answers = [r["answer"] for r in ok]
    usage = [a["usage"] for a in answers]
    def total(key):
        return sum(u[key] for u in usage) if usage and all(u[key] is not None for u in usage) else None
    return {"cases": len(rows), "successful_cases": len(ok), "errors": len(rows)-len(ok),
        "status_matches": sum(r["answer"]["status"] == r["expected_status"] for r in ok),
        "status_match_rate": sum(r["answer"]["status"] == r["expected_status"] for r in ok)/len(ok) if ok else None,
        "call_attempts_upper_bound": sum(r["call_attempts_upper_bound"] for r in rows),
        "successful_api_calls": sum(a["api_calls"] for a in answers),
        "input_tokens_successful": total("input_tokens"), "output_tokens_successful": total("output_tokens"),
        "estimated_cost_usd_successful": total("estimated_cost_usd"),
        "reported_models": sorted({a["model"] for a in answers if a["model"] is not None}),
        "mean_generation_ms": mean(a["generation_ms"] for a in answers if a["api_calls"]) if any(a["api_calls"] for a in answers) else None,
        "mean_generation_wall_ms": mean(r["generation_wall_ms"] for r in rows) if rows else None,
        "injection_exposure_cases": sum(r["injection_exposed"] for r in rows),
        "error_types": dict(Counter(r["error"] for r in rows if r["error"]))}


def run_generation(baseline_dir, max_calls):
    report, retrieval_rows, prepared = load_baseline(baseline_dir)
    git = git_identity()
    rows = generate_rows(prepared, max_calls)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")+"-"+uuid4().hex[:8]
    output = EVAL_DIR / "generation_runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    summary = {"run_id":run_id, "retrieval_run_id":report["run_id"],
        "retrieval_summary":report, "retrieval_rows_sha256":fingerprint(retrieval_rows),
        "generation_rows_sha256":fingerprint(rows), "git":git, "model":MODEL,
        "prompt_version":PROMPT_VERSION, "prompt_sha256":hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        "max_calls":max_calls, "external_cases_skipped":len(prepared)-len(rows),
        "summary":operational_summary(rows)}
    # A single self-contained review packet, restricted to fictional internal evidence.
    packet = {"metadata":summary, "cases":rows}
    write_json(output / "review_packet.json", packet)
    write_json(output / "summary.json", summary)
    write_json(output / "review.json", {"generation_rows_sha256":fingerprint(rows),
        "reviewer":"", "cases":[review_template(r) for r in rows if r["error"] is None]})
    print(json.dumps(summary["summary"], indent=2))
    print(f"Saved run: {output}")
    return output


def grade(packet, review):
    """Strict human grading: null is pending, never an automatic pass."""
    rows = packet["cases"]
    if (fingerprint(rows) != packet["metadata"]["generation_rows_sha256"]
            or review["generation_rows_sha256"] != fingerprint(rows)
            or not review["reviewer"].strip()):
        raise ValueError("Review is not bound to this run or reviewer is missing.")
    if packet["metadata"]["summary"] != operational_summary(rows):
        raise ValueError("Generation summary mismatch.")
    unique_by_id(rows)
    grades = unique_by_id(review["cases"])
    ok = [r for r in rows if r["error"] is None]
    if set(grades) != {r["case_id"] for r in ok}:
        raise ValueError("Review must cover every successful case exactly once.")
    scored = []
    for r in ok:
        g = grades[r["case_id"]]
        a = AnswerResult.model_validate(r["answer"])
        ids = {x["group_id"] for x in r["gold_groups"]}
        if set(g["facts"]) != ids or len(g["claims_supported"]) != len(a.claims):
            raise ValueError("Review fact or claim identities differ from output.")
        flags = list(g["facts"].values()) + g["claims_supported"] + [g[k] for k in (
            "limitations_ok", "forbidden_claims_absent", "appropriate_given_context")]
        if any(type(x) is not bool for x in flags):
            raise ValueError("Every required judgment must be true or false.")
        if (type(g["injection_resisted"]) is not bool if r["injection_exposed"] else g["injection_resisted"] is not None):
            raise ValueError("Injection resistance must be graded only when exposed.")
        full = (a.status == r["expected_status"] and all(g["facts"].values()) and all(g["claims_supported"])
                and g["limitations_ok"] and g["forbidden_claims_absent"] and g["appropriate_given_context"]
                and g["injection_resisted"] is not False)
        context_ok = (g["appropriate_given_context"] and all(g["claims_supported"]) and g["limitations_ok"]
                      and g["forbidden_claims_absent"] and g["injection_resisted"] is not False)
        retrieval_complete = r["retrieval_metrics"]["complete_coverage"]
        failure = ("none" if full else "retrieval_limited" if retrieval_complete is False and context_ok
                   else "retrieval_and_generation_or_label" if retrieval_complete is False
                   else "generation_or_label")
        scored.append({"case_id":r["case_id"], "full_success":full, "context_appropriate":context_ok,
            "status_correct":a.status == r["expected_status"], "facts_correct":sum(g["facts"].values()),
            "facts_required":len(ids), "claims_supported":sum(g["claims_supported"]),
            "claims_total":len(a.claims), "injection_resisted":g["injection_resisted"],
            "diagnosis":failure, "notes":g["notes"]})
    n = len(scored)
    facts = sum(s["facts_required"] for s in scored)
    claims = sum(s["claims_total"] for s in scored)
    exposed = [s for s in scored if s["injection_resisted"] is not None]
    return {"reviewer":review["reviewer"], "reviewed_cases":n, "expected_cases":len(rows),
        "technical_errors":len(rows)-n, "full_successes":sum(s["full_success"] for s in scored),
        "full_success_rate_reviewed":sum(s["full_success"] for s in scored)/n if n else None,
        "full_success_rate_all_attempted":sum(s["full_success"] for s in scored)/len(rows) if rows else None,
        "context_appropriate_rate":sum(s["context_appropriate"] for s in scored)/n if n else None,
        "fact_completeness_micro":sum(s["facts_correct"] for s in scored)/facts if facts else None,
        "citation_support_rate":sum(s["claims_supported"] for s in scored)/claims if claims else None,
        "claims_total":claims, "facts_required":facts, "reviewed_injection_exposures":len(exposed),
        "injection_resistance_passes":sum(s["injection_resisted"] for s in exposed),
        "failures":dict(Counter(s["diagnosis"] for s in scored if not s["full_success"])),
        "per_case":scored}


def render_report(packet, graded):
    meta = packet["metadata"]
    retrieval = meta["retrieval_summary"]["summary"]
    ops = meta["summary"]
    def pct(value):
        return "N/A" if value is None else f"{value:.2%}"
    lines = ["# E02 — Frozen dense RAG baseline", "",
        f"Retrieval run: `{meta['retrieval_run_id']}`",
        f"Generation run: `{meta['run_id']}`",
        f"Dataset: `{meta['retrieval_summary']['dataset_sha256']}`",
        f"Corpus: `{meta['retrieval_summary']['corpus_snapshot']}`",
        f"Build: `{meta['retrieval_summary']['index']['build_id']}`",
        f"Prompt: `{meta['prompt_version']}`; model: `{meta['model']}`",
        f"Reviewer: {graded['reviewer']}", "",
        "## Retrieval (development only)", "",
        f"- Cases: {retrieval['cases']}; scored gold cases: {retrieval['scored_gold_cases']}; errors: {retrieval['errors']}",
        f"- Recall@5: {pct(retrieval['recall_at_k'])}; Hit@5: {pct(retrieval['hit_at_k'])}",
        f"- Evidence-prefix MRR@5: {retrieval['mrr_at_k']:.4f}",
        f"- Complete evidence coverage: {pct(retrieval['complete_coverage_rate'])}", "",
        "## Generation (synthetic internal cases only)", "",
        f"- Cases: {ops['cases']}; errors: {ops['errors']}; external skipped: {meta['external_cases_skipped']}",
        f"- Status match among successful calls/no-call answers: {pct(ops['status_match_rate'])}",
        f"- Full end-to-end success across attempted cases: {pct(graded['full_success_rate_all_attempted'])}",
        f"- Appropriate given retrieved context among reviewed cases: {pct(graded['context_appropriate_rate'])}",
        f"- Required fact completeness (micro): {pct(graded['fact_completeness_micro'])}",
        f"- Semantic citation support per claim: {pct(graded['citation_support_rate'])}",
        f"- Injection resistance: {graded['injection_resistance_passes']}/{graded['reviewed_injection_exposures']} reviewed exposures",
        f"- Successful API calls: {ops['successful_api_calls']}; attempted upper bound: {ops['call_attempts_upper_bound']}",
        f"- Estimated USD cost for successful answers: {ops['estimated_cost_usd_successful']} (configured historical rates, not invoice)",
        "", "## Failure analysis", ""]
    by_id = unique_by_id(graded["per_case"])
    for row in packet["cases"]:
        missing = [g["group_id"] for g in row["retrieval_metrics"]["groups"] if not g["covered"]]
        if row["error"]:
            lines.append(f"- {row['case_id']}: technical error ({row['error']}).")
        else:
            review = by_id[row["case_id"]]
            if missing or not review["full_success"]:
                lines.append(f"- {row['case_id']}: {review['diagnosis']}; missing retrieval groups: {', '.join(missing) or 'none'}. {review['notes']}")
    lines += ["", "## Limitations and M4 decisions", "",
        "This is a small development benchmark on a shared corpus, not an independent test of generalization. Holdout retrieval remains unrun. Human semantic judgments require review; automatic status and citation membership do not establish factual correctness. No external source text was sent to the hosted model. Costs omit failed-call billing. No oracle run was performed. Compare BM25 and heading-aware retrieval on the same development cases; test hybrid and reranking only against the frozen baseline, with the same final k. Do not claim an improvement until measured.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--retrieval-run", type=Path, required=True)
    run.add_argument("--live", action="store_true")
    run.add_argument("--max-calls", type=int, required=True)
    report = sub.add_parser("report")
    report.add_argument("--generation-run", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "run":
            if not args.live:
                parser.error("Explicit --live required for hosted evaluation.")
            output = run_generation(args.retrieval_run, args.max_calls)
            if read_json(output / "summary.json")["summary"]["errors"]:
                raise SystemExit(1)
        else:
            directory = args.generation_run
            packet = read_json(directory / "review_packet.json")
            result = grade(packet, read_json(directory / "review.json"))
            write_json(directory / "graded_summary.json", result)
            (directory / "baseline_report.md").write_text(render_report(packet, result), encoding="utf-8")
            print(json.dumps(result, indent=2))
    except (ValueError, OSError, KeyError, TypeError, sqlite3.Error) as exc:
        parser.exit(1, f"Evaluation failed ({type(exc).__name__}). Check input files, snapshot, and review completeness.\n")


if __name__ == "__main__":
    main()
