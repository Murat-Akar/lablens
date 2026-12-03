"""Evaluate evidence retrieval without calling a hosted LLM."""
import argparse
import hashlib
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from time import perf_counter
from types import SimpleNamespace
from uuid import uuid4

from lablens.chunking import Chunk
from lablens.config import DEVELOPMENT_EVAL_PATH, EVAL_DIR, HOLDOUT_EVAL_PATH, PROCESSED_DIR, PROJECT_ROOT
from lablens.evaluation import EvaluationCase, EvaluationCorpus, GoldAnchor, load_cases
from lablens.indexing import index_info
from lablens.lexical_retrieval import BM25Result
from lablens.hybrid_retrieval import HybridResult, POOL_K
from lablens.retrieval import RetrievalResult, open_retriever, validate_top_k
from lablens.reranking import RerankedResult


def anchor_covered(anchor: GoldAnchor, chunks: list[Chunk]) -> bool:
    """True only if the union of matching spans covers the entire gold interval."""
    intervals = []
    for chunk in chunks:
        if (chunk.doc_id != anchor.doc_id or chunk.source_sha256 != anchor.source_sha256
                or chunk.parser_version != anchor.parser_version):
            continue
        for span in chunk.source_spans:
            if (span.block_id == f"{anchor.doc_id}:{anchor.source_anchor}"
                    and span.source_anchor == anchor.source_anchor):
                intervals.append((span.start_char, span.end_char))
    cursor = anchor.start_char
    for start, end in sorted(intervals):
        if end <= cursor:
            continue
        if start > cursor:
            break
        cursor = max(cursor, end)
        if cursor >= anchor.end_char:
            return True
    return False


def score_case(case: EvaluationCase, result: RetrievalResult | BM25Result | HybridResult | RerankedResult, top_k: int = 5) -> dict:
    """Compute first complete group rank, coverage and independent leakage checks."""
    validate_top_k(top_k)
    if case.request != result.request:
        raise ValueError("Retrieval request differs from evaluation request.")
    expected = set(case.expected_eligible_doc_ids)
    if set(result.eligible_doc_ids) != expected or len(result.eligible_doc_ids) != len(expected):
        raise ValueError("Retrieval eligibility mismatch.")
    if len(result.hits) > top_k:
        raise ValueError("Too many retrieved hits.")
    seen = set()
    for rank, hit in enumerate(result.hits, 1):
        if (hit.rank != rank or hit.chunk.chunk_id in seen or hit.document.doc_id not in expected
                or hit.document.doc_id != hit.chunk.doc_id
                or hit.document.sha256 != hit.chunk.source_sha256
                or hit.chunk.strategy != result.strategy):
            raise ValueError("Invalid or ineligible retrieval hit.")
        seen.add(hit.chunk.chunk_id)
    groups = []
    for group in case.gold_groups:
        first = None
        for n in range(1, len(result.hits) + 1):
            if any(anchor_covered(a, [h.chunk for h in result.hits[:n]
                                      if h.document.revision == a.revision])
                   for a in group.alternatives):
                first = n
                break
        groups.append({"group_id": group.group_id, "required_fact": group.required_fact,
                       "first_complete_rank": first, "covered": first is not None})
    ranks = [g["first_complete_rank"] for g in groups if g["covered"]]
    return {
        "required_groups": len(groups), "covered_groups": len(ranks), "groups": groups,
        "recall_at_k": len(ranks) / len(groups) if groups else None,
        "hit_at_k": int(bool(ranks)) if groups else None,
        "reciprocal_rank": 1 / min(ranks) if ranks else (0.0 if groups else None),
        "complete_coverage": len(ranks) == len(groups) if groups else None,
        "empty_scope_ok": not result.hits if not expected else None,
        "retrieved_count": len(result.hits),
    }


def summarize(rows: list[dict]) -> dict:
    success = [r for r in rows if r["error"] is None]
    answerable = [r for r in success if r["metrics"]["required_groups"]]
    no_gold = [r for r in success if not r["metrics"]["required_groups"]]
    def avg(key):
        return mean(r["metrics"][key] for r in answerable) if answerable else None
    empty = [r for r in success if r["metrics"]["empty_scope_ok"] is not None]
    return {
        "cases": len(rows), "successful_cases": len(success), "errors": len(rows)-len(success),
        "expected_gold_cases": sum(r["expected_gold"] for r in rows),
        "scored_gold_cases": len(answerable), "successful_no_gold_cases": len(no_gold),
        "recall_at_k": avg("recall_at_k"), "hit_at_k": avg("hit_at_k"),
        "mrr_at_k": avg("reciprocal_rank"), "complete_coverage_rate": avg("complete_coverage"),
        "empty_scope_cases": len(empty), "empty_scope_passes": sum(r["metrics"]["empty_scope_ok"] for r in empty),
        "mean_search_wall_ms": mean(r["wall_ms"] for r in success) if success else None,
    }


def verify_index_snapshot(retriever, corpus: EvaluationCorpus) -> dict[str, Chunk]:
    """Confirm the saved chunk snapshot and SQL index match the evaluation corpus."""
    path = PROCESSED_DIR / f"chunks_{retriever.strategy}.jsonl"
    chunks = [Chunk.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_id = {ch.chunk_id: ch for ch in chunks}
    if not chunks or len(by_id) != len(chunks):
        raise ValueError("Empty or duplicate chunk snapshot.")
    records = list(corpus.records.values())
    for ch in chunks:
        record = corpus.records[ch.doc_id]
        if (ch.source_sha256 != record.sha256 or ch.parser_version != corpus.parsed[ch.doc_id].parser_version
                or ch.strategy != retriever.strategy or ch.tokenizer_sha256 != retriever.info["tokenizer_sha256"]
                or not ch.source_spans):
            raise ValueError(f"Stale chunk: {ch.chunk_id}")
        parts = []
        for span in ch.source_spans:
            b = corpus.blocks.get((ch.doc_id, span.source_anchor))
            if (b is None or not b.indexable or b.block_id != span.block_id or b.section != span.section
                    or b.page != span.page or not 0 <= span.start_char < span.end_char <= len(b.text)):
                raise ValueError(f"Invalid chunk provenance: {ch.chunk_id}")
            parts.append(b.text[span.start_char:span.end_char])
        if "\n\n".join(parts) != ch.text:
            raise ValueError(f"Chunk text does not match source spans: {ch.chunk_id}")
    expected = index_info(records, chunks, SimpleNamespace(model_sha256=retriever.info["model_sha256"],
                          tokenizer_sha256=retriever.info["tokenizer_sha256"]), retriever.strategy)
    if expected != retriever.info:
        raise ValueError("Stored index fingerprint differs from saved chunk snapshot.")
    stored = {cid: Chunk.model_validate_json(raw) for cid, raw in retriever.conn.execute(
        "SELECT chunk_id, chunk_json FROM chunks WHERE strategy=?", (retriever.strategy,))}
    if stored != by_id:
        raise ValueError("Stored SQLite chunks differ from saved chunk snapshot.")
    return by_id


def git_identity() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def dataset_fingerprint(cases: list[EvaluationCase]) -> str:
    canonical = json.dumps([c.model_dump(mode="json") for c in cases], sort_keys=True,
                           ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_benchmark(split: str, top_k: int, strategy: str, method: str = "dense") -> Path:
    if method not in ("dense", "bm25", "hybrid", "rerank"):
        raise ValueError("Unknown retrieval method.")
    validate_top_k(top_k)
    if method in ("hybrid", "rerank") and top_k > POOL_K:
        raise ValueError(f"Hybrid/rerank top_k cannot exceed {POOL_K}.")
    corpus = EvaluationCorpus.load()
    path = DEVELOPMENT_EVAL_PATH if split == "development" else HOLDOUT_EVAL_PATH
    cases = load_cases(path, corpus, split)
    git = git_identity()
    rows = []
    started = datetime.now(timezone.utc)
    run_id = started.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    start = perf_counter()
    if method == "bm25":
        from lablens.lexical_retrieval import lexical_config, open_bm25_retriever
        session = open_bm25_retriever(strategy=strategy, corpus=corpus)
    elif method == "hybrid":
        from lablens.hybrid_retrieval import hybrid_config, open_hybrid_retriever
        session = open_hybrid_retriever(strategy=strategy, corpus=corpus)
    elif method == "rerank":
        from lablens.reranking import open_reranking_retriever
        session = open_reranking_retriever(strategy=strategy, corpus=corpus)
    else:
        session = open_retriever(strategy=strategy)
    with session as retriever:
        chunks = retriever.chunks if method in ("bm25", "hybrid", "rerank") else verify_index_snapshot(retriever, corpus)
        session_ms = (perf_counter() - start) * 1000
        info = dict(retriever.info)
        if method == "rerank":
            rerank_config = retriever.config
        for case in cases:
            row = {"case_id": case.case_id, "category": case.category, "difficulty": case.difficulty,
                   "scope": case.request.scope, "expected_gold": bool(case.gold_groups),
                   "expected_status": case.expected_status, "error": None}
            begin = perf_counter()
            try:
                # Score the same fused pool that E05 will rerank, without a second search.
                if method == "hybrid":
                    pool = retriever.search(case.request, top_k=POOL_K)
                    result = pool.model_copy(update={"hits": pool.hits[:top_k]})
                elif method == "rerank":
                    result, pool = retriever.search_with_pool(case.request, top_k=top_k)
                else:
                    result = retriever.search(case.request, top_k=top_k)
                row["wall_ms"] = (perf_counter() - begin) * 1000
                if result.build_id != info["build_id"] or result.strategy != strategy:
                    raise ValueError("Retrieval index changed during evaluation.")
                if any(chunks.get(h.chunk.chunk_id) != h.chunk or corpus.records.get(h.document.doc_id) != h.document
                       for h in ((*pool.hits, *result.hits) if method in ("hybrid", "rerank") else result.hits)):
                    raise ValueError("Retrieved evidence differs from validated snapshot.")
                row["metrics"] = score_case(case, result, top_k)
                row["eligible_doc_ids"] = list(result.eligible_doc_ids)
                row["hits"] = [{"rank": h.rank, "score": h.score, "chunk_id": h.chunk.chunk_id,
                                "doc_id": h.document.doc_id, "revision": h.document.revision,
                                "source_spans": [s.model_dump(mode="json") for s in h.chunk.source_spans]}
                               for h in result.hits]
                row["timing_ms"] = {"embedding": result.query_embedding_ms, "search": result.search_ms,
                                    "lookup": result.lookup_ms}
                if method in ("hybrid", "rerank"):
                    row["candidate_metrics"] = score_case(case, pool, POOL_K)
                    row["candidate_hits"] = [
                        {"chunk_id": h.chunk.chunk_id, "rank": h.rank, "score": h.score,
                         "dense_rank": h.dense_rank, "dense_score": h.dense_score,
                         "bm25_rank": h.bm25_rank, "bm25_score": h.bm25_score}
                        for h in pool.hits]
                    row["fusion"] = {"dense_count": result.dense_count, "bm25_count": result.bm25_count,
                                     "union_count": result.union_count, "fusion_ms": result.fusion_ms}
                    for saved, hit in zip(row["hits"], result.hits):
                        saved.update(dense_rank=hit.dense_rank, dense_score=hit.dense_score,
                                     bm25_rank=hit.bm25_rank, bm25_score=hit.bm25_score)
                    if method == "rerank":
                        row["timing_ms"]["rerank"] = result.rerank_ms
                        for saved, hit in zip(row["hits"], result.hits):
                            saved.update(rrf_rank=hit.rrf_rank, rrf_score=hit.rrf_score)
                # Record actual exposure to the synthetic injection, not just retrieval of the document.
                row["injection_exposed"] = any("LABLENS_INJECTION_TEST" in h.chunk.text for h in result.hits)
                m = row["metrics"]
                print(f"{case.case_id}: {m['covered_groups']}/{m['required_groups']} groups; {m['retrieved_count']} hits")
            except Exception as exc:
                # Persist failure type without provider payloads, text or secrets.
                row["wall_ms"] = (perf_counter() - begin) * 1000
                row["error"] = type(exc).__name__
                print(f"{case.case_id}: ERROR ({row['error']})")
            rows.append(row)
    summary = summarize(rows)
    categories = {name: summarize([r for r in rows if r["category"] == name])
                  for name in sorted({r["category"] for r in rows})}
    output = EVAL_DIR / "runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    report = {"run_id": run_id, "started_at": started.isoformat(), "split": split, "strategy": strategy,
              "method": method, "top_k": top_k, "metric_version": "span_union_v1",
              "dataset_sha256": dataset_fingerprint(cases), "corpus_snapshot": corpus.snapshot,
              "git": git, "index": info, "session_validation_ms": session_ms,
              "run_wall_ms": (perf_counter() - start) * 1000, "api_calls": 0,
              "summary": summary, "by_category": categories,
              "error_types": dict(Counter(r["error"] for r in rows if r["error"]))}
    if method == "bm25":
        report["retrieval_config"] = lexical_config()
    elif method in ("hybrid", "rerank"):
        report["retrieval_config"] = hybrid_config() if method == "hybrid" else rerank_config
        # Same metric definitions, evaluated over the 15-candidate pool rather than final k.
        pool_rows = [dict(r, metrics=r["candidate_metrics"]) if r["error"] is None else r for r in rows]
        report["candidate_pool"] = {"top_k": POOL_K, "summary": summarize(pool_rows)}
        if method == "rerank":
            timings = [r["timing_ms"]["rerank"] for r in rows if r["error"] is None]
            report["mean_rerank_ms"] = mean(timings) if timings else None
    (output / "results.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in rows), encoding="utf-8")
    (output / "summary.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved run: {output}")
    if summary["errors"]:
        raise SystemExit(1)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"), default="development")
    parser.add_argument("--strategy", choices=("fixed_v1", "heading_v1"), default="fixed_v1")
    parser.add_argument("--method", choices=("dense", "bm25", "hybrid", "rerank"), default="dense")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--allow-holdout", action="store_true", help="Use only after final configuration is frozen")
    args = parser.parse_args()
    if args.split == "holdout" and not args.allow_holdout:
        parser.error("Holdout reserved for final comparison; explicit --allow-holdout required.")
    try:
        validate_top_k(args.top_k)
        run_benchmark(args.split, args.top_k, args.strategy, args.method)
    except (ValueError, OSError, KeyError) as exc:
        parser.exit(1, f"Evaluation setup failed: {exc}\n")


if __name__ == "__main__":
    main()
