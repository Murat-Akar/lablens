"""Metadata-filtered dense + BM25 retrieval with reciprocal rank fusion."""
import argparse
import math
from contextlib import contextmanager
from datetime import date
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from lablens.chunking import Chunk
from lablens.evaluation import EvaluationCorpus
from lablens.lexical_retrieval import lexical_config, open_bm25_retriever
from lablens.metadata import eligible_documents
from lablens.retrieval import TOP_K, open_retriever, validate_top_k
from lablens.schemas import AskRequest, DocumentRecord

BRANCH_K = 15
POOL_K = 15
RRF_CONSTANT = 60


def hybrid_config():
    return {"algorithm": "rrf_v1", "rrf_constant": RRF_CONSTANT,
            "dense_top_k": BRANCH_K, "bm25_top_k": BRANCH_K,
            "fused_pool_k": POOL_K, "branch_weights": {"dense": 1, "bm25": 1},
            "deduplicate_by": "chunk_id", "tie_break": "chunk_id_ascending",
            "bm25": lexical_config()}


class HybridHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: int = Field(ge=1)
    score: float = Field(gt=0, allow_inf_nan=False)
    document: DocumentRecord
    chunk: Chunk
    dense_rank: int | None = Field(default=None, ge=1, le=BRANCH_K)
    dense_score: float | None = Field(default=None, ge=-1, le=1, allow_inf_nan=False)
    bm25_rank: int | None = Field(default=None, ge=1, le=BRANCH_K)
    bm25_score: float | None = Field(default=None, gt=0, allow_inf_nan=False)


class HybridResult(BaseModel):
    """RRF scores are not cosine similarities or probabilities."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    request: AskRequest
    strategy: str
    build_id: str
    eligible_doc_ids: tuple[str, ...]
    hits: tuple[HybridHit, ...]
    query_embedding_ms: float = Field(ge=0)
    search_ms: float = Field(ge=0)
    lookup_ms: float = Field(ge=0)
    fusion_ms: float = Field(ge=0)
    dense_count: int = Field(ge=0, le=BRANCH_K)
    bm25_count: int = Field(ge=0, le=BRANCH_K)
    union_count: int = Field(ge=0, le=2*BRANCH_K)


class HybridRetriever:
    """Both branches must use the same verified strategy and corpus snapshot."""
    def __init__(self, dense, bm25):
        if (dense.strategy != bm25.strategy or dense.info != bm25.info
                or tuple(dense.documents) != tuple(bm25.documents)):
            raise ValueError("Hybrid branches have incompatible index snapshots.")
        self.dense = dense
        self.bm25 = bm25
        self.strategy = dense.strategy
        self.info = dict(dense.info)
        self.documents = tuple(dense.documents)
        self.chunks = bm25.chunks

    def _validate_branch(self, result, request, eligible, name):
        if (result.request != request or result.strategy != self.strategy
                or result.build_id != self.info["build_id"]
                or result.eligible_doc_ids != tuple(sorted(eligible))
                or len(result.hits) > BRANCH_K):
            raise ValueError(f"Invalid {name} branch identity or eligibility.")
        seen = set()
        for rank, hit in enumerate(result.hits, 1):
            cid = hit.chunk.chunk_id
            if (hit.rank != rank or cid in seen
                    or eligible.get(hit.document.doc_id) != hit.document
                    or self.chunks.get(cid) != hit.chunk
                    or hit.chunk.doc_id != hit.document.doc_id
                    or hit.chunk.strategy != self.strategy
                    or not math.isfinite(hit.score)
                    or (name == "dense" and not -1 <= hit.score <= 1)
                    or (name == "bm25" and hit.score <= 0)):
                raise ValueError(f"Invalid or ineligible {name} hit.")
            seen.add(cid)

    def search(self, request: AskRequest, top_k: int = TOP_K) -> HybridResult:
        validate_top_k(top_k)
        if top_k > POOL_K:
            raise ValueError(f"Hybrid top_k cannot exceed {POOL_K}.")
        eligible = {d.doc_id: d for d in eligible_documents(self.documents, request)}
        base = dict(request=request, strategy=self.strategy, build_id=self.info["build_id"],
                    eligible_doc_ids=tuple(sorted(eligible)))
        if not eligible:
            return HybridResult(**base, hits=(), query_embedding_ms=0, search_ms=0,
                                lookup_ms=0, fusion_ms=0, dense_count=0, bm25_count=0, union_count=0)
        # Branches independently prefilter before ranking; never silently fall back on error.
        dense = self.dense.search(request, top_k=BRANCH_K)
        bm25 = self.bm25.search(request, top_k=BRANCH_K)
        start = perf_counter()
        self._validate_branch(dense, request, eligible, "dense")
        self._validate_branch(bm25, request, eligible, "bm25")
        d = {h.chunk.chunk_id: h for h in dense.hits}
        b = {h.chunk.chunk_id: h for h in bm25.hits}
        scores = {cid: (1/(RRF_CONSTANT+d[cid].rank) if cid in d else 0)
                        + (1/(RRF_CONSTANT+b[cid].rank) if cid in b else 0)
                  for cid in d.keys() | b.keys()}
        ranked = sorted(scores, key=lambda cid: (-scores[cid], cid))[:POOL_K]
        hits = []
        for rank, cid in enumerate(ranked[:top_k], 1):
            dh, bh = d.get(cid), b.get(cid)
            source = dh if dh is not None else bh
            hits.append(HybridHit(rank=rank, score=scores[cid], document=source.document,
                                  chunk=source.chunk, dense_rank=dh.rank if dh else None,
                                  dense_score=dh.score if dh else None,
                                  bm25_rank=bh.rank if bh else None,
                                  bm25_score=bh.score if bh else None))
        fusion_ms = (perf_counter()-start)*1000
        return HybridResult(**base, hits=tuple(hits), query_embedding_ms=dense.query_embedding_ms,
                            search_ms=dense.search_ms+bm25.search_ms+fusion_ms,
                            lookup_ms=dense.lookup_ms+bm25.lookup_ms,
                            fusion_ms=fusion_ms, dense_count=len(d), bm25_count=len(b), union_count=len(scores))


@contextmanager
def open_hybrid_retriever(strategy="fixed_v1", *, corpus=None):
    # BM25 uses validated, read-only SQLite; dense owns the sole Qdrant session.
    if corpus is None:
        corpus = EvaluationCorpus.load()
    with open_bm25_retriever(strategy=strategy, corpus=corpus) as bm25:
        with open_retriever(strategy=strategy) as dense:
            yield HybridRetriever(dense, bm25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", required=True)
    parser.add_argument("--workspace", choices=("novacell", "helixpoint"), default="novacell")
    parser.add_argument("--scope", choices=("internal", "external"), default="internal")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--reference-doc-id")
    parser.add_argument("--strategy", choices=("fixed_v1", "heading_v1"), default="fixed_v1")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    request = AskRequest(question=args.question, workspace=args.workspace, scope=args.scope,
                         as_of=args.as_of, reference_doc_id=args.reference_doc_id)
    with open_hybrid_retriever(args.strategy) as retriever:
        result = retriever.search(request, args.top_k)
    if args.json:
        print(result.model_dump_json())
    else:
        print(f"Hybrid RRF | dense={result.dense_count} BM25={result.bm25_count} union={result.union_count}")
        for hit in result.hits:
            print(f"\n{hit.rank}. {hit.document.doc_id} | revision {hit.document.revision} | RRF {hit.score:.8f}")
            print(f"Dense rank: {hit.dense_rank}; BM25 rank: {hit.bm25_rank}")
            print(hit.chunk.text)
        if not result.hits:
            print("No evidence retrieved.")
        print(f"Fusion: {result.fusion_ms:.3f} ms; build: {result.build_id}")


if __name__ == "__main__":
    main()
