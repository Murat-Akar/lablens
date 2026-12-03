"""Local ONNX cross-encoder reranking of the existing RRF candidate pool."""
import argparse
import hashlib
import math
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from lablens.chunking import Chunk
from lablens.hybrid_retrieval import HybridResult, POOL_K, hybrid_config, open_hybrid_retriever
from lablens.metadata import eligible_documents
from lablens.retrieval import TOP_K, validate_top_k
from lablens.schemas import AskRequest, DocumentRecord

MODEL = "Xenova/ms-marco-MiniLM-L-6-v2"
REVISION = "e746e4abf0750f080e1e996a20dfcb32482661f2"
MODEL_FILE = "onnx/model_quantized.onnx"
MODEL_SHA256 = "e9d8ebf845c413e981c175bfe49a3bfa9b3dcce2a3ba54875ee5df5a58639fbe"
MAX_LENGTH = 512
BATCH_SIZE = 4
CPU_THREADS = 2


def sha256_file(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class CrossEncoder:
    def __init__(self, *, download=False):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer
        def get(filename):
            return hf_hub_download(repo_id=MODEL, revision=REVISION, filename=filename,
                                   local_files_only=not download)
        model = get(MODEL_FILE)
        tokenizer = get("tokenizer.json")
        if sha256_file(model) != MODEL_SHA256:
            raise ValueError("Cross-encoder model SHA-256 mismatch.")
        self.tokenizer = Tokenizer.from_file(tokenizer)
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH, strategy="longest_first")
        pad_id = self.tokenizer.token_to_id("[PAD]")
        if pad_id != 0:
            raise ValueError("Unexpected cross-encoder padding token.")
        self.tokenizer.enable_padding(pad_id=pad_id, pad_token="[PAD]")
        options = ort.SessionOptions()
        options.intra_op_num_threads = CPU_THREADS
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model, sess_options=options, providers=["CPUExecutionProvider"])
        self.input_names = {i.name for i in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.input_names <= {"input_ids", "attention_mask", "token_type_ids"}:
            raise ValueError("Unexpected cross-encoder input contract.")
        if "logits" not in {o.name for o in self.session.get_outputs()}:
            raise ValueError("Missing cross-encoder logits output.")
        self.config = {"model": MODEL, "revision": REVISION, "model_file": MODEL_FILE,
                       "model_sha256": MODEL_SHA256, "tokenizer_sha256": sha256_file(tokenizer),
                       "max_pair_tokens": MAX_LENGTH, "truncation": "longest_first",
                       "batch_size": BATCH_SIZE, "threads": CPU_THREADS,
                       "provider": "CPUExecutionProvider", "onnxruntime_version": ort.__version__,
                       "score": "raw_logit", "input": "question_and_chunk_text"}

    def score(self, question, passages):
        import numpy as np
        if not question.strip() or any(not p.strip() for p in passages):
            raise ValueError("Empty cross-encoder input.")
        scores = []
        for i in range(0, len(passages), BATCH_SIZE):
            batch = passages[i:i+BATCH_SIZE]
            enc = self.tokenizer.encode_batch([(question, p) for p in batch])
            feed = {name: np.asarray([getattr(e, attr) for e in enc], dtype=np.int64)
                    for name, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                       ("token_type_ids", "type_ids")) if name in self.input_names}
            logits = np.asarray(self.session.run(["logits"], feed)[0])
            if logits.shape != (len(batch), 1) or not np.isfinite(logits).all():
                raise ValueError("Invalid cross-encoder logits.")
            scores.extend(float(v) for v in logits[:, 0])
        return scores


class RerankedHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: int = Field(ge=1)
    score: float = Field(allow_inf_nan=False)
    document: DocumentRecord
    chunk: Chunk
    rrf_rank: int = Field(ge=1, le=POOL_K)
    rrf_score: float = Field(gt=0, allow_inf_nan=False)
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None


class RerankedResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request: AskRequest
    strategy: str
    build_id: str
    eligible_doc_ids: tuple[str, ...]
    hits: tuple[RerankedHit, ...]
    query_embedding_ms: float = Field(ge=0)
    search_ms: float = Field(ge=0)
    lookup_ms: float = Field(ge=0)
    fusion_ms: float = Field(ge=0)
    rerank_ms: float = Field(ge=0)
    dense_count: int
    bm25_count: int
    union_count: int


class RerankingRetriever:
    def __init__(self, hybrid, encoder):
        self.hybrid = hybrid
        self.encoder = encoder
        self.strategy = hybrid.strategy
        self.info = dict(hybrid.info)
        self.documents = hybrid.documents
        self.chunks = hybrid.chunks
        self.config = {"algorithm": "cross_encoder_v1", "hybrid": hybrid_config(),
                       "reranker": dict(encoder.config), "tie_break": "rrf_rank_ascending"}

    def search_with_pool(self, request, top_k=TOP_K):
        validate_top_k(top_k)
        if top_k > POOL_K:
            raise ValueError(f"Reranker top_k cannot exceed {POOL_K}.")
        pool = self.hybrid.search(request, top_k=POOL_K)
        eligible = {d.doc_id:d for d in eligible_documents(self.documents, request)}
        if (pool.request != request or pool.strategy != self.strategy or pool.build_id != self.info["build_id"]
                or pool.eligible_doc_ids != tuple(sorted(eligible)) or len(pool.hits)>POOL_K):
            raise ValueError("Invalid reranking pool identity or eligibility.")
        seen = set()
        for rank, hit in enumerate(pool.hits, 1):
            cid = hit.chunk.chunk_id
            if (hit.rank != rank or cid in seen or eligible.get(hit.document.doc_id) != hit.document
                    or self.chunks.get(cid) != hit.chunk or hit.chunk.doc_id != hit.document.doc_id
                    or hit.chunk.strategy != self.strategy):
                raise ValueError("Invalid or ineligible reranking candidate.")
            seen.add(cid)
        start = perf_counter()
        scores = list(self.encoder.score(request.question, [h.chunk.text for h in pool.hits])) if pool.hits else []
        if len(scores) != len(pool.hits) or any(not math.isfinite(s) for s in scores):
            raise ValueError("Invalid reranker score count or values.")
        ordered = sorted(zip(pool.hits, scores), key=lambda p: (-p[1], p[0].rank))[:top_k]
        hits = tuple(RerankedHit(rank=i, score=s, document=h.document, chunk=h.chunk,
                                rrf_rank=h.rank, rrf_score=h.score, dense_rank=h.dense_rank,
                                dense_score=h.dense_score, bm25_rank=h.bm25_rank, bm25_score=h.bm25_score)
                     for i,(h,s) in enumerate(ordered,1))
        elapsed = (perf_counter()-start)*1000 if pool.hits else 0
        result = RerankedResult(**pool.model_dump(exclude={"hits"}), hits=hits, rerank_ms=elapsed)
        return result, pool

    def search(self, request, top_k=TOP_K):
        return self.search_with_pool(request, top_k)[0]


@contextmanager
def open_reranking_retriever(strategy="fixed_v1", *, corpus=None):
    encoder = CrossEncoder()
    with open_hybrid_retriever(strategy=strategy, corpus=corpus) as hybrid:
        yield RerankingRetriever(hybrid, encoder)


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-model", action="store_true", help="Download pinned model and verify pair scoring")
    parser.add_argument("--question")
    parser.add_argument("--workspace", choices=("novacell", "helixpoint"), default="novacell")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--scope", choices=("internal", "external"), default="internal")
    parser.add_argument("--reference-doc-id")
    parser.add_argument("--strategy", choices=("fixed_v1", "heading_v1"), default="fixed_v1")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    args = parser.parse_args()
    if args.check_model:
        encoder = CrossEncoder(download=True)
        scores = encoder.score("How many people live in Berlin?", ["Berlin has a population of 3,520,031 registered inhabitants.", "New York City is famous for the Metropolitan Museum of Art."])
        if len(scores) != 2 or scores[0] <= scores[1]:
            raise ValueError("Cross-encoder smoke test failed: relevant pair must outrank unrelated pair.")
        print(json.dumps(encoder.config, indent=2))
        print("Smoke scores:", scores)
        print("Cross-encoder ready.")
        return
    if not args.question:
        parser.error("Provide --question or --check-model.")
    request = AskRequest(question=args.question, workspace=args.workspace, as_of=args.as_of,
                         scope=args.scope, reference_doc_id=args.reference_doc_id)
    with open_reranking_retriever(args.strategy) as retriever:
        result, pool = retriever.search_with_pool(request, args.top_k)
    print(f"Reranked {len(pool.hits)} candidates in {result.rerank_ms:.1f} ms")
    for hit in result.hits:
        print(f"\n{hit.rank}. {hit.document.doc_id} | logit {hit.score:.5f} | RRF rank {hit.rrf_rank}\n{hit.chunk.text}")


if __name__ == "__main__":
    main()
