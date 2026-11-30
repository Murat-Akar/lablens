"""Dense retrieval with deterministic eligibility and authoritative evidence."""
import argparse
import math
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from time import perf_counter

from pydantic import BaseModel, ConfigDict, Field

from lablens.chunking import Chunk
from lablens.config import DATABASE_PATH, QDRANT_PATH
from lablens.embeddings import (
    EMBEDDING_DIM, MODEL_NAME, QUERY_PREFIX, TOKENIZER_REVISION,
    EmbeddingEngine, validate_vector,
)
from lablens.indexing import (
    STRATEGY, collection_name, connect_db, payload, point_id,
    read_chunk, read_documents, read_index_info, verify_points,
)
from lablens.metadata import eligible_documents, load_manifest
from lablens.schemas import AskRequest, DocumentRecord

TOP_K = 5


class RetrievalHit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: int = Field(ge=1)
    score: float = Field(ge=-1, le=1)
    document: DocumentRecord
    chunk: Chunk


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    request: AskRequest
    strategy: str
    build_id: str
    eligible_doc_ids: tuple[str, ...]
    hits: tuple[RetrievalHit, ...]
    query_embedding_ms: float = Field(ge=0)
    search_ms: float = Field(ge=0)
    lookup_ms: float = Field(ge=0)


def validate_top_k(top_k: int) -> None:
    if type(top_k) is not int or not 1 <= top_k <= 100:
        raise ValueError("top_k must be an integer between 1 and 100.")


def validate_model_identity(info: dict, engine) -> None:
    expected = {
        "model": MODEL_NAME,
        "model_revision": TOKENIZER_REVISION,
        "model_sha256": engine.model_sha256,
        "tokenizer_sha256": engine.tokenizer_sha256,
        "query_prefix": QUERY_PREFIX,
        "dimensions": EMBEDDING_DIM,
        "distance": "Cosine",
    }
    if any(info.get(key) != value for key, value in expected.items()):
        raise ValueError("Embedding configuration differs from index; rebuild required.")


class DenseRetriever:
    """Use an already-open SQLite/Qdrant pair; caller owns their lifetime."""

    def __init__(self, conn, client, current_documents, strategy=STRATEGY,
                 engine=None):
        from qdrant_client import models

        self.conn = conn
        self.client = client
        self.strategy = strategy
        self.engine = engine
        self.collection = collection_name(strategy)
        self.info = read_index_info(conn, strategy)
        self.documents = read_documents(conn, strategy)
        if self.documents != sorted(current_documents, key=lambda d: d.doc_id):
            raise ValueError("Index manifest is stale; rebuild required.")
        if (self.info.get("collection") != self.collection
                or self.info.get("strategy") != strategy
                or len(self.documents) != self.info.get("documents")):
            raise ValueError("Index metadata mismatch.")
        rows = conn.execute(
            "SELECT point_id, chunk_id, doc_id FROM chunks WHERE strategy=?",
            (strategy,),
        ).fetchall()
        if len(rows) != self.info.get("chunks"):
            raise ValueError("SQLite chunk count mismatch.")
        if any(pid != point_id(cid) for pid, cid, _ in rows):
            raise ValueError("SQLite point identity mismatch.")
        config = client.get_collection(self.collection).config.params.vectors
        if (not isinstance(config, models.VectorParams)
                or config.size != EMBEDDING_DIM
                or config.distance != models.Distance.COSINE):
            raise ValueError("Vector collection configuration mismatch.")
        verify_points(client, self.collection, {
            pid: {"chunk_id": cid, "doc_id": did, "strategy": strategy}
            for pid, cid, did in rows
        })
        if engine is not None:
            validate_model_identity(self.info, engine)

    def search(self, request: AskRequest, top_k: int = TOP_K) -> RetrievalResult:
        from qdrant_client import models

        validate_top_k(top_k)
        eligible = {d.doc_id: d for d in eligible_documents(self.documents, request)}
        ids = tuple(sorted(eligible))
        base = dict(request=request, strategy=self.strategy,
                    build_id=self.info["build_id"], eligible_doc_ids=ids)
        # Never turn an empty allowlist into an unfiltered search.
        if not ids:
            return RetrievalResult(**base, hits=(), query_embedding_ms=0,
                                   search_ms=0, lookup_ms=0)

        # Lazy model initialization, once per session. Not included in query timing.
        if self.engine is None:
            engine = EmbeddingEngine()
            validate_model_identity(self.info, engine)
            self.engine = engine
        validate_model_identity(self.info, self.engine)
        start = perf_counter()
        vector = validate_vector(self.engine.embed_query(request.question))
        embedding_ms = (perf_counter() - start) * 1000

        query_filter = models.Filter(must=[
            models.FieldCondition(key="doc_id", match=models.MatchAny(any=list(ids))),
            models.FieldCondition(key="strategy", match=models.MatchValue(value=self.strategy)),
        ])
        start = perf_counter()
        points = self.client.query_points(
            collection_name=self.collection, query=vector.tolist(),
            query_filter=query_filter, limit=top_k,
            with_payload=True, with_vectors=False,
        ).points
        search_ms = (perf_counter() - start) * 1000

        start = perf_counter()
        hits = []
        seen = set()
        if len(points) > top_k:
            raise ValueError("Search exceeded requested result limit.")
        for rank, point in enumerate(points, 1):
            data = point.payload or {}
            cid, did = data.get("chunk_id"), data.get("doc_id")
            if (not isinstance(cid, str) or not isinstance(did, str)
                    or did not in eligible or cid in seen
                    or str(point.id) != point_id(cid)):
                raise ValueError("Ineligible or invalid retrieval hit.")
            chunk = read_chunk(self.conn, cid, self.strategy)
            document = eligible[did]
            if (data != payload(chunk) or chunk.doc_id != did
                    or chunk.strategy != self.strategy
                    or chunk.source_sha256 != document.sha256
                    or chunk.tokenizer_sha256 != self.info["tokenizer_sha256"]):
                raise ValueError("Retrieved chunk does not match indexed evidence.")
            score = float(point.score)
            if not math.isfinite(score) or not -1.000001 <= score <= 1.000001:
                raise ValueError("Invalid cosine similarity score.")
            score = min(1.0, max(-1.0, score))
            if hits and score > hits[-1].score + 1e-6:
                raise ValueError("Unexpected search result order.")
            hits.append(RetrievalHit(rank=rank, score=score, document=document, chunk=chunk))
            seen.add(cid)
        return RetrievalResult(**base, hits=tuple(hits), query_embedding_ms=embedding_ms,
                               search_ms=search_ms, lookup_ms=(perf_counter()-start)*1000)


@contextmanager
def open_retriever(strategy=STRATEGY, db_path: Path = DATABASE_PATH,
                   qdrant_path: Path = QDRANT_PATH, engine=None):
    """Verify the live manifest and stored index once per local session."""
    from qdrant_client import QdrantClient

    if not db_path.is_file() or not qdrant_path.is_dir():
        raise ValueError("Index files missing; run lablens.indexing first.")
    current = load_manifest()
    with closing(QdrantClient(path=str(qdrant_path))) as client, closing(connect_db(db_path)) as conn:
        yield DenseRetriever(conn, client, current, strategy, engine)


def print_result(result: RetrievalResult) -> None:
    print("\n" + "=" * 60)
    print("Question:", result.request.question)
    print("Workspace:", result.request.workspace, "| Scope:", result.request.scope,
          "| As of:", result.request.as_of)
    print("Reference:", result.request.reference_doc_id or "(none)")
    print("Eligible documents:", len(result.eligible_doc_ids),
          ", ".join(result.eligible_doc_ids))
    print("Retrieved chunks:", len(result.hits))
    for hit in result.hits:
        print(f"\n{hit.rank}. {hit.document.doc_id} | Revision {hit.document.revision} | Score {hit.score:.6f}")
        print("Title:", hit.document.title)
        print("Chunk:", hit.chunk.chunk_id)
        print("Sources:", "; ".join(dict.fromkeys(
            f"{span.source_anchor} ({span.section or 'no section'})"
            for span in hit.chunk.source_spans)))
        print(hit.chunk.text)
    if not result.hits:
        print("No evidence retrieved.")
    print(f"Timing (ms): embedding={result.query_embedding_ms:.2f}, "
          f"search={result.search_ms:.2f}, lookup={result.lookup_ms:.2f}")
    print("Build ID:", result.build_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question", help="One question; omit to run demo cases")
    parser.add_argument("--workspace", choices=["novacell", "helixpoint"], default="novacell")
    parser.add_argument("--scope", choices=["internal", "external"], default="internal")
    parser.add_argument("--as-of", type=date.fromisoformat, default=date.today())
    parser.add_argument("--reference-doc-id")
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument("--strategy", choices=["fixed_v1", "heading_v1"], default=STRATEGY)
    parser.add_argument("--json", action="store_true", help="Print full structured results")
    args = parser.parse_args()
    validate_top_k(args.top_k)
    review = "How often must controlled documents be reviewed?"
    if args.question is not None:
        requests = [AskRequest(question=args.question, workspace=args.workspace,
                    scope=args.scope, as_of=args.as_of, reference_doc_id=args.reference_doc_id)]
    else:
        requests = [
            AskRequest(question=review, as_of=date(2026, 11, 28)),
            AskRequest(question=review, as_of=date(2024, 6, 15)),
            AskRequest(question=review, workspace="helixpoint", as_of=date(2026, 11, 28)),
            AskRequest(question="How long must equipment maintenance records be retained?", as_of=date(2026, 11, 28)),
            AskRequest(question="How often should controlled documents be reviewed?", scope="external", reference_doc_id="REF-003", as_of=date(2026, 11, 28)),
            AskRequest(question=review, as_of=date(2020, 1, 1)),
        ]
    with open_retriever(strategy=args.strategy) as retriever:
        for request in requests:
            result = retriever.search(request, top_k=args.top_k)
            if args.json:
                print(result.model_dump_json())
            else:
                print_result(result)


if __name__ == "__main__":
    main()
