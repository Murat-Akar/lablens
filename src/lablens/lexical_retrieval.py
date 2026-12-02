"""Small-corpus BM25 retrieval over the validated SQLite chunk snapshot.

BM25 statistics are computed on eligible chunks only. No vector database,
embedding model, API calls or new dependency is needed for lexical search.
"""
import argparse
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from datetime import date
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
import unicodedata

from pydantic import BaseModel, ConfigDict, Field

from lablens.chunking import Chunk
from lablens.config import DATABASE_PATH
from lablens.evaluation import EvaluationCorpus
from lablens.indexing import read_documents, read_index_info
from lablens.metadata import eligible_documents
from lablens.retrieval import TOP_K, validate_top_k
from lablens.schemas import AskRequest, DocumentRecord

K1 = 1.5
B = 0.75
TOKENIZER_VERSION = "unicode_hyphen_v1"
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:-[^\W_]+)*", re.UNICODE)
DASHES = str.maketrans({c: "-" for c in "\u2010\u2011\u2012\u2013\u2014\u2212"})


def lexical_config() -> dict:
    return {"algorithm": "bm25_positive_idf_v1", "k1": K1, "b": B,
            "tokenizer": TOKENIZER_VERSION, "statistics_scope": "eligible_chunks",
            "query_term_frequency": "unique", "match_policy": "at_least_one_shared_token",
            "tie_break": "chunk_id_ascending", "indexed_fields": ["chunk.text"]}


def tokenize(text: str) -> tuple[str, ...]:
    """Keep whole hyphenated identifiers and their components, case-insensitively."""
    normalized = unicodedata.normalize("NFKC", text).casefold().translate(DASHES)
    terms = []
    for token in TOKEN_PATTERN.findall(normalized):
        terms.append(token)
        if "-" in token:
            terms.extend(token.split("-"))
    return tuple(terms)


class BM25Hit(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    rank: int = Field(ge=1)
    score: float = Field(gt=0, allow_inf_nan=False)
    document: DocumentRecord
    chunk: Chunk


class BM25Result(BaseModel):
    """Raw lexical scores, deliberately not cosine scores; retrieval-only for E01."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    request: AskRequest
    strategy: str
    build_id: str
    eligible_doc_ids: tuple[str, ...]
    hits: tuple[BM25Hit, ...]
    query_embedding_ms: float = Field(ge=0)
    search_ms: float = Field(ge=0)
    lookup_ms: float = Field(ge=0)


class BM25Retriever:
    """Pre-tokenize trusted chunks once, then filter before statistics and ranking."""
    def __init__(self, documents, chunks, info):
        self.documents = tuple(documents)
        self.info = dict(info)
        self.strategy = info["strategy"]
        self.chunks = {c.chunk_id: c for c in chunks}
        docs = {d.doc_id: d for d in self.documents}
        if (len(docs) != len(self.documents) or len(self.chunks) != len(chunks)
                or set(docs) != {c.doc_id for c in chunks}
                or len(docs) != info["documents"] or len(chunks) != info["chunks"]):
            raise ValueError("Incomplete or duplicate lexical snapshot.")
        self.term_counts = {}
        self.lengths = {}
        for c in chunks:
            if (c.strategy != self.strategy or c.source_sha256 != docs[c.doc_id].sha256
                    or c.tokenizer_sha256 != info["tokenizer_sha256"]):
                raise ValueError("Incompatible lexical chunk.")
            tokens = tokenize(c.text)
            self.term_counts[c.chunk_id] = Counter(tokens)
            self.lengths[c.chunk_id] = len(tokens)

    def search(self, request: AskRequest, top_k: int = TOP_K) -> BM25Result:
        validate_top_k(top_k)
        start = perf_counter()
        eligible = {d.doc_id: d for d in eligible_documents(self.documents, request)}
        ids = tuple(sorted(eligible))
        base = dict(request=request, strategy=self.strategy, build_id=self.info["build_id"],
                    eligible_doc_ids=ids, query_embedding_ms=0)
        # A missing scope is never an invitation to search all documents.
        if not ids:
            return BM25Result(**base, hits=(), search_ms=0, lookup_ms=0)
        candidates = [cid for cid, c in self.chunks.items() if c.doc_id in eligible]
        terms = sorted(set(tokenize(request.question)))
        n = len(candidates)
        avgdl = sum(self.lengths[cid] for cid in candidates) / n if n else 0
        ranked = []
        if avgdl and terms:
            df = {t: sum(t in self.term_counts[cid] for cid in candidates) for t in terms}
            idf = {t: math.log1p((n - freq + 0.5) / (freq + 0.5))
                   for t, freq in df.items() if freq}
            for cid in candidates:
                counts = self.term_counts[cid]
                norm = K1 * (1 - B + B * self.lengths[cid] / avgdl)
                score = sum(weight * counts[t] * (K1 + 1) / (counts[t] + norm)
                            for t, weight in idf.items() if counts[t])
                if score > 0:
                    ranked.append((cid, score))
        ranked.sort(key=lambda pair: (-pair[1], pair[0]))
        search_ms = (perf_counter() - start) * 1000
        start = perf_counter()
        hits = tuple(BM25Hit(rank=rank, score=score, document=eligible[self.chunks[cid].doc_id],
                             chunk=self.chunks[cid])
                     for rank, (cid, score) in enumerate(ranked[:top_k], 1))
        return BM25Result(**base, hits=hits, search_ms=search_ms,
                          lookup_ms=(perf_counter() - start) * 1000)


@contextmanager
def open_bm25_retriever(strategy="fixed_v1", db_path: Path = DATABASE_PATH, *, corpus=None):
    """Read-only SQLite validation; does not open Qdrant or initialize embeddings."""
    # Lazy import to reuse the existing snapshot checker without a module cycle.
    from lablens.retrieval_evaluation import verify_index_snapshot

    if not db_path.is_file():
        raise ValueError("SQLite index missing; run lablens.indexing first.")
    if corpus is None:
        corpus = EvaluationCorpus.load()
    with closing(sqlite3.connect(db_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        info = read_index_info(conn, strategy)
        documents = read_documents(conn, strategy)
        if documents != sorted(corpus.records.values(), key=lambda d: d.doc_id):
            raise ValueError("Index manifest is stale; rebuild required.")
        chunks = verify_index_snapshot(SimpleNamespace(conn=conn, strategy=strategy, info=info), corpus)
        # Check that SQL identity/text columns agree with the authoritative JSON too.
        rows = conn.execute("SELECT chunk_id, doc_id, text FROM chunks WHERE strategy=?", (strategy,))
        if any(cid not in chunks or did != chunks[cid].doc_id or text != chunks[cid].text
               for cid, did, text in rows):
            raise ValueError("SQLite text or identity differs from chunk snapshot.")
        retriever = BM25Retriever(documents, list(chunks.values()), info)
    yield retriever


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
    with open_bm25_retriever(args.strategy) as retriever:
        result = retriever.search(request, args.top_k)
    if args.json:
        print(result.model_dump_json())
    else:
        print("BM25 lexical retrieval | eligible documents:", len(result.eligible_doc_ids))
        for hit in result.hits:
            print(f"\n{hit.rank}. {hit.document.doc_id} | Revision {hit.document.revision} | BM25 {hit.score:.6f}")
            print(hit.chunk.chunk_id)
            print(hit.chunk.text)
        if not result.hits:
            print("No matching evidence.")
        print(f"Search: {result.search_ms:.2f} ms; build: {result.build_id}")


if __name__ == "__main__":
    main()
