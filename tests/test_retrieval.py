"""Offline retrieval tests: real local databases, controlled embedding vectors."""
from contextlib import closing
from datetime import date
from types import SimpleNamespace

import numpy as np
import pytest

from lablens.chunking import Chunk, SourceSpan
from lablens.embeddings import EMBEDDING_DIM
from lablens.indexing import build_index, connect_db, point_id
from lablens.retrieval import DenseRetriever, validate_top_k, validate_model_identity
from lablens.schemas import AskRequest, DocumentRecord


class FakeEngine:
    model_sha256 = "c" * 64
    tokenizer_sha256 = "b" * 64

    def __init__(self):
        self.query_calls = 0

    def embed_passages(self, texts):
        scores = {"NC-001": .96, "NC-002": .60, "NC-003": .99,
                  "HP-001": .98, "REF-001": .97}
        vectors = []
        for text in texts:
            score = scores[text]
            v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
            v[0], v[1] = score, np.sqrt(1-score**2)
            vectors.append(v)
        return vectors

    def embed_query(self, text):
        self.query_calls += 1
        v = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        v[0] = 1
        return v


def make_record(doc_id, tenant, revision, status, start, end):
    external = tenant is None
    return DocumentRecord(
        source_id=doc_id, doc_id=doc_id, family_id="REVIEW",
        tenant_id=tenant, title="Review policy", publisher="Fixture",
        revision=revision, revision_date=None, status=status,
        source_type="external" if external else "internal",
        effective_from=start, effective_to=end, file_type="md",
        mime_type="text/markdown", file_path=f"data/raw/{doc_id}.md",
        canonical_url="https://example.com/reference" if external else None,
        retrieved_at=None, sha256="a"*64, page_count=None, size_bytes=100,
        synthetic=not external, license_url=None, license_id="fixture",
        allowed_use="test", review_status="approved",
    )


@pytest.fixture
def indexed(tmp_path):
    qdrant = pytest.importorskip("qdrant_client")
    records = [
        make_record("NC-001", "novacell", "1", "superseded", "2024-01-01", "2025-01-01"),
        make_record("NC-002", "novacell", "2", "approved", "2025-01-01", None),
        make_record("NC-003", "novacell", "3", "draft", None, None),
        make_record("HP-001", "helixpoint", "1", "approved", "2024-01-01", None),
        make_record("REF-001", None, "1", "reference", None, None),
    ]
    chunks = [Chunk(chunk_id=f"chunk-{r.doc_id}", doc_id=r.doc_id,
                    source_sha256=r.sha256, parser_version="v1", strategy="fixed_v1",
                    tokenizer_sha256="b"*64, kind="text", page=None, text=r.doc_id,
                    token_count=3, source_spans=(SourceSpan(block_id=r.doc_id,
                        source_anchor="lines:1-1", section="Review", page=None,
                        start_char=0, end_char=len(r.doc_id)),)) for r in records]
    engine = FakeEngine()
    db, vectors = tmp_path / "db.sqlite", tmp_path / "vectors"
    build_index(records, chunks, engine, db, vectors)
    with closing(qdrant.QdrantClient(path=str(vectors))) as client, closing(connect_db(db)) as conn:
        yield conn, client, records, engine


@pytest.mark.parametrize("workspace,scope,as_of,reference,expected", [
    ("novacell", "internal", "2025-01-01", None, "NC-002"),
    ("novacell", "internal", "2024-06-15", None, "NC-001"),
    ("helixpoint", "internal", "2026-11-28", None, "HP-001"),
    ("novacell", "external", "2026-11-28", "REF-001", "REF-001"),
])
def test_prefilter_before_top_k(indexed, workspace, scope, as_of, reference, expected):
    conn, client, records, engine = indexed
    retriever = DenseRetriever(conn, client, records, engine=engine)
    request = AskRequest(question="Review?", workspace=workspace, scope=scope,
                         as_of=as_of, reference_doc_id=reference)
    result = retriever.search(request, top_k=1)
    assert result.eligible_doc_ids == (expected,)
    assert len(result.hits) == 1
    hit = result.hits[0]
    assert hit.document.doc_id == hit.chunk.doc_id == expected
    assert hit.chunk.text == expected
    assert hit.rank == 1
    assert hit.chunk.source_spans[0].source_anchor == "lines:1-1"
    if expected == "NC-002":
        assert hit.score == pytest.approx(.60, abs=1e-6)


def test_empty_scope_skips_embedding(indexed):
    conn, client, records, engine = indexed
    retriever = DenseRetriever(conn, client, records, engine=engine)
    for request in [AskRequest(question="Review?", as_of=date(2020, 1, 1)),
                    AskRequest(question="Review?", scope="external", as_of=date(2026, 11, 28),
                               reference_doc_id="REF-999")]:
        result = retriever.search(request)
        assert result.hits == result.eligible_doc_ids == ()
    assert engine.query_calls == 0


def test_stale_manifest_rejected(indexed):
    conn, client, records, engine = indexed
    with pytest.raises(ValueError, match="stale"):
        DenseRetriever(conn, client, records[:-1], engine=engine)


def test_invalid_payload_rejected(indexed):
    conn, client, records, engine = indexed
    client.set_payload(collection_name="lablens_fixed_v1", payload={"doc_id":"HP-001"},
                       points=[point_id("chunk-NC-002")], wait=True)
    with pytest.raises(ValueError, match="point links"):
        DenseRetriever(conn, client, records, engine=engine)


def test_model_identity_mismatch():
    from lablens.embeddings import MODEL_NAME, TOKENIZER_REVISION, QUERY_PREFIX
    engine = FakeEngine()
    info = dict(model=MODEL_NAME, model_revision=TOKENIZER_REVISION,
                query_prefix=QUERY_PREFIX, dimensions=EMBEDDING_DIM,
                distance="Cosine", tokenizer_sha256=engine.tokenizer_sha256,
                model_sha256=engine.model_sha256)
    validate_model_identity(info, engine)
    with pytest.raises(ValueError, match="rebuild required"):
        validate_model_identity(info, SimpleNamespace(model_sha256="wrong",
                                tokenizer_sha256=engine.tokenizer_sha256))


def test_top_k_validation():
    validate_top_k(5)
    for value in [0, -1, 101, 1.5, True]:
        with pytest.raises(ValueError, match="top_k"):
            validate_top_k(value)
