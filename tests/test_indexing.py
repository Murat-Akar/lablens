"""Offline indexing tests with deterministic substitute embeddings."""
import re
from contextlib import closing
from types import SimpleNamespace
from uuid import UUID

import numpy as np
import pytest

from lablens.chunking import chunk_document
from lablens.embeddings import EMBEDDING_DIM
from lablens.indexing import (build_index, collection_name, connect_db, inspect_index,
                               load_chunks, point_id, read_chunk, read_documents,
                               read_index_info)
from lablens.parsing import ParsedDocument, SourceBlock
from lablens.schemas import DocumentRecord


class TinyTokenizer:
    def encode(self, text, add_special_tokens=True):
        offsets = [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]
        ids = list(range(len(offsets)))
        if add_special_tokens:
            ids = [101, *ids, 102]
        return SimpleNamespace(ids=ids, offsets=offsets)


class FakeEngine:
    tokenizer = TinyTokenizer()
    tokenizer_sha256 = "b" * 64
    model_sha256 = "c" * 64

    def embed_passages(self, texts):
        vectors = []
        for text in texts:
            vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
            vector[sum(map(ord, text)) % EMBEDDING_DIM] = 1.0
            vectors.append(vector)
        return vectors


@pytest.fixture
def corpus():
    records, parsed = [], []
    for doc_id, text in [("NC-001", "Review every six months."),
                         ("HP-001", "Review every nine months.")]:
        record = DocumentRecord(
            source_id=doc_id, doc_id=doc_id, family_id="SOP-DOC-001",
            tenant_id="novacell" if doc_id.startswith("NC") else "helixpoint",
            title="Review policy", publisher="Fictional lab", revision="1",
            revision_date=None, status="approved", source_type="internal",
            effective_from="2025-01-01", effective_to=None, file_type="md",
            mime_type="text/markdown", file_path=f"data/raw/{doc_id}.md",
            canonical_url=None, retrieved_at=None, sha256="a" * 64,
            page_count=None, size_bytes=100, synthetic=True, license_url=None,
            license_id="fixture", allowed_use="demo", review_status="approved",
        )
        records.append(record)
        parsed.append(ParsedDocument(doc_id=doc_id, source_sha256=record.sha256,
            blocks=[SourceBlock(block_id=f"{doc_id}:lines:1-1", doc_id=doc_id,
                source_anchor="lines:1-1", section="Review", text=text)]))
    engine = FakeEngine()
    chunks = [c for p in parsed for c in chunk_document(
        p, engine.tokenizer, engine.tokenizer_sha256, "fixed_v1")]
    return records, parsed, chunks, engine


def test_stable_point_ids():
    assert str(UUID(point_id("NC-002-example"))) == point_id("NC-002-example")
    assert point_id("NC-002-example") != point_id("NC-001-example")
    assert collection_name("heading_v1") == "lablens_heading_v1"


def test_chunk_snapshot_validation(tmp_path, corpus):
    records, parsed, chunks, engine = corpus
    path = tmp_path / "chunks.jsonl"
    path.write_text("\n".join(c.model_dump_json() for c in chunks), encoding="utf-8")
    assert load_chunks(path, records, parsed, engine.tokenizer, engine.tokenizer_sha256) == chunks
    # Missing record must fail, even if remaining JSON is valid.
    path.write_text(chunks[0].model_dump_json(), encoding="utf-8")
    with pytest.raises(ValueError, match="snapshot mismatch"):
        load_chunks(path, records, parsed, engine.tokenizer, engine.tokenizer_sha256)


def test_unready_sqlite_index_rejected(tmp_path):
    with closing(connect_db(tmp_path / "lab.db")) as conn:
        with pytest.raises(ValueError, match="not ready"):
            read_index_info(conn)
        with conn:
            conn.execute("INSERT INTO index_state VALUES ('fixed_v1', 'building', '{}')")
        with pytest.raises(ValueError, match="not ready"):
            read_index_info(conn)


def test_persistent_index_and_repeat_build(tmp_path, corpus):
    pytest.importorskip("qdrant_client")
    records, _, chunks, engine = corpus
    db, qdrant = tmp_path / "lab.db", tmp_path / "vectors"
    first = build_index(records, chunks, engine, db, qdrant)
    assert inspect_index(db, qdrant) == first
    with closing(connect_db(db)) as conn:
        assert read_chunk(conn, chunks[0].chunk_id) == chunks[0]
        assert {d.doc_id for d in read_documents(conn)} == {r.doc_id for r in records}
    second = build_index(records, chunks, engine, db, qdrant)
    assert first == second == inspect_index(db, qdrant)
    assert second["chunks"] == 2


def test_failed_rebuild_not_ready(tmp_path, corpus):
    pytest.importorskip("qdrant_client")
    records, _, chunks, engine = corpus
    db, qdrant = tmp_path / "lab.db", tmp_path / "vectors"
    build_index(records, chunks, engine, db, qdrant)

    class BrokenEngine(FakeEngine):
        def embed_passages(self, texts):
            raise RuntimeError("simulated failure")

    with pytest.raises(RuntimeError, match="simulated failure"):
        build_index(records, chunks, BrokenEngine(), db, qdrant)
    with pytest.raises(ValueError, match="not ready"):
        inspect_index(db, qdrant)
    build_index(records, chunks, engine, db, qdrant)
    assert inspect_index(db, qdrant)["chunks"] == 2


def test_mismatched_vector_payload_detected(tmp_path, corpus):
    qdrant_client = pytest.importorskip("qdrant_client")
    records, _, chunks, engine = corpus
    db, qdrant = tmp_path / "lab.db", tmp_path / "vectors"
    build_index(records, chunks, engine, db, qdrant)
    with closing(qdrant_client.QdrantClient(path=str(qdrant))) as client:
        client.set_payload(collection_name="lablens_fixed_v1",
                           payload={"doc_id": "WRONG"}, points=[point_id(chunks[0].chunk_id)], wait=True)
    with pytest.raises(ValueError, match="point links"):
        inspect_index(db, qdrant)
