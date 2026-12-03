"""Build and inspect a persistent, strategy-scoped LabLens index."""
import argparse
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from time import perf_counter
from uuid import NAMESPACE_URL, uuid5

from lablens.chunking import Chunk, chunk_document, load_parsed_documents
from lablens.config import DATABASE_PATH, PROCESSED_DIR, QDRANT_PATH
from lablens.embeddings import (
    BATCH_SIZE, EMBEDDING_DIM, MODEL_NAME, QUERY_PREFIX,
    EmbeddingEngine, TOKENIZER_REVISION, validate_vector,
)
from lablens.metadata import load_manifest
from lablens.schemas import DocumentRecord

STRATEGY = "fixed_v1"


def collection_name(strategy: str) -> str:
    if strategy not in ("fixed_v1", "heading_v1"):
        raise ValueError(f"Unknown strategy: {strategy}")
    return f"lablens_{strategy}"


def point_id(chunk_id: str) -> str:
    # Qdrant accepts UUIDs; our existing chunk IDs are arbitrary strings.
    return str(uuid5(NAMESPACE_URL, "lablens:" + chunk_id))


def load_chunks(path: Path, records, parsed, tokenizer, tokenizer_hash,
                strategy: str = STRATEGY) -> list[Chunk]:
    """Reject stale, altered, missing or duplicate chunk records before indexing."""
    collection_name(strategy)
    chunks = [Chunk.model_validate_json(line) for line in
              path.read_text(encoding="utf-8").splitlines() if line.strip()]
    # Cheap for our small corpus. Recompute expected chunks with the same
    # parser snapshot and tokenizer so even a missing chunk is detected.
    expected = [c for p in parsed for c in
                chunk_document(p, tokenizer, tokenizer_hash, strategy)]
    if (len({c.chunk_id for c in chunks}) != len(chunks)
            or {c.doc_id for c in chunks} != {r.doc_id for r in records}
            or chunks != expected):
        raise ValueError("Chunk snapshot mismatch; rerun lablens.chunking.")
    return chunks


def connect_db(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            strategy TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            record_json TEXT NOT NULL,
            PRIMARY KEY (strategy, doc_id)
        );
        CREATE TABLE IF NOT EXISTS chunks (
            strategy TEXT NOT NULL,
            chunk_id TEXT NOT NULL,
            doc_id TEXT NOT NULL,
            point_id TEXT NOT NULL UNIQUE,
            text TEXT NOT NULL,
            chunk_json TEXT NOT NULL,
            PRIMARY KEY (strategy, chunk_id),
            FOREIGN KEY (strategy, doc_id) REFERENCES documents(strategy, doc_id)
        );
        CREATE INDEX IF NOT EXISTS chunks_by_document ON chunks(strategy, doc_id);
        CREATE TABLE IF NOT EXISTS index_state (
            strategy TEXT PRIMARY KEY,
            status TEXT NOT NULL CHECK(status IN ('building', 'ready')),
            info_json TEXT NOT NULL
        );
    """)
    return conn


def index_info(records, chunks, engine, strategy):
    info = dict(strategy=strategy, collection=collection_name(strategy),
                model=MODEL_NAME, model_revision=TOKENIZER_REVISION,
                model_sha256=engine.model_sha256,
                tokenizer_sha256=engine.tokenizer_sha256,
                query_prefix=QUERY_PREFIX, dimensions=EMBEDDING_DIM,
                distance="Cosine", documents=len(records), chunks=len(chunks))
    identity = json.dumps([info,
        [r.model_dump(mode="json") for r in sorted(records, key=lambda r: r.doc_id)],
        [c.model_dump(mode="json") for c in chunks]],
        sort_keys=True, ensure_ascii=False)
    info["build_id"] = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return info


def verify_points(client, collection: str, expected: dict) -> None:
    """Check exact point identities and payload links, not just count."""
    if client.count(collection_name=collection, exact=True).count != len(expected):
        raise ValueError("Qdrant point count does not match SQLite snapshot.")
    found = {}
    offset = None
    while True:
        points, offset = client.scroll(collection_name=collection, limit=256,
                                       offset=offset, with_payload=True, with_vectors=False)
        for point in points:
            if str(point.id) in found:
                raise ValueError("Duplicate Qdrant point.")
            found[str(point.id)] = point.payload
        if offset is None:
            break
    if found != expected:
        raise ValueError("Qdrant point links do not match SQLite snapshot.")


def payload(chunk: Chunk) -> dict:
    return {"chunk_id": chunk.chunk_id, "doc_id": chunk.doc_id,
            "strategy": chunk.strategy}


def build_index(records, chunks, engine, db_path: Path, qdrant_path: Path,
                strategy: str = STRATEGY) -> dict:
    from qdrant_client import QdrantClient, models

    collection = collection_name(strategy)
    if not records or not chunks:
        raise ValueError("Cannot build an empty index.")
    docs = {r.doc_id: r for r in records}
    if (len(docs) != len(records) or len({c.chunk_id for c in chunks}) != len(chunks)
            or set(docs) != {c.doc_id for c in chunks}):
        raise ValueError("Incomplete or duplicate index input.")
    for c in chunks:
        if (c.strategy != strategy or c.source_sha256 != docs[c.doc_id].sha256
                or c.tokenizer_sha256 != engine.tokenizer_sha256):
            raise ValueError(f"Incompatible chunk: {c.chunk_id}")
    info = index_info(records, chunks, engine, strategy)
    expected = {point_id(c.chunk_id): payload(c) for c in chunks}
    if len(expected) != len(chunks):
        raise ValueError("Point ID collision.")
    qdrant_path.mkdir(parents=True, exist_ok=True)
    # One local process at a time. Open Qdrant before invalidating SQL state.
    with closing(QdrantClient(path=str(qdrant_path))) as client, closing(connect_db(db_path)) as conn:
        # Two independent databases cannot share one transaction. Mark the
        # strategy unavailable before touching its vectors. A failed build
        # remains 'building' and can be recovered by rerunning the command.
        with conn:
            conn.execute("INSERT OR REPLACE INTO index_state VALUES (?, 'building', ?)",
                         (strategy, json.dumps(info)))
        if client.collection_exists(collection):
            client.delete_collection(collection_name=collection)
        client.create_collection(collection_name=collection,
                                 vectors_config=models.VectorParams(size=EMBEDDING_DIM,
                                                                    distance=models.Distance.COSINE))
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start:start + BATCH_SIZE]
            vectors = engine.embed_passages([c.text for c in batch])
            if len(vectors) != len(batch):
                raise ValueError("Vector count mismatch.")
            points = [models.PointStruct(id=point_id(c.chunk_id),
                                        vector=validate_vector(v).tolist(), payload=payload(c))
                      for c, v in zip(batch, vectors)]
            client.upsert(collection_name=collection, points=points, wait=True)
            done = start + len(batch)
            if done == len(chunks) or done % 64 == 0:
                print(f"Indexed {done}/{len(chunks)} chunks")
        verify_points(client, collection, expected)
        # Publish the matching SQL snapshot and readiness marker together.
        with conn:
            conn.execute("DELETE FROM chunks WHERE strategy=?", (strategy,))
            conn.execute("DELETE FROM documents WHERE strategy=?", (strategy,))
            conn.executemany("INSERT INTO documents VALUES (?, ?, ?)",
                             [(strategy, r.doc_id, r.model_dump_json()) for r in records])
            conn.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                             [(strategy, c.chunk_id, c.doc_id, point_id(c.chunk_id),
                               c.text, c.model_dump_json()) for c in chunks])
            conn.execute("UPDATE index_state SET status='ready' WHERE strategy=?", (strategy,))
    return info


def read_index_info(conn, strategy=STRATEGY) -> dict:
    row = conn.execute("SELECT status, info_json FROM index_state WHERE strategy=?",
                       (strategy,)).fetchone()
    if row is None or row[0] != "ready":
        raise ValueError("Index not ready; run lablens.indexing first.")
    return json.loads(row[1])


def read_documents(conn, strategy=STRATEGY) -> list[DocumentRecord]:
    read_index_info(conn, strategy)
    return [DocumentRecord.model_validate_json(row[0]) for row in conn.execute(
        "SELECT record_json FROM documents WHERE strategy=? ORDER BY doc_id", (strategy,))]


def read_chunk(conn, chunk_id, strategy=STRATEGY) -> Chunk:
    read_index_info(conn, strategy)
    row = conn.execute("SELECT chunk_json FROM chunks WHERE strategy=? AND chunk_id=?",
                       (strategy, chunk_id)).fetchone()
    if row is None:
        raise KeyError(chunk_id)
    return Chunk.model_validate_json(row[0])


def inspect_index(db_path: Path, qdrant_path: Path, strategy=STRATEGY) -> dict:
    from qdrant_client import QdrantClient, models

    if not db_path.is_file() or not qdrant_path.is_dir():
        raise ValueError("Index files missing; run lablens.indexing first.")
    with closing(QdrantClient(path=str(qdrant_path))) as client, closing(connect_db(db_path)) as conn:
        info = read_index_info(conn, strategy)
        docs = read_documents(conn, strategy)
        rows = conn.execute("SELECT point_id, chunk_id, doc_id FROM chunks WHERE strategy=?",
                            (strategy,)).fetchall()
        if len(docs) != info["documents"] or len(rows) != info["chunks"]:
            raise ValueError("SQLite count mismatch.")
        config = client.get_collection(info["collection"]).config.params.vectors
        if (not isinstance(config, models.VectorParams) or config.size != EMBEDDING_DIM
                or config.distance != models.Distance.COSINE):
            raise ValueError("Vector collection configuration mismatch.")
        expected = {pid: dict(chunk_id=cid, doc_id=did, strategy=strategy)
                    for pid, cid, did in rows}
        verify_points(client, info["collection"], expected)
        return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Verify saved index without loading model")
    parser.add_argument("--strategy", choices=("fixed_v1", "heading_v1"),
                        default=STRATEGY, help="Select the chunk snapshot and collection")
    args = parser.parse_args()
    start = perf_counter()
    if args.inspect:
        info = inspect_index(DATABASE_PATH, QDRANT_PATH, strategy=args.strategy)
        # Validate against the actual current manifest, not merely SQL counts.
        current = sorted(load_manifest(), key=lambda r: r.doc_id)
        with closing(connect_db(DATABASE_PATH)) as conn:
            if read_documents(conn, strategy=args.strategy) != current:
                raise ValueError("Index manifest is stale; rebuild required.")
    else:
        records = load_manifest()
        parsed = load_parsed_documents(PROCESSED_DIR / "parsed_documents.jsonl", records)
        engine = EmbeddingEngine()
        chunks = load_chunks(PROCESSED_DIR / f"chunks_{args.strategy}.jsonl", records,
                             parsed, engine.tokenizer, engine.tokenizer_sha256,
                             strategy=args.strategy)
        info = build_index(records, chunks, engine, DATABASE_PATH, QDRANT_PATH,
                           strategy=args.strategy)
        inspect_index(DATABASE_PATH, QDRANT_PATH, strategy=args.strategy)
    print("\nIndex ready")
    print("Collection:", info["collection"])
    print("Documents:", info["documents"])
    print("SQLite chunks:", info["chunks"])
    print("Qdrant points:", info["chunks"])
    print("Dimensions:", info["dimensions"])
    print("Distance:", info["distance"])
    print("Build ID:", info["build_id"])
    print("SQLite/Qdrant point links: verified")
    print("SQLite:", DATABASE_PATH)
    print("Qdrant:", QDRANT_PATH)
    print(f"Elapsed: {perf_counter() - start:.2f} seconds")


if __name__ == "__main__":
    main()
