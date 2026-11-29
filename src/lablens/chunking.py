"""Build token-bounded retrieval chunks with stable source spans."""
import hashlib
import json
from pathlib import Path
from typing import Iterator, Literal

from pydantic import BaseModel, ConfigDict, Field

from lablens.config import PROCESSED_DIR
from lablens.metadata import load_manifest
from lablens.parsing import ParsedDocument, SourceBlock

TOKENIZER_REPO = "Qdrant/bge-small-en-v1.5-onnx-Q"
TOKENIZER_REVISION = "aa8f8b060edb00e03bfdd08813a2949946c8ba55"
CHUNK_SIZE = 300
OVERLAP = 40
MODEL_LIMIT = 512
Strategy = Literal["fixed_v1", "heading_v1"]


class SourceSpan(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    block_id: str
    source_anchor: str
    section: str | None
    page: int | None
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)


class Chunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    chunk_id: str
    doc_id: str
    source_sha256: str
    parser_version: str
    strategy: Strategy
    tokenizer_sha256: str
    kind: Literal["text", "table_row"]
    page: int | None
    text: str = Field(min_length=1)
    token_count: int = Field(gt=0)
    source_spans: tuple[SourceSpan, ...]


def load_tokenizer():
    # Import only for the real run; unit tests need no network or model files.
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    path = Path(hf_hub_download(
        repo_id=TOKENIZER_REPO, filename="tokenizer.json", revision=TOKENIZER_REVISION,
    ))
    tokenizer = Tokenizer.from_file(str(path))
    # Count the full input rather than silently clipping it to a model limit.
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer, hashlib.sha256(path.read_bytes()).hexdigest()


def token_count(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False).ids)


def groups(blocks: list[SourceBlock], strategy: Strategy) -> Iterator[list[SourceBlock]]:
    """Keep pages separate; heading-aware also keeps sections separate.

    A non-indexable block or table row breaks a text run in both strategies.
    """
    if strategy not in ("fixed_v1", "heading_v1"):
        raise ValueError(f"Unsupported strategy: {strategy}")
    pending: list[SourceBlock] = []
    for item in blocks:
        if not item.indexable or item.kind == "table_row":
            if pending:
                yield pending
                pending = []
            if item.indexable:
                yield [item]
            continue
        if pending and (
            item.page != pending[-1].page
            or (strategy == "heading_v1" and item.section != pending[-1].section)
        ):
            yield pending
            pending = []
        pending.append(item)
    if pending:
        yield pending


def windows(tokenizer, text: str, size: int, overlap: int) -> Iterator[tuple[int, int]]:
    """Use tokenizer offsets to slice original text, not decoded token IDs."""
    encoding = tokenizer.encode(text, add_special_tokens=False)
    offsets = encoding.offsets
    if not offsets:
        raise ValueError("Indexable text has no tokens.")
    start = 0
    while start < len(offsets):
        stop = min(start + size, len(offsets))
        left = 0 if start == 0 else offsets[start][0]
        # Include trailing original characters at the end of the group.
        right = len(text) if stop == len(offsets) else offsets[stop - 1][1]
        # Re-tokenization can change counts at a sliced subword boundary.
        while stop > start and token_count(tokenizer, text[left:right]) > size:
            stop -= 1
            right = offsets[stop - 1][1] if stop > start else left
        if stop <= start or right <= left:
            raise ValueError("Unable to create a valid token window.")
        yield left, right
        if stop == len(offsets):
            break
        start = max(start + 1, stop - overlap)


def chunk_document(
    parsed: ParsedDocument, tokenizer, tokenizer_sha256: str, strategy: Strategy,
    size: int = CHUNK_SIZE, overlap: int = OVERLAP,
) -> list[Chunk]:
    if not 0 <= overlap < size <= CHUNK_SIZE:
        raise ValueError("Require 0 <= overlap < size <= 300.")
    if any(b.doc_id != parsed.doc_id for b in parsed.blocks):
        raise ValueError(f"{parsed.doc_id}: source block document mismatch.")
    if len({b.block_id for b in parsed.blocks}) != len(parsed.blocks):
        raise ValueError(f"{parsed.doc_id}: duplicate block IDs.")
    result = []
    for group in groups(parsed.blocks, strategy):
        # Build one string and keep each block's character interval in it.
        text = "\n\n".join(b.text for b in group)
        positions = []
        cursor = 0
        for b in group:
            positions.append((b, cursor, cursor + len(b.text)))
            cursor += len(b.text) + 2
        kind = group[0].kind
        if kind == "table_row":
            if token_count(tokenizer, text) > size:
                raise ValueError(f"{group[0].block_id}: table row exceeds chunk budget.")
            spans = [(0, len(text))]
        else:
            spans = windows(tokenizer, text, size, overlap)
        for left, right in spans:
            chunk_text = text[left:right]
            count = token_count(tokenizer, chunk_text)
            full_count = len(tokenizer.encode(chunk_text, add_special_tokens=True).ids)
            if not 0 < count <= size or full_count > MODEL_LIMIT:
                raise ValueError(f"{parsed.doc_id}: invalid chunk token count.")
            sources = tuple(
                SourceSpan(block_id=b.block_id, source_anchor=b.source_anchor,
                           section=b.section, page=b.page,
                           start_char=max(left, begin) - begin,
                           end_char=min(right, end) - begin)
                for b, begin, end in positions
                if max(left, begin) < min(right, end)
            )
            # IDs change when the strategy or relevant input changes.
            identity = json.dumps([
                parsed.doc_id, parsed.source_sha256, parsed.parser_version,
                strategy, tokenizer_sha256, size, overlap,
                [s.model_dump() for s in sources], chunk_text,
            ], ensure_ascii=False, sort_keys=True)
            digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
            result.append(Chunk(
                chunk_id=f"{parsed.doc_id}-{digest}", doc_id=parsed.doc_id,
                source_sha256=parsed.source_sha256, parser_version=parsed.parser_version,
                strategy=strategy, tokenizer_sha256=tokenizer_sha256, kind=kind,
                page=group[0].page, text=chunk_text, token_count=count, source_spans=sources,
            ))
    if not result:
        raise ValueError(f"{parsed.doc_id}: no chunks produced.")
    return result


def load_parsed_documents(path: Path, records) -> list[ParsedDocument]:
    expected = {r.doc_id: r.sha256 for r in records}
    documents = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parsed = ParsedDocument.model_validate_json(line)
        if parsed.doc_id in documents or expected.get(parsed.doc_id) != parsed.source_sha256:
            raise ValueError(f"Duplicate, unknown or stale parsed record: {parsed.doc_id}")
        documents[parsed.doc_id] = parsed
    if set(documents) != set(expected):
        raise ValueError("Parsed corpus is incomplete; rerun lablens.parsing.")
    return [documents[doc_id] for doc_id in sorted(documents)]


def main() -> None:
    records = load_manifest()
    parsed = load_parsed_documents(PROCESSED_DIR / "parsed_documents.jsonl", records)
    tokenizer, fingerprint = load_tokenizer()
    print(f"Tokenizer: {TOKENIZER_REPO}")
    print(f"Revision: {TOKENIZER_REVISION}")
    print(f"Tokenizer SHA-256: {fingerprint}")
    example = tokenizer.encode("FORM-EQ-12", add_special_tokens=False)
    print(f"Example tokens: {example.tokens}")
    print(f"Example token IDs: {example.ids}")
    print(f"Chunk size: {CHUNK_SIZE}; overlap: {OVERLAP}")
    # Build both variants before publishing either result.
    outputs = {}
    for strategy in ("fixed_v1", "heading_v1"):
        chunks = [c for p in parsed for c in chunk_document(p, tokenizer, fingerprint, strategy)]
        if len({c.chunk_id for c in chunks}) != len(chunks):
            raise ValueError(f"{strategy}: duplicate chunk IDs.")
        outputs[strategy] = chunks
    for strategy, chunks in outputs.items():
        output = PROCESSED_DIR / f"chunks_{strategy}.jsonl"
        temporary = output.with_suffix(".tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as file:
            for chunk in chunks:
                file.write(chunk.model_dump_json() + "\n")
        temporary.replace(output)
        counts = [c.token_count for c in chunks]
        print(f"\n[{strategy}]")
        print(f"Documents: {len({c.doc_id for c in chunks})}")
        print(f"Chunks: {len(chunks)}")
        print(f"Table row chunks: {sum(c.kind == 'table_row' for c in chunks)}")
        print(f"Tokens: min={min(counts)}, mean={sum(counts)/len(counts):.1f}, max={max(counts)}")
        print(f"Total chunk tokens (including overlap): {sum(counts)}")
        print(f"Output: {output}")
    print("\nChunking complete. No embeddings generated.")


if __name__ == "__main__":
    main()
