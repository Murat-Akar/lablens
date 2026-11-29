"""Offline tests; the small test tokenizer supplies real character offsets."""
import re
from types import SimpleNamespace

import pytest

from lablens.chunking import chunk_document, load_parsed_documents
from lablens.parsing import ParsedDocument, SourceBlock


class TestTokenizer:
    __test__ = False

    def encode(self, text, add_special_tokens=True):
        matches = list(re.finditer(r"\w+|[^\w\s]", text))
        offsets = [m.span() for m in matches]
        ids = list(range(len(matches)))
        if add_special_tokens:
            ids = [101, *ids, 102]
        return SimpleNamespace(ids=ids, offsets=offsets)


def block(n, text, **changes):
    fields = dict(block_id=f"D:b{n}", doc_id="D", source_anchor=f"b{n}",
                  section="A", page=1, text=text)
    return SourceBlock(**(fields | changes))


def document(*blocks):
    return ParsedDocument(doc_id="D", source_sha256="a" * 64, blocks=list(blocks))


def chunks(parsed, strategy="fixed_v1", size=6, overlap=2):
    return chunk_document(parsed, TestTokenizer(), "b" * 64, strategy, size, overlap)


def test_window_size_overlap_and_original_text():
    source = block(1, "zero one two three four five six seven eight nine")
    result = chunks(document(source))
    assert [c.text for c in result] == ["zero one two three four five", "four five six seven eight nine"]
    assert all(c.token_count == 6 for c in result)
    for c in result:
        span = c.source_spans[0]
        assert c.text == source.text[span.start_char:span.end_char]


def test_fixed_merges_sections_heading_preserves_them():
    p = document(block(1, "alpha beta"), block(2, "gamma delta", section="B"))
    fixed = chunks(p)
    heading = chunks(p, "heading_v1")
    assert len(fixed) == 1 and len(fixed[0].source_spans) == 2
    assert len(heading) == 2
    assert {s.block_id for c in fixed for s in c.source_spans} == {s.block_id for c in heading for s in c.source_spans}


def test_page_boundaries_and_nonindexable_blocks():
    p = document(block(1, "alpha"), block(2, "excluded", indexable=False),
                 block(3, "beta"), block(4, "gamma", page=2))
    for strategy in ("fixed_v1", "heading_v1"):
        result = chunks(p, strategy)
        assert [c.text for c in result] == ["alpha", "beta", "gamma"]
        assert [c.page for c in result] == [1, 1, 2]


def test_table_row_atomic_and_context_preserved():
    row = block(2, "Category: Audit\nPeriod: 7 years", kind="table_row", page=None,
                table_index=1, row_index=1)
    p = document(block(1, "intro", page=None), row, block(3, "other", page=None))
    result = chunks(p, size=10)
    assert [c.kind for c in result] == ["text", "table_row", "text"]
    assert result[1].text == row.text
    assert result[1].source_spans[0].block_id == row.block_id
    with pytest.raises(ValueError, match="table row exceeds"):
        chunks(p, size=3, overlap=1)


def test_deterministic_chunk_ids_and_strategy_identity():
    p = document(block(1, "alpha beta gamma"))
    assert chunks(p) == chunks(p)
    assert chunks(p)[0].chunk_id != chunks(p, "heading_v1")[0].chunk_id


def test_invalid_chunk_parameters_and_empty_result():
    p = document(block(1, "alpha beta"))
    with pytest.raises(ValueError, match="overlap"):
        chunks(p, size=3, overlap=3)
    with pytest.raises(ValueError, match="no chunks"):
        chunks(document(block(1, "excluded", indexable=False)))


def test_stale_parsed_source_rejected(tmp_path):
    p = document(block(1, "alpha beta"))
    path = tmp_path / "parsed.jsonl"
    path.write_text(p.model_dump_json() + "\n", encoding="utf-8")
    assert load_parsed_documents(path, [SimpleNamespace(doc_id="D", sha256="a" * 64)]) == [p]
    with pytest.raises(ValueError, match="stale"):
        load_parsed_documents(path, [SimpleNamespace(doc_id="D", sha256="b" * 64)])
