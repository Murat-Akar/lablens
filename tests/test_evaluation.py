"""Offline tests for evaluation labels and snapshot integrity."""
import pytest
from pydantic import ValidationError

from lablens.evaluation import EvaluationCase, EvaluationCorpus, GoldAnchor, load_cases
from lablens.parsing import ParsedDocument, SourceBlock
from lablens.schemas import DocumentRecord


@pytest.fixture
def corpus():
    record = DocumentRecord(
        source_id="TEST-001", doc_id="TEST-001", family_id="SOP-TEST",
        tenant_id="novacell", title="Test policy", publisher="Test lab",
        revision="2", revision_date="2025-01-01", status="approved",
        source_type="internal", effective_from="2025-01-01", effective_to=None,
        file_type="md", mime_type="text/markdown", file_path="data/raw/test.md",
        canonical_url=None, retrieved_at=None, sha256="a" * 64, page_count=None,
        size_bytes=1, synthetic=True, license_url=None, license_id="synthetic",
        allowed_use="portfolio_demo", review_status="original_synthetic",
    )
    parsed = ParsedDocument(doc_id=record.doc_id, source_sha256=record.sha256, blocks=[
        SourceBlock(block_id="TEST-001:lines:1-1", doc_id="TEST-001",
                    source_anchor="lines:1-1", text="Review every 6 months."),
        SourceBlock(block_id="TEST-001:lines:2-2", doc_id="TEST-001",
                    source_anchor="lines:2-2", text="Review every 6 months.", indexable=False),
    ])
    return EvaluationCorpus([record], [parsed])


@pytest.fixture
def case_data(corpus):
    text = "every 6 months"
    return {
        "case_id": "DEV-01", "split": "development", "corpus_snapshot": corpus.snapshot,
        "request": {"question": "How often?", "workspace": "novacell", "scope": "internal",
                    "as_of": "2026-11-28", "reference_doc_id": None},
        "category": "document_review", "difficulty": "easy",
        "evaluation_mode": "retrieval_and_generation", "expected_status": "answered",
        "expected_eligible_doc_ids": ["TEST-001"],
        "gold_groups": [{"group_id": "interval", "required_fact": "6 months", "alternatives": [{
            "doc_id": "TEST-001", "revision": "2", "source_sha256": "a" * 64,
            "parser_version": "v1", "source_anchor": "lines:1-1", "start_char": 7,
            "end_char": 7 + len(text), "required_text": text,
        }]}],
        "rubric": "Must specify six months.",
    }


def test_valid_case_and_jsonl(tmp_path, corpus, case_data):
    case = EvaluationCase.model_validate(case_data)
    corpus.validate_case(case)
    path = tmp_path / "development.jsonl"
    path.write_text(case.model_dump_json() + "\n", encoding="utf-8")
    assert load_cases(path, corpus, "development") == [case]


@pytest.mark.parametrize("changes, match", [
    ({"start_char": -1}, "start_char"),
    ({"end_char": 7}, "positive length"),
    ({"required_text": "wrong length"}, "length"),
])
def test_malformed_gold_interval(case_data, changes, match):
    anchor = case_data["gold_groups"][0]["alternatives"][0]
    with pytest.raises(ValidationError, match=match):
        GoldAnchor.model_validate(anchor | changes)


@pytest.mark.parametrize("changes, match", [
    ({"source_anchor": "lines:99-99"}, "Missing or non-indexable"),
    ({"source_anchor": "lines:2-2"}, "Missing or non-indexable"),
    ({"revision": "1"}, "revision or hash mismatch"),
    ({"source_sha256": "b" * 64}, "revision or hash mismatch"),
    ({"parser_version": "v2"}, "parser version mismatch"),
    ({"start_char": 8, "end_char": 22}, "Gold text mismatch"),
    ({"start_char": 100, "end_char": 114}, "outside source block"),
    ({"doc_id": "TEST-OTHER"}, "Unknown or ineligible"),
])
def test_invalid_gold_against_corpus(corpus, case_data, changes, match):
    case_data["gold_groups"][0]["alternatives"][0].update(changes)
    with pytest.raises(ValueError, match=match):
        corpus.validate_case(EvaluationCase.model_validate(case_data))


def test_wrong_workspace_is_not_gold(corpus, case_data):
    case_data["request"]["workspace"] = "helixpoint"
    with pytest.raises(ValueError, match="Eligible document mismatch"):
        corpus.validate_case(EvaluationCase.model_validate(case_data))


def test_snapshot_detects_changed_text(corpus, case_data):
    p = corpus.parsed["TEST-001"]
    changed = p.model_copy(update={"blocks": [p.blocks[0].model_copy(update={"text": "Changed text."}), p.blocks[1]]})
    new = EvaluationCorpus(list(corpus.records.values()), [changed])
    assert new.snapshot != corpus.snapshot
    with pytest.raises(ValueError, match="snapshot does not match"):
        new.validate_case(EvaluationCase.model_validate(case_data))


@pytest.mark.parametrize("changes, match", [
    ({"gold_groups": []}, "require gold groups"),
    ({"expected_status": "insufficient_evidence"}, "require a reason"),
    ({"expected_status": "conflict"}, "at least two"),
    ({"split": "holdout"}, "prefix"),
    ({"expected_eligible_doc_ids": ["TEST-001", "TEST-001"]}, "Duplicate expected"),
])
def test_inconsistent_case_rejected(case_data, changes, match):
    with pytest.raises(ValidationError, match=match):
        EvaluationCase.model_validate(case_data | changes)


def test_no_answer_cases(corpus, case_data):
    case_data.update(expected_status="insufficient_evidence", gold_groups=[],
                     no_answer_reason="missing_information")
    corpus.validate_case(EvaluationCase.model_validate(case_data))
    case_data["request"]["as_of"] = "2020-01-01"
    case_data.update(expected_eligible_doc_ids=[], no_answer_reason="no_eligible_documents")
    corpus.validate_case(EvaluationCase.model_validate(case_data))


def test_duplicate_alternative(case_data):
    alternatives = case_data["gold_groups"][0]["alternatives"]
    alternatives.append(alternatives[0])
    with pytest.raises(ValidationError, match="Duplicate alternative"):
        EvaluationCase.model_validate(case_data)


def test_external_generation_not_enabled(case_data):
    case_data["request"]["scope"] = "external"
    with pytest.raises(ValidationError, match="retrieval-only"):
        EvaluationCase.model_validate(case_data)


def test_duplicate_case_id(tmp_path, corpus, case_data):
    path = tmp_path / "development.jsonl"
    line = EvaluationCase.model_validate(case_data).model_dump_json()
    path.write_text((line + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="line 2: Duplicate case ID"):
        load_cases(path, corpus, "development")


def test_bad_json_and_wrong_split(tmp_path, corpus, case_data):
    path = tmp_path / "development.jsonl"
    path.write_text("not JSON\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_cases(path, corpus, "development")
    case_data.update(case_id="HOLD-01", split="holdout")
    path.write_text(EvaluationCase.model_validate(case_data).model_dump_json() + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="split does not match dataset"):
        load_cases(path, corpus, "development")
