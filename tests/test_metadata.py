import hashlib
import json
from datetime import date

import pytest
from pydantic import ValidationError

from lablens.metadata import eligible_documents, is_eligible, load_manifest
from lablens.schemas import AskRequest, DocumentRecord


@pytest.fixture
def record_data():
    return {
        "source_id": "TEST-001", "doc_id": "TEST-001",
        "family_id": "SOP-TEST", "tenant_id": "novacell",
        "title": "Test policy", "publisher": "Test lab", "revision": "2",
        "revision_date": "2025-01-01", "status": "approved",
        "source_type": "internal", "effective_from": "2025-01-01",
        "effective_to": None, "file_type": "md", "mime_type": "text/markdown",
        "file_path": "data/raw/test.md", "canonical_url": None,
        "retrieved_at": None, "sha256": "a" * 64, "page_count": None,
        "size_bytes": 1, "synthetic": True, "license_url": None,
        "license_id": "original-synthetic-fixture", "allowed_use": "portfolio_demo",
        "review_status": "original_synthetic",
    }


def request_at(value="2026-11-28", **kwargs):
    return AskRequest(question="What is the policy?", as_of=value, **kwargs)


def test_dates_are_parsed(record_data):
    assert DocumentRecord.model_validate(record_data).effective_from == date(2025, 1, 1)


@pytest.mark.parametrize("changes", [
    {"status": "aproved"},
    {"tenant_id": None},
    {"effective_from": "yesterday"},
    {"effective_to": "2024-01-01"},
    {"sha256": "invalid"},
])
def test_invalid_metadata_rejected(record_data, changes):
    with pytest.raises(ValidationError):
        DocumentRecord.model_validate(record_data | changes)


def test_current_and_historical_revision(record_data):
    current = DocumentRecord.model_validate(record_data)
    old = DocumentRecord.model_validate(record_data | {
        "source_id": "TEST-OLD", "doc_id": "TEST-OLD", "revision": "1",
        "status": "superseded", "effective_from": "2024-01-01",
        "effective_to": "2025-01-01",
    })
    docs = [current, old]
    assert eligible_documents(docs, request_at("2024-06-15")) == [old]
    assert eligible_documents(docs, request_at("2025-01-01")) == [current]
    assert eligible_documents(docs, request_at("2023-12-31")) == []


def test_draft_is_excluded(record_data):
    draft = DocumentRecord.model_validate(record_data | {"status": "draft", "effective_from": None})
    assert not is_eligible(draft, request_at())


def test_workspace_isolation(record_data):
    doc = DocumentRecord.model_validate(record_data)
    assert not is_eligible(doc, request_at(workspace="helixpoint"))


def test_external_scope(record_data):
    internal = DocumentRecord.model_validate(record_data)
    external = DocumentRecord.model_validate(record_data | {
        "doc_id": "REF-TEST", "source_id": "REF-TEST", "source_type": "external",
        "tenant_id": None, "status": "reference", "effective_from": None,
        "canonical_url": "https://example.org/reference", "synthetic": False,
    })
    docs = [internal, external]
    assert eligible_documents(docs, request_at()) == [internal]
    assert eligible_documents(docs, request_at(scope="external")) == [external]
    assert eligible_documents(docs, request_at(scope="external", reference_doc_id="REF-OTHER")) == []


def test_manifest_integrity(tmp_path, record_data):
    source = tmp_path / record_data["file_path"]
    source.parent.mkdir(parents=True)
    source.write_bytes(b"a")
    record_data["sha256"] = hashlib.sha256(b"a").hexdigest()
    manifest = tmp_path / "sources.jsonl"
    manifest.write_text(json.dumps(record_data) + "\n", encoding="utf-8")
    assert len(load_manifest(manifest, tmp_path)) == 1
    source.write_bytes(b"b")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_manifest(manifest, tmp_path)
    source.unlink()
    with pytest.raises(ValueError, match="source file missing"):
        load_manifest(manifest, tmp_path)


def test_duplicate_manifest_record(tmp_path, record_data):
    source = tmp_path / record_data["file_path"]
    source.parent.mkdir(parents=True)
    source.write_bytes(b"a")
    record_data["sha256"] = hashlib.sha256(b"a").hexdigest()
    manifest = tmp_path / "sources.jsonl"
    manifest.write_text((json.dumps(record_data) + "\n") * 2, encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate document ID"):
        load_manifest(manifest, tmp_path)
