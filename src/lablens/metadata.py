"""Read the trusted manifest, verify file integrity and resolve search scope."""
import hashlib
import json
from datetime import date
from pathlib import Path

from lablens.config import PROJECT_ROOT, SOURCE_MANIFEST_PATH
from lablens.schemas import AskRequest, DocumentRecord


def verify_source_file(record: DocumentRecord, project_root: Path) -> None:
    raw_root = (project_root / "data" / "raw").resolve()
    relative_path = Path(record.file_path)
    if relative_path.is_absolute():
        raise ValueError(f"{record.doc_id}: source path must be relative.")
    path = (project_root / relative_path).resolve()
    if not path.is_relative_to(raw_root):
        raise ValueError(f"{record.doc_id}: source path is outside data/raw.")
    if path.suffix.lower() != f".{record.file_type}":
        raise ValueError(f"{record.doc_id}: file extension does not match metadata.")
    if not path.is_file():
        raise ValueError(f"{record.doc_id}: source file missing: {path}")
    content = path.read_bytes()
    if len(content) != record.size_bytes:
        raise ValueError(f"{record.doc_id}: file size mismatch.")
    if hashlib.sha256(content).hexdigest() != record.sha256:
        raise ValueError(f"{record.doc_id}: SHA-256 mismatch.")


def load_manifest(
    manifest_path: Path = SOURCE_MANIFEST_PATH,
    project_root: Path = PROJECT_ROOT,
) -> list[DocumentRecord]:
    documents: list[DocumentRecord] = []
    seen_ids: set[str] = set()
    seen_revisions: set[tuple] = set()

    with manifest_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = DocumentRecord.model_validate(json.loads(line))
                if record.doc_id in seen_ids:
                    raise ValueError(f"Duplicate document ID: {record.doc_id}")
                revision_key = (
                    record.source_type,
                    record.tenant_id if record.source_type == "internal" else record.publisher,
                    record.family_id,
                    record.revision,
                )
                if revision_key in seen_revisions:
                    raise ValueError(f"Duplicate family revision: {revision_key}")
                verify_source_file(record, project_root)
            except (ValueError, OSError) as error:
                raise ValueError(f"Manifest line {line_number}: {error}") from error
            seen_ids.add(record.doc_id)
            seen_revisions.add(revision_key)
            documents.append(record)

    if not documents:
        raise ValueError("Source manifest is empty.")
    return documents


def is_eligible(document: DocumentRecord, request: AskRequest) -> bool:
    if document.source_type != request.scope:
        return False

    if request.scope == "external":
        return (
            request.reference_doc_id is None
            or document.doc_id == request.reference_doc_id
        )

    if document.tenant_id != request.workspace:
        return False
    if document.status not in ("approved", "superseded"):
        return False
    if document.effective_from is None or request.as_of < document.effective_from:
        return False
    if document.effective_to is not None and request.as_of >= document.effective_to:
        return False
    return True


def eligible_documents(
    documents: list[DocumentRecord], request: AskRequest
) -> list[DocumentRecord]:
    return [document for document in documents if is_eligible(document, request)]


def main() -> None:
    documents = load_manifest()
    print(f"Validated documents: {len(documents)}")
    print("All source file hashes and sizes match.")
    print()
    scenarios = [
        ("NovaCell current", "novacell", "internal", date(2026, 11, 28)),
        ("NovaCell historical", "novacell", "internal", date(2024, 6, 15)),
        ("HelixPoint current", "helixpoint", "internal", date(2026, 11, 28)),
        ("External references", "novacell", "external", date(2026, 11, 28)),
    ]
    for label, workspace, scope, as_of in scenarios:
        request = AskRequest(question="Inspect eligible documents", workspace=workspace, scope=scope, as_of=as_of)
        eligible = eligible_documents(documents, request)
        print(f"{label} ({as_of}): {len(eligible)} documents")
        print(", ".join(sorted(document.doc_id for document in eligible)))
        print()


if __name__ == "__main__":
    main()
