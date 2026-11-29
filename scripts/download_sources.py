
import hashlib
import json
from datetime import datetime, timezone
from io import BytesIO

import httpx
from pypdf import PdfReader

from lablens.config import (
    PROJECT_ROOT,
    FDA_DIR,
    SOURCE_MANIFEST_PATH,
)


FDA_BASE_URL = "https://www.fda.gov/media"

FDA_REUSE_POLICY = (
    "https://www.fda.gov/about-fda/about-website/website-policies"
)

# Trusted, manually verified source metadata.
SOURCES = [
    {
        "doc_id": "REF-001",
        "family_id": "MAN-000025",
        "title": "Regulatory Testing Laboratory Manual of Quality Policies",
        "revision": "07",
        "revision_date": "2025-07-01",
        "media_id": "187901",
        "expected_pages": 45,
    },
    {
        "doc_id": "REF-002",
        "family_id": "MAN-000025",
        "title": "ORA Manual of Quality Policies",
        "revision": "05",
        "revision_date": "2022-06-14",
        "media_id": "73734",
        "expected_pages": 46,
    },
    {
        "doc_id": "REF-003",
        "family_id": "MAN-000026",
        "title": "Document Control and Management",
        "revision": "03",
        "revision_date": "2023-07-11",
        "media_id": "73789",
        "expected_pages": 9,
    },
    {
        "doc_id": "REF-004",
        "family_id": "ORA-LAB.4.13",
        "title": "Record and Data Management",
        "revision": "02",
        "revision_date": "2019-05-15",
        "media_id": "73870",
        "expected_pages": 11,
    },
    {
        "doc_id": "REF-005",
        "family_id": "MAN-000033",
        "title": "Audits",
        "revision": "04",
        "revision_date": "2022-10-07",
        "media_id": "73876",
        "expected_pages": 13,
    },
    {
        "doc_id": "REF-006",
        "family_id": "MAN-000034",
        "title": "Management Review",
        "revision": "03",
        "revision_date": "2023-07-11",
        "media_id": "73885",
        "expected_pages": 7,
    },
    {
        "doc_id": "REF-007",
        "family_id": "ORA-LAB.5.5.1",
        "title": "Equipment Records",
        "revision": "02",
        "revision_date": "2019-06-06",
        "media_id": "73942",
        "expected_pages": 6,
    },
    {
        "doc_id": "REF-008",
        "family_id": "CFSAN-LQM",
        "title": "CFSAN Laboratory Quality Manual",
        "revision": "4",
        "revision_date": None,
        "media_id": "79152",
        "expected_pages": 28,
    },
]


def calculate_sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()



def validate_pdf(content: bytes, expected_pages: int) -> int:
    if not content.startswith(b"%PDF-"):
        raise ValueError("Downloaded content is not a PDF.")

    reader = PdfReader(BytesIO(content))

    if reader.is_encrypted:
        result = reader.decrypt("")

        if result == 0:
            raise ValueError(
                "PDF requires a password to open."
            )

        print("Encrypted PDF opened successfully.")

    page_count = len(reader.pages)

    if page_count != expected_pages:
        raise ValueError(
            f"Expected {expected_pages} pages, found {page_count}. "
            "The source may have changed."
        )

    if not (reader.pages[0].extract_text() or "").strip():
        raise ValueError("First page contains no extractable text.")

    return page_count



def load_existing_manifest() -> dict:
    if not SOURCE_MANIFEST_PATH.exists():
        return {}

    records = {}

    with SOURCE_MANIFEST_PATH.open(
        "r", encoding="utf-8"
    ) as file:
        for line in file:
            if line.strip():
                record = json.loads(line)
                records[record["doc_id"]] = record

    return records


def acquire_document(
    client: httpx.Client,
    source: dict,
    existing_record: dict | None = None,
) -> dict:

    doc_id = source["doc_id"]
    url = f"{FDA_BASE_URL}/{source['media_id']}/download"
    file_path = FDA_DIR / f"{doc_id}.pdf"

    print(f"\n[{doc_id}] {source['title']}")

    if file_path.exists():
        print("Using existing local file.")
        content = file_path.read_bytes()
    else:
        print("Downloading...")

        response = client.get(url)
        response.raise_for_status()
        content = response.content

    page_count = validate_pdf(
        content,
        source["expected_pages"],
    )

    sha256 = calculate_sha256(content)

    if existing_record and sha256 != existing_record["sha256"]:
        raise ValueError(
            f"Content hash changed for {doc_id}. "
            "Manual review is required before replacing the source."
        )

    if not file_path.exists():
        file_path.write_bytes(content)

    record = {
        "source_id": doc_id,
        "doc_id": doc_id,
        "family_id": source["family_id"],
        "tenant_id": None,
        "title": source["title"],
        "publisher": "U.S. Food and Drug Administration",
        "revision": source["revision"],
        "revision_date": source["revision_date"],
        "status": "reference",
        "source_type": "external",
        "effective_from": None,
        "effective_to": None,
        "file_type": "pdf",
        "mime_type": "application/pdf",
        "file_path": file_path.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "canonical_url": url,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "sha256": sha256,
        "page_count": page_count,
        "size_bytes": len(content),
        "synthetic": False,
        "license_url": FDA_REUSE_POLICY,
        "license_id": "FDA-website-policy",
        "allowed_use": "local_development",
        "review_status": "document_rights_review_pending",
    }

    # Preserve previously recorded provenance and review decisions.
    if existing_record:
        record["retrieved_at"] = existing_record["retrieved_at"]
        record["allowed_use"] = existing_record["allowed_use"]
        record["review_status"] = existing_record["review_status"]

    print(f"Pages: {page_count}")
    print(f"Size: {len(content) / 1024:.1f} KB")
    print(f"SHA-256: {sha256[:16]}...")
    print("Validated successfully.")

    return record


def main() -> None:
    FDA_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_MANIFEST_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    existing_records = load_existing_manifest()

    records = []
    failures = []

    print("=" * 60)
    print("LabLens - FDA Source Acquisition")
    print("=" * 60)

    with httpx.Client(
        timeout=60.0,
        follow_redirects=True,
        headers={"User-Agent": "LabLens-Portfolio/1.0"},
    ) as client:

        for source in SOURCES:
            try:
                record = acquire_document(
                    client,
                    source,
                    existing_records.get(source["doc_id"]),
                )
                records.append(record)

            except Exception as error:
                failures.append(
                    (source["doc_id"], str(error))
                )
                print(f"FAILED: {error}")

    if failures:
        print("\nAcquisition incomplete.")

        for doc_id, error in failures:
            print(f"{doc_id}: {error}")

        print("Existing manifest has not been replaced.")
        raise SystemExit(1)

    # Preserve other records, including future synthetic documents.
    existing_records.update(
        {record["doc_id"]: record for record in records}
    )

    temporary_path = SOURCE_MANIFEST_PATH.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        for record in existing_records.values():
            file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    temporary_path.replace(SOURCE_MANIFEST_PATH)

    print("\n" + "=" * 60)
    print("Acquisition complete")
    print("=" * 60)

    print(f"Documents: {len(records)}")
    print(f"Total pages: {sum(r['page_count'] for r in records)}")
    print(f"Failed documents: {len(failures)}")
    print(f"Manifest: {SOURCE_MANIFEST_PATH}")
    print("Public reuse review: pending")


if __name__ == "__main__":
    main()
