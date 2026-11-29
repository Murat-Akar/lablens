import hashlib
from pathlib import Path

import pytest
from docx import Document
from pypdf import PdfReader, PdfWriter
from reportlab.pdfgen import canvas

from lablens.parsing import normalize_text, parse_document
from lablens.schemas import DocumentRecord


def record_for(path: Path, root: Path, doc_id="TEST-001") -> DocumentRecord:
    kind = path.suffix[1:]
    content = path.read_bytes()
    page_count = None
    if kind == "pdf":
        reader = PdfReader(path)
        if reader.is_encrypted:
            reader.decrypt("")
        page_count = len(reader.pages)
    return DocumentRecord(
        source_id=doc_id, doc_id=doc_id, family_id="SOP-TEST",
        tenant_id="novacell", title="Test", publisher="Test lab", revision="1",
        revision_date="2025-01-01", status="approved", source_type="internal",
        effective_from="2025-01-01", effective_to=None, file_type=kind,
        mime_type={"pdf": "application/pdf", "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "md": "text/markdown"}[kind],
        file_path=path.relative_to(root).as_posix(), canonical_url=None,
        retrieved_at=None, sha256=hashlib.sha256(content).hexdigest(),
        page_count=page_count, size_bytes=len(content), synthetic=True,
        license_url=None, license_id="original-synthetic-fixture",
        allowed_use="portfolio_demo", review_status="original_synthetic",
    )


@pytest.fixture
def raw(tmp_path):
    path = tmp_path / "data" / "raw"
    path.mkdir(parents=True)
    return path


def sample_pdf(path):
    pdf = canvas.Canvas(str(path))
    pdf.drawString(50, 750, "Test lab")
    pdf.drawString(50, 700, "1. Document Review")
    pdf.drawString(50, 680, "Review every six months.")
    pdf.drawString(50, 35, "Page 1")
    pdf.showPage()
    pdf.drawString(50, 700, "2. Record retention")
    pdf.drawString(50, 680, "Retain for five years.")
    pdf.save()


def test_normalize():
    assert normalize_text("  ID-12\t  5 years\r\n\n  next  ") == "ID-12 5 years\nnext"


def test_pdf_pages_and_headings(tmp_path, raw):
    path = raw / "test.pdf"
    sample_pdf(path)
    result = parse_document(record_for(path, tmp_path), tmp_path)
    assert [b.page for b in result.blocks] == [1, 2]
    assert result.blocks[0].section == "1. Document Review"
    assert "six months" in result.blocks[0].text
    assert "Test lab" not in result.blocks[0].text
    assert "Page 1" not in result.blocks[0].text
    assert result.blocks[1].source_anchor == "page:2:block:1"


def test_encrypted_pdf(tmp_path, raw):
    original = raw / "plain.pdf"
    sample_pdf(original)
    writer = PdfWriter(clone_from=original)
    writer.encrypt("", algorithm="AES-128")
    path = raw / "encrypted.pdf"
    writer.write(path)
    assert PdfReader(path).is_encrypted
    result = parse_document(record_for(path, tmp_path), tmp_path)
    assert "six months" in result.blocks[0].text


def test_docx_table_context_and_order(tmp_path, raw):
    path = raw / "test.docx"
    doc = Document()
    doc.add_heading("Retention", 1)
    table = doc.add_table(rows=0, cols=3)
    for row in [("Record category", "Retention period", "Starting event"),
                ("Maintenance", "5 years", "Retirement"), ("Audits", "7 years", "Closure")]:
        for cell, value in zip(table.add_row().cells, row):
            cell.text = value
    doc.add_paragraph("End of schedule.")
    doc.save(path)
    result = parse_document(record_for(path, tmp_path), tmp_path)
    rows = [b for b in result.blocks if b.kind == "table_row"]
    assert len(rows) == 2
    assert rows[0].text == "Record category: Maintenance\nRetention period: 5 years\nStarting event: Retirement"
    assert "7 years" not in rows[0].text
    assert rows[0].source_anchor == "table:1:row:1"
    assert rows[0].section == "Retention"
    assert rows[0].page is None
    assert result.blocks[-1].text == "End of schedule."


def test_markdown_anchors(tmp_path, raw):
    path = raw / "test.md"
    path.write_text("# Policy\n\n## Review\n\nEvery six months.\n", encoding="utf-8")
    result = parse_document(record_for(path, tmp_path), tmp_path)
    last = result.blocks[-1]
    assert last.section == "Policy > Review"
    assert last.source_anchor == "lines:5-5"
    assert last.page is None


def test_source_integrity(tmp_path, raw):
    path = raw / "test.md"
    path.write_text("Original", encoding="utf-8")
    record = record_for(path, tmp_path)
    path.write_text("Modified", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        parse_document(record, tmp_path)


def test_empty_document_rejected(tmp_path, raw):
    path = raw / "test.md"
    path.write_text(" \n", encoding="utf-8")
    with pytest.raises(ValueError, match="no indexable"):
        parse_document(record_for(path, tmp_path), tmp_path)
