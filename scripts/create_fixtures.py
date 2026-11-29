"""Build the original, fictional LabLens corpus and merge its manifest."""
import hashlib
import json
from collections import Counter
from io import BytesIO
from pathlib import Path
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from docx import Document
from docx.shared import Inches, Pt
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

from lablens.config import PROJECT_ROOT, SYNTHETIC_DIR, SOURCE_MANIFEST_PATH

FIXTURES_PATH = PROJECT_ROOT / "data" / "manifests" / "synthetic_fixtures.json"
TENANTS = {"novacell": "NovaCell Research", "helixpoint": "HelixPoint Bioscience"}
MIME_TYPES = {
    "pdf": "application/pdf",
    "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "md": "text/markdown",
}


def metadata_line(fixture: dict) -> str:
    start = fixture["effective_from"] or "Not effective"
    end = fixture["effective_to"] or "Open-ended"
    if fixture["status"] == "draft":
        end = "Not applicable"
    return (
        f"{fixture['family_id']} | Revision {fixture['revision']} | "
        f"{fixture['status'].upper()} | Effective from: {start} | "
        f"Effective to (exclusive): {end}"
    )


def render_pdf(fixture: dict) -> bytes:
    buffer = BytesIO()
    styles = getSampleStyleSheet()
    styles["Normal"].fontSize = 10.5
    styles["Normal"].leading = 15
    styles["Normal"].spaceAfter = 8
    styles["Heading2"].textColor = colors.HexColor("#23445A")
    styles["Heading2"].spaceBefore = 14
    styles["Heading2"].spaceAfter = 6
    pdf = SimpleDocTemplate(
        buffer, pagesize=letter, leftMargin=54, rightMargin=54,
        topMargin=78, bottomMargin=60, title=fixture["title"],
        author="LabLens synthetic fixtures", invariant=1,
    )

    def decorate(canvas, document):
        canvas.saveState()
        canvas.setFont("Helvetica-Bold", 10)
        canvas.setFillColor(colors.HexColor("#23445A"))
        canvas.drawString(54, 753, TENANTS[fixture["tenant_id"]])
        canvas.setFont("Helvetica", 9)
        canvas.drawString(54, 738, f"{fixture['family_id']} | Rev {fixture['revision']} | {fixture['status'].upper()}")
        canvas.setStrokeColor(colors.HexColor("#B9C5CC"))
        canvas.line(54, 729, 558, 729)
        canvas.line(54, 48, 558, 48)
        canvas.setFillColor(colors.HexColor("#475569"))
        canvas.drawString(54, 34, "SYNTHETIC TRAINING FIXTURE - NOT AN ACTUAL LAB POLICY")
        canvas.drawRightString(558, 34, f"Page {document.page}")
        canvas.restoreState()

    story = [Paragraph(escape(fixture["title"]), styles["Title"]),
             Paragraph(escape(metadata_line(fixture)), styles["Normal"]), Spacer(1, 8)]
    for index, section in enumerate(fixture["sections"]):
        # Two related sections per page create predictable page anchors.
        if index and index % 2 == 0:
            story.append(PageBreak())
        story.append(Paragraph(escape(section["heading"]), styles["Heading2"]))
        for text in section["paragraphs"]:
            story.append(Paragraph(escape(text), styles["Normal"]))
    pdf.build(story, onFirstPage=decorate, onLaterPages=decorate)
    return buffer.getvalue()


def normalize_docx_zip(content: bytes) -> bytes:
    """Remove varying ZIP entry timestamps for reproducible fixture bytes."""
    result = BytesIO()
    with ZipFile(BytesIO(content)) as source, ZipFile(result, "w") as target:
        for name in sorted(source.namelist()):
            info = ZipInfo(name, date_time=(2020, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.create_system = 0
            target.writestr(info, source.read(name))
    return result.getvalue()


def render_docx(fixture: dict) -> bytes:
    document = Document()
    document.core_properties.title = fixture["title"]
    document.core_properties.author = "LabLens synthetic fixtures"
    document.sections[0].top_margin = Inches(0.8)
    document.sections[0].bottom_margin = Inches(0.8)
    document.styles["Normal"].font.name = "Calibri"
    document.styles["Normal"].font.size = Pt(11)
    document.sections[0].header.paragraphs[0].text = TENANTS[fixture["tenant_id"]]
    document.sections[0].footer.paragraphs[0].text = "SYNTHETIC TRAINING FIXTURE - NOT AN ACTUAL LAB POLICY"
    document.add_heading(fixture["title"], 0)
    document.add_paragraph(metadata_line(fixture))
    for section in fixture["sections"]:
        document.add_heading(section["heading"], level=1)
        for text in section["paragraphs"]:
            document.add_paragraph(text)
        if "table" in section:
            data = section["table"]
            table = document.add_table(rows=1, cols=len(data["headers"]))
            table.style = "Light Shading Accent 1"
            for cell, text in zip(table.rows[0].cells, data["headers"]):
                cell.text = text
            for row in data["rows"]:
                for cell, text in zip(table.add_row().cells, row):
                    cell.text = text
    buffer = BytesIO()
    document.save(buffer)
    return normalize_docx_zip(buffer.getvalue())


def render_markdown(fixture: dict) -> bytes:
    lines = [f"# {fixture['title']}", "", TENANTS[fixture["tenant_id"]],
             "", metadata_line(fixture), "",
             "SYNTHETIC TRAINING FIXTURE - NOT AN ACTUAL LAB POLICY", ""]
    for section in fixture["sections"]:
        lines.extend([f"## {section['heading']}", ""])
        for text in section["paragraphs"]:
            lines.extend([text, ""])
    return ("\n".join(lines).rstrip() + "\n").encode("utf-8")


def generate(fixture: dict) -> tuple[bytes, int | None]:
    kind = fixture["file_type"]
    if kind == "pdf":
        content = render_pdf(fixture)
        reader = PdfReader(BytesIO(content))
        assert all((page.extract_text() or "").strip() for page in reader.pages)
        return content, len(reader.pages)
    if kind == "docx":
        content = render_docx(fixture)
        document = Document(BytesIO(content))
        assert len(document.tables) == sum("table" in s for s in fixture["sections"])
        return content, None
    if kind == "md":
        return render_markdown(fixture), None
    raise ValueError(f"Unsupported format: {kind}")


def sha256(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    fixtures = json.loads(FIXTURES_PATH.read_text(encoding="utf-8"))
    if len(fixtures) != 16 or len({f["doc_id"] for f in fixtures}) != 16:
        raise ValueError("Expected exactly 16 unique synthetic fixtures.")
    if not SOURCE_MANIFEST_PATH.exists():
        raise FileNotFoundError("Run scripts/download_sources.py first.")
    records = {}
    for line in SOURCE_MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            if record["doc_id"] in records:
                raise ValueError("Duplicate document ID in existing manifest.")
            records[record["doc_id"]] = record
    if {r["doc_id"] for r in records.values() if r["source_type"] == "external"} != {f"REF-{i:03}" for i in range(1, 9)}:
        raise ValueError("Expected the eight acquired FDA source records.")

    pending = []
    print("LabLens - Synthetic Fixture Generation")
    for fixture in fixtures:
        doc_id = fixture["doc_id"]
        kind = fixture["file_type"]
        tenant = fixture["tenant_id"]
        path = SYNTHETIC_DIR / tenant / f"{doc_id}.{kind}"
        content, page_count = generate(fixture)
        digest = sha256(content)
        old = records.get(doc_id)
        # Never silently replace a previously recorded corpus snapshot.
        if old and old["sha256"] != digest:
            raise ValueError(f"Generated bytes changed for {doc_id}; review before replacing.")
        if path.exists() and sha256(path.read_bytes()) != digest:
            raise ValueError(f"Existing file changed for {doc_id}; review before replacing.")
        record = {k: v for k, v in fixture.items() if k != "sections"}
        record.update({
            "source_id": doc_id, "publisher": TENANTS[tenant],
            "revision_date": "2026-10-01" if doc_id == "NC-003" else fixture["effective_from"],
            "source_type": "internal", "mime_type": MIME_TYPES[kind],
            "file_path": path.relative_to(PROJECT_ROOT).as_posix(),
            "canonical_url": None, "retrieved_at": None,
            "sha256": digest, "page_count": page_count,
            "size_bytes": len(content), "synthetic": True,
            "license_url": None, "license_id": "original-synthetic-fixture",
            "allowed_use": "portfolio_demo", "review_status": "original_synthetic",
        })
        pending.append((path, content, record))

    # Only write after all 16 documents have been generated and checked.
    for path, content, record in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        action = "Verified existing" if path.exists() else "Created"
        if not path.exists():
            path.write_bytes(content)
        records[record["doc_id"]] = record
        print(f"[{record['doc_id']}] {action}: {path.name}")

    temporary = SOURCE_MANIFEST_PATH.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for record in records.values():
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    temporary.replace(SOURCE_MANIFEST_PATH)

    counts = Counter(f["file_type"] for f in fixtures)
    print("\nGeneration complete")
    print(f"Synthetic documents: {len(fixtures)}")
    print(f"Synthetic formats: {counts['pdf']} PDF, {counts['docx']} DOCX, {counts['md']} Markdown")
    print(f"Total manifest records: {len(records)}")
    print(f"Manifest: {SOURCE_MANIFEST_PATH}")


if __name__ == "__main__":
    main()
