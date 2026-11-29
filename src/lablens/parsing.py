"""Extract source blocks without embeddings or LLM calls."""
import json
import re
from pathlib import Path
from typing import Literal

from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph
from pydantic import BaseModel, ConfigDict, Field
from pypdf import PdfReader

from lablens.config import PROJECT_ROOT, PROCESSED_DIR
from lablens.metadata import load_manifest, verify_source_file
from lablens.schemas import DocumentRecord


class SourceBlock(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    block_id: str
    doc_id: str
    source_anchor: str
    kind: Literal["text", "table_row"] = "text"
    section: str | None = None
    page: int | None = Field(default=None, ge=1)
    text: str = Field(min_length=1)
    table_index: int | None = Field(default=None, ge=1)
    row_index: int | None = Field(default=None, ge=1)
    indexable: bool = True


class ParsedDocument(BaseModel):
    doc_id: str
    source_sha256: str
    parser_version: str = "v1"
    blocks: list[SourceBlock]
    warnings: list[str] = Field(default_factory=list)


# Heuristic, not a general PDF layout detector. Avoid numbered list items
# with long sentences and dotted table-of-contents leaders where possible.
NUMBERED_HEADING = re.compile(r"^\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{1,100}$")
PAGE_NUMBER = re.compile(r"^Page\s+\d+(?:\s+of\s+\d+)?$", re.IGNORECASE)
MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
# Known layout-risk pages from corpus discovery. Retain the text for inspection,
# but do not use flattened diagrams/complex table text as answer evidence.
LAYOUT_RISK = {"REF-003": {7}, "REF-004": {8}}


def normalize_text(text: str) -> str:
    """Normalize horizontal whitespace, retaining line boundaries and symbols."""
    return "\n".join(
        re.sub(r"[^\S\n]+", " ", line).strip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        if line.strip()
    )


def block(record: DocumentRecord, anchor: str, text: str, **kwargs) -> SourceBlock:
    return SourceBlock(
        block_id=f"{record.doc_id}:{anchor}", doc_id=record.doc_id,
        source_anchor=anchor, text=text, **kwargs,
    )


def is_pdf_heading(line: str) -> bool:
    return bool(NUMBERED_HEADING.fullmatch(line)) and not (
        "..." in line or line.endswith((".", ";", ":"))
    )


def parse_pdf(record: DocumentRecord, path: Path) -> ParsedDocument:
    reader = PdfReader(path)
    if reader.is_encrypted and reader.decrypt("") == 0:
        raise ValueError("PDF requires a password to open.")
    if len(reader.pages) != record.page_count:
        raise ValueError("PDF page count does not match manifest.")

    blocks = []
    warnings = []
    section = None
    for page_number, page in enumerate(reader.pages, start=1):
        raw = normalize_text(page.extract_text() or "")
        if not raw:
            warnings.append(f"Page {page_number}: no extractable text; OCR unsupported.")
            continue
        lines = raw.splitlines()
        # Remove only known synthetic page furniture and standalone page labels.
        # Do not indiscriminately remove repeated lines from real policies.
        furniture = {
            record.publisher,
            f"{record.family_id} | Rev {record.revision} | {record.status.upper()}",
            "SYNTHETIC TRAINING FIXTURE - NOT AN ACTUAL LAB POLICY",
        } if record.synthetic else set()
        lines = [line for line in lines if line not in furniture and not PAGE_NUMBER.fullmatch(line)]
        risky = page_number in LAYOUT_RISK.get(record.doc_id, set())
        if risky:
            warnings.append(f"Page {page_number}: known complex layout; excluded from retrieval.")
        segment = 0
        pending = []

        def flush():
            nonlocal segment
            if pending:
                segment += 1
                blocks.append(block(record, f"page:{page_number}:block:{segment}",
                    "\n".join(pending), section=section, page=page_number, indexable=not risky))
                pending.clear()

        for line in lines:
            if is_pdf_heading(line):
                flush()
                section = line
            # Preserve heading text in the source, including when it is the
            # only line on a page. Do not discard original extracted evidence.
            pending.append(line)
        flush()
    if not record.synthetic:
        warnings.append("PDF extraction is text-only; layout, tables, diagrams and heading detection are not guaranteed.")
    return ParsedDocument(doc_id=record.doc_id, source_sha256=record.sha256, blocks=blocks, warnings=warnings)


def parse_docx(record: DocumentRecord, path: Path) -> ParsedDocument:
    document = Document(path)
    blocks = []
    warnings = []
    section = None
    paragraph_index = 0
    table_index = 0
    # Iterate body XML to preserve the order of paragraphs and tables.
    for element in document.element.body.iterchildren():
        if element.tag.endswith("}p"):
            paragraph_index += 1
            paragraph = Paragraph(element, document)
            text = normalize_text(paragraph.text)
            if not text:
                continue
            if paragraph.style.name.startswith("Heading") or paragraph.style.name == "Title":
                section = text
            blocks.append(block(record, f"paragraph:{paragraph_index}", text, section=section))
        elif element.tag.endswith("}tbl"):
            table_index += 1
            table = Table(element, document)
            if len(table.rows) < 2:
                warnings.append(f"Table {table_index}: no data rows.")
                continue
            headers = [normalize_text(cell.text) for cell in table.rows[0].cells]
            # V1 supports rectangular tables with a single, nonempty header row.
            if not all(headers) or len(set(headers)) != len(headers) or any(
                row._tr.xpath(".//w:gridSpan | .//w:vMerge") or len(row.cells) != len(headers)
                for row in table.rows
            ):
                warnings.append(f"Table {table_index}: unsupported merged or irregular layout; skipped.")
                continue
            for row_index, row in enumerate(table.rows[1:], start=1):
                values = [normalize_text(cell.text) for cell in row.cells]
                if not any(values):
                    continue
                text = "\n".join(f"{header}: {value}" for header, value in zip(headers, values))
                blocks.append(block(record, f"table:{table_index}:row:{row_index}", text,
                    section=section, kind="table_row", table_index=table_index, row_index=row_index))
    return ParsedDocument(doc_id=record.doc_id, source_sha256=record.sha256, blocks=blocks, warnings=warnings)


def parse_markdown(record: DocumentRecord, path: Path) -> ParsedDocument:
    blocks = []
    headings: list[tuple[int, str]] = []
    pending = []
    start = 1

    def flush(end: int):
        if pending:
            text = normalize_text("\n".join(pending))
            if text:
                blocks.append(block(record, f"lines:{start}-{end}", text,
                    section=" > ".join(title for _, title in headings) or None))
            pending.clear()

    for number, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), start=1):
        heading = MD_HEADING.fullmatch(line)
        if heading:
            flush(number - 1)
            level, title = len(heading.group(1)), heading.group(2)
            headings = [(depth, value) for depth, value in headings if depth < level]
            headings.append((level, title))
        if not line.strip():
            flush(number - 1)
            continue
        if not pending:
            start = number
        pending.append(line)
    if pending:
        flush(number)
    return ParsedDocument(doc_id=record.doc_id, source_sha256=record.sha256, blocks=blocks)


def parse_document(record: DocumentRecord, project_root: Path = PROJECT_ROOT) -> ParsedDocument:
    verify_source_file(record, project_root)
    path = project_root / record.file_path
    parser = {"pdf": parse_pdf, "docx": parse_docx, "md": parse_markdown}[record.file_type]
    result = parser(record, path)
    if not any(item.indexable for item in result.blocks):
        raise ValueError(f"{record.doc_id}: no indexable source blocks.")
    return result


def main() -> None:
    documents = load_manifest()
    results = []
    for record in documents:
        try:
            parsed = parse_document(record)
        except Exception as error:
            raise RuntimeError(f"Parsing failed for {record.doc_id}; output not replaced.") from error
        results.append(parsed)
        print(f"[{record.doc_id}] {len(parsed.blocks)} blocks, {len(parsed.warnings)} warnings")
    output = PROCESSED_DIR / "parsed_documents.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as file:
        for parsed in results:
            file.write(parsed.model_dump_json() + "\n")
    temporary.replace(output)
    all_blocks = [item for parsed in results for item in parsed.blocks]
    print("\nParsing complete")
    print(f"Documents: {len(results)}")
    print(f"Source blocks: {len(all_blocks)}")
    print(f"Indexable blocks: {sum(item.indexable for item in all_blocks)}")
    print(f"Table rows: {sum(item.kind == 'table_row' for item in all_blocks)}")
    print(f"Warnings: {sum(len(parsed.warnings) for parsed in results)}")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
