"""Typed contracts for source documents and query scope."""
from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Workspace = Literal["novacell", "helixpoint"]
Scope = Literal["internal", "external"]


class DocumentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    source_id: str
    doc_id: str
    family_id: str
    tenant_id: Workspace | None
    title: str
    publisher: str
    revision: str
    revision_date: date | None
    status: Literal["approved", "superseded", "draft", "reference", "withdrawn", "unknown"]
    source_type: Scope
    effective_from: date | None
    effective_to: date | None
    file_type: Literal["pdf", "docx", "md"]
    mime_type: str
    file_path: str
    canonical_url: str | None
    retrieved_at: datetime | None
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    page_count: int | None = Field(ge=1)
    size_bytes: int = Field(gt=0)
    synthetic: bool
    license_url: str | None
    license_id: str
    allowed_use: str
    review_status: str

    @model_validator(mode="after")
    def validate_metadata(self) -> "DocumentRecord":
        if self.effective_to is not None and (
            self.effective_from is None or self.effective_to <= self.effective_from
        ):
            raise ValueError("Effective end must be later than effective start.")

        if self.source_type == "internal":
            if self.tenant_id is None or self.status == "reference":
                raise ValueError("Internal documents require a workspace and an internal status.")
            if self.status in ("approved", "superseded") and self.effective_from is None:
                raise ValueError("Approved and superseded documents require an effective start.")
            if self.status == "superseded" and self.effective_to is None:
                raise ValueError("Superseded documents require an effective end.")
            if self.status == "draft" and (self.effective_from is not None or self.effective_to is not None):
                raise ValueError("Draft documents cannot have an effective interval.")
        else:
            if self.tenant_id is not None or self.status != "reference":
                raise ValueError("External references must not belong to an internal workspace.")
            if self.effective_from is not None or self.effective_to is not None:
                raise ValueError("External reference dates must not be treated as local effective dates.")
            if not self.canonical_url:
                raise ValueError("External references require a source URL.")

        expected_mime = {
            "pdf": "application/pdf",
            "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "md": "text/markdown",
        }
        if self.mime_type != expected_mime[self.file_type]:
            raise ValueError("MIME type does not match file type.")
        if (self.file_type == "pdf") != (self.page_count is not None):
            raise ValueError("Only PDFs have a recorded fixed page count.")
        return self


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    question: str = Field(min_length=1)
    workspace: Workspace = "novacell"
    scope: Scope = "internal"
    as_of: date
    reference_doc_id: str | None = None

    @model_validator(mode="after")
    def validate_scope(self) -> "AskRequest":
        if self.reference_doc_id is not None and self.scope != "external":
            raise ValueError("Reference document selection requires external scope.")
        return self
