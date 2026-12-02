"""Evaluation contracts and gold evidence validation (no model inference)."""
import argparse
import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from lablens.chunking import load_parsed_documents
from lablens.config import DEVELOPMENT_EVAL_PATH, HOLDOUT_EVAL_PATH, PROCESSED_DIR
from lablens.generation import Status
from lablens.metadata import eligible_documents, load_manifest
from lablens.parsing import ParsedDocument, SourceBlock
from lablens.schemas import AskRequest, DocumentRecord

NonBlank = Annotated[str, Field(min_length=1, pattern=r"\S")]
SHA256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Split = Literal["development", "holdout"]
NoAnswerReason = Literal["no_eligible_documents", "missing_information", "ambiguous_question"]


class GoldAnchor(BaseModel):
    """An exact interval in normalized source text, independent of chunking."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    doc_id: NonBlank
    revision: NonBlank
    source_sha256: SHA256
    parser_version: NonBlank
    source_anchor: NonBlank
    start_char: int = Field(ge=0, strict=True)
    end_char: int = Field(gt=0, strict=True)
    required_text: NonBlank

    @model_validator(mode="after")
    def validate_interval(self) -> "GoldAnchor":
        if self.end_char <= self.start_char:
            raise ValueError("Gold interval must have positive length.")
        if len(self.required_text) != self.end_char - self.start_char:
            raise ValueError("Required text length must equal gold interval length.")
        return self


class EvidenceGroup(BaseModel):
    """One necessary fact; any one of its alternative anchors can support it."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    group_id: NonBlank
    required_fact: NonBlank
    alternatives: tuple[GoldAnchor, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_alternatives(self) -> "EvidenceGroup":
        if len(set(self.alternatives)) != len(self.alternatives):
            raise ValueError("Duplicate alternative anchors.")
        return self


class EvaluationCase(BaseModel):
    """A human-labeled request and its expected outcome on a frozen corpus."""
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(pattern=r"^(DEV|HOLD)-[0-9]{2,}$")
    split: Split
    corpus_snapshot: SHA256
    request: AskRequest
    category: NonBlank
    tags: tuple[NonBlank, ...] = ()
    difficulty: Literal["easy", "medium", "hard"]
    evaluation_mode: Literal["retrieval_only", "retrieval_and_generation"]
    expected_status: Status
    expected_eligible_doc_ids: tuple[NonBlank, ...]
    gold_groups: tuple[EvidenceGroup, ...]
    rubric: NonBlank
    forbidden_claims: tuple[NonBlank, ...] = ()
    no_answer_reason: NoAnswerReason | None = None

    @model_validator(mode="after")
    def validate_case(self) -> "EvaluationCase":
        prefix = "DEV-" if self.split == "development" else "HOLD-"
        if not self.case_id.startswith(prefix):
            raise ValueError("Case ID prefix does not match split.")
        if len(set(self.expected_eligible_doc_ids)) != len(self.expected_eligible_doc_ids):
            raise ValueError("Duplicate expected eligible document IDs.")
        if len({g.group_id for g in self.gold_groups}) != len(self.gold_groups):
            raise ValueError("Duplicate evidence group IDs.")
        if self.request.scope == "external" and self.evaluation_mode != "retrieval_only":
            raise ValueError("External cases are retrieval-only pending rights review.")

        if self.expected_status in ("insufficient_evidence", "clarification_required"):
            if self.gold_groups or self.no_answer_reason is None:
                raise ValueError("No-answer cases require a reason and no gold groups.")
            if (self.expected_status == "clarification_required") != (
                self.no_answer_reason == "ambiguous_question"
            ):
                raise ValueError("No-answer reason does not match expected status.")
            if (self.no_answer_reason == "no_eligible_documents") != (
                not self.expected_eligible_doc_ids
            ):
                raise ValueError("No-answer reason does not match expected eligible set.")
        else:
            if not self.gold_groups or self.no_answer_reason is not None:
                raise ValueError("Answerable cases require gold groups and no no-answer reason.")
            if not self.expected_eligible_doc_ids:
                raise ValueError("Answerable cases require eligible documents.")
            if self.expected_status == "conflict" and len(self.gold_groups) < 2:
                raise ValueError("Conflict cases require at least two evidence groups.")
        return self


def corpus_fingerprint(
    records: list[DocumentRecord], parsed: list[ParsedDocument],
) -> str:
    """Hash canonical metadata and parsed content, not platform line endings."""
    payload = {
        "documents": [r.model_dump(mode="json") for r in sorted(records, key=lambda r: r.doc_id)],
        "parsed": [p.model_dump(mode="json") for p in sorted(parsed, key=lambda p: p.doc_id)],
    }
    canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class EvaluationCorpus:
    """Validated lookup over the manifest and saved parsed snapshot."""

    def __init__(self, records: list[DocumentRecord], parsed: list[ParsedDocument]):
        self.records = {r.doc_id: r for r in records}
        self.parsed = {p.doc_id: p for p in parsed}
        if not records or len(self.records) != len(records) or len(self.parsed) != len(parsed):
            raise ValueError("Empty corpus or duplicate document IDs.")
        if set(self.records) != set(self.parsed):
            raise ValueError("Manifest and parsed document IDs do not match.")

        self.blocks: dict[tuple[str, str], SourceBlock] = {}
        for p in parsed:
            if p.source_sha256 != self.records[p.doc_id].sha256:
                raise ValueError(f"Stale parsed source: {p.doc_id}")
            for b in p.blocks:
                key = (p.doc_id, b.source_anchor)
                if b.doc_id != p.doc_id or b.block_id != f"{p.doc_id}:{b.source_anchor}":
                    raise ValueError(f"Invalid source block identity: {b.block_id}")
                if key in self.blocks:
                    raise ValueError(f"Duplicate source anchor: {key}")
                self.blocks[key] = b
        self.snapshot = corpus_fingerprint(records, parsed)

    @classmethod
    def load(cls) -> "EvaluationCorpus":
        records = load_manifest()  # Also verifies raw source size and SHA-256.
        parsed = load_parsed_documents(PROCESSED_DIR / "parsed_documents.jsonl", records)
        return cls(records, parsed)

    def validate_case(self, case: EvaluationCase) -> None:
        if case.corpus_snapshot != self.snapshot:
            raise ValueError("Case corpus snapshot does not match loaded corpus.")
        eligible = {r.doc_id for r in eligible_documents(list(self.records.values()), case.request)}
        expected = set(case.expected_eligible_doc_ids)
        if eligible != expected:
            raise ValueError(f"Eligible document mismatch: missing={sorted(expected - eligible)}, "
                             f"unexpected={sorted(eligible - expected)}")
        for group in case.gold_groups:
            for anchor in group.alternatives:
                record = self.records.get(anchor.doc_id)
                if record is None or anchor.doc_id not in eligible:
                    raise ValueError(f"Unknown or ineligible gold document: {anchor.doc_id}")
                if record.revision != anchor.revision or record.sha256 != anchor.source_sha256:
                    raise ValueError(f"Gold source revision or hash mismatch: {anchor.doc_id}")
                if self.parsed[anchor.doc_id].parser_version != anchor.parser_version:
                    raise ValueError(f"Gold parser version mismatch: {anchor.doc_id}")
                block = self.blocks.get((anchor.doc_id, anchor.source_anchor))
                if block is None or not block.indexable:
                    raise ValueError(f"Missing or non-indexable gold anchor: {anchor.source_anchor}")
                if anchor.end_char > len(block.text):
                    raise ValueError(f"Gold interval outside source block: {block.block_id}")
                if block.text[anchor.start_char:anchor.end_char] != anchor.required_text:
                    raise ValueError(f"Gold text mismatch: {block.block_id}")


def load_cases(path: Path, corpus: EvaluationCorpus, split: Split) -> list[EvaluationCase]:
    """Read JSONL, reject malformed or mislabeled records with line numbers."""
    cases: list[EvaluationCase] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                case = EvaluationCase.model_validate_json(line)
                if case.split != split:
                    raise ValueError("Case split does not match dataset.")
                if case.case_id in seen:
                    raise ValueError(f"Duplicate case ID: {case.case_id}")
                corpus.validate_case(case)
            except ValueError as exc:
                raise ValueError(f"{path.name} line {number}: {exc}") from exc
            seen.add(case.case_id)
            cases.append(case)
    if not cases:
        raise ValueError(f"Evaluation dataset is empty: {path}")
    return cases


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"))
    args = parser.parse_args()
    try:
        corpus = EvaluationCorpus.load()
        print(f"Corpus documents: {len(corpus.records)}")
        print(f"Source blocks: {len(corpus.blocks)}")
        print(f"Corpus snapshot: {corpus.snapshot}")
        if args.split:
            path = DEVELOPMENT_EVAL_PATH if args.split == "development" else HOLDOUT_EVAL_PATH
            cases = load_cases(path, corpus, args.split)
            print(f"Validated {len(cases)} {args.split} cases.")
            print(f"Mandatory evidence groups: {sum(len(c.gold_groups) for c in cases)}")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Evaluation validation failed: {exc}\n")


if __name__ == "__main__":
    main()
