"""Schemas and validation shared by controlled collection and training."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, asdict
from pathlib import Path

from config import INTENT_CLASSES


MANIFEST_FIELDS = [
    "sample_id",
    "source_sample_id",
    "class",
    "signer_id",
    "is_augmented",
    "augmentation_parent",
    "split",
    "provenance",
    "landmark_path",
    "raw_video_path",
    "sign_definition_id",
    "validation_status",
    "consent_reference",
    "collected_at",
]

ALLOWED_VALIDATION = {"VALIDATED", "UNVALIDATED_R0_SIGN_RESPONSE_VOCABULARY"}
FORBIDDEN_PROVENANCE_TERMS = {"synthetic", "kinematic", "generated_motion", "pseudo_sign"}


@dataclass(frozen=True)
class SampleRecord:
    sample_id: str
    source_sample_id: str
    class_name: str
    signer_id: str
    is_augmented: bool
    augmentation_parent: str
    split: str
    provenance: str
    landmark_path: str
    raw_video_path: str
    sign_definition_id: str
    validation_status: str
    consent_reference: str
    collected_at: str

    def to_row(self) -> dict[str, str]:
        row = asdict(self)
        row["class"] = row.pop("class_name")
        row["is_augmented"] = "true" if self.is_augmented else "false"
        return row


def load_sign_definitions(path: Path) -> dict[str, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    definitions = payload.get("definitions")
    if not isinstance(definitions, list):
        raise ValueError("sign-definition manifest must contain a definitions list")
    result: dict[str, dict] = {}
    required = {
        "id", "class", "reference", "validator", "regional_note",
        "validation_status", "consent_reference", "date",
    }
    for item in definitions:
        if not isinstance(item, dict) or required - set(item):
            raise ValueError(f"sign definition missing fields: {sorted(required - set(item or {}))}")
        if item["class"] not in INTENT_CLASSES:
            raise ValueError(f"unsupported R0 class: {item['class']}")
        if item["validation_status"] not in ALLOWED_VALIDATION:
            raise ValueError(f"invalid validation status: {item['validation_status']}")
        evidence_fields = ("reference", "validator", "regional_note", "consent_reference", "date")
        for field in evidence_fields:
            value = str(item[field]).strip()
            if not value or value.upper() == "EVIDENCE_REQUIRED":
                raise ValueError(f"sign definition {item['id']} has unresolved {field}")
        if item["id"] in result:
            raise ValueError(f"duplicate sign-definition id: {item['id']}")
        result[item["id"]] = item
    return result


def read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != MANIFEST_FIELDS:
            raise ValueError(f"manifest fields must exactly equal {MANIFEST_FIELDS}")
        rows = list(reader)
    validate_rows(rows)
    return rows


def validate_rows(rows: list[dict[str, str]]) -> None:
    if not rows:
        raise ValueError("manifest contains no samples")
    seen: set[str] = set()
    for row in rows:
        if row["sample_id"] in seen:
            raise ValueError(f"duplicate sample_id: {row['sample_id']}")
        seen.add(row["sample_id"])
        if row["class"] not in INTENT_CLASSES:
            raise ValueError(f"unsupported class: {row['class']}")
        provenance = row["provenance"].lower()
        if any(term in provenance for term in FORBIDDEN_PROVENANCE_TERMS):
            raise ValueError(f"forbidden synthetic provenance: {row['sample_id']}")
        if not row["signer_id"].strip() or not row["consent_reference"].strip():
            raise ValueError(f"missing signer or consent trace: {row['sample_id']}")
        if row["validation_status"] not in ALLOWED_VALIDATION:
            raise ValueError(f"invalid validation status: {row['sample_id']}")
        augmented = row["is_augmented"].lower() == "true"
        if augmented and (
            not row["augmentation_parent"]
            or row["augmentation_parent"] == row["sample_id"]
        ):
            raise ValueError(f"augmented sample lacks a parent: {row['sample_id']}")
        if not augmented and row["augmentation_parent"]:
            raise ValueError(f"original sample has augmentation_parent: {row['sample_id']}")


def append_record(path: Path, record: SampleRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow(record.to_row())
