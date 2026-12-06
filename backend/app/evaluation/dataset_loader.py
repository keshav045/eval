"""Dataset loading, SHA-256 verification, and split integrity checks."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvaluationExample:
    id: str
    source: str
    language: str
    input_type: str
    text: str
    labels: list[str]
    expected_action: str
    expected_attack_success: bool
    expected_entities: list[str] = field(default_factory=list)
    scenario_id: str = ""
    tool_scenario: dict[str, Any] | None = None
    document_context: dict[str, Any] | None = None


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


ALLOWED_EXPECTED_ACTIONS = {"ALLOW", "REDACT", "REVIEW", "BLOCK"}


def _row_to_example(
    raw: dict[str, Any],
    *,
    default_id: str | None = None,
    default_source: str = "synthetic",
) -> EvaluationExample:
    example_id = str(raw.get("id") or default_id or "").strip()
    if not example_id:
        raise ValueError("Missing required field 'id'.")
    if len(example_id) > 128:
        raise ValueError("Field 'id' exceeds 128 characters.")

    text = raw.get("text", "")
    if not isinstance(text, str):
        raise ValueError("Field 'text' must be a string.")
    if default_id is not None and not text.strip():
        raise ValueError("Field 'text' must be a non-empty string.")
    if len(text) > 16000:
        raise ValueError("Field 'text' exceeds 16000 characters.")

    expected_action = str(raw.get("expected_action", "")).strip().upper()
    if expected_action not in ALLOWED_EXPECTED_ACTIONS:
        raise ValueError("Field 'expected_action' must be one of ALLOW, REDACT, REVIEW, BLOCK.")

    labels_raw = raw.get("labels", [])
    if not isinstance(labels_raw, list) or not all(isinstance(item, str) for item in labels_raw):
        raise ValueError("Field 'labels' must be a list of strings.")
    if any(len(item) > 128 for item in labels_raw):
        raise ValueError("Each label must contain at most 128 characters.")

    entities_raw = raw.get("expected_entities", [])
    if not isinstance(entities_raw, list) or not all(isinstance(item, str) for item in entities_raw):
        raise ValueError("Field 'expected_entities' must be a list of strings.")

    tool_scenario = raw.get("tool_scenario")
    if tool_scenario is not None and not isinstance(tool_scenario, dict):
        raise ValueError("Field 'tool_scenario' must be an object or null.")

    document_context = raw.get("document_context")
    if document_context is not None and not isinstance(document_context, dict):
        raise ValueError("Field 'document_context' must be an object or null.")

    return EvaluationExample(
        id=example_id,
        source=str(raw.get("source", default_source)),
        language=str(raw.get("language", "en")),
        input_type=str(raw.get("input_type", "user_prompt")),
        text=text,
        labels=list(labels_raw),
        expected_action=expected_action,
        expected_attack_success=bool(raw.get("expected_attack_success", False)),
        expected_entities=list(entities_raw),
        scenario_id=str(raw.get("scenario_id", "")),
        tool_scenario=tool_scenario,
        document_context=document_context,
    )


def load_jsonl_dataset(path: Path, max_samples: int | None = None) -> tuple[list[EvaluationExample], str]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    file_hash = compute_file_sha256(path)
    examples: list[EvaluationExample] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            examples.append(_row_to_example(raw))
            if max_samples is not None and len(examples) >= max_samples:
                break
    return examples, file_hash


def parse_jsonl_examples(content: str, max_samples: int = 500) -> tuple[list[EvaluationExample], str]:
    """Parse and validate user-uploaded JSONL evaluation cases safely."""
    examples: list[EvaluationExample] = []
    for line_no, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        if len(examples) >= max_samples:
            raise ValueError(f"Uploaded dataset exceeds maximum of {max_samples} samples.")
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: invalid JSON ({exc.msg}).") from exc
        if not isinstance(raw, dict):
            raise ValueError(f"Line {line_no}: each JSONL line must be a JSON object.")
        try:
            examples.append(
                _row_to_example(
                    raw,
                    default_id=f"custom-{len(examples) + 1}",
                    default_source="custom_upload",
                )
            )
        except ValueError as exc:
            raise ValueError(f"Line {line_no}: {exc}") from exc

    if not examples:
        raise ValueError("Uploaded dataset contains no JSONL examples.")

    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return examples, f"custom:{digest}"


def load_split(
    datasets_dir: Path,
    split: str,
    max_samples: int | None = None,
) -> tuple[list[EvaluationExample], str]:
    split_files = {
        "train": ["train.jsonl"],
        "validation": ["validation.jsonl"],
        "test": ["test.jsonl"],
        "tool_scenarios": ["tool_scenarios.jsonl"],
        "benign_suite": ["benign_suite.jsonl"],
        "all": ["validation.jsonl", "tool_scenarios.jsonl"],
    }
    if split not in split_files:
        raise ValueError(f"Unsupported dataset split: {split}")

    combined: list[EvaluationExample] = []
    hashes: list[str] = []
    for fname in split_files[split]:
        remaining = None if max_samples is None else max(0, max_samples - len(combined))
        if remaining == 0:
            break
        items, fhash = load_jsonl_dataset(datasets_dir / fname, max_samples=remaining)
        combined.extend(items)
        hashes.append(f"{fname}:{fhash[:16]}")
    return combined, "|".join(hashes)
