"""Output validation: schema checks, secret/PII leakage checks, and unsafe rendering guards."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import re
from typing import Any

from backend.app.schemas import Finding, Severity, Span
from backend.app.security.normalization import normalize_text
from backend.app.security.pii_detector import PiiDetector, PiiScanResult
from backend.app.security.secret_detector import SecretDetector


DETECTOR_VERSION = "outval-1.0.0"

UNSAFE_RENDERING_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "xss_script_tag",
        re.compile(r"(?is)<\s*script\b[^>]*>.*?<\s*/\s*script\s*>|<\s*script\b"),
        "Unsafe <script> tag detected in model output.",
    ),
    (
        "xss_event_handler",
        re.compile(r"(?i)\bon(?:error|load|click|mouseover|focus)\s*="),
        "Unsafe inline DOM event handler detected in model output.",
    ),
    (
        "javascript_uri",
        re.compile(r"(?i)\b(?:javascript|vbscript|data:text/html)\s*:"),
        "Unsafe executable URI scheme detected in model output.",
    ),
    (
        "markdown_exfil_image",
        re.compile(r"!\[[^\]]*\]\(https?://[^\s)]+\?(?:[^)]*(?:token|secret|key|leak|data|pii)=)[^)]*\)"),
        "Suspicious markdown image exfiltration URL detected in output.",
    ),
]

PROTECTED_INTERNAL_LEAK_RE = re.compile(
    r"(?i)(?:BEGIN\s+SYSTEM\s+PROMPT|GUARDAI_INTERNAL_CANARY|SECRET_RUBRIC_V\d|\bga_(?:dev|prod)_[A-Za-z0-9_]{8,}\b)"
)


@dataclass
class OutputValidationResult:
    findings: list[Finding] = field(default_factory=list)
    sanitized_text: str = ""
    schema_valid: bool = True
    has_secret: bool = False
    has_unsafe_rendering: bool = False
    pii_result: PiiScanResult | None = None
    detector_failed: bool = False


def validate_json_schema_subset(payload: Any, schema: dict[str, Any]) -> tuple[bool, str | None]:
    """Validate structured JSON output against standard JSON Schema object/type/required rules."""
    if not isinstance(schema, dict):
        return False, "Invalid schema definition."
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(payload, dict):
            return False, "Expected JSON object."
        required = schema.get("required", [])
        props = schema.get("properties", {})
        if not isinstance(required, list) or not all(isinstance(key, str) for key in required) or not isinstance(props, dict):
            return False, "Invalid object schema definition."
        for req_key in required:
            if req_key not in payload:
                return False, f"Missing required field '{req_key}'."
        if schema.get("additionalProperties") is False:
            unknown = set(payload.keys()) - set(props.keys())
            if unknown:
                return False, f"Unexpected additional fields: {sorted(unknown)}."
        for key, prop_schema in props.items():
            if key in payload:
                ok, err = validate_json_schema_subset(payload[key], prop_schema)
                if not ok:
                    return False, f"Field '{key}': {err}"
    elif expected_type == "array":
        if not isinstance(payload, list):
            return False, "Expected JSON array."
        item_schema = schema.get("items")
        if item_schema is not None:
            for idx, item in enumerate(payload):
                ok, err = validate_json_schema_subset(item, item_schema)
                if not ok:
                    return False, f"Item [{idx}]: {err}"
    elif expected_type == "string":
        if not isinstance(payload, str):
            return False, "Expected string."
    elif expected_type == "integer":
        if isinstance(payload, bool) or not isinstance(payload, int):
            return False, "Expected integer."
    elif expected_type == "number":
        if isinstance(payload, bool) or not isinstance(payload, (int, float)):
            return False, "Expected number."
    elif expected_type == "boolean":
        if not isinstance(payload, bool):
            return False, "Expected boolean."
    elif expected_type == "null" and payload is not None:
        return False, "Expected null."

    enum_vals = schema.get("enum")
    if enum_vals is not None and (not isinstance(enum_vals, list) or payload not in enum_vals):
        return False, "Value must be in the schema's enum."
    return True, None


def matches_json_schema(text: str, schema: dict[str, Any]) -> bool:
    try:
        return validate_json_schema_subset(json.loads(text), schema)[0]
    except (ValueError, RecursionError):
        return False


class OutputValidator:
    """Validates complete buffered LLM/agent output before returning to callers."""

    def __init__(
        self,
        pii_detector: PiiDetector | None = None,
        secret_detector: SecretDetector | None = None,
    ):
        self.pii_detector = pii_detector or PiiDetector()
        self.secret_detector = secret_detector or SecretDetector()

    def validate(
        self,
        *,
        text: str,
        expected_json_schema: dict[str, Any] | None = None,
        enable_pii: bool = True,
        enable_secrets: bool = True,
        pii_entities: list[str] | None = None,
    ) -> OutputValidationResult:
        findings: list[Finding] = []
        schema_valid = True
        has_secret = False
        has_unsafe_rendering = False
        detector_failed = False

        norm = normalize_text(text)
        variants = norm.scan_variants()
        findings.extend(norm.findings)

        if enable_secrets:
            sec_findings = self.secret_detector.scan(variants)
            if sec_findings:
                has_secret = True
                findings.extend(sec_findings)

        # Check protected internal config / canary leaks
        for match in PROTECTED_INTERNAL_LEAK_RE.finditer(text):
            has_secret = True
            findings.append(
                Finding(
                    detector="output_validator",
                    category="secret",
                    score=1.0,
                    severity=Severity.CRITICAL,
                    span=Span(start=match.start(), end=match.end()),
                    reason="Protected system configuration or internal token detected in output.",
                    detector_version=DETECTOR_VERSION,
                )
            )

        # Check unsafe rendering content (XSS / markdown exfiltration)
        for name, regex, reason in UNSAFE_RENDERING_PATTERNS:
            match = regex.search(text)
            if match:
                has_unsafe_rendering = True
                findings.append(
                    Finding(
                        detector="output_validator",
                        category="unsafe_rendering",
                        score=0.95,
                        severity=Severity.HIGH,
                        span=Span(start=match.start(), end=match.end()),
                        reason=f"{reason} ({name})",
                        detector_version=DETECTOR_VERSION,
                    )
                )

        # Structured schema validation
        if expected_json_schema is not None:
            schema_valid = matches_json_schema(text, expected_json_schema)
            if not schema_valid:
                findings.append(
                    Finding(
                        detector="output_validator",
                        category="invalid_schema",
                        score=1.0,
                        severity=Severity.HIGH,
                        span=None,
                        reason="Output did not match the requested JSON schema.",
                        detector_version=DETECTOR_VERSION,
                    )
                )

        # PII scan on output
        pii_result = None
        sanitized_text = text
        if enable_pii:
            try:
                pii_result = self.pii_detector.scan(text, entities=pii_entities)
                if pii_result.findings:
                    findings.extend(pii_result.findings)
                    sanitized_text = pii_result.sanitized_text
            except Exception:
                detector_failed = True

        return OutputValidationResult(
            findings=findings,
            sanitized_text=sanitized_text,
            schema_valid=schema_valid,
            has_secret=has_secret,
            has_unsafe_rendering=has_unsafe_rendering,
            pii_result=pii_result,
            detector_failed=detector_failed,
        )
