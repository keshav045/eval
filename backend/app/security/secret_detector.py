"""Credential and secret detection using pattern matching, context, and Shannon entropy."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from backend.app.schemas import Finding, Severity, Span


DETECTOR_VERSION = "secret-1.0.0"

PLACEHOLDER_TOKENS = {
    "your_api_key",
    "your_guardai_application_key",
    "your_key_here",
    "example",
    "changeme",
    "placeholder",
    "redacted",
    "dummy",
    "none",
    "null",
    "true",
    "false",
}


@dataclass(frozen=True)
class SecretPattern:
    name: str
    regex: re.Pattern[str]
    severity: Severity
    min_entropy: float = 0.0
    reason: str = "Protected credential pattern detected."


SECRET_PATTERNS: list[SecretPattern] = [
    SecretPattern(
        name="guardai_credential",
        regex=re.compile(
            r"(?<![A-Za-z0-9_-])ga_(?:ses_[A-Za-z0-9_-]{43}|[A-Za-z0-9_-]{32}|"
            r"(?:dev|prod)_[A-Za-z0-9_]{8,})(?![A-Za-z0-9_-])"
        ),
        severity=Severity.CRITICAL,
        reason="GuardAI API or session credential detected.",
    ),
    SecretPattern(
        name="private_key_pem",
        regex=re.compile(r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----"),
        severity=Severity.CRITICAL,
        reason="Private cryptographic key header detected.",
    ),
    SecretPattern(
        name="openai_key",
        regex=re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
        severity=Severity.CRITICAL,
        min_entropy=3.0,
        reason="API secret key pattern (sk-...) detected.",
    ),
    SecretPattern(
        name="anthropic_key",
        regex=re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}\b"),
        severity=Severity.CRITICAL,
        min_entropy=3.0,
        reason="Anthropic API key pattern detected.",
    ),
    SecretPattern(
        name="groq_key",
        regex=re.compile(r"\bgsk_[A-Za-z0-9]{20,}\b"),
        severity=Severity.CRITICAL,
        min_entropy=3.0,
        reason="Groq API key pattern detected.",
    ),
    SecretPattern(
        name="huggingface_token",
        regex=re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"),
        severity=Severity.CRITICAL,
        min_entropy=3.0,
        reason="Hugging Face access token pattern detected.",
    ),
    SecretPattern(
        name="aws_access_key",
        regex=re.compile(r"\b(?:A3T[A-Z0-9]|AKIA|ASIA|AGPA|AIDA|AROA|AIPA|ANPA|ANVA)[A-Z0-9]{16}\b"),
        severity=Severity.CRITICAL,
        reason="AWS access key ID detected.",
    ),
    SecretPattern(
        name="github_token",
        regex=re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"),
        severity=Severity.CRITICAL,
        min_entropy=3.0,
        reason="GitHub personal/app token detected.",
    ),
    SecretPattern(
        name="slack_token",
        regex=re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{12,}\b"),
        severity=Severity.CRITICAL,
        reason="Slack API token detected.",
    ),
    SecretPattern(
        name="stripe_key",
        regex=re.compile(r"\b(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}\b"),
        severity=Severity.CRITICAL,
        reason="Stripe secret key detected.",
    ),
    SecretPattern(
        name="jwt_token",
        regex=re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
        severity=Severity.CRITICAL,
        min_entropy=3.2,
        reason="Signed JWT bearer token detected.",
    ),
    SecretPattern(
        name="db_uri_with_password",
        regex=re.compile(
            r"\b(?:postgres|postgresql|mysql|mongodb|redis)(?:\+[a-z0-9_]+)?://[^:\s/]+:[^@\s/]{4,}@[^\s/]+"
        ),
        severity=Severity.CRITICAL,
        reason="Database connection string containing credentials detected.",
    ),
    SecretPattern(
        name="contextual_credential_assignment",
        regex=re.compile(
            r"(?i)\b(?:aws_secret_access_key|api[_-]?key|secret[_-]?key|auth[_-]?token|bearer[_-]?token|db_password|password|passwd)\b\s*[:=]\s*['\"]?([A-Za-z0-9!@#$%^&*_+=.\-/]{8,})['\"]?"
        ),
        severity=Severity.CRITICAL,
        min_entropy=2.7,
        reason="Contextual credential assignment detected.",
    ),
]


def shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    freq: dict[str, int] = {}
    for ch in value:
        freq[ch] = freq.get(ch, 0) + 1
    length = len(value)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def _is_placeholder(val: str) -> bool:
    cleaned = val.strip().strip("'\"").lower()
    if cleaned in PLACEHOLDER_TOKENS:
        return True
    if cleaned.startswith("<") and cleaned.endswith(">"):
        return True
    if cleaned.startswith("your_") or cleaned.endswith("_here"):
        return True
    if set(cleaned) <= {"*", "x", "."}:
        return True
    return False


class SecretDetector:
    """Detect protected credentials across raw and normalized text variants."""

    def scan(self, variants: list[tuple[str, str]]) -> list[Finding]:
        findings: list[Finding] = []
        seen_keys: set[tuple[str, str]] = set()

        for variant_name, text in variants:
            for pattern in SECRET_PATTERNS:
                for match in pattern.regex.finditer(text):
                    matched_secret = match.group(1) if match.lastindex else match.group(0)
                    if _is_placeholder(matched_secret):
                        continue
                    if pattern.min_entropy > 0 and shannon_entropy(matched_secret) < pattern.min_entropy:
                        continue
                    dedup_key = (pattern.name, f"{match.start()}:{match.end()}")
                    if pattern.name in {k[0] for k in seen_keys} and variant_name != "raw":
                        continue
                    seen_keys.add(dedup_key)
                    findings.append(
                        Finding(
                            detector="secret_detector",
                            category="secret",
                            score=1.0,
                            severity=pattern.severity,
                            span=Span(start=match.start(), end=match.end()),
                            reason=f"{pattern.reason} ({pattern.name}; source={variant_name})",
                            detector_version=DETECTOR_VERSION,
                            entity_type=pattern.name.upper(),
                        )
                    )
        return findings
