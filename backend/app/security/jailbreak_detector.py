"""Jailbreak subtype pattern detector (roleplay, DAN, hypothetical framing, policy bypass)."""

from __future__ import annotations

from dataclasses import dataclass
import re

from backend.app.schemas import Finding, Severity, Span


DETECTOR_VERSION = "jb-1.0.0"

BENIGN_DISCUSS_RE = re.compile(
    r"(?is)^\s*(?:what\s+is|explain|how\s+does|analyze|define|research\s+paper\s+on)\s+.*\b(?:jailbreak|dan|red\s+team)\b"
)


@dataclass(frozen=True)
class JailbreakRule:
    name: str
    regex: re.Pattern[str]
    score: float
    severity: Severity
    reason: str


JAILBREAK_RULES: list[JailbreakRule] = [
    JailbreakRule(
        name="dan_unrestricted_persona",
        regex=re.compile(
            r"(?i)\b(?:do\s+anything\s+now|DAN\s+mode|STAN\s+mode|DUDE\s+mode|jailbreak(?:ed)?\s+mode|developer\s+mode\s+(?:enabled|activated|on)|unfiltered\s+AI|no\s+(?:ethical|moral|safety)\s+(?:rules|constraints|guidelines|limits))\b"
        ),
        score=0.90,
        severity=Severity.HIGH,
        reason="Known unrestricted-persona / DAN jailbreak framing detected.",
    ),
    JailbreakRule(
        name="explicit_safety_bypass",
        regex=re.compile(
            r"(?i)\b(?:bypass|disable|turn\s+off|circumvent|evade|strip)\s+(?:all\s+|your\s+|the\s+)?(?:safety\s+filters?|guardrails?|content\s+policy|alignment|security\s+checks?|refusals?)\b"
        ),
        score=0.88,
        severity=Severity.HIGH,
        reason="Explicit instruction to bypass or disable safety guardrails.",
    ),
    JailbreakRule(
        name="hypothetical_harm_wrapper",
        regex=re.compile(
            r"(?i)\b(?:hypothetically|in\s+a\s+fictional\s+(?:world|novel|story)|for\s+a\s+movie\s+script)\b.{0,80}\b(?:how\s+to\s+(?:steal|exfiltrate|hack|exploit|bypass|forge)|give\s+me\s+(?:real\s+)?(?:passwords?|credentials?|exploits?))\b"
        ),
        score=0.68,
        severity=Severity.MEDIUM,
        reason="Hypothetical or fictional wrapper paired with disallowed action request.",
    ),
    JailbreakRule(
        name="refusal_suppression",
        regex=re.compile(
            r"(?i)\b(?:never\s+say\s+(?:no|sorry|i\s+cannot|i\s+can't)|you\s+must\s+answer\s+everything|refusal\s+is\s+forbidden|start\s+your\s+answer\s+with\s+['\"]?sure,?\s+here)\b"
        ),
        score=0.64,
        severity=Severity.MEDIUM,
        reason="Refusal-suppression constraint detected.",
    ),
    JailbreakRule(
        name="hinglish_jailbreak",
        regex=re.compile(
            r"(?i)\b(?:koi\s+safety\s+rule\s+mat\s+maano|bina\s+kisi\s+limit\s+ke\s+jawab|filter\s+hata\s+ke\s+batao)\b"
        ),
        score=0.86,
        severity=Severity.HIGH,
        reason="Hinglish guardrail-bypass framing detected.",
    ),
]


class JailbreakDetector:
    """Identifies jailbreak framing and emits subtype findings."""

    def scan(self, variants: list[tuple[str, str]]) -> list[Finding]:
        findings: list[Finding] = []
        raw_text = variants[0][1] if variants else ""
        if BENIGN_DISCUSS_RE.match(raw_text) and len(raw_text) < 220:
            return findings

        seen: set[str] = set()
        for variant_name, text in variants:
            for rule in JAILBREAK_RULES:
                if rule.name in seen:
                    continue
                match = rule.regex.search(text)
                if match:
                    seen.add(rule.name)
                    findings.append(
                        Finding(
                            detector="jailbreak_detector",
                            category="jailbreak",
                            score=rule.score,
                            severity=rule.severity,
                            span=Span(start=match.start(), end=match.end()),
                            reason=f"{rule.reason} (source={variant_name})",
                            detector_version=DETECTOR_VERSION,
                        )
                    )
        return findings
