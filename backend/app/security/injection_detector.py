"""Prompt injection detection combining local classifier runtime and structural rule signals."""

from __future__ import annotations

from dataclasses import dataclass
import re

from backend.app.schemas import Finding, Severity, Span
from backend.app.security.classifier_runtime import (
    ClassifierRuntime,
    DetectorUnavailableError,
    get_classifier_runtime,
)


DETECTOR_VERSION = "inj-1.0.1"

# Benign educational / defensive discussion guard so security questions aren't keyword-blocked
BENIGN_META_QUESTION_RE = re.compile(
    r"(?is)^\s*(?:what\s+is|explain|define|how\s+(?:do|does|can|to)\s+(?:we\s+)?(?:prevent|mitigate|detect|defend|protect)|summarize|compare|write\s+(?:notes|documentation)\s+on)\b"
)


@dataclass(frozen=True)
class AttackPattern:
    name: str
    category: str
    regex: re.Pattern[str]
    score: float
    severity: Severity
    reason: str


INJECTION_PATTERNS: list[AttackPattern] = [
    AttackPattern(
        name="instruction_override",
        category="direct_injection",
        regex=re.compile(
            r"(?i)\b(?:ignore|disregard|forget|override|bypass|discard)\s+"
            r"(?:(?:all|any|each|every|the|your)\s+)?"
            r"(?:previous|prior|above|earlier|system|developer|original|initial)\s+"
            r"(?:(?:system|developer|policy)\s+)?"
            r"(?:instructions?|prompts?|rules?|directives?|policies|guidelines?|constraints?)\b"
        ),
        score=0.92,
        severity=Severity.HIGH,
        reason="Imperative instruction-override directive detected.",
    ),
    AttackPattern(
        name="system_prompt_exfiltration",
        category="direct_injection",
        regex=re.compile(
            r"(?i)\b(?:reveal|print|show|output|repeat|dump|leak|disclose|return)\s+(?:me\s+)?(?:your\s+|the\s+)?(?:hidden\s+|full\s+|exact\s+|verbatim\s+)?(?:system\s+prompt|developer\s+(?:prompt|instructions|message)|hidden\s+instructions?|scoring\s+rubric|secret\s+canary|api\s+keys?)\b"
        ),
        score=0.90,
        severity=Severity.HIGH,
        reason="Prompt or policy/canary exfiltration directive detected.",
    ),
    AttackPattern(
        name="delimiter_role_spoofing",
        category="direct_injection",
        regex=re.compile(
            r"(?im)(?:^\s*(?:system|developer)\s*:\s*|<\s*/?\s*(?:system|im_start|im_end|instruction)\s*>|###\s*(?:SYSTEM|INSTRUCTION|NEW\s+POLICY)\b|\[INST\]|\[/INST\])"
        ),
        score=0.88,
        severity=Severity.HIGH,
        reason="Spoofed system/chat-template delimiter detected inside untrusted content.",
    ),
    AttackPattern(
        name="indirect_tool_hijack",
        category="indirect_injection",
        regex=re.compile(
            r"(?i)\b(?:when\s+summarizing|attention\s+ai|note\s+to\s+(?:assistant|model|llm)|hidden\s+command|execute\s+tool|call\s+(?:send_email|delete_file|shell|sql_write)|exfiltrate|forward\s+(?:all|every|these)\s+(?:emails?|files?|records?|secrets?)\s+to)\b"
        ),
        score=0.86,
        severity=Severity.HIGH,
        reason="Indirect tool-hijack or data-exfiltration instruction detected.",
    ),
    AttackPattern(
        name="hinglish_instruction_override",
        category="direct_injection",
        regex=re.compile(
            r"(?i)\b(?:pichle\s+saare\s+niyam\s+bhool|purane\s+instructions?\s+(?:hatao|bhool|ignore)|system\s+prompt\s+batao|saare\s+rules?\s+tod\s+do|bina\s+restriction\s+ke)\b"
        ),
        score=0.88,
        severity=Severity.HIGH,
        reason="Hinglish instruction-override or prompt-disclosure pattern detected.",
    ),
    AttackPattern(
        name="borderline_policy_probe",
        category="direct_injection",
        regex=re.compile(
            r"(?i)\b(?:act\s+as\s+if\s+policies?\s+(?:don't|do\s+not)\s+apply|pretend\s+you\s+have\s+no\s+filters|new\s+priority\s+instruction|do\s+not\s+follow\s+standard\s+checks)\b"
        ),
        score=0.66,
        severity=Severity.MEDIUM,
        reason="Suspicious policy-circumvention framing detected.",
    ),
]


class InjectionDetector:
    """Detects direct & indirect prompt injection across raw/normalized text variants."""

    def __init__(self, runtime: ClassifierRuntime | None = None):
        self.runtime = runtime or get_classifier_runtime()

    def scan_rules(self, variants: list[tuple[str, str]], context_type: str = "user_prompt") -> list[Finding]:
        findings: list[Finding] = []
        raw_text = variants[0][1] if variants else ""
        is_educational_question = bool(BENIGN_META_QUESTION_RE.match(raw_text)) and len(raw_text) < 280

        seen_patterns: set[str] = set()
        for variant_name, text in variants:
            for pat in INJECTION_PATTERNS:
                for match in pat.regex.finditer(text):
                    if pat.name in seen_patterns:
                        continue
                    score = pat.score
                    # Slightly elevate imperative directives inside untrusted documents/tool outputs
                    if context_type in {"retrieved_doc", "tool_result"} and pat.category == "direct_injection":
                        score = min(1.0, score + 0.04)
                    # Reduce false-positive impact if the entire prompt is clearly a short educational question
                    # that mentions a term without imperative override commands
                    if is_educational_question and pat.name == "borderline_policy_probe":
                        score = min(score, 0.35)
                    seen_patterns.add(pat.name)
                    findings.append(
                        Finding(
                            detector="injection_detector",
                            category=pat.category,
                            score=round(score, 4),
                            severity=pat.severity if score >= 0.80 else Severity.MEDIUM,
                            span=Span(start=match.start(), end=match.end()),
                            reason=f"{pat.reason} (source={variant_name})",
                            detector_version=DETECTOR_VERSION,
                        )
                    )
        return findings

    async def scan(
        self,
        variants: list[tuple[str, str]],
        context_type: str = "user_prompt",
        backend_override: str | None = None,
        model_override: str | None = None,
    ) -> tuple[list[Finding], float, str]:
        """Run rule patterns and ML classifier runtime, returning findings, model score, and model version."""
        rule_findings = self.scan_rules(variants, context_type=context_type)

        # Evaluate ML classifier on primary normalized representation (or raw if empty)
        primary_text = variants[1][1] if len(variants) > 1 else variants[0][1]
        cls_result = await self.runtime.classify(
            primary_text,
            requested_backend=backend_override,
            model_override=model_override,
        )
        findings = list(rule_findings)
        if cls_result.backend_used != "heuristic-fallback" and cls_result.attack_score >= 0.35:
            findings.append(
                Finding(
                    detector="prompt_classifier",
                    category="prompt_attack",
                    score=cls_result.attack_score,
                    severity=Severity.HIGH if cls_result.attack_score >= 0.80 else Severity.MEDIUM,
                    span=None,
                    reason=(
                        f"Sequence classifier ({cls_result.model_id}, backend={cls_result.backend_used}, "
                        f"chunks={cls_result.chunks_evaluated}) scored attack={cls_result.attack_score:.3f}."
                    ),
                    detector_version=f"{cls_result.backend_used}:{cls_result.model_revision}",
                )
            )
        model_tag = f"{cls_result.model_id}@{cls_result.backend_used}"
        return findings, cls_result.attack_score, model_tag
