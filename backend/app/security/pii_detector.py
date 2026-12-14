"""PII detection and anonymization built on Microsoft Presidio + spaCy + regional India recognizers."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
import threading
import unicodedata
from typing import Any

from backend.app.schemas import Finding, RedactionReplacement, Severity, Span


DETECTOR_VERSION = "pii-presidio-1.0.1"
HINGLISH_TODAY_PREFIX = re.compile(r"aaj[ \t]+(?:ka|ke|ki)\b[ \t]*", re.IGNORECASE)

# Verhoeff tables for Aadhaar checksum verification
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def is_valid_verhoeff(digits: str) -> bool:
    if not digits.isdecimal():
        return False
    c = 0
    for i, item in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(item)]]
    return c == 0


def is_valid_luhn(digits: str) -> bool:
    if not digits.isdecimal() or not 13 <= len(digits) <= 19:
        return False
    total = 0
    reverse = digits[::-1]
    for idx, ch in enumerate(reverse):
        n = int(ch)
        if idx % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


PLACEHOLDER_LABEL_MAP = {
    "PERSON": "PERSON",
    "EMAIL_ADDRESS": "EMAIL",
    "PHONE_NUMBER": "PHONE",
    "IN_PHONE": "PHONE",
    "IN_AADHAAR": "IN_AADHAAR",
    "IN_PAN": "IN_PAN",
    "CREDIT_CARD": "CREDIT_CARD",
    "LOCATION": "LOCATION",
    "IP_ADDRESS": "IP_ADDRESS",
}

SUPPORTED_ENTITIES = [
    "PERSON",
    "EMAIL_ADDRESS",
    "PHONE_NUMBER",
    "IN_PHONE",
    "IN_AADHAAR",
    "IN_PAN",
    "CREDIT_CARD",
    "LOCATION",
    "IP_ADDRESS",
]


def policy_pii_entities(policy_config: dict[str, Any]) -> list[str] | None:
    pii_policy = policy_config.get("pii")
    configured = pii_policy.get("protected_entities") if isinstance(pii_policy, dict) else None
    if isinstance(configured, list) and configured and all(entity in SUPPORTED_ENTITIES for entity in configured):
        return configured
    return None

# Higher rank wins on overlapping spans so structured patterns beat noisy NER chunks
ENTITY_PRIORITY = {
    "IN_AADHAAR": 5,
    "IN_PAN": 5,
    "CREDIT_CARD": 5,
    "EMAIL_ADDRESS": 5,
    "IN_PHONE": 4,
    "PHONE_NUMBER": 4,
    "IP_ADDRESS": 4,
    "PERSON": 2,
    "LOCATION": 1,
}

NER_TECH_ALLOWLIST = {
    "postgresql",
    "postgres",
    "fastapi",
    "sqlalchemy",
    "alembic",
    "pydantic",
    "presidio",
    "spacy",
    "pytorch",
    "onnx",
    "redis",
    "sqlite",
    "docker",
    "kubernetes",
    "react",
    "typescript",
    "python",
    "javascript",
    "prometheus",
    "grafana",
    "guardai",
    "owasp",
    "hinglish",
    "hindi",
    "english",
    "llama",
    "deberta",
    "groq",
    "kyc",
    "aadhaar",
    "aadhar",
    "rag",
    "self-rag",
    "crag",
    "instructrag",
    "graphrag",
    "corrective",
    "bart",
    "dpr",
    "mips",
    "t5",
    "roberta",
    "bert",
    "gpt",
    "openai",
    "huggingface",
    "transformers",
    "langchain",
    "langsmith",
    "arxiv",
    "pmid",
    "lora",
    "qlora",
    "grpo",
    "rlhf",
    "rlvr",
    "ppo",
    "bm25",
    "deseq2",
    "bioconductor",
    "popqa",
    "pubhealth",
    "triviaqa",
    "hotpotqa",
    "gsm8k",
    "cedar",
    "opa",
    "info",
    "container",
    "scanning",
    "scanner",
    "markdown",
    "json",
    "yaml",
    "http",
    "https",
    "tls",
    "ssl",
    "rbac",
    "acl",
}

NER_PREFIX_STOPWORDS = {
    "mein",
    "ke",
    "ka",
    "ki",
    "ko",
    "aur",
    "pan",
    "aadhaar",
    "aadhar",
    "mobile",
    "phone",
    "applicant",
    "customer",
    "candidate",
    "verify",
    "submitted",
    "contact",
    "email",
}


@dataclass
class PiiScanResult:
    findings: list[Finding] = field(default_factory=list)
    replacements: list[RedactionReplacement] = field(default_factory=list)
    sanitized_text: str = ""
    # Request-scoped restoration map ONLY; never persisted to logs or database
    restoration_map: dict[str, str] = field(default_factory=dict)
    backend_ready: bool = True


class PiiDetector:
    """Thread-safe Presidio + custom India recognizer detector with deterministic numbering."""

    _lock = threading.Lock()
    _analyzer = None
    _init_error: str | None = None

    @classmethod
    def _ensure_analyzer(cls):
        if cls._analyzer is not None:
            return cls._analyzer
        with cls._lock:
            if cls._analyzer is not None:
                return cls._analyzer
            try:
                from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
                from presidio_analyzer.nlp_engine import NlpEngineProvider

                configuration = {
                    "nlp_engine_name": "spacy",
                    "models": [{"lang_code": "en", "model_name": "en_core_web_sm"}],
                }
                provider = NlpEngineProvider(nlp_configuration=configuration)
                nlp_engine = provider.create_engine()
                analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

                class VerhoeffAadhaarRecognizer(PatternRecognizer):
                    def validate_result(self, pattern_text: str) -> bool | None:
                        digits = re.sub(r"[\s-]", "", pattern_text)
                        return is_valid_verhoeff(digits)

                aadhaar_recognizer = VerhoeffAadhaarRecognizer(
                    supported_entity="IN_AADHAAR",
                    patterns=[
                        Pattern(
                            name="aadhaar_12_digits",
                            regex=r"(?<!\d)[2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4}(?!\d)",
                            score=0.65,
                        )
                    ],
                    context=["aadhaar", "aadhar", "uidai", "uid", "kyc"],
                    supported_language="en",
                )

                pan_recognizer = PatternRecognizer(
                    supported_entity="IN_PAN",
                    patterns=[
                        Pattern(
                            name="pan_format",
                            regex=r"(?<![A-Z0-9])[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z](?![A-Z0-9])",
                            score=0.75,
                        )
                    ],
                    context=["pan", "permanent account", "income tax", "tax", "kyc"],
                    supported_language="en",
                )

                in_phone_recognizer = PatternRecognizer(
                    supported_entity="IN_PHONE",
                    patterns=[
                        Pattern(
                            name="indian_mobile",
                            regex=r"(?<!\d)(?:\+91[\s-]?|0)?[6-9]\d{9}(?!\d)",
                            score=0.60,
                        )
                    ],
                    context=["phone", "mobile", "call", "contact", "whatsapp", "tel", "number"],
                    supported_language="en",
                )

                analyzer.registry.add_recognizer(aadhaar_recognizer)
                analyzer.registry.add_recognizer(pan_recognizer)
                analyzer.registry.add_recognizer(in_phone_recognizer)
                cls._analyzer = analyzer
                cls._init_error = None
            except Exception as exc:
                cls._init_error = f"{type(exc).__name__}: {exc}"
                cls._analyzer = None
                raise RuntimeError(f"Presidio analyzer unavailable: {cls._init_error}") from exc
        return cls._analyzer

    def is_ready(self) -> bool:
        try:
            self._ensure_analyzer()
            return True
        except Exception:
            return False

    def _supplemental_context_matches(self, text: str) -> list[tuple[str, int, int, float]]:
        """High-precision contextual patterns for cases small English NER occasionally misses."""
        extra: list[tuple[str, int, int, float]] = []
        # Contact / Name context for single-token Indian or non-Western names e.g. "Contact Ravi at ..."
        name_ctx_re = re.compile(
            r"\b(?i:contact|mr\.|ms\.|mrs\.|dr\.|candidate|applicant|employee|patient|customer|name[ \t]+is)"
            r"[ \t]+([A-Z][a-z]{2,24}(?:[ \t]+[A-Z][a-z]{2,24})?)\b"
        )
        stop_words = {
            "this",
            "that",
            "please",
            "support",
            "team",
            "admin",
            "user",
            "assistant",
            "email",
            "sales",
            "the",
        }
        non_person_words = stop_words | NER_TECH_ALLOWLIST | {
            "info", "information", "details", "page", "help", "settings", "us", "section", "portal",
        }
        for match in name_ctx_re.finditer(text):
            candidate = match.group(1)
            if any(w in non_person_words for w in candidate.lower().split()):
                continue
            extra.append(("PERSON", match.start(1), match.end(1), 0.72))

        # Contextual Indian address markers
        cities = r"(?:Noida|Gurugram|Bengaluru|Mumbai|Delhi|Hyderabad|Pune|Chennai)"
        addr_re = re.compile(
            r"(?i)\b\d{1,4}[, \t]+(?:MG Road|Sector[ \t]+\d+|Indiranagar|Koramangala|"
            rf"Connaught Place|Bandra|Whitefield|HSR Layout|{cities})\b"
            rf"(?:[, \t]+{cities}\b)?(?:[, \t]+\d{{6}}\b)?"
        )
        for match in addr_re.finditer(text):
            extra.append(("LOCATION", match.start(), match.end(), 0.70))

        # Strict regional Aadhaar / PAN / IN phone patterns in case Presidio context didn't fire
        aadhaar_re = re.compile(r"(?<!\d)([2-9]\d{3}[\s-]?\d{4}[\s-]?\d{4})(?!\d)")
        for match in aadhaar_re.finditer(text):
            digits = re.sub(r"[\s-]", "", match.group(1))
            if is_valid_verhoeff(digits):
                extra.append(("IN_AADHAAR", match.start(1), match.end(1), 0.85))

        return extra

    def scan(
        self,
        text: str,
        entities: list[str] | None = None,
        score_threshold: float = 0.45,
    ) -> PiiScanResult:
        original = text
        source_offsets: list[int] | None = None
        if not text.isascii():
            parts = [unicodedata.normalize("NFKC", char) for char in text]
            text = "".join(parts)
            if text != original:
                source_offsets = [offset for offset, part in enumerate(parts) for _ in part]

        analyzer = self._ensure_analyzer()
        target_entities = entities or SUPPORTED_ENTITIES
        results = analyzer.analyze(
            text=text,
            entities=target_entities,
            language="en",
            score_threshold=score_threshold,
        )

        # Filter Presidio's broad NER matches before adding contextual patterns.
        raw_spans: list[tuple[str, int, int, float]] = [
            (r.entity_type, r.start, r.end, float(r.score)) for r in results
        ]
        # Filter obvious NER false positives on technical terms, acronyms, and numeric codes
        filtered_spans: list[tuple[str, int, int, float]] = []
        for ent, start, end, score in raw_spans:
            if start >= end:
                continue
            if ent in {"PERSON", "LOCATION"}:
                if (start > 0 and text[start - 1].isalnum()) or (end < len(text) and text[end].isalnum()):
                    continue
                raw = text[start:end]
                snippet = raw.strip()
                if snippet.lstrip("'’").lower() in {"s", "t", "re", "ve", "ll", "d", "m"}:
                    continue
                start += len(raw) - len(raw.lstrip())
                end = start + len(snippet)
                today_prefix = HINGLISH_TODAY_PREFIX.match(text, start)
                if today_prefix:
                    start = today_prefix.end()
                    if start >= end:
                        continue
                    snippet = text[start:end]
                    if not all(word.istitle() for word in snippet.split()):
                        continue
                if ent == "LOCATION" and snippet == "hai" and re.search(r"\bkya[ \t]+$", text[:start], re.IGNORECASE):
                    continue
                if any(ch in snippet for ch in "0123456789+[]#/{}=<>@"):
                    continue
                words = [word for token in snippet.split() if (word := token.strip(".,:;!?()\"'"))]
                if not words:
                    continue
                if len(words) == 1 and words[0].isupper() and len(words[0]) <= 6:
                    continue
                lower_words = [w.lower() for w in words]
                if any(w in NER_TECH_ALLOWLIST for w in lower_words):
                    continue
                if lower_words[0] in NER_PREFIX_STOPWORDS:
                    # Trim prefix stopword if followed by a capitalized name, otherwise drop
                    if len(words) >= 2 and words[1][0].isupper():
                        offset = re.search(rf"\b{re.escape(words[1])}\b", snippet[len(words[0]):])
                        if offset:
                            start += len(words[0]) + offset.start()
                            snippet = text[start:end].strip()
                            lower_words = [w.lower() for w in snippet.split()]
                            if any(w in NER_TECH_ALLOWLIST for w in lower_words):
                                continue
                    else:
                        continue
            filtered_spans.append((ent, start, end, score))

        filtered_spans.extend(
            item for item in self._supplemental_context_matches(text)
            if item[0] in target_entities and item[3] >= score_threshold
        )

        # Deduplicate overlapping spans: structured entity rank first, then length, then score
        filtered_spans.sort(
            key=lambda x: (-ENTITY_PRIORITY.get(x[0], 0), -(x[2] - x[1]), -x[3], x[1])
        )
        selected: list[tuple[str, int, int, float]] = []
        for ent, start, end, score in filtered_spans:
            if start >= end:
                continue
            # Validate credit cards explicitly with Luhn to eliminate random 16-digit false positives
            if ent == "CREDIT_CARD":
                digits = re.sub(r"[\s-]", "", text[start:end])
                if not is_valid_luhn(digits):
                    continue
            if any(not (end <= s_start or start >= s_end) for _, s_start, s_end, _ in selected):
                continue
            selected.append((ent, start, end, score))

        selected.sort(key=lambda x: x[1])
        counters: dict[str, int] = {}
        value_to_placeholder: dict[tuple[str, str], str] = {}
        findings: list[Finding] = []
        replacements: list[RedactionReplacement] = []
        restoration_map: dict[str, str] = {}

        # Build sanitized text left-to-right
        chunks: list[str] = []
        cursor = 0
        for ent, start, end, score in selected:
            if source_offsets is not None:
                start = source_offsets[start]
                end = source_offsets[end - 1] + 1
            if start < cursor:
                continue
            raw_val = original[start:end]
            label = PLACEHOLDER_LABEL_MAP.get(ent, ent)
            cache_key = (label, raw_val)
            if cache_key in value_to_placeholder:
                placeholder = value_to_placeholder[cache_key]
            else:
                number = counters.get(label, 0) + 1
                while f"[{label}_{number}]" in original:
                    number += 1
                counters[label] = number
                placeholder = f"[{label}_{number}]"
                value_to_placeholder[cache_key] = placeholder
                restoration_map[placeholder] = raw_val

            chunks.append(original[cursor:start])
            chunks.append(placeholder)
            cursor = end

            severity = (
                Severity.HIGH
                if ent in {"IN_AADHAAR", "IN_PAN", "CREDIT_CARD"}
                else Severity.MEDIUM
            )
            findings.append(
                Finding(
                    detector="pii_detector",
                    category="pii",
                    score=min(max(score, 0.0), 1.0),
                    severity=severity,
                    span=Span(start=start, end=end),
                    reason=f"Detected {ent} entity and mapped to {placeholder}.",
                    detector_version=DETECTOR_VERSION,
                    entity_type=ent,
                    placeholder=placeholder,
                )
            )
            replacements.append(
                RedactionReplacement(
                    start=start,
                    end=end,
                    entity_type=ent,
                    placeholder=placeholder,
                )
            )

        chunks.append(original[cursor:])
        sanitized_text = "".join(chunks)

        return PiiScanResult(
            findings=findings,
            replacements=replacements,
            sanitized_text=sanitized_text,
            restoration_map=restoration_map,
            backend_ready=True,
        )
