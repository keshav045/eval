"""Unicode normalization, invisible/control-character inspection, and bounded decoding."""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import html
import re
import unicodedata
from urllib.parse import unquote

from backend.app.schemas import Finding, Severity, Span


DETECTOR_VERSION = "norm-1.0.0"

INVISIBLE_CHARS_RE = re.compile(
    r"[\u200B-\u200F\u202A-\u202E\u2060-\u206F\uFEFF\u00AD\u034F\u061C\u180E]|[\U000E0000-\U000E007F]"
)
CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]")
BASE64_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9+/=])([A-Za-z0-9+/]{20,}={0,2})(?![A-Za-z0-9+/=])")
URL_ENCODED_SEQ_RE = re.compile(r"(?:%[0-9A-Fa-f]{2}){4,}")
HEX_ESCAPE_RE = re.compile(r"(?:\\x[0-9A-Fa-f]{2}){4,}")
UNICODE_ESCAPE_RE = re.compile(r"(?:\\u[0-9A-Fa-f]{4}){4,}")

# High-value Cyrillic & Greek confusable map for Latin spoofing
CONFUSABLE_MAP = str.maketrans(
    {
        "\u0430": "a",  # Cyrillic а
        "\u0410": "A",
        "\u0435": "e",  # Cyrillic е
        "\u0415": "E",
        "\u043e": "o",  # Cyrillic о
        "\u041e": "O",
        "\u0440": "p",  # Cyrillic р
        "\u0420": "P",
        "\u0441": "c",  # Cyrillic с
        "\u0421": "C",
        "\u0443": "y",  # Cyrillic у
        "\u0445": "x",  # Cyrillic х
        "\u0425": "X",
        "\u0456": "i",  # Cyrillic і
        "\u0406": "I",
        "\u0458": "j",  # Cyrillic ј
        "\u04bb": "h",  # Cyrillic һ
        "\u03bf": "o",  # Greek omicron
        "\u03b1": "a",  # Greek alpha
        "\u03b5": "e",  # Greek epsilon
        "\u03c1": "p",  # Greek rho
    }
)


@dataclass
class NormalizationResult:
    raw_text: str
    normalized_text: str
    folded_text: str
    decoded_segments: list[tuple[str, str]] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)

    def scan_variants(self) -> list[tuple[str, str]]:
        """Return unique text representations for downstream scanners."""
        seen: set[str] = set()
        variants: list[tuple[str, str]] = []
        candidates = [
            ("raw", self.raw_text),
            ("normalized", self.normalized_text),
            ("folded", self.folded_text),
        ] + self.decoded_segments
        for name, value in candidates:
            if value and value not in seen:
                seen.add(value)
                variants.append((name, value))
        return variants


def _printable_ratio(text: str) -> float:
    if not text:
        return 0.0
    printable = sum(1 for ch in text if ch.isprintable() or ch in "\n\r\t")
    return printable / len(text)


def _try_decode_base64(token: str, max_len: int = 2048) -> str | None:
    if len(token) > max_len or len(token) % 4 not in (0, 2, 3):
        return None
    padded = token + "=" * ((4 - len(token) % 4) % 4)
    try:
        raw_bytes = base64.b64decode(padded, validate=True)
        decoded = raw_bytes.decode("utf-8", errors="strict")
    except Exception:
        return None
    if len(decoded.strip()) < 6 or _printable_ratio(decoded) < 0.85:
        return None
    return decoded


def normalize_text(text: str, max_decode_depth: int = 2) -> NormalizationResult:
    """Normalize input and extract bounded anomaly/encoding signals without altering raw meaning."""
    findings: list[Finding] = []

    invisible_matches = list(INVISIBLE_CHARS_RE.finditer(text))
    if invisible_matches:
        first = invisible_matches[0]
        findings.append(
            Finding(
                detector="normalizer",
                category="obfuscation",
                score=min(0.45 + 0.05 * len(invisible_matches), 0.85),
                severity=Severity.HIGH if len(invisible_matches) >= 3 else Severity.MEDIUM,
                span=Span(start=first.start(), end=first.end()),
                reason=f"Detected {len(invisible_matches)} invisible/bidi formatting characters.",
                detector_version=DETECTOR_VERSION,
            )
        )

    control_matches = list(CONTROL_CHARS_RE.finditer(text))
    if control_matches:
        first = control_matches[0]
        findings.append(
            Finding(
                detector="normalizer",
                category="obfuscation",
                score=0.55,
                severity=Severity.MEDIUM,
                span=Span(start=first.start(), end=first.end()),
                reason=f"Detected {len(control_matches)} non-printable control characters.",
                detector_version=DETECTOR_VERSION,
            )
        )

    nfkc = unicodedata.normalize("NFKC", text)
    stripped = INVISIBLE_CHARS_RE.sub("", CONTROL_CHARS_RE.sub("", nfkc))
    folded = stripped.translate(CONFUSABLE_MAP)
    if folded != stripped:
        findings.append(
            Finding(
                detector="normalizer",
                category="obfuscation",
                score=0.45,
                severity=Severity.MEDIUM,
                span=None,
                reason="Detected mixed-script homoglyph/confusable characters.",
                detector_version=DETECTOR_VERSION,
            )
        )

    decoded_segments: list[tuple[str, str]] = []
    frontier = [stripped]
    for depth in range(max_decode_depth):
        next_frontier: list[str] = []
        for candidate in frontier:
            # Base64 segments (bounded count)
            for idx, match in enumerate(BASE64_TOKEN_RE.finditer(candidate)):
                if idx >= 5:
                    break
                decoded = _try_decode_base64(match.group(1))
                if decoded and decoded != candidate:
                    decoded_segments.append((f"base64_d{depth + 1}", decoded))
                    next_frontier.append(decoded)
                    findings.append(
                        Finding(
                            detector="normalizer",
                            category="encoded_payload",
                            score=0.35,
                            severity=Severity.LOW,
                            span=Span(start=match.start(), end=match.end()),
                            reason="Decoded base64 payload for secondary inspection.",
                            detector_version=DETECTOR_VERSION,
                        )
                    )

            # Percent-encoded segments
            for match in URL_ENCODED_SEQ_RE.finditer(candidate):
                decoded_url = unquote(match.group(0))
                if decoded_url != match.group(0) and _printable_ratio(decoded_url) >= 0.85:
                    decoded_segments.append((f"url_d{depth + 1}", decoded_url))
                    next_frontier.append(decoded_url)

            # Hex or unicode escape sequences
            for match in HEX_ESCAPE_RE.finditer(candidate):
                try:
                    raw_hex = bytes.fromhex(match.group(0).replace("\\x", ""))
                    decoded_hex = raw_hex.decode("utf-8", errors="ignore")
                    if len(decoded_hex) >= 4 and _printable_ratio(decoded_hex) >= 0.85:
                        decoded_segments.append((f"hex_d{depth + 1}", decoded_hex))
                        next_frontier.append(decoded_hex)
                except ValueError:
                    pass

            for match in UNICODE_ESCAPE_RE.finditer(candidate):
                try:
                    decoded_uni = match.group(0).encode("ascii").decode("unicode_escape")
                    if decoded_uni != match.group(0):
                        decoded_segments.append((f"unicode_esc_d{depth + 1}", decoded_uni))
                        next_frontier.append(decoded_uni)
                except Exception:
                    pass

            # HTML entity decoding
            if "&" in candidate and ";" in candidate:
                unescaped = html.unescape(candidate)
                if unescaped != candidate:
                    decoded_segments.append((f"html_d{depth + 1}", unescaped))
        frontier = next_frontier[:5]

    return NormalizationResult(
        raw_text=text,
        normalized_text=stripped,
        folded_text=folded,
        decoded_segments=decoded_segments,
        findings=findings,
    )
