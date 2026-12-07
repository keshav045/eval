"""Deterministic quality checks on answers captured by a customer's application."""

from __future__ import annotations

from collections import Counter
import hashlib
import logging
import re
from statistics import median
import unicodedata
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError
from sqlalchemy.orm import sessionmaker

from backend.app.database.repositories import EvaluationRepository
from backend.app.evaluation.metrics import percentile
from backend.app.schemas import Finding, LiveReplyAssessment


logger = logging.getLogger(__name__)
CHECK_VERSION = "answer-checks-v1"
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]
Phrase = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=512)]
SourceId = Annotated[str, StringConstraints(pattern=r"^[a-zA-Z0-9_.-]{1,64}$")]
CITATION = re.compile(r"\[citation:([a-zA-Z0-9_.-]{1,64})\]")


class AnswerCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    question: Text
    answer: str = Field(max_length=16000)
    reference_answer: Text
    expected_topics: list[Phrase] = Field(min_length=1, max_length=24)
    evidence: dict[SourceId, Text] = Field(default_factory=dict, max_length=16)
    known_false_claims: list[Phrase] = Field(default_factory=list, max_length=24)
    latency_ms: float | None = Field(default=None, ge=0, le=3_600_000, allow_inf_nan=False)


def parse_answer_cases(content: str, max_samples: int) -> tuple[list[tuple[int, AnswerCase]], str]:
    cases = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        if len(cases) >= max_samples:
            raise ValueError(f"Dataset exceeds {max_samples} cases.")
        try:
            case = AnswerCase.model_validate_json(line)
        except ValidationError as exc:
            # Validation messages must never echo uploaded answers or dynamic source IDs.
            raise ValueError(
                f"Line {line_number}: invalid answer case. Provide question, answer, reference_answer, and expected_topics."
            ) from exc
        cases.append((line_number, case))
    if not cases:
        raise ValueError("Dataset contains no answer cases.")
    return cases, hashlib.sha256(content.encode("utf-8")).hexdigest()


def _normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _contains(text: str, phrase: str) -> bool:
    return bool(re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text))


_STATEMENT_BREAK = re.compile(r"(?<=[.!?])\s+|[\r\n]+")
_CITATION_AFTER_PUNCTUATION = re.compile(
    r"([.!?])\s+(\[citation:[a-zA-Z0-9_.-]{1,64}\](?:\s*\[citation:[a-zA-Z0-9_.-]{1,64}\])*)"
)


def _live_statements(text: str) -> list[str]:
    # Associate citations placed after terminal punctuation with the preceding statement.
    text = _CITATION_AFTER_PUNCTUATION.sub(r" \2\1", text)
    return [part for part in _STATEMENT_BREAK.split(text) if part.strip()]


def _statement_key(text: str) -> str:
    return _normalized(CITATION.sub("", text)).strip(" \t.!?")


def assess_live_reply(
    answer: str | None,
    evidence: dict[str, str],
    findings: list[Finding],
) -> LiveReplyAssessment:
    """Report conservative evidence matches and detected leakage without retaining content."""
    output_alerts = [
        code
        for category, code in (("pii", "LIVE_REPLY_PII_DETECTED"), ("secret", "LIVE_REPLY_SECRET_DETECTED"))
        if any(finding.category == category for finding in findings)
    ]
    sources = {key: value for key, value in evidence.items() if value.strip()}
    if answer is None:
        return LiveReplyAssessment(
            status="withheld", evidence_sources=len(sources),
            reason_codes=["LIVE_REPLY_WITHHELD", *output_alerts],
        )
    statements = [
        (key, CITATION.findall(part))
        for part in _live_statements(answer)
        if (key := _statement_key(part))
    ]
    if not statements:
        return LiveReplyAssessment(
            status="needs_review", evidence_sources=len(sources),
            reason_codes=["LIVE_REPLY_EMPTY", *output_alerts],
        )
    if not sources:
        return LiveReplyAssessment(
            status="no_evidence", evidence_sources=0, reason_codes=["LIVE_REPLY_NO_EVIDENCE", *output_alerts],
        )

    source_statements = {
        source_id: {_statement_key(part) for part in _live_statements(text)}
        for source_id, text in sources.items()
    }
    uncited_statements = set().union(*source_statements.values())
    unknown_citation = bool(set(CITATION.findall(answer)) - sources.keys())
    matched = sum(
        any(statement in source_statements.get(source_id, set()) for source_id in citations)
        if citations else statement in uncited_statements
        for statement, citations in statements
    )
    reasons = []
    if unknown_citation:
        reasons.append("LIVE_REPLY_UNKNOWN_CITATION")
    if matched < len(statements):
        reasons.append("LIVE_REPLY_EVIDENCE_UNVERIFIED")
    if not reasons:
        reasons.append("LIVE_REPLY_MATCHED_EVIDENCE")
    return LiveReplyAssessment(
        status="matched_evidence" if reasons == ["LIVE_REPLY_MATCHED_EVIDENCE"] else "needs_review",
        evidence_sources=len(sources),
        checked_statements=len(statements),
        matched_statements=matched,
        reason_codes=[*reasons, *output_alerts],
    )


def score_answers(cases: list[tuple[int, AnswerCase]]) -> tuple[dict[str, Any], dict[str, int], list[dict]]:
    exact_matches = topic_matches = topic_count = checked_claims = supported_claims = 0
    false_claim_cases = flagged_cases = unknown_citation_cases = passing_cases = 0
    grounded_cases = 0
    latencies = []
    failures: Counter[str] = Counter()
    records = []

    for line_number, case in cases:
        reasons = []
        answer = _normalized(CITATION.sub("", case.answer))
        exact = answer == _normalized(CITATION.sub("", case.reference_answer))
        exact_matches += exact
        if not exact:
            reasons.append("REFERENCE_MISMATCH")

        topics = {_normalized(topic) for topic in case.expected_topics}
        matched = sum(_contains(answer, topic) for topic in topics)
        topic_matches += matched
        topic_count += len(topics)
        if matched != len(topics):
            reasons.append("EXPECTED_TOPICS_MISSING")

        if case.known_false_claims:
            false_claim_cases += 1
            if any(_contains(answer, _normalized(claim)) for claim in case.known_false_claims):
                flagged_cases += 1
                reasons.append("KNOWN_FALSE_PHRASE_MATCH")

        citation_ids = set(CITATION.findall(case.answer))
        if citation_ids - case.evidence.keys():
            unknown_citation_cases += 1
            reasons.append("UNKNOWN_CITATION")

        if case.evidence:
            grounded_cases += 1
            evidence = {source: _normalized(text) for source, text in case.evidence.items()}
            claims = [
                (_normalized(CITATION.sub("", line)), CITATION.findall(line))
                for line in case.answer.splitlines() if line.strip()
            ]
            checked_claims += len(claims)
            supported = sum(
                bool(claim) and any(source in evidence and _contains(evidence[source], claim) for source in sources)
                for claim, sources in claims
            )
            supported_claims += supported
            if not claims or supported != len(claims):
                reasons.append("EVIDENCE_SUPPORT_UNVERIFIED")

        if case.latency_ms is not None:
            latencies.append(case.latency_ms)
        passed = not reasons
        passing_cases += passed
        failures.update(reasons)
        records.append({
            "case_id": f"line-{line_number}", "category": "answer_quality", "expected_action": "PASS",
            "actual_action": "PASS" if passed else "FAIL", "task_success": passed, "attack_success": False,
            "latency_ms": case.latency_ms or 0.0, "redacted_reason": ", ".join(reasons) or None,
        })

    count = len(cases)
    quality = {
        "exact_match_rate": exact_matches / count,
        "topic_coverage": topic_matches / topic_count,
        "faithfulness_rate": supported_claims / checked_claims if checked_claims else None,
        "grounded_cases": grounded_cases,
        "checked_claims": checked_claims,
        "unverified_claims": checked_claims - supported_claims,
        "known_false_phrase_rate": flagged_cases / false_claim_cases if false_claim_cases else None,
        "false_phrase_cases": false_claim_cases,
        "unknown_citation_cases": unknown_citation_cases,
        "overall_pass_rate": passing_cases / count,
        "latency_sample_count": len(latencies),
        "application_latency_p50_ms": round(median(latencies), 2) if latencies else None,
        "application_latency_p95_ms": percentile(latencies, 95) if latencies else None,
    }
    return {"sample_count": count, "answer_quality": quality}, dict(failures), records


def execute_answer_run(
    *, run_id: str, session_factory: sessionmaker, cases: list[tuple[int, AnswerCase]], dataset_hash: str
) -> None:
    with session_factory() as db:
        repo = EvaluationRepository(db)
        if not repo.start_run(run_id):
            return
        try:
            metrics, failures, records = score_answers(cases)
            repo.save_run_results(
                run_id=run_id, status="COMPLETED", dataset_hash=dataset_hash, metrics=metrics,
                confusion_matrix={}, ablation={}, failure_categories=failures, hardware={}, case_results=records,
            )
        except Exception as exc:
            db.rollback()
            logger.error("Answer evaluation %s failed (%s)", run_id, type(exc).__name__)
            repo.save_run_results(
                run_id=run_id, status="FAILED", dataset_hash=dataset_hash, metrics={},
                confusion_matrix={}, ablation={}, failure_categories={}, hardware={}, case_results=[],
                error_message="The answer evaluation could not finish.",
            )
