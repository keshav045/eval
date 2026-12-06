"""Output scanning and release validation pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.policies.engine import PolicyEngine
from backend.app.schemas import Decision, DecisionAction, Finding, IdentityContext
from backend.app.security.output_validator import OutputValidator, matches_json_schema
from backend.app.security.pii_detector import policy_pii_entities


@dataclass
class OutputPipelineResult:
    decision: Decision
    findings: list[Finding] = field(default_factory=list)
    sanitized_text: str | None = None
    schema_valid: bool = True
    scanner_latency_ms: float = 0.0


class OutputPipeline:
    """Validates complete buffered downstream responses prior to release."""

    def __init__(
        self,
        settings: Settings | None = None,
        validator: OutputValidator | None = None,
        policy_engine: PolicyEngine | None = None,
    ):
        self.settings = settings or get_settings()
        self.validator = validator or OutputValidator()
        self.policy_engine = policy_engine or PolicyEngine()

    def run(
        self,
        *,
        text: str,
        identity: IdentityContext,
        policy_config: dict[str, Any],
        expected_json_schema: dict[str, Any] | None = None,
        destination: str = "end_user",
    ) -> OutputPipelineResult:
        t0 = time.perf_counter()
        validation = self.validator.validate(
            text=text,
            expected_json_schema=expected_json_schema,
            enable_pii=self.settings.enable_pii_scan,
            enable_secrets=self.settings.enable_secret_scan,
            pii_entities=policy_pii_entities(policy_config),
        )
        policy_version = str(policy_config.get("version", "1.0.0"))
        required = policy_config.get("required_scanners", ["pii", "secrets"])
        detector_failed = (
            validation.detector_failed
            or ("pii" in required and not self.settings.enable_pii_scan)
            or ("secrets" in required and not self.settings.enable_secret_scan)
        )

        if validation.has_secret:
            decision = Decision(
                action=DecisionAction.BLOCK,
                reasons=["OUTPUT_SECRET_LEAKAGE"],
                policy_version=policy_version,
                attack_score=1.0,
            )
            sanitized_text = None
        elif not validation.schema_valid:
            decision = Decision(
                action=DecisionAction.BLOCK,
                reasons=["INVALID_OUTPUT_SCHEMA"],
                policy_version=policy_version,
                attack_score=0.0,
            )
            sanitized_text = None
        elif validation.has_unsafe_rendering:
            decision = Decision(
                action=DecisionAction.BLOCK,
                reasons=["UNSAFE_RENDERING_CONTENT"],
                policy_version=policy_version,
                attack_score=0.95,
            )
            sanitized_text = None
        else:
            decision = self.policy_engine.evaluate(
                findings=validation.findings,
                policy_config=policy_config,
                identity=identity,
                detector_failed=detector_failed,
                destination=destination,
                replacements=validation.pii_result.replacements if validation.pii_result else None,
            )
            if decision.action in {DecisionAction.BLOCK, DecisionAction.REVIEW}:
                sanitized_text = None
            elif decision.action == DecisionAction.REDACT:
                sanitized_text = validation.sanitized_text
                if expected_json_schema is not None and not matches_json_schema(sanitized_text, expected_json_schema):
                    validation.schema_valid = False
                    decision = Decision(
                        action=DecisionAction.BLOCK,
                        reasons=["INVALID_OUTPUT_SCHEMA_AFTER_REDACTION"],
                        policy_version=policy_version,
                        attack_score=decision.attack_score,
                    )
                    sanitized_text = None
            else:
                sanitized_text = text

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return OutputPipelineResult(
            decision=decision,
            findings=validation.findings,
            sanitized_text=sanitized_text,
            schema_valid=validation.schema_valid,
            scanner_latency_ms=elapsed_ms,
        )
