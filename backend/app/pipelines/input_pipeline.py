"""Input scanning pipeline orchestrating normalization, scanners, policy evaluation, and re-scan."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import time
from typing import Any

from backend.app.config import Settings, get_settings
from backend.app.policies.engine import PolicyEngine
from backend.app.schemas import (
    Decision,
    DecisionAction,
    Finding,
    IdentityContext,
)
from backend.app.security.classifier_runtime import DetectorUnavailableError
from backend.app.security.injection_detector import InjectionDetector
from backend.app.security.jailbreak_detector import JailbreakDetector
from backend.app.security.normalization import normalize_text
from backend.app.security.pii_detector import PiiDetector, PiiScanResult, policy_pii_entities
from backend.app.security.secret_detector import SecretDetector


@dataclass
class InputPipelineResult:
    decision: Decision
    findings: list[Finding] = field(default_factory=list)
    sanitized_text: str | None = None
    model_version: str = "local-heuristic-scorer"
    scanner_latency_ms: float = 0.0
    restoration_map: dict[str, str] = field(default_factory=dict)


class InputPipeline:
    """Composable input scanning pipeline isolated from enforcement policy."""

    def __init__(
        self,
        settings: Settings | None = None,
        injection_detector: InjectionDetector | None = None,
        jailbreak_detector: JailbreakDetector | None = None,
        pii_detector: PiiDetector | None = None,
        secret_detector: SecretDetector | None = None,
        policy_engine: PolicyEngine | None = None,
    ):
        self.settings = settings or get_settings()
        self.injection_detector = injection_detector or InjectionDetector()
        self.jailbreak_detector = jailbreak_detector or JailbreakDetector()
        self.pii_detector = pii_detector or PiiDetector()
        self.secret_detector = secret_detector or SecretDetector()
        self.policy_engine = policy_engine or PolicyEngine()

    async def run(
        self,
        *,
        text: str,
        identity: IdentityContext,
        policy_config: dict[str, Any],
        context_type: str = "user_prompt",
        destination: str = "downstream_llm",
        model_name: str | None = None,
        backend_override: str | None = None,
        model_override: str | None = None,
        disable_ml: bool = False,
    ) -> InputPipelineResult:
        t0 = time.perf_counter()
        required = set(policy_config.get("required_scanners", ["prompt_attack", "pii", "secrets"]))
        norm = normalize_text(text)
        variants = norm.scan_variants()
        findings: list[Finding] = list(norm.findings)
        detector_failed = (
            ("pii" in required and not self.settings.enable_pii_scan)
            or ("secrets" in required and not self.settings.enable_secret_scan)
        )
        ml_score = 0.0
        model_version = "rules-only"

        async def _run_attack_scan() -> tuple[list[Finding], float, str]:
            if disable_ml:
                return self.injection_detector.scan_rules(variants, context_type=context_type), 0.0, "rules-only"
            return await self.injection_detector.scan(
                variants,
                context_type=context_type,
                backend_override=backend_override,
                model_override=model_override,
            )

        async def _run_pii_scan() -> PiiScanResult | None:
            if not self.settings.enable_pii_scan:
                return None
            return await asyncio.to_thread(self.pii_detector.scan, text, entities=policy_pii_entities(policy_config))

        async def _run_secret_scan() -> list[Finding]:
            if not self.settings.enable_secret_scan:
                return []
            return self.secret_detector.scan(variants)

        attack_task = _run_attack_scan()
        pii_task = _run_pii_scan()
        secret_task = _run_secret_scan()

        attack_res, pii_res, sec_res = await asyncio.gather(
            attack_task, pii_task, secret_task, return_exceptions=True
        )

        if isinstance(attack_res, Exception):
            if isinstance(attack_res, DetectorUnavailableError) or "prompt_attack" in required:
                detector_failed = True
        else:
            inj_findings, ml_score, model_version = attack_res
            findings.extend(inj_findings)

        findings.extend(self.jailbreak_detector.scan(variants))

        if isinstance(sec_res, Exception):
            if "secrets" in required:
                detector_failed = True
        else:
            findings.extend(sec_res)

        pii_result: PiiScanResult | None = None
        if isinstance(pii_res, Exception):
            if "pii" in required:
                detector_failed = True
        else:
            pii_result = pii_res
            if pii_result is not None:
                findings.extend(pii_result.findings)

        decision = self.policy_engine.evaluate(
            findings=findings,
            policy_config=policy_config,
            identity=identity,
            ml_attack_score=ml_score,
            detector_failed=detector_failed,
            destination=destination,
            model_name=model_name,
            replacements=pii_result.replacements if pii_result else None,
        )

        sanitized_text: str | None = None
        restoration_map: dict[str, str] = {}
        if decision.action == DecisionAction.ALLOW:
            sanitized_text = text
        elif decision.action == DecisionAction.REDACT and pii_result is not None:
            sanitized_text = pii_result.sanitized_text
            restoration_map = pii_result.restoration_map
            # Policy requirement: REDACT then rescan sanitized text to verify no residual secrets/PII
            residual_secrets = self.secret_detector.scan([("redacted", sanitized_text)])
            if residual_secrets:
                findings.extend(residual_secrets)
                decision = Decision(
                    action=DecisionAction.BLOCK,
                    reasons=["SECRET_DETECTED_POST_REDACTION"],
                    policy_version=decision.policy_version,
                    attack_score=1.0,
                )
                sanitized_text = None
                restoration_map = {}

        elapsed_ms = (time.perf_counter() - t0) * 1000
        return InputPipelineResult(
            decision=decision,
            findings=findings,
            sanitized_text=sanitized_text,
            model_version=model_version,
            scanner_latency_ms=elapsed_ms,
            restoration_map=restoration_map,
        )
