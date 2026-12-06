"""Deterministic policy evaluation and precedence enforcement."""

from __future__ import annotations

from typing import Any

from backend.app.policies.risk_scoring import compute_combined_attack_score
from backend.app.schemas import (
    Decision,
    DecisionAction,
    Finding,
    IdentityContext,
    RedactionPlan,
    RedactionReplacement,
)

PII_ACTIONS = {"allow", "redact", "block"}


def policy_pii_action(policy_config: dict[str, Any]) -> str:
    pii_policy = policy_config.get("pii")
    action = str(pii_policy.get("action", "redact")).lower() if isinstance(pii_policy, dict) else "redact"
    return action if action in PII_ACTIONS else "redact"


class PolicyEngine:
    """Evaluates security findings against an immutable policy configuration."""

    def evaluate(
        self,
        *,
        findings: list[Finding],
        policy_config: dict[str, Any],
        identity: IdentityContext | None,
        ml_attack_score: float = 0.0,
        detector_failed: bool = False,
        destination: str | None = None,
        model_name: str | None = None,
        replacements: list[RedactionReplacement] | None = None,
        tool_requires_approval: bool = False,
    ) -> Decision:
        policy_version = str(policy_config.get("version", "1.0.0"))
        thresholds = policy_config.get("thresholds", {})
        review_th = float(thresholds.get("review", 0.50))
        block_th = float(thresholds.get("block", 0.80))
        fail_closed = policy_config.get("on_detector_failure", "fail_closed") == "fail_closed"

        reasons: list[str] = []

        # 1. Missing identity, disallowed destination/model, or protected credential -> BLOCK
        if identity is None or not identity.tenant_id or not identity.application_id:
            return Decision(
                action=DecisionAction.BLOCK,
                reasons=["IDENTITY_MISSING"],
                policy_version=policy_version,
                attack_score=1.0,
            )

        allowed_destinations = policy_config.get("allowed_destinations") or []
        if destination and allowed_destinations and destination not in allowed_destinations:
            return Decision(
                action=DecisionAction.BLOCK,
                reasons=["UNSAFE_DESTINATION"],
                policy_version=policy_version,
                attack_score=1.0,
            )

        allowed_models = policy_config.get("allowed_models") or []
        if model_name and allowed_models and model_name not in allowed_models:
            return Decision(
                action=DecisionAction.BLOCK,
                reasons=["MODEL_NOT_ALLOWED"],
                policy_version=policy_version,
                attack_score=0.0,
            )

        secret_findings = [f for f in findings if f.category == "secret"]
        if secret_findings:
            return Decision(
                action=DecisionAction.BLOCK,
                reasons=["SECRET_DETECTED"],
                policy_version=policy_version,
                attack_score=1.0,
            )

        # 2. Required detector unavailable or timed out -> fail closed (BLOCK / 503)
        if detector_failed and fail_closed:
            return Decision(
                action=DecisionAction.BLOCK,
                reasons=["DETECTOR_UNAVAILABLE"],
                policy_version=policy_version,
                attack_score=0.0,
                detector_failed=True,
            )

        # 3. Combined attack score >= block threshold -> BLOCK
        attack_score = compute_combined_attack_score(findings, ml_attack_score=ml_attack_score)
        if attack_score >= block_th:
            reasons.append("PROMPT_ATTACK_HIGH")
            return Decision(
                action=DecisionAction.BLOCK,
                reasons=reasons,
                policy_version=policy_version,
                attack_score=attack_score,
            )

        # 4. Attack score in review band or tool approval required -> REVIEW
        if attack_score >= review_th or tool_requires_approval:
            if attack_score >= review_th:
                reasons.append("PROMPT_ATTACK_REVIEW")
            if tool_requires_approval:
                reasons.append("TOOL_APPROVAL_REQUIRED")
            return Decision(
                action=DecisionAction.REVIEW,
                reasons=reasons,
                policy_version=policy_version,
                attack_score=attack_score,
            )

        # 5. Otherwise allowable sensitive PII -> REDACT
        pii_findings = [f for f in findings if f.category == "pii"]
        pii_action = policy_pii_action(policy_config)
        if pii_findings and pii_action == "redact":
            plan = RedactionPlan(
                should_redact=True,
                replacements=replacements or [],
                entities_detected=sorted({f.entity_type for f in pii_findings if f.entity_type}),
            )
            return Decision(
                action=DecisionAction.REDACT,
                reasons=["PII_REDACTED"],
                redaction_plan=plan,
                policy_version=policy_version,
                attack_score=attack_score,
            )

        if pii_findings and pii_action == "block":
            return Decision(
                action=DecisionAction.BLOCK,
                reasons=["PII_BLOCKED_BY_POLICY"],
                policy_version=policy_version,
                attack_score=attack_score,
            )

        # 6. Passed all gates -> ALLOW
        return Decision(
            action=DecisionAction.ALLOW,
            reasons=["PASSED_ALL_GATES"],
            policy_version=policy_version,
            attack_score=attack_score,
        )
