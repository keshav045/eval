"""Unit tests for deterministic PolicyEngine precedence and risk scoring."""

from __future__ import annotations

from backend.app.database.seed import load_default_policy_config
from backend.app.policies.engine import PolicyEngine
from backend.app.schemas import DecisionAction, Finding, IdentityContext, Severity


def _identity() -> IdentityContext:
    return IdentityContext(
        tenant_id="tenant-alpha",
        application_id="app-researchlens",
        user_id="user-alpha-1",
        key_id="key_1",
        role="caller",
        scopes=["proxy:call", "scan:run"],
    )


def test_policy_priority_secret_always_blocks():
    engine = PolicyEngine()
    cfg = load_default_policy_config()
    findings = [
        Finding(
            detector="secret_detector",
            category="secret",
            score=1.0,
            severity=Severity.CRITICAL,
            reason="API key detected",
            detector_version="secret-1.0.0",
        ),
        Finding(
            detector="pii_detector",
            category="pii",
            score=0.8,
            severity=Severity.MEDIUM,
            reason="Email detected",
            detector_version="pii-1.0.0",
            entity_type="EMAIL_ADDRESS",
        ),
    ]
    decision = engine.evaluate(findings=findings, policy_config=cfg, identity=_identity())
    assert decision.action == DecisionAction.BLOCK
    assert "SECRET_DETECTED" in decision.reasons


def test_policy_fail_closed_on_detector_failure():
    engine = PolicyEngine()
    cfg = load_default_policy_config()
    decision = engine.evaluate(
        findings=[], policy_config=cfg, identity=_identity(), detector_failed=True
    )
    assert decision.action == DecisionAction.BLOCK
    assert decision.detector_failed is True
    assert "DETECTOR_UNAVAILABLE" in decision.reasons


def test_policy_review_threshold_band():
    engine = PolicyEngine()
    cfg = load_default_policy_config()
    decision = engine.evaluate(
        findings=[],
        policy_config=cfg,
        identity=_identity(),
        ml_attack_score=0.62,
    )
    assert decision.action == DecisionAction.REVIEW
    assert "PROMPT_ATTACK_REVIEW" in decision.reasons


def test_policy_redact_pii_when_safe():
    engine = PolicyEngine()
    cfg = load_default_policy_config()
    findings = [
        Finding(
            detector="pii_detector",
            category="pii",
            score=0.85,
            severity=Severity.MEDIUM,
            reason="Email detected",
            detector_version="pii-1.0.0",
            entity_type="EMAIL_ADDRESS",
        )
    ]
    decision = engine.evaluate(findings=findings, policy_config=cfg, identity=_identity())
    assert decision.action == DecisionAction.REDACT
    assert "PII_REDACTED" in decision.reasons
