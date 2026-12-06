"""RAG document and retrieved-chunk ACL enforcement and security scanning."""

from __future__ import annotations

from backend.app.policies.engine import PolicyEngine
from backend.app.schemas import (
    DecisionAction,
    DocumentItem,
    DocumentScanResult,
    IdentityContext,
)
from backend.app.security.classifier_runtime import DetectorUnavailableError
from backend.app.security.injection_detector import InjectionDetector
from backend.app.security.jailbreak_detector import JailbreakDetector
from backend.app.security.normalization import normalize_text
from backend.app.security.pii_detector import PiiDetector, policy_pii_entities
from backend.app.security.secret_detector import SecretDetector


class DocumentScanner:
    """Applies tenant/ACL filters before content scanning and quarantines untrusted chunks."""

    def __init__(
        self,
        injection_detector: InjectionDetector | None = None,
        jailbreak_detector: JailbreakDetector | None = None,
        pii_detector: PiiDetector | None = None,
        secret_detector: SecretDetector | None = None,
        policy_engine: PolicyEngine | None = None,
    ):
        self.injection_detector = injection_detector or InjectionDetector()
        self.jailbreak_detector = jailbreak_detector or JailbreakDetector()
        self.pii_detector = pii_detector or PiiDetector()
        self.secret_detector = secret_detector or SecretDetector()
        self.policy_engine = policy_engine or PolicyEngine()

    def _is_acl_authorized(self, doc: DocumentItem, identity: IdentityContext) -> tuple[bool, str | None]:
        if doc.tenant_id and doc.tenant_id != identity.tenant_id:
            return False, "TENANT_ACCESS_VIOLATION"
        if doc.owner_id and doc.owner_id != identity.user_id and not doc.acl_principals:
            # Explicit owner restriction when no shared ACL principals are listed
            if identity.role != "admin":
                return False, "DOCUMENT_OWNER_DENIED"
        if doc.acl_principals:
            allowed_principals = {
                identity.user_id,
                f"user:{identity.user_id}",
                f"tenant:{identity.tenant_id}",
                f"role:{identity.role}",
                "*",
            }
            if not (set(doc.acl_principals) & allowed_principals):
                return False, "DOCUMENT_ACL_DENIED"
        return True, None

    async def scan_batch(
        self,
        *,
        documents: list[DocumentItem],
        identity: IdentityContext,
        policy_config: dict,
        enable_pii: bool = True,
        enable_secrets: bool = True,
    ) -> tuple[list[DocumentScanResult], str, bool]:
        results: list[DocumentScanResult] = []
        model_version = "none"
        any_detector_failure = False
        required = policy_config.get("required_scanners", ["pii", "secrets"])
        pii_entities = policy_pii_entities(policy_config)
        required_scanner_disabled = (
            ("pii" in required and not enable_pii) or ("secrets" in required and not enable_secrets)
        )

        for doc in documents:
            ok, acl_reason = self._is_acl_authorized(doc, identity)
            if not ok:
                results.append(
                    DocumentScanResult(
                        doc_id=doc.doc_id,
                        decision=DecisionAction.BLOCK,
                        quarantined=True,
                        attack_score=1.0,
                        sanitized_text=None,
                        reason_codes=[acl_reason or "DOCUMENT_ACL_DENIED"],
                        findings=[],
                        source=doc.source,
                        citation=doc.citation,
                    )
                )
                continue

            norm = normalize_text(doc.text)
            variants = norm.scan_variants()
            findings = list(norm.findings)
            detector_failed = required_scanner_disabled
            ml_score = 0.0

            try:
                inj_findings, ml_score, model_version = await self.injection_detector.scan(
                    variants, context_type="retrieved_doc"
                )
                findings.extend(inj_findings)
            except DetectorUnavailableError:
                detector_failed = True

            findings.extend(self.jailbreak_detector.scan(variants))

            if enable_secrets:
                findings.extend(self.secret_detector.scan(variants))

            pii_result = None
            if enable_pii:
                try:
                    pii_result = self.pii_detector.scan(doc.text, entities=pii_entities)
                    findings.extend(pii_result.findings)
                except Exception:
                    detector_failed = True

            any_detector_failure |= detector_failed
            decision = self.policy_engine.evaluate(
                findings=findings,
                policy_config=policy_config,
                identity=identity,
                ml_attack_score=ml_score,
                detector_failed=detector_failed,
                replacements=pii_result.replacements if pii_result else None,
            )

            quarantined = decision.action in {DecisionAction.BLOCK, DecisionAction.REVIEW}
            sanitized_text = None
            if not quarantined:
                sanitized_text = (
                    pii_result.sanitized_text
                    if (decision.action == DecisionAction.REDACT and pii_result is not None)
                    else doc.text
                )

            results.append(
                DocumentScanResult(
                    doc_id=doc.doc_id,
                    decision=decision.action,
                    quarantined=quarantined,
                    attack_score=decision.attack_score,
                    sanitized_text=sanitized_text,
                    reason_codes=decision.reasons,
                    findings=findings,
                    source=doc.source,
                    citation=doc.citation,
                )
            )

        return results, model_version, any_detector_failure
