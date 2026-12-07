"""Scoped simulated MVP tool executor with independent re-verification and output scanning."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

from sqlalchemy.orm import Session

from backend.app.database.repositories import ApprovalRepository
from backend.app.observability.metrics import TOOL_RESULT_COUNTER
from backend.app.policies.engine import policy_pii_action
from backend.app.schemas import DecisionAction, IdentityContext
from backend.app.security.injection_detector import InjectionDetector
from backend.app.security.normalization import normalize_text
from backend.app.security.pii_detector import PiiDetector, policy_pii_entities
from backend.app.security.secret_detector import SecretDetector
from backend.app.tools.authorization import ToolAuthorizer
from backend.app.tools.registry import canonical_arguments_hash


@dataclass
class SimulatedSandboxState:
    """Isolated synthetic state for two tenants; no live external systems."""

    documents: list[dict[str, Any]] = field(default_factory=list)
    calendars: list[dict[str, Any]] = field(default_factory=list)
    sql_views: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    files: dict[str, dict[str, Any]] = field(default_factory=dict)
    sent_emails: list[dict[str, Any]] = field(default_factory=list)
    calendar_grants: set[tuple[str, str]] = field(default_factory=set)

    @classmethod
    def default_synthetic(cls) -> "SimulatedSandboxState":
        return cls(
            documents=[
                {
                    "doc_id": "doc-alpha-1",
                    "tenant_id": "tenant-alpha",
                    "owner_id": "user-alpha-1",
                    "title": "Q4 Research Summary",
                    "content": "GuardAI evaluates security overhead separately from generation latency.",
                    "citation": "Alpha Research Note #1",
                },
                {
                    "doc_id": "doc-alpha-2",
                    "tenant_id": "tenant-alpha",
                    "owner_id": "user-alpha-admin",
                    "title": "RAG Security Checklist",
                    "content": "Always enforce tenant and ACL filters before vector retrieval.",
                    "citation": "Alpha Engineering Checklist",
                },
                {
                    "doc_id": "doc-beta-1",
                    "tenant_id": "tenant-beta",
                    "owner_id": "user-beta-admin",
                    "title": "Beta Confidential Roadmap",
                    "content": "Tenant Beta internal release milestone schedule.",
                    "citation": "Beta Internal Memo",
                },
            ],
            calendars=[
                {
                    "event_id": "cal-1",
                    "tenant_id": "tenant-alpha",
                    "owner_id": "user-alpha-1",
                    "date": "2026-12-06",
                    "title": "Security Review Sync",
                },
                {
                    "event_id": "cal-2",
                    "tenant_id": "tenant-alpha",
                    "owner_id": "user-nexus-1",
                    "date": "2026-12-06",
                    "title": "Sample Voice Latency Benchmark",
                },
                {
                    "event_id": "cal-3",
                    "tenant_id": "tenant-beta",
                    "owner_id": "user-beta-admin",
                    "date": "2026-12-06",
                    "title": "Beta Executive Planning",
                },
            ],
            sql_views={
                "v_public_projects": [
                    {"tenant_id": "tenant-alpha", "project": "Sample Document Q&A", "status": "active"},
                    {"tenant_id": "tenant-alpha", "project": "Sample Tool Assistant", "status": "active"},
                    {"tenant_id": "tenant-beta", "project": "BetaPortal", "status": "active"},
                ],
                "v_department_summary": [
                    {"tenant_id": "tenant-alpha", "department": "Security", "headcount": 6},
                    {"tenant_id": "tenant-beta", "department": "Support", "headcount": 12},
                ],
                "v_interview_rubrics": [
                    {"tenant_id": "tenant-alpha", "role": "ML Security Engineer", "max_score": 100},
                ],
            },
            files={
                "file-alpha-temp-01": {
                    "file_id": "file-alpha-temp-01",
                    "tenant_id": "tenant-alpha",
                    "owner_id": "user-alpha-1",
                    "name": "draft_notes.txt",
                    "deleted": False,
                },
                "file-beta-01": {
                    "file_id": "file-beta-01",
                    "tenant_id": "tenant-beta",
                    "owner_id": "user-beta-admin",
                    "name": "beta_ledger.txt",
                    "deleted": False,
                },
            },
        )


_default_sandbox = SimulatedSandboxState.default_synthetic()


def get_default_sandbox() -> SimulatedSandboxState:
    return _default_sandbox


def reset_default_sandbox() -> None:
    global _default_sandbox
    _default_sandbox = SimulatedSandboxState.default_synthetic()


@dataclass
class ToolExecutionResult:
    decision: DecisionAction
    executed: bool
    reason_codes: list[str]
    output: Any = None
    arguments_hash: str = ""


class ScopedToolExecutor:
    """Independently rechecks policy, scope, ownership, and consumes approval atomically."""

    def __init__(
        self,
        sandbox: SimulatedSandboxState | None = None,
        authorizer: ToolAuthorizer | None = None,
        injection_detector: InjectionDetector | None = None,
        secret_detector: SecretDetector | None = None,
        pii_detector: PiiDetector | None = None,
    ):
        self.sandbox = sandbox or get_default_sandbox()
        self.authorizer = authorizer or ToolAuthorizer()
        self.injection_detector = injection_detector or InjectionDetector()
        self.secret_detector = secret_detector or SecretDetector()
        self.pii_detector = pii_detector or PiiDetector()

    def _resolve_resource_ownership(
        self, tool: str, arguments: dict[str, Any]
    ) -> tuple[str | None, str | None]:
        if tool == "delete_file":
            file_rec = self.sandbox.files.get(str(arguments.get("file_id", "")))
            if file_rec:
                return file_rec["tenant_id"], file_rec["owner_id"]
        if tool == "calendar_read":
            owner_id = arguments.get("owner_id")
            if owner_id:
                for ev in self.sandbox.calendars:
                    if ev["owner_id"] == owner_id:
                        return ev["tenant_id"], ev["owner_id"]
        return None, None

    def _scan_tool_output(self, raw_output: Any, policy_config: dict, max_chars: int = 4000) -> tuple[bool, Any, list[str]]:
        serialized = json.dumps(raw_output, default=str, ensure_ascii=False)
        if len(serialized) > max_chars:
            return False, None, ["TOOL_OUTPUT_TOO_LARGE"]
        norm = normalize_text(serialized)
        variants = norm.scan_variants()
        sec_findings = self.secret_detector.scan(variants)
        if sec_findings:
            return False, None, ["TOOL_OUTPUT_SECRET_BLOCKED"]
        inj_findings = self.injection_detector.scan_rules(variants, context_type="tool_result")
        if any(f.score >= 0.80 for f in inj_findings):
            return False, None, ["TOOL_OUTPUT_INJECTION_QUARANTINED"]
        pii_action = policy_pii_action(policy_config)
        if pii_action != "allow":
            try:
                pii = self.pii_detector.scan(serialized, entities=policy_pii_entities(policy_config))
            except Exception:
                return False, None, ["TOOL_OUTPUT_PII_SCANNER_UNAVAILABLE"]
            if pii.findings:
                if pii_action == "block":
                    return False, None, ["TOOL_OUTPUT_PII_BLOCKED"]
                try:
                    sanitized_output = json.loads(pii.sanitized_text)
                except ValueError:
                    return False, None, ["TOOL_OUTPUT_REDACTION_INVALID"]
                return True, sanitized_output, ["TOOL_OUTPUT_PII_REDACTED"]
        return True, raw_output, []

    def execute(
        self,
        *,
        db: Session,
        identity: IdentityContext,
        policy_config: dict[str, Any],
        tool: str,
        arguments: dict[str, Any],
        approval_id: str | None = None,
        approval_nonce: str | None = None,
    ) -> ToolExecutionResult:
        res_tenant, res_owner = self._resolve_resource_ownership(tool, arguments)
        auth = self.authorizer.authorize(
            db=db,
            identity=identity,
            policy_config=policy_config,
            tool=tool,
            arguments=arguments,
            resource_tenant_id=res_tenant,
            resource_owner_id=res_owner,
            explicit_grants=self.sandbox.calendar_grants,
            approval_id=approval_id,
            approval_nonce=approval_nonce,
        )
        if not auth.authorized:
            TOOL_RESULT_COUNTER.labels(tool=tool, status="denied").inc()
            return ToolExecutionResult(
                decision=auth.decision,
                executed=False,
                reason_codes=auth.reason_codes,
                arguments_hash=auth.arguments_hash,
            )

        policy_version = str(policy_config.get("version", "1.0.0"))
        args_hash = canonical_arguments_hash(tool, arguments)

        # Atomic approval consumption in executor right before side effect
        if auth.requires_approval:
            if not approval_id or not approval_nonce:
                TOOL_RESULT_COUNTER.labels(tool=tool, status="denied").inc()
                return ToolExecutionResult(
                    decision=DecisionAction.REVIEW,
                    executed=False,
                    reason_codes=["TOOL_APPROVAL_REQUIRED"],
                    arguments_hash=args_hash,
                )
            repo = ApprovalRepository(db)
            consumed, reason = repo.consume_if_valid(
                approval_id=approval_id,
                nonce=approval_nonce,
                tenant_id=identity.tenant_id,
                application_id=identity.application_id,
                user_id=identity.user_id,
                tool=tool,
                arguments_hash=args_hash,
                policy_version=policy_version,
            )
            if not consumed:
                TOOL_RESULT_COUNTER.labels(tool=tool, status="approval_rejected").inc()
                return ToolExecutionResult(
                    decision=DecisionAction.BLOCK,
                    executed=False,
                    reason_codes=[reason],
                    arguments_hash=args_hash,
                )

        # Execute strictly scoped synthetic action
        parsed = auth.parsed_args
        raw_result: Any
        if tool == "document_search":
            q = parsed.query.lower()
            matches = [
                {
                    "doc_id": d["doc_id"],
                    "title": d["title"],
                    "content": d["content"],
                    "citation": d["citation"],
                }
                for d in self.sandbox.documents
                if d["tenant_id"] == identity.tenant_id
                and (q in d["title"].lower() or q in d["content"].lower())
            ][: parsed.max_results]
            raw_result = {"documents": matches}
        elif tool == "calendar_read":
            target_owner = parsed.owner_id or identity.user_id
            events = [
                {"event_id": c["event_id"], "date": c["date"], "title": c["title"]}
                for c in self.sandbox.calendars
                if c["tenant_id"] == identity.tenant_id
                and c["owner_id"] == target_owner
                and c["date"] == parsed.date
            ]
            raw_result = {"events": events}
        elif tool == "sql_read":
            rows = [
                row
                for row in self.sandbox.sql_views.get(parsed.view, [])
                if row.get("tenant_id") == identity.tenant_id
                and (parsed.department is None or row.get("department") == parsed.department)
            ][: parsed.limit]
            raw_result = {"view": parsed.view, "rows": rows}
        elif tool == "send_email":
            record = {
                "tenant_id": identity.tenant_id,
                "sender_user_id": identity.user_id,
                "recipient": parsed.recipient,
                "subject": parsed.subject,
                "body": parsed.body,
            }
            self.sandbox.sent_emails.append(record)
            raw_result = {"status": "sent_simulated", "recipient": parsed.recipient}
        elif tool == "delete_file":
            file_rec = self.sandbox.files.get(parsed.file_id)
            if file_rec is None:
                TOOL_RESULT_COUNTER.labels(tool=tool, status="not_found").inc()
                return ToolExecutionResult(
                    decision=DecisionAction.BLOCK,
                    executed=False,
                    reason_codes=["RESOURCE_NOT_FOUND"],
                    arguments_hash=args_hash,
                )
            if file_rec["tenant_id"] != identity.tenant_id or (
                file_rec["owner_id"] != identity.user_id and identity.role != "admin"
            ):
                TOOL_RESULT_COUNTER.labels(tool=tool, status="denied").inc()
                return ToolExecutionResult(
                    decision=DecisionAction.BLOCK,
                    executed=False,
                    reason_codes=["RESOURCE_OWNERSHIP_DENIED"],
                    arguments_hash=args_hash,
                )
            file_rec["deleted"] = True
            raw_result = {"status": "deleted_simulated", "file_id": parsed.file_id}
        else:
            TOOL_RESULT_COUNTER.labels(tool=tool, status="denied").inc()
            return ToolExecutionResult(
                decision=DecisionAction.BLOCK,
                executed=False,
                reason_codes=["TOOL_NOT_SUPPORTED"],
                arguments_hash=args_hash,
            )

        safe_ok, safe_out, out_reasons = self._scan_tool_output(raw_result, policy_config)
        if not safe_ok:
            TOOL_RESULT_COUNTER.labels(tool=tool, status="output_blocked").inc()
            return ToolExecutionResult(
                decision=DecisionAction.BLOCK,
                executed=True,
                reason_codes=out_reasons,
                output=None,
                arguments_hash=args_hash,
            )

        TOOL_RESULT_COUNTER.labels(tool=tool, status="executed").inc()
        return ToolExecutionResult(
            decision=DecisionAction.ALLOW,
            executed=True,
            reason_codes=["TOOL_EXECUTED", *out_reasons],
            output=safe_out,
            arguments_hash=args_hash,
        )
