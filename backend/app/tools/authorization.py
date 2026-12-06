"""Deterministic, deny-by-default tool authorization engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from backend.app.database.repositories import ApprovalRepository, ensure_utc
from backend.app.database.models import utcnow
from backend.app.schemas import DecisionAction, IdentityContext
from backend.app.tools.registry import (
    ToolDefinition,
    canonical_arguments_hash,
    validate_tool_arguments,
)


@dataclass
class ToolAuthResult:
    decision: DecisionAction
    authorized: bool
    reason_codes: list[str] = field(default_factory=list)
    arguments_hash: str = ""
    requires_approval: bool = False
    tool_def: ToolDefinition | None = None
    parsed_args: Any = None


class ToolAuthorizer:
    """Validates tool name, schema, policy, principal scope, ownership, and approval status."""

    def authorize(
        self,
        *,
        db: Session,
        identity: IdentityContext,
        policy_config: dict[str, Any],
        tool: str,
        arguments: dict[str, Any],
        resource_tenant_id: str | None = None,
        resource_owner_id: str | None = None,
        explicit_grants: set[tuple[str, str]] | None = None,
        approval_id: str | None = None,
        approval_nonce: str | None = None,
    ) -> ToolAuthResult:
        args_hash = canonical_arguments_hash(tool, arguments)
        policy_version = str(policy_config.get("version", "1.0.0"))

        tool_def, parsed_args, val_error = validate_tool_arguments(tool, arguments)
        if val_error == "UNKNOWN_TOOL" or tool_def is None:
            return ToolAuthResult(
                decision=DecisionAction.BLOCK,
                authorized=False,
                reason_codes=["UNKNOWN_TOOL"],
                arguments_hash=args_hash,
            )
        if val_error is not None:
            return ToolAuthResult(
                decision=DecisionAction.BLOCK,
                authorized=False,
                reason_codes=[val_error],
                arguments_hash=args_hash,
                tool_def=tool_def,
            )

        tools_policy = policy_config.get("tools", {})
        default_effect = str(policy_config.get("default_tool_effect", "deny")).lower()
        tool_rule = tools_policy.get(tool)
        if tool_rule is None:
            if default_effect != "allow":
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["TOOL_NOT_IN_ALLOWLIST"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            effect = "review" if tool_def.requires_approval_default else "allow"
            required_scope = tool_def.required_scope
            requires_approval = tool_def.requires_approval_default
        else:
            effect = str(tool_rule.get("effect", "deny")).lower()
            required_scope = str(tool_rule.get("scope", tool_def.required_scope))
            requires_approval = bool(
                tool_rule.get("requires_approval", effect == "review" or tool_def.requires_approval_default)
            )

        if effect == "deny" or tool_def.default_denied:
            return ToolAuthResult(
                decision=DecisionAction.BLOCK,
                authorized=False,
                reason_codes=["TOOL_DENIED_BY_POLICY"],
                arguments_hash=args_hash,
                tool_def=tool_def,
            )

        # Tenant isolation check first (defense-in-depth before scope evaluation)
        if resource_tenant_id and resource_tenant_id != identity.tenant_id:
            return ToolAuthResult(
                decision=DecisionAction.BLOCK,
                authorized=False,
                reason_codes=["CROSS_TENANT_ACCESS_DENIED"],
                arguments_hash=args_hash,
                tool_def=tool_def,
            )

        if identity.role != "admin" and required_scope not in identity.scopes:
            return ToolAuthResult(
                decision=DecisionAction.BLOCK,
                authorized=False,
                reason_codes=["INSUFFICIENT_TOOL_SCOPE"],
                arguments_hash=args_hash,
                tool_def=tool_def,
            )

        # Cross-user data read guard (e.g., calendar_read for another user)
        target_owner = resource_owner_id or (
            getattr(parsed_args, "owner_id", None) if tool == "calendar_read" else None
        )
        if target_owner and target_owner != identity.user_id:
            grants = explicit_grants or set()
            if (identity.user_id, target_owner) not in grants:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["CROSS_USER_ACCESS_DENIED"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )

        # SQL view allowlist check
        if tool == "sql_read":
            allowed_views = set((tool_rule or {}).get("allowed_views", []))
            requested_view = getattr(parsed_args, "view", "")
            if requested_view not in allowed_views:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["SQL_VIEW_NOT_ALLOWED"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )

        if requires_approval:
            if not approval_id or not approval_nonce:
                return ToolAuthResult(
                    decision=DecisionAction.REVIEW,
                    authorized=False,
                    reason_codes=["TOOL_APPROVAL_REQUIRED"],
                    arguments_hash=args_hash,
                    requires_approval=True,
                    tool_def=tool_def,
                    parsed_args=parsed_args,
                )

            repo = ApprovalRepository(db)
            approval = repo.get_for_tenant(approval_id, identity.tenant_id)
            now = utcnow()
            if approval is None:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["APPROVAL_NOT_FOUND"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            if approval.application_id != identity.application_id or approval.user_id != identity.user_id:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["APPROVAL_PRINCIPAL_MISMATCH"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            if approval.tool != tool:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["APPROVAL_TOOL_MISMATCH"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            if approval.arguments_hash != args_hash:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["APPROVAL_ARGUMENTS_MISMATCH"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            if approval.policy_version != policy_version:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["APPROVAL_POLICY_MISMATCH"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            if approval.nonce != approval_nonce:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["APPROVAL_NONCE_MISMATCH"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            expiry = ensure_utc(approval.expiry)
            if expiry is not None and expiry <= now:
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["APPROVAL_EXPIRED"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            if approval.status == "CONSUMED":
                return ToolAuthResult(
                    decision=DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=["APPROVAL_REPLAYED"],
                    arguments_hash=args_hash,
                    tool_def=tool_def,
                )
            if approval.status != "APPROVED":
                return ToolAuthResult(
                    decision=DecisionAction.REVIEW if approval.status == "PENDING" else DecisionAction.BLOCK,
                    authorized=False,
                    reason_codes=[f"APPROVAL_STATUS_{approval.status}"],
                    arguments_hash=args_hash,
                    requires_approval=True,
                    tool_def=tool_def,
                    parsed_args=parsed_args,
                )

        return ToolAuthResult(
            decision=DecisionAction.ALLOW,
            authorized=True,
            reason_codes=["TOOL_AUTHORIZED"],
            arguments_hash=args_hash,
            requires_approval=requires_approval,
            tool_def=tool_def,
            parsed_args=parsed_args,
        )
