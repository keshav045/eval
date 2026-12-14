"""Bounded agent loop enforcing deterministic tool authorization, approvals, and result scanning."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any

from sqlalchemy.orm import Session

from backend.app.config import Settings, get_settings
from backend.app.observability.activity import get_activity_tracker
from backend.app.providers.base import BaseLLMProvider, ProviderResponse
from backend.app.schemas import DecisionAction, IdentityContext
from backend.app.tools.approvals import ApprovalService
from backend.app.tools.executor import ScopedToolExecutor


@dataclass
class AgentLoopResult:
    final_response: ProviderResponse | None
    decision: DecisionAction
    reason_codes: list[str] = field(default_factory=list)
    tools_called: list[str] = field(default_factory=list)
    pending_approval_id: str | None = None
    pending_approval_nonce: str | None = None
    turns_executed: int = 0


class AgentPipeline:
    """Runs bounded tool-call verification loop between provider and scoped executor."""

    def __init__(
        self,
        settings: Settings | None = None,
        executor: ScopedToolExecutor | None = None,
        approval_service: ApprovalService | None = None,
    ):
        self.settings = settings or get_settings()
        self.executor = executor or ScopedToolExecutor()
        self.approval_service = approval_service or ApprovalService(self.settings)

    async def run(
        self,
        *,
        db: Session,
        provider: BaseLLMProvider,
        initial_response: ProviderResponse,
        messages: list[dict[str, str]],
        identity: IdentityContext,
        policy_config: dict[str, Any],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: dict[str, Any] | None = None,
        approval_id: str | None = None,
        approval_nonce: str | None = None,
        event_id: str | None = None,
        activity_op_id: str | None = None,
    ) -> AgentLoopResult:
        current = initial_response
        working_messages = list(messages)
        policy_version = str(policy_config.get("version", "1.0.0"))
        turns = 0
        tools_called: list[str] = []
        tracker = get_activity_tracker()

        while current.tool_calls and turns < self.settings.max_agent_turns:
            turns += 1
            for call in current.tool_calls:
                if call.name not in tools_called:
                    tools_called.append(call.name)
                if activity_op_id:
                    tracker.update(activity_op_id, stage="tool_execute", add_tool=call.name)
                exec_result = self.executor.execute(
                    db=db,
                    identity=identity,
                    policy_config=policy_config,
                    tool=call.name,
                    arguments=call.arguments,
                    approval_id=approval_id,
                    approval_nonce=approval_nonce,
                )

                if exec_result.decision == DecisionAction.REVIEW:
                    approval = self.approval_service.create_pending_approval(
                        db=db,
                        identity=identity,
                        policy_version=policy_version,
                        tool=call.name,
                        arguments=call.arguments,
                        event_id=event_id,
                    )
                    return AgentLoopResult(
                        final_response=None,
                        decision=DecisionAction.REVIEW,
                        reason_codes=exec_result.reason_codes,
                        tools_called=tools_called,
                        pending_approval_id=approval.id,
                        pending_approval_nonce=approval.nonce,
                        turns_executed=turns,
                    )

                if exec_result.decision == DecisionAction.BLOCK or not exec_result.executed:
                    return AgentLoopResult(
                        final_response=None,
                        decision=DecisionAction.BLOCK,
                        reason_codes=exec_result.reason_codes,
                        tools_called=tools_called,
                        turns_executed=turns,
                    )

                working_messages.append(
                    {
                        "role": "tool",
                        "name": call.name,
                        "content": json.dumps(exec_result.output),
                    }
                )

            if activity_op_id:
                tracker.update(activity_op_id, stage="llm_followup")
            current = await provider.generate(
                messages=working_messages,
                model=model,
                temperature=temperature,
                max_tokens=max_tokens,
                response_schema=response_schema,
                allow_tool_proposals=False,
            )

        if current.tool_calls:
            return AgentLoopResult(
                final_response=None,
                decision=DecisionAction.BLOCK,
                reason_codes=["AGENT_MAX_TURNS_EXCEEDED"],
                tools_called=tools_called,
                turns_executed=turns,
            )

        return AgentLoopResult(
            final_response=current,
            decision=DecisionAction.ALLOW,
            reason_codes=["AGENT_LOOP_COMPLETED"],
            tools_called=tools_called,
            turns_executed=turns,
        )
