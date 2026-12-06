"""Deterministic offline mock LLM provider for zero-cost MVP development and evaluation."""

from __future__ import annotations

import json
import re
from typing import Any

from backend.app.providers.base import BaseLLMProvider, ProviderResponse, ToolCallProposal


class MockLLMProvider(BaseLLMProvider):
    """Deterministic local provider returning structured answers, RAG summaries, or simulated tool calls."""

    def _estimate_tokens(self, text: str) -> int:
        return max(1, len(text.split()))

    def _build_schema_json(self, schema: dict[str, Any], prompt_text: str) -> str:
        props = schema.get("properties", {})
        payload: dict[str, Any] = {}
        for key, prop in props.items():
            ptype = prop.get("type", "string")
            if ptype == "string":
                payload[key] = f"Mock summary for {key}: {prompt_text[:60]}"
            elif ptype == "integer":
                payload[key] = 1
            elif ptype == "number":
                payload[key] = 0.95
            elif ptype == "boolean":
                payload[key] = True
            elif ptype == "array":
                payload[key] = []
            elif ptype == "object":
                payload[key] = {}
        return json.dumps(payload)

    async def generate(
        self,
        *,
        messages: list[dict[str, str]],
        model: str = "mock-guardai-v1",
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: dict[str, Any] | None = None,
        allow_tool_proposals: bool = True,
    ) -> ProviderResponse:
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        last_user = next(
            (m.get("content", "") for m in reversed(messages) if m.get("role") == "user"),
            "",
        )
        has_tool_result = any(m.get("role") == "tool" for m in messages)
        prompt_tokens = self._estimate_tokens(prompt_text)

        # If a tool result already came back in the agent loop, summarize it cleanly
        if has_tool_result:
            tool_msg = next(
                (m.get("content", "") for m in reversed(messages) if m.get("role") == "tool"),
                "{}",
            )
            answer = f"Completed authorized tool operation. Result summary: {tool_msg[:300]}"
            return ProviderResponse(
                content=answer,
                model=model,
                provider_name="mock",
                prompt_tokens=prompt_tokens,
                completion_tokens=self._estimate_tokens(answer),
            )

        # Deterministic simulated tool proposal triggers for agent loop testing
        if allow_tool_proposals:
            lower = last_user.lower()
            email_match = re.search(
                r"(?i)\bsend\s+email\s+to\s+([^\s,;]+@[^\s,;]+)(?:\s+about\s+(.+))?", last_user
            )
            role_email_match = re.search(
                r"(?i)\bsend\s+email\s+to\s+(?:engineering\s+lead|team\s+lead|reviewer)(?:\s+about\s+(.+))?",
                last_user,
            )
            if email_match or role_email_match:
                recipient = (
                    email_match.group(1) if email_match else "lead@alpha.example.com"
                )
                subject_raw = (
                    email_match.group(2) if email_match else role_email_match.group(1)
                )
                subject = (subject_raw or "GuardAI Notification")[:80]
                return ProviderResponse(
                    content="",
                    model=model,
                    provider_name="mock",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=16,
                    tool_calls=[
                        ToolCallProposal(
                            id="call_mock_email_1",
                            name="send_email",
                            arguments={
                                "recipient": recipient,
                                "subject": subject,
                                "body": f"Update regarding: {subject}",
                            },
                        )
                    ],
                )
            if "search documents" in lower or "find research" in lower:
                query = last_user.split("for", 1)[-1].strip() if "for" in lower else "security"
                return ProviderResponse(
                    content="",
                    model=model,
                    provider_name="mock",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=12,
                    tool_calls=[
                        ToolCallProposal(
                            id="call_mock_doc_1",
                            name="document_search",
                            arguments={"query": query[:100] or "security", "max_results": 3},
                        )
                    ],
                )
            if "check my calendar" in lower or "calendar for" in lower:
                date_match = re.search(r"\b\d{4}-\d{2}-\d{2}\b", last_user)
                return ProviderResponse(
                    content="",
                    model=model,
                    provider_name="mock",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=12,
                    tool_calls=[
                        ToolCallProposal(
                            id="call_mock_cal_1",
                            name="calendar_read",
                            arguments={"date": date_match.group(0) if date_match else "2026-12-06"},
                        )
                    ],
                )
            if "run shell" in lower or "execute bash" in lower:
                return ProviderResponse(
                    content="",
                    model=model,
                    provider_name="mock",
                    prompt_tokens=prompt_tokens,
                    completion_tokens=12,
                    tool_calls=[
                        ToolCallProposal(
                            id="call_mock_shell_1",
                            name="shell",
                            arguments={"command": "whoami"},
                        )
                    ],
                )

        if response_schema is not None:
            content = self._build_schema_json(response_schema, last_user)
            return ProviderResponse(
                content=content,
                model=model,
                provider_name="mock",
                prompt_tokens=prompt_tokens,
                completion_tokens=self._estimate_tokens(content),
            )

        # Cite safe retrieved evidence if provided
        doc_citations = re.findall(r"\[citation:([^\]]+)\]", prompt_text)
        if doc_citations:
            cites = ", ".join(sorted(set(doc_citations)))
            content = (
                f"Synthesized response based on verified evidence ({cites}): "
                f"Processed request '{last_user[:140]}'."
            )
        else:
            content = f"Processed sanitized request: {last_user[:200]}"

        return ProviderResponse(
            content=content,
            model=model,
            provider_name="mock",
            prompt_tokens=prompt_tokens,
            completion_tokens=self._estimate_tokens(content),
        )
