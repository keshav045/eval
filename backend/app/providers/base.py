"""Provider abstraction and data models for downstream LLMs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


class ProviderUnavailableError(RuntimeError):
    """Raised when a configured downstream provider fails or times out."""


@dataclass
class ToolCallProposal:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ProviderResponse:
    content: str
    model: str
    provider_name: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tool_calls: list[ToolCallProposal] = field(default_factory=list)


class BaseLLMProvider(ABC):
    @abstractmethod
    async def generate(
        self,
        *,
        messages: list[dict[str, str]],
        model: str,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: dict[str, Any] | None = None,
        allow_tool_proposals: bool = True,
    ) -> ProviderResponse:
        """Generate a complete response from the downstream provider."""
