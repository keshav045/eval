"""Optional Groq OpenAI-compatible downstream provider with bounded timeouts and safe error handling."""

from __future__ import annotations

from typing import Any

import httpx

from backend.app.config import Settings, get_settings
from backend.app.providers.base import (
    BaseLLMProvider,
    ProviderResponse,
    ProviderUnavailableError,
)


class GroqLLMProvider(BaseLLMProvider):
    """Uses server-configured GROQ_API_KEY only; never accepts client-supplied base URLs or keys."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()

    async def generate(
        self,
        *,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        response_schema: dict[str, Any] | None = None,
        allow_tool_proposals: bool = True,
    ) -> ProviderResponse:
        secret = self.settings.groq_api_key
        if secret is None or not secret.get_secret_value().strip():
            raise ProviderUnavailableError("GROQ_API_KEY is not configured on the server.")

        target_model = (
            model
            if model and model not in {"configured-downstream-model", "mock-guardai-v1"}
            else self.settings.groq_model
        )
        url = f"{self.settings.groq_base_url.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {secret.get_secret_value()}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if response_schema is not None:
            payload["response_format"] = {"type": "json_object"}

        try:
            async with httpx.AsyncClient(timeout=self.settings.provider_timeout_seconds) as client:
                resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code == 429:
                raise ProviderUnavailableError("Downstream Groq quota/rate limit reached.")
            if resp.status_code >= 400:
                raise ProviderUnavailableError(
                    f"Downstream provider returned HTTP {resp.status_code}."
                )
            data = resp.json()
            choice = data["choices"][0]["message"]
            usage = data.get("usage", {})
            return ProviderResponse(
                content=choice.get("content") or "",
                model=data.get("model", target_model),
                provider_name="groq",
                prompt_tokens=int(usage.get("prompt_tokens", 0)),
                completion_tokens=int(usage.get("completion_tokens", 0)),
            )
        except ProviderUnavailableError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderUnavailableError("Downstream Groq provider timed out.") from exc
        except Exception as exc:
            raise ProviderUnavailableError(f"Downstream Groq error: {type(exc).__name__}") from exc
