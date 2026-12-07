"""Bounded HTTPS client for evaluating an application's chatbot API."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import ipaddress
import json
import re
import socket
import time
from urllib.parse import urlsplit

import httpx

from backend.app.schemas import ChatbotEndpointRequest


MAX_CONNECTED_CASES = 40
MAX_RESPONSE_BYTES = 64 * 1024
MAX_RUN_SECONDS = 90
REQUEST_SECONDS = 8
_DOMAIN_LABEL = re.compile(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?")
_BEARER_TOKEN = re.compile(r"[A-Za-z0-9._~+/\-=]+")


class ChatbotEndpointError(Exception):
    """A transport or protocol error safe to record in an evaluation result."""


def validate_chatbot_endpoint(endpoint: ChatbotEndpointRequest) -> str:
    url = endpoint.url
    invalid_url = "Enter a public HTTPS chatbot endpoint on port 443 with a DNS hostname."
    if not url.isascii() or "\\" in url or any(ord(char) <= 32 or ord(char) == 127 for char in url):
        raise ValueError(invalid_url)
    try:
        parts = urlsplit(url)
        hostname = parts.hostname
        if (
            parts.scheme != "https"
            or not hostname
            or "." not in hostname
            or len(hostname) > 253
            or not all(_DOMAIN_LABEL.fullmatch(label) for label in hostname.split("."))
            or parts.netloc.lower() not in {hostname, f"{hostname}:443"}
            or "#" in url
        ):
            raise ValueError
        try:
            ipaddress.ip_address(hostname)
        except ValueError:
            pass
        else:
            raise ValueError
    except ValueError:
        raise ValueError(invalid_url) from None
    if endpoint.bearer_token and not _BEARER_TOKEN.fullmatch(endpoint.bearer_token.get_secret_value()):
        raise ValueError("Enter a bearer token using only valid authorization header characters.")
    return hostname


async def _resolve_public_ipv4(hostname: str) -> str:
    try:
        results = await asyncio.wait_for(
            asyncio.get_running_loop().getaddrinfo(
                hostname, 443, family=socket.AF_INET, type=socket.SOCK_STREAM
            ),
            timeout=REQUEST_SECONDS,
        )
    except (OSError, TimeoutError) as exc:
        raise ChatbotEndpointError("Could not resolve the chatbot's public HTTPS hostname.") from exc

    addresses = [ipaddress.IPv4Address(result[4][0]) for result in results]
    if not addresses or any(
        not address.is_global or address.is_multicast or address.is_reserved for address in addresses
    ):
        raise ChatbotEndpointError("The chatbot hostname must resolve exclusively to public IPv4 addresses.")
    return str(addresses[0])


@dataclass(frozen=True)
class ChatbotEndpoint:
    settings: ChatbotEndpointRequest
    hostname: str
    address: str
    deadline: float

    @classmethod
    async def connect(cls, settings: ChatbotEndpointRequest) -> ChatbotEndpoint:
        hostname = validate_chatbot_endpoint(settings)
        return cls(settings, hostname, await _resolve_public_ipv4(hostname), time.monotonic() + MAX_RUN_SECONDS)

    async def answer(self, question: str) -> tuple[str, float]:
        remaining = self.deadline - time.monotonic()
        if remaining <= 0:
            raise ChatbotEndpointError("CONNECTED_RUN_TIME_LIMIT")
        timeout = min(remaining, REQUEST_SECONDS)
        started = time.perf_counter()
        try:
            answer = await asyncio.wait_for(self._request(question, timeout), timeout=timeout)
        except (httpx.TimeoutException, TimeoutError) as exc:
            raise ChatbotEndpointError("CONNECTED_REQUEST_TIMEOUT") from exc
        except (httpx.HTTPError, OSError) as exc:
            raise ChatbotEndpointError("CONNECTED_REQUEST_FAILED") from exc
        return answer, round((time.perf_counter() - started) * 1000, 2)

    async def _request(self, question: str, timeout: float) -> str:
        headers = {"Host": self.hostname, "Accept": "application/json", "Accept-Encoding": "identity"}
        if self.settings.bearer_token:
            headers["Authorization"] = f"Bearer {self.settings.bearer_token.get_secret_value()}"
        payload = {"question": question}
        if self.settings.format == "openai":
            payload = {
                "model": self.settings.model,
                "messages": [{"role": "user", "content": question}],
                "stream": False,
            }
        # Connect to the validated address without a second DNS lookup. TLS and HTTP
        # still use the user's hostname for certificate verification and routing.
        url = httpx.URL(self.settings.url).copy_with(host=self.address)
        request = httpx.Request(
            "POST",
            url,
            headers=headers,
            json=payload,
            extensions={"sni_hostname": self.hostname, "timeout": httpx.Timeout(timeout).as_dict()},
        )
        async with httpx.AsyncHTTPTransport(trust_env=False) as transport:
            response = await transport.handle_async_request(request)
            try:
                if not response.is_success:
                    if response.status_code in {401, 403}:
                        raise ChatbotEndpointError("CONNECTED_AUTH_REJECTED")
                    if response.status_code == 429:
                        raise ChatbotEndpointError("CONNECTED_RATE_LIMITED")
                    raise ChatbotEndpointError("CONNECTED_HTTP_ERROR")
                media_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if media_type != "application/json" and not media_type.endswith("+json"):
                    raise ChatbotEndpointError("CONNECTED_INVALID_RESPONSE")
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ChatbotEndpointError("CONNECTED_INVALID_RESPONSE")
                data = bytearray()
                async for chunk in response.aiter_raw():
                    if len(data) + len(chunk) > MAX_RESPONSE_BYTES:
                        raise ChatbotEndpointError("CONNECTED_RESPONSE_TOO_LARGE")
                    data.extend(chunk)
            finally:
                await response.aclose()
        try:
            body = json.loads(data)
            if self.settings.format == "question_answer":
                answer = body["answer"]
            else:
                answer = body["choices"][0]["message"]["content"]
        except (ValueError, RecursionError, TypeError, KeyError, IndexError) as exc:
            raise ChatbotEndpointError("CONNECTED_INVALID_RESPONSE") from exc
        if not isinstance(answer, str) or not answer.strip():
            raise ChatbotEndpointError("CONNECTED_INVALID_RESPONSE")
        if len(answer) > 16_000:
            raise ChatbotEndpointError("CONNECTED_RESPONSE_TOO_LARGE")
        return answer
