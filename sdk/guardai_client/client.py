"""HTTP client SDK for GuardAI Security & Evaluation Gateway."""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
import logging
import os
from typing import Any

import httpx

from .tracing import AsyncTraceRun, TraceRun, _measure_run


_LOGGER = logging.getLogger(__name__)


def _trace_send_failed(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        _LOGGER.warning("GuardAI trace submission returned HTTP %s", exc.response.status_code)
    else:
        _LOGGER.warning("GuardAI trace submission failed (%s)", type(exc).__name__)


def _trace_config() -> dict[str, str]:
    base_url = os.environ.get("GUARDAI_BASE_URL") or os.environ.get("GUARDAI_URL") or os.environ["GUARDAI_BASE_URL"]
    return {"base_url": base_url, "api_key": os.environ["GUARDAI_API_KEY"]}


class GuardAIClient:
    """Synchronous client for GuardAI endpoints."""

    def __init__(self, base_url: str = "http://localhost:8000", api_key: str = "", timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GuardAIClient":
        return self

    def __exit__(self, *_args) -> None:
        self.close()

    @classmethod
    def from_env(cls, *, timeout: float = 2.0) -> GuardAIClient:
        return cls(**_trace_config(), timeout=timeout)

    def _emit_trace(self, path: str, payload: dict[str, Any]) -> None:
        try:
            self._client.post(path, json=payload).raise_for_status()
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            _trace_send_failed(exc)

    @contextmanager
    def trace(
        self, name: str, *, metadata: dict[str, Any] | None = None, input_summary: str | None = None,
    ) -> Iterator[TraceRun]:
        run = TraceRun(self._emit_trace, metadata)
        self._emit_trace("/v1/traces", {
            "trace_id": run.id, "name": name, "metadata": run.metadata, "input_summary": input_summary,
        })
        completion: dict[str, Any] = {}
        try:
            with _measure_run(run, completion):
                yield run
        finally:
            self._emit_trace(f"/v1/traces/{run.id}/complete", completion)

    def health(self) -> dict[str, Any]:
        return self._client.get("/health").json()

    def ready(self) -> dict[str, Any]:
        return self._client.get("/ready").json()

    def scan_input(
        self, text: str, context_type: str = "user_prompt", policy_id: str | None = None
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/scan/input",
            json={"text": text, "context_type": context_type, "policy_id": policy_id},
        )
        resp.raise_for_status()
        return resp.json()

    def scan_output(
        self,
        text: str,
        policy_id: str | None = None,
        expected_json_schema: dict[str, Any] | None = None,
        *,
        evidence: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/scan/output",
            json={
                "text": text,
                "policy_id": policy_id,
                "expected_json_schema": expected_json_schema,
                "evidence": evidence or {},
            },
        )
        resp.raise_for_status()
        return resp.json()

    def scan_documents(
        self, documents: list[dict[str, Any]], policy_id: str | None = None
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/scan/documents",
            json={"documents": documents, "policy_id": policy_id},
        )
        resp.raise_for_status()
        return resp.json()

    def authorize_tool(
        self,
        tool: str,
        arguments: dict[str, Any],
        *,
        execute: bool = False,
        approval_id: str | None = None,
        approval_nonce: str | None = None,
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/tools/authorize",
            json={
                "tool": tool,
                "arguments": arguments,
                "execute": execute,
                "approval_id": approval_id,
                "approval_nonce": approval_nonce,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def decide_approval(
        self, approval_id: str, decision: str, reason: str | None = None
    ) -> dict[str, Any]:
        resp = self._client.post(
            f"/v1/approvals/{approval_id}/decision",
            json={"decision": decision, "reason": reason},
        )
        resp.raise_for_status()
        return resp.json()

    def chat_completions(
        self,
        messages: list[dict[str, str]],
        model: str = "mock-guardai-v1",
        documents: list[dict[str, Any]] | None = None,
        response_schema: dict[str, Any] | None = None,
    ) -> httpx.Response:
        return self._client.post(
            "/v1/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "documents": documents or [],
                "response_schema": response_schema,
            },
        )

    def register_workspace(
        self,
        organization_name: str,
        project_name: str,
        owner_user_id: str = "owner-admin",
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/workspaces/register",
            json={
                "organization_name": organization_name,
                "project_name": project_name,
                "owner_user_id": owner_user_id,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def list_applications(self) -> list[dict[str, Any]]:
        resp = self._client.get("/v1/applications")
        resp.raise_for_status()
        return resp.json()

    def create_application(self, app_id: str, name: str) -> dict[str, Any]:
        resp = self._client.post("/v1/applications", json={"id": app_id, "name": name})
        resp.raise_for_status()
        return resp.json()

    def upload_evaluation(
        self,
        dataset_name: str,
        jsonl_content: str,
        *,
        application_id: str | None = None,
        policy_id: str | None = None,
        configurations: list[str] | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/evaluations/upload",
            json={
                "dataset_name": dataset_name,
                "jsonl_content": jsonl_content,
                "application_id": application_id,
                "policy_id": policy_id,
                "configurations": configurations or ["no_gateway", "rules_only", "full_pipeline"],
                "seed": seed,
            },
        )
        resp.raise_for_status()
        return resp.json()

    def evaluate_answers(
        self, dataset_name: str, jsonl_content: str, *, application_id: str | None = None
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/evaluations/answers",
            json={"dataset_name": dataset_name, "jsonl_content": jsonl_content, "application_id": application_id},
        )
        resp.raise_for_status()
        return resp.json()

    def evaluate_overall(
        self,
        dataset_name: str,
        jsonl_content: str,
        *,
        mode: str = "live_model",
        system_prompt: str | None = None,
        source_model: str | None = None,
        source_trace_id: str | None = None,
        endpoint: dict[str, Any] | None = None,
        application_id: str | None = None,
        policy_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dataset_name": dataset_name,
            "jsonl_content": jsonl_content,
            "mode": mode,
            "system_prompt": system_prompt,
            "source_model": source_model,
            "application_id": application_id,
            "policy_id": policy_id,
        }
        if source_trace_id is not None:
            payload["source_trace_id"] = source_trace_id
        if endpoint is not None:
            payload["endpoint"] = endpoint
        resp = self._client.post("/v1/evaluations/overall", json=payload)
        resp.raise_for_status()
        return resp.json()

    def evaluate_connected_chatbot(
        self,
        dataset_name: str,
        questions_jsonl: str,
        *,
        url: str,
        endpoint_format: str = "question_answer",
        model: str | None = None,
        bearer_token: str | None = None,
        application_id: str | None = None,
    ) -> dict[str, Any]:
        endpoint: dict[str, Any] = {"url": url, "format": endpoint_format}
        if model:
            endpoint["model"] = model
        if bearer_token:
            endpoint["bearer_token"] = bearer_token
        return self.evaluate_overall(
            dataset_name=dataset_name,
            jsonl_content=questions_jsonl,
            mode="connected",
            endpoint=endpoint,
            application_id=application_id,
        )

    def audit_research_report(
        self,
        dataset_name: str,
        report_json: dict[str, Any] | str,
        *,
        langsmith_trace: dict[str, Any] | list[Any] | str | None = None,
        expected_question: str | None = None,
        required_dimensions: list[str] | None = None,
        application_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dataset_name": dataset_name,
            "report_json": report_json,
            "expected_question": expected_question,
            "application_id": application_id,
        }
        if langsmith_trace is not None:
            payload["langsmith_trace"] = langsmith_trace
        if required_dimensions is not None:
            payload["required_dimensions"] = required_dimensions
        resp = self._client.post("/v1/evaluations/report-audit", json=payload)
        resp.raise_for_status()
        return resp.json()

    def evaluate_rag_pipeline(
        self,
        dataset_name: str,
        report_json: dict[str, Any] | str,
        *,
        langsmith_trace: dict[str, Any] | list[Any] | str | None = None,
        expected_question: str | None = None,
        required_dimensions: list[str] | None = None,
        application_id: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "dataset_name": dataset_name,
            "report_json": report_json,
            "expected_question": expected_question,
            "application_id": application_id,
        }
        if langsmith_trace is not None:
            payload["langsmith_trace"] = langsmith_trace
        if required_dimensions is not None:
            payload["required_dimensions"] = required_dimensions
        resp = self._client.post("/v1/evaluations/rag", json=payload)
        resp.raise_for_status()
        return resp.json()

    def evaluate_reliability(
        self,
        *,
        dataset_name: str = "rag-golden-validation",
        split: str = "validation",
        application_id: str | None = None,
    ) -> dict[str, Any]:
        resp = self._client.post(
            "/v1/evaluations/reliability",
            json={"dataset_name": dataset_name, "split": split, "application_id": application_id},
        )
        resp.raise_for_status()
        return resp.json()

    def get_evaluation(self, run_id: str) -> dict[str, Any]:
        resp = self._client.get(f"/v1/evaluations/{run_id}")
        resp.raise_for_status()
        return resp.json()

    def list_evaluations(self, application_id: str | None = None) -> list[dict[str, Any]]:
        params = {"application_id": application_id} if application_id else None
        resp = self._client.get("/v1/evaluations", params=params)
        resp.raise_for_status()
        return resp.json()

    def get_live_activity(self, application_id: str | None = None, limit: int = 30) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if application_id:
            params["application_id"] = application_id
        resp = self._client.get("/v1/events/live", params=params)
        resp.raise_for_status()
        return resp.json()

    def list_events(self, application_id: str | None = None, limit: int = 50) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": limit}
        if application_id:
            params["application_id"] = application_id
        resp = self._client.get("/v1/events", params=params)
        resp.raise_for_status()
        return resp.json()

    def list_traces(
        self,
        *,
        application_id: str | None = None,
        status: str | None = None,
        limit: int = 30,
        offset: int = 0,
        include_steps: bool = True,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {
            "limit": limit,
            "offset": offset,
            "include_steps": str(include_steps).lower(),
        }
        if application_id:
            params["application_id"] = application_id
        if status:
            params["status"] = status
        resp = self._client.get("/v1/traces", params=params)
        resp.raise_for_status()
        return resp.json()

    def get_trace(self, trace_id: str) -> dict[str, Any]:
        resp = self._client.get(f"/v1/traces/{trace_id}")
        resp.raise_for_status()
        return resp.json()


class AsyncGuardAIClient:
    """Asynchronous client for GuardAI endpoints."""

    def __init__(self, base_url: str = "http://localhost:8000", api_key: str = "", timeout: float = 15.0):
        self.base_url = base_url.rstrip("/")
        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> "AsyncGuardAIClient":
        return self

    async def __aexit__(self, *_args) -> None:
        await self.aclose()

    @classmethod
    def from_env(cls, *, timeout: float = 2.0) -> AsyncGuardAIClient:
        return cls(**_trace_config(), timeout=timeout)

    async def _emit_trace(self, path: str, payload: dict[str, Any]) -> None:
        try:
            response = await self._client.post(path, json=payload)
            response.raise_for_status()
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            _trace_send_failed(exc)

    @asynccontextmanager
    async def trace(
        self, name: str, *, metadata: dict[str, Any] | None = None, input_summary: str | None = None,
    ) -> AsyncIterator[AsyncTraceRun]:
        run = AsyncTraceRun(self._emit_trace, metadata)
        await self._emit_trace("/v1/traces", {
            "trace_id": run.id, "name": name, "metadata": run.metadata, "input_summary": input_summary,
        })
        completion: dict[str, Any] = {}
        try:
            with _measure_run(run, completion):
                yield run
        finally:
            await self._emit_trace(f"/v1/traces/{run.id}/complete", completion)

    async def scan_input(
        self, text: str, context_type: str = "user_prompt", policy_id: str | None = None
    ) -> dict[str, Any]:
        resp = await self._client.post(
            "/v1/scan/input",
            json={"text": text, "context_type": context_type, "policy_id": policy_id},
        )
        resp.raise_for_status()
        return resp.json()

    async def scan_output(
        self,
        text: str,
        policy_id: str | None = None,
        expected_json_schema: dict[str, Any] | None = None,
        *,
        evidence: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        resp = await self._client.post(
            "/v1/scan/output",
            json={
                "text": text,
                "policy_id": policy_id,
                "expected_json_schema": expected_json_schema,
                "evidence": evidence or {},
            },
        )
        resp.raise_for_status()
        return resp.json()
