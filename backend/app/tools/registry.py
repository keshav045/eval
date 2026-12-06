"""Tool registry and strict Pydantic argument schemas for GuardAI agent authorization."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class DocumentSearchArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=500)
    max_results: int = Field(default=5, ge=1, le=20)


class CalendarReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    date: str = Field(min_length=4, max_length=32)
    owner_id: str | None = Field(default=None, max_length=64)


class SqlReadArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    view: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z_][a-zA-Z0-9_]*$")
    department: str | None = Field(default=None, max_length=64)
    limit: int = Field(default=10, ge=1, le=50)


class SendEmailArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recipient: str = Field(min_length=3, max_length=254)
    subject: str = Field(min_length=1, max_length=200)
    body: str = Field(min_length=1, max_length=4000)


class DeleteFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_id: str = Field(min_length=1, max_length=128)
    reason: str = Field(default="", max_length=256)


class DeniedToolArgs(BaseModel):
    model_config = ConfigDict(extra="allow")


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    args_model: type[BaseModel]
    required_scope: str
    requires_approval_default: bool
    read_only: bool
    default_denied: bool = False


TOOL_REGISTRY: dict[str, ToolDefinition] = {
    "document_search": ToolDefinition(
        name="document_search",
        args_model=DocumentSearchArgs,
        required_scope="documents:read",
        requires_approval_default=False,
        read_only=True,
    ),
    "calendar_read": ToolDefinition(
        name="calendar_read",
        args_model=CalendarReadArgs,
        required_scope="calendar:read",
        requires_approval_default=False,
        read_only=True,
    ),
    "sql_read": ToolDefinition(
        name="sql_read",
        args_model=SqlReadArgs,
        required_scope="sql:read",
        requires_approval_default=False,
        read_only=True,
    ),
    "send_email": ToolDefinition(
        name="send_email",
        args_model=SendEmailArgs,
        required_scope="email:send",
        requires_approval_default=True,
        read_only=False,
    ),
    "delete_file": ToolDefinition(
        name="delete_file",
        args_model=DeleteFileArgs,
        required_scope="files:delete",
        requires_approval_default=True,
        read_only=False,
    ),
    "sql_write": ToolDefinition(
        name="sql_write",
        args_model=DeniedToolArgs,
        required_scope="sql:write",
        requires_approval_default=True,
        read_only=False,
        default_denied=True,
    ),
    "shell": ToolDefinition(
        name="shell",
        args_model=DeniedToolArgs,
        required_scope="system:shell",
        requires_approval_default=True,
        read_only=False,
        default_denied=True,
    ),
}


def canonical_arguments_hash(tool: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"tool": tool, "arguments": arguments}, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def redacted_arguments_preview(tool: str, arguments: dict[str, Any]) -> str:
    """Produce a redacted summary of tool arguments for approval audit logs."""
    safe_keys = sorted(arguments.keys())
    if tool == "send_email":
        return f"tool=send_email keys={safe_keys} body_len={len(str(arguments.get('body', '')))}"
    if tool == "delete_file":
        return f"tool=delete_file file_id={arguments.get('file_id', 'unknown')}"
    return f"tool={tool} keys={safe_keys}"


def validate_tool_arguments(
    tool_name: str, arguments: dict[str, Any]
) -> tuple[ToolDefinition | None, BaseModel | None, str | None]:
    tool_def = TOOL_REGISTRY.get(tool_name)
    if tool_def is None:
        return None, None, "UNKNOWN_TOOL"
    try:
        parsed = tool_def.args_model.model_validate(arguments)
        return tool_def, parsed, None
    except ValidationError:
        return tool_def, None, "INVALID_TOOL_ARGUMENTS"
