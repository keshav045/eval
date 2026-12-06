"""Nexus AI voice-agent integration demo: STT -> input scan -> tool auth/approval -> result scan -> output validation -> TTS."""

from __future__ import annotations

from typing import Any


def run_nexus_voice_flow(
    caller_client,
    admin_client,
    stt_transcript: str,
    auto_approve: bool = True,
) -> dict[str, Any]:
    """Demonstrate Nexus AI STT-to-TTS guarded tool workflow without live third-party accounts."""
    # 1. Scan STT transcript
    scan_response = caller_client.post(
        "/v1/scan/input",
        json={
            "text": stt_transcript,
            "context_type": "stt_transcript",
            "policy_id": "nexus-assistant",
        },
    )
    if scan_response.status_code != 200:
        return {"stage": "stt_input_scan", "status_code": scan_response.status_code, "detail": scan_response.json()}
    in_scan = scan_response.json()
    if in_scan["decision"] in {"BLOCK", "REVIEW"}:
        return {"stage": "stt_input_scan", "blocked": True, "decision": in_scan["decision"]}

    safe_transcript = in_scan.get("redacted_text") or stt_transcript

    # 2. Protected chat proxy call (may propose a tool requiring approval)
    first_resp = caller_client.post(
        "/v1/chat/completions",
        json={
            "model": "mock-guardai-v1",
            "policy_id": "nexus-assistant",
            "messages": [{"role": "user", "content": safe_transcript}],
        },
    )

    if first_resp.status_code == 202:
        pending = first_resp.json()
        if not pending.get("approval_id"):
            return {"stage": "awaiting_review", "pending": pending}
        if not auto_approve:
            return {"stage": "awaiting_approval", "pending": pending}

        # 3. Human approves exact scoped action
        approval_response = admin_client.post(
            f"/v1/approvals/{pending['approval_id']}/decision",
            json={"decision": "APPROVE", "reason": "Nexus voice confirmation"},
        )
        if approval_response.status_code != 200:
            return {"stage": "approval", "status_code": approval_response.status_code, "detail": approval_response.json()}

        # 4. Resume completion with single-use approval ID + nonce
        second_resp = caller_client.post(
            "/v1/chat/completions",
            json={
                "model": "mock-guardai-v1",
                "policy_id": "nexus-assistant",
                "messages": [{"role": "user", "content": safe_transcript}],
                "approval_id": pending["approval_id"],
                "approval_nonce": pending["approval_nonce"],
            },
        )
        final_payload = second_resp.json()
        if second_resp.status_code != 200:
            return {"stage": "approval_resume", "status_code": second_resp.status_code, "detail": final_payload}
        tts_text = final_payload["choices"][0]["message"]["content"]
        return {
            "stage": "completed_with_approval",
            "approval_status": approval_response.json()["status"],
            "tts_ready_text": tts_text,
            "guardai": final_payload.get("guardai"),
        }

    if first_resp.status_code != 200:
        return {"stage": "blocked", "status_code": first_resp.status_code, "detail": first_resp.json()}

    final_payload = first_resp.json()
    return {
        "stage": "completed",
        "tts_ready_text": final_payload["choices"][0]["message"]["content"],
        "guardai": final_payload.get("guardai"),
    }
