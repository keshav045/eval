# GuardAI Security Architecture & Threat Model

## 1. Security Basis & Trust Boundaries
GuardAI aligns with the OWASP Top 10 for LLM Applications (Prompt Injection, Sensitive Information Disclosure, and Excessive Agency).

**Untrusted inputs**:
- User prompts and STT transcripts (`user_prompt`, `stt_transcript`)
- Retrieved RAG documents, web snippets, emails, and MCP resources (`retrieved_doc`)
- Downstream tool results (`tool_result`) and LLM proposals

**Trusted identity boundary**:
- Caller identity (`tenant_id`, `application_id`, `user_id`, `role`, `scopes`) is derived strictly from verified SHA-256 hashed API keys (`api_keys` table), never from request body fields.
- Policy mutations (`PUT /v1/policies/{id}`), key creation/revocation, and audit retention purges require `admin` role and are strictly tenant/application scoped.

## 2. Defense-in-Depth Controls
- **Normalization & De-obfuscation**: Unicode NFKC normalization, invisible/bidi control character detection, homoglyph folding, and bounded encoding inspection (base64, URL, hex, HTML). Both raw and normalized views are scanned.
- **Prompt Attack Scanning**: Combines bounded CPU sequence classification (`ClassifierRuntime` supporting `Llama-Prompt-Guard-2-22M`/`86M`, ONNX Runtime, and local deterministic multi-signal scoring) with structural injection and jailbreak detectors. Benign security discussions are separated from imperative override/exfiltration directives.
- **PII & Secret Protection**: Microsoft Presidio + spaCy (`en_core_web_sm`) + custom India recognizers (Verhoeff-validated Aadhaar-like, PAN-like, Indian phone) + Luhn-validated cards + high-entropy credential patterns. Secrets always hard-block (`BLOCK`); allowable PII is deterministically redacted (`[PERSON_1]`, `[EMAIL_1]`) and re-scanned prior to external forwarding.
- **RAG Security**: Tenant and ACL checks execute **before** scanning/synthesis. Suspicious chunks are quarantined; allowed chunks retain citation metadata and are never concatenated as system instructions.
- **Deterministic Tool Authorization & Replay Prevention**: Deny-by-default tool allowlist, strict Pydantic argument schemas, allowlisted read-only SQL views, cross-user/cross-tenant guards, and human-in-the-loop approvals bound to `(tenant_id, application_id, user_id, tool, canonical_arguments_hash, policy_version, expiry, single_use_nonce)`. Approvals are consumed atomically via conditional SQL compare-and-swap (`rowcount == 1`), blocking replay, expiry, policy drift, and argument tampering.
- **Fail-Closed Enforcement**: Missing/unavailable required scanners (`DETECTOR_UNAVAILABLE`) or downstream provider failures return `503` without unsafe fallback to unguarded provider access.
- **Complete-Response Output Scanning**: v1 explicitly disables streaming (`422`) so complete model outputs undergo JSON schema, secret/canary, PII, and XSS/markdown-exfiltration validation before release.

## 3. Privacy, Retention & Key Hygiene
- **Zero raw secrets or PII in audit logs**: `security_events` and `detections` store redacted metadata, reason codes, scores, and timings only (`LOG_RAW_PROMPTS=false`).
- **Hashed API Keys**: Only SHA-256 key hashes are persisted; raw keys are returned once at creation.
- **Retention**: Configurable `AUDIT_RETENTION_DAYS` with `DELETE /v1/events/retention` purge workflow.
- **No UI Provider Credentials**: Downstream provider API keys (e.g., `GROQ_API_KEY`) must only be set via server environment variables, never in frontend UI inputs.

## 4. Known Limitations & Non-Guarantees
- GuardAI reduces risk across prompt, RAG, tool, and output layers, **but cannot guarantee elimination of all adversarial prompt injections, subtle semantic leakage, or model misbehavior**.
- Underlying datastores and tool executors must independently enforce access controls (GuardAI uses simulated MVP tools/sandbox; real destructive tools and arbitrary terminal execution are out of scope).
- Without licensed Hugging Face access / locally cached `meta-llama/Llama-Prompt-Guard-2-22M` weights, the classifier runs in local deterministic heuristic mode (`backend="heuristic-fallback"`), and optional HF ablation configs report `skipped_unavailable` transparently rather than fabricating ML scores.
