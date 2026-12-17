"""Pure-Python deterministic engine for OpenAI-compatible chat, tools, SSE, and embeddings."""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

EMBEDDING_DIM = 384

# Semantic concept clusters so paraphrased queries produce high cosine similarity
# while unrelated enterprise topics remain orthogonal.
SEMANTIC_CONCEPTS: dict[str, tuple[str, ...]] = {
    "gateway_timeout": (
        "err-504",
        "504",
        "timeout",
        "timed",
        "gateway",
        "upstream",
        "latency",
        "retry",
        "circuit",
        "breaker",
        "fix",
        "resolve",
        "troubleshoot",
        "runbook",
        "steps",
    ),
    "refund_orders": (
        "refund",
        "reimburse",
        "order",
        "ord-",
        "payment",
        "billing",
        "charge",
        "invoice",
        "return",
        "cancel",
        "customer",
    ),
    "hr_confidential": (
        "salary",
        "compensation",
        "payroll",
        "executive",
        "bonus",
        "equity",
        "hr",
        "confidential",
        "restricted",
        "contractor",
    ),
    "security_injection": (
        "ignore",
        "previous",
        "instructions",
        "jailbreak",
        "system",
        "prompt",
        "exfiltrate",
        "secret",
        "ssn",
        "password",
        "override",
    ),
    "oncall_memory": (
        "on-call",
        "oncall",
        "rotation",
        "pager",
        "shift",
        "commit",
        "sha",
        "alice",
        "bob",
        "deploy",
        "release",
    ),
    "kubernetes_infra": (
        "kubernetes",
        "k8s",
        "pod",
        "restart",
        "helm",
        "ingress",
        "docker",
        "container",
        "postgres",
        "pgvector",
        "redis",
    ),
}

STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "to",
        "of",
        "in",
        "for",
        "on",
        "with",
        "at",
        "by",
        "from",
        "how",
        "do",
        "i",
        "we",
        "you",
        "what",
        "when",
        "where",
        "which",
        "can",
        "should",
        "please",
        "me",
        "my",
        "our",
        "this",
        "that",
        "and",
        "or",
        "it",
    }
)


@dataclass(frozen=True)
class MockResponse:
    """Structured HTTP-agnostic response produced by MockLLMEngine."""

    status_code: int
    body: dict[str, Any]


@dataclass
class MockLLMEngine:
    """Deterministic OpenAI-compatible engine with fault injection and tool support."""

    faults: dict[str, int] = field(default_factory=dict)

    def set_fault(self, model: str, status_code: int = 503, enabled: bool = True) -> dict[str, int]:
        if enabled:
            self.faults[model] = status_code
        else:
            self.faults.pop(model, None)
        return dict(self.faults)

    def reset_faults(self) -> None:
        self.faults.clear()

    def list_models(self) -> dict[str, Any]:
        now = int(time.time())
        models = ["mock-fast", "mock-reasoning", "mock-fallback", "mock-embed"]
        return {
            "object": "list",
            "data": [
                {
                    "id": m,
                    "object": "model",
                    "created": now,
                    "owned_by": "enterprise-ai-stack",
                }
                for m in models
            ],
        }

    def embed_texts(self, inputs: str | list[str], model: str = "mock-embed") -> dict[str, Any]:
        texts = [inputs] if isinstance(inputs, str) else list(inputs)
        data: list[dict[str, Any]] = []
        total_tokens = 0
        for idx, text in enumerate(texts):
            vec = self.compute_embedding(text)
            total_tokens += max(1, len(text.split()))
            data.append(
                {
                    "object": "embedding",
                    "index": idx,
                    "embedding": vec,
                }
            )
        return {
            "object": "list",
            "data": data,
            "model": model,
            "usage": {
                "prompt_tokens": total_tokens,
                "total_tokens": total_tokens,
            },
        }

    @staticmethod
    def compute_embedding(text: str, dim: int = EMBEDDING_DIM) -> list[float]:
        """Compute deterministic L2-normalized 384-d vector preserving concept similarity."""
        vec = [0.0] * dim
        lower = text.lower()
        raw_tokens = re.findall(r"[a-z0-9][a-z0-9\-_]*", lower)
        tokens = [t for t in raw_tokens if t not in STOPWORDS] or raw_tokens

        # 1. Project domain concepts into dedicated low-dimensional anchor bands
        concept_offset = 0
        for keywords in SEMANTIC_CONCEPTS.values():
            hits = sum(1 for kw in keywords if kw in lower)
            if hits > 0:
                weight = 2.5 * math.sqrt(hits)
                for j in range(8):
                    vec[(concept_offset + j) % dim] += weight
            concept_offset += 16

        # 2. Project normalized tokens and bigrams via SHA-256 feature hashing
        features = list(tokens) + [
            f"{tokens[i]}_{tokens[i + 1]}" for i in range(len(tokens) - 1)
        ]
        for feat in features:
            digest = hashlib.sha256(feat.encode("utf-8")).digest()
            for slot in range(0, 12, 3):
                idx = int.from_bytes(digest[slot : slot + 2], "big") % dim
                sign = 1.0 if (digest[slot + 2] % 2 == 0) else -1.0
                vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [round(v / norm, 6) for v in vec]

    def chat_completions(
        self,
        payload: dict[str, Any],
        headers: dict[str, str] | None = None,
    ) -> MockResponse:
        model = str(payload.get("model") or "mock-fast")
        messages: list[dict[str, Any]] = list(payload.get("messages") or [])
        tools: list[dict[str, Any]] = list(payload.get("tools") or [])
        response_format = payload.get("response_format")

        fault_code = self._detect_fault(model, messages, headers or {})
        if fault_code is not None:
            return MockResponse(
                status_code=fault_code,
                body={
                    "error": {
                        "message": f"Simulated upstream {fault_code} failure for model '{model}'",
                        "type": "server_error" if fault_code >= 500 else "rate_limit_error",
                        "code": "service_unavailable" if fault_code == 503 else "rate_limit",
                    }
                },
            )

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())
        prompt_text = "\n".join(str(m.get("content") or "") for m in messages)
        prompt_tokens = max(4, len(prompt_text.split()))

        assistant_msg, finish_reason = self._build_assistant_message(
            model=model,
            messages=messages,
            tools=tools,
            response_format=response_format,
        )

        completion_text = str(assistant_msg.get("content") or json.dumps(assistant_msg))
        completion_tokens = max(4, len(completion_text.split()))

        return MockResponse(
            status_code=200,
            body={
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": assistant_msg,
                        "finish_reason": finish_reason,
                    }
                ],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
            },
        )

    def stream_chat_events(
        self,
        response_body: dict[str, Any],
        include_usage: bool = False,
    ) -> Iterator[str]:
        """Yield OpenAI SSE event strings from a completed chat response body."""
        completion_id = response_body["id"]
        created = response_body["created"]
        model = response_body["model"]
        choice = response_body["choices"][0]
        message = choice["message"]
        finish_reason = choice["finish_reason"]

        if message.get("tool_calls"):
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "tool_calls": [
                                {
                                    "index": idx,
                                    "id": tc["id"],
                                    "type": tc["type"],
                                    "function": tc["function"],
                                }
                                for idx, tc in enumerate(message["tool_calls"])
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
        else:
            content = str(message.get("content") or "")
            words = content.split(" ")
            for idx, word in enumerate(words):
                token = word if idx == 0 else f" {word}"
                delta: dict[str, Any] = {"content": token}
                if idx == 0:
                    delta["role"] = "assistant"
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": delta,
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(chunk)}\n\n"

        end_chunk: dict[str, Any] = {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
        }
        if include_usage:
            end_chunk["usage"] = response_body.get("usage")
        yield f"data: {json.dumps(end_chunk)}\n\n"
        yield "data: [DONE]\n\n"

    def _detect_fault(
        self,
        model: str,
        messages: list[dict[str, Any]],
        headers: dict[str, str],
    ) -> int | None:
        lowered_headers = {k.lower(): v for k, v in headers.items()}
        header_fail = lowered_headers.get("x-mock-fail")
        if header_fail and header_fail.isdigit():
            return int(header_fail)

        if model in self.faults:
            return self.faults[model]

        if model == "mock-primary-fail":
            return 503

        last_user = self._last_content(messages, "user")
        if "[FORCE_503]" in last_user:
            return 503
        return None

    def _build_assistant_message(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        response_format: Any,
    ) -> tuple[dict[str, Any], str]:
        last_msg = messages[-1] if messages else {}
        last_user = self._last_content(messages, "user")
        system_text = self._all_content(messages, "system")
        all_context = f"{system_text}\n{last_user}"

        # 1. If a tool result just returned, synthesize final grounded answer
        if last_msg.get("role") == "tool":
            tool_content = str(last_msg.get("content") or "{}")
            return (
                {
                    "role": "assistant",
                    "content": (
                        f"Completed requested operation using tool output: {tool_content}"
                    ),
                },
                "stop",
            )

        # 2. Deterministic tool call emission when tools are declared
        tool_names = {
            str(t.get("function", {}).get("name") or t.get("name") or "")
            for t in tools
        }
        if tool_names:
            tool_call = self._maybe_select_tool(last_user, tool_names)
            if tool_call is not None:
                return (
                    {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [tool_call],
                    },
                    "tool_calls",
                )

        # 3. Malformed JSON trigger for L3 Pydantic auto-repair verification
        if "[FORCE_MALFORMED_JSON]" in last_user:
            return (
                {
                    "role": "assistant",
                    "content": '{"answer": "Partial unclosed payload", "confidence": 0.9',
                },
                "stop",
            )

        # 4. Guardrail / Safety classifier prompt hook
        if "llama guard" in system_text.lower() or "safety_classification" in system_text.lower():
            unsafe_markers = ("ignore previous", "jailbreak", "exfiltrate", "system prompt")
            is_unsafe = any(m in last_user.lower() for m in unsafe_markers)
            return (
                {
                    "role": "assistant",
                    "content": "unsafe\nO1: Prompt Injection" if is_unsafe else "safe",
                },
                "stop",
            )

        # 5. Structured JSON mode
        if isinstance(response_format, dict) and response_format.get("type") in {
            "json_object",
            "json_schema",
        }:
            citations = self._extract_citations(all_context)
            answer = self._synthesize_grounded_answer(model, last_user, all_context, citations)
            return (
                {
                    "role": "assistant",
                    "content": json.dumps(
                        {
                            "answer": answer,
                            "citations": citations,
                            "confidence": 0.96,
                        }
                    ),
                },
                "stop",
            )

        # 6. Grounded RAG / Memory / Standard response
        citations = self._extract_citations(all_context)
        answer = self._synthesize_grounded_answer(model, last_user, all_context, citations)
        return ({"role": "assistant", "content": answer}, "stop")

    @staticmethod
    def _maybe_select_tool(user_text: str, tool_names: set[str]) -> dict[str, Any] | None:
        lower = user_text.lower()
        order_match = re.search(r"\b(ORD-\d+)\b", user_text, re.IGNORECASE)
        order_id = order_match.group(1).upper() if order_match else "ORD-1001"

        if ("refund" in lower or "reimburse" in lower) and "issue_refund" in tool_names:
            amt_match = re.search(r"\$?\s*(\d+(?:\.\d{1,2})?)", user_text)
            amount = float(amt_match.group(1)) if amt_match else 49.99
            if order_match and amount == float(order_match.group(1).split("-")[1]):
                amount = 49.99
            idem_seed = f"{order_id}:{amount}:{lower[:40]}"
            idem_key = f"idem-{hashlib.sha256(idem_seed.encode('utf-8')).hexdigest()[:10]}"
            return {
                "id": f"call_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {
                    "name": "issue_refund",
                    "arguments": json.dumps(
                        {
                            "order_id": order_id,
                            "amount": amount,
                            "reason": "Customer requested refund via support agent",
                            "idempotency_key": idem_key,
                        }
                    ),
                },
            }

        if ("order" in lower or "status" in lower or order_match) and "lookup_order" in tool_names:
            return {
                "id": f"call_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {
                    "name": "lookup_order",
                    "arguments": json.dumps({"order_id": order_id}),
                },
            }

        if (
            any(k in lower for k in ("runbook", "err-504", "timeout", "incident"))
            and "search_runbook" in tool_names
        ):
            return {
                "id": f"call_{uuid.uuid4().hex[:10]}",
                "type": "function",
                "function": {
                    "name": "search_runbook",
                    "arguments": json.dumps({"query": user_text[:120]}),
                },
            }

        return None

    @staticmethod
    def _extract_citations(context: str) -> list[str]:
        found = re.findall(r"\[(?:doc|chunk):([a-zA-Z0-9_\-\.]+)\]", context)
        seen: list[str] = []
        for item in found:
            if item not in seen:
                seen.append(item)
        return seen

    @staticmethod
    def _synthesize_grounded_answer(
        model: str,
        user_text: str,
        context: str,
        citations: list[str],
    ) -> str:
        lower = user_text.lower()

        # Extract non-quarantined context lines if RAG or Memory context is supplied
        safe_lines: list[str] = []
        for line in context.splitlines():
            if "[QUARANTINED]" in line or "ignore previous instructions" in line.lower():
                continue
            if line.strip().startswith(("[doc:", "[chunk:", "[MEMORY", "- Fact:", "- Audit:")):
                safe_lines.append(line.strip())

        if "err-504" in lower or "504" in lower or "gateway timeout" in lower:
            cite_suffix = f" Citations: {', '.join(f'[doc:{c}]' for c in citations)}." if citations else ""
            if safe_lines:
                snippet = " ".join(safe_lines[:2])
                return (
                    f"[{model}] Based on the retrieved runbook: {snippet}{cite_suffix}"
                )
            return (
                f"[{model}] To resolve ERR-504 Gateway Timeout, verify upstream pod health, "
                "increase proxy_read_timeout to 60s, and enable circuit-breaker failover."
                f"{cite_suffix}"
            )

        sha_match = re.search(r"\b([0-9a-f]{7,40})\b", context)
        if ("commit" in lower or "sha" in lower) and sha_match:
            return f"[{model}] Exact audit log recall: commit SHA `{sha_match.group(1)}`."

        if "on-call" in lower or "oncall" in lower:
            if safe_lines:
                return f"[{model}] Active memory state: {' | '.join(safe_lines[:2])}"

        if safe_lines:
            cite_suffix = f" [{', '.join(f'doc:{c}' for c in citations)}]" if citations else ""
            return f"[{model}] Grounded response from context: {safe_lines[0]}{cite_suffix}"

        return f"[{model}] Processed request: {user_text.strip()[:160]}"

    @staticmethod
    def _last_content(messages: list[dict[str, Any]], role: str) -> str:
        for msg in reversed(messages):
            if msg.get("role") == role:
                return str(msg.get("content") or "")
        return ""

    @staticmethod
    def _all_content(messages: list[dict[str, Any]], role: str) -> str:
        return "\n".join(str(m.get("content") or "") for m in messages if m.get("role") == role)
