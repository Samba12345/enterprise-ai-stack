"""L1 Model Serving: Unified OpenAI-compatible HTTP inference client with TTFT & TPOT tracking."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol

from stack.l9_telemetry import conventions as conv
from stack.l9_telemetry.telemetry import (
    TelemetryManager,
    estimate_cost_usd,
    get_telemetry,
    safe_telemetry_preview,
)


class InferenceProvider(str, Enum):
    """Supported OpenAI-compatible L1 inference backends."""

    MOCK = "mock"
    VLLM = "vllm"
    SGLANG = "sglang"
    OLLAMA = "ollama"
    OPENAI = "openai"
    GATEWAY = "gateway"


DEFAULT_BASE_URLS: dict[InferenceProvider, str] = {
    InferenceProvider.MOCK: "http://localhost:8001/v1",
    InferenceProvider.VLLM: "http://localhost:8002/v1",
    InferenceProvider.SGLANG: "http://localhost:8002/v1",
    InferenceProvider.OLLAMA: "http://localhost:11434/v1",
    InferenceProvider.OPENAI: "https://api.openai.com/v1",
    InferenceProvider.GATEWAY: "http://localhost:4000/v1",
}


@dataclass(frozen=True)
class InferenceConfig:
    """Configuration for OpenAI-compatible L1 HTTP inference."""

    provider: InferenceProvider = InferenceProvider.MOCK
    base_url: str = "http://localhost:8001/v1"
    api_key: str = "sk-mock-local-dev"
    default_model: str = "mock-fast"
    embedding_model: str = "mock-embed"
    timeout_s: float = 30.0

    @classmethod
    def from_env(cls, *, prefer_gateway: bool = False) -> InferenceConfig:
        if prefer_gateway:
            return cls(
                provider=InferenceProvider.GATEWAY,
                base_url=os.getenv("GATEWAY_URL", "http://localhost:4000/v1").rstrip("/"),
                api_key=os.getenv("GATEWAY_VIRTUAL_KEY", os.getenv("OPENAI_API_KEY", "sk-mock-local-dev")),
                default_model=os.getenv("MODEL_FAST", "fast-tier"),
                embedding_model=os.getenv("MODEL_EMBEDDING", "embed-tier"),
            )

        raw_provider = os.getenv("LLM_PROVIDER", "mock").lower()
        provider = (
            InferenceProvider(raw_provider)
            if raw_provider in {p.value for p in InferenceProvider}
            else InferenceProvider.MOCK
        )
        default_url = DEFAULT_BASE_URLS[provider]
        base_url = os.getenv("L1_BASE_URL") or (
            os.getenv("MOCK_LLM_LOCAL_URL", default_url)
            if provider == InferenceProvider.MOCK
            else default_url
        )
        default_model = "mock-fast" if provider == InferenceProvider.MOCK else os.getenv(
            "MODEL_FAST", "Qwen/Qwen2.5-7B-Instruct"
        )
        return cls(
            provider=provider,
            base_url=base_url.rstrip("/"),
            api_key=os.getenv("OPENAI_API_KEY", "sk-mock-local-dev"),
            default_model=default_model,
            embedding_model="mock-embed" if provider == InferenceProvider.MOCK else "embed-tier",
        )


@dataclass
class ChatResult:
    """Normalized chat completion result with TTFT/TPOT latency metrics."""

    model: str
    content: str
    finish_reason: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    ttft_ms: float
    tpot_ms: float
    duration_ms: float
    cost_usd: float
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    cache_hit: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class StreamDelta:
    """Single streaming token delta emitted by stream_chat()."""

    content: str = ""
    finish_reason: str | None = None
    ttft_ms: float | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class InferenceClient(Protocol):
    """Protocol for L1 OpenAI-compatible inference clients."""

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.0,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResult: ...

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        extra_headers: dict[str, str] | None = None,
    ) -> Iterator[StreamDelta]: ...

    def embeddings(
        self,
        texts: str | list[str],
        *,
        model: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> list[list[float]]: ...


class InferenceHTTPError(RuntimeError):
    """Raised when an OpenAI-compatible endpoint returns a non-2xx HTTP status."""

    def __init__(self, status_code: int, message: str, body: dict[str, Any] | None = None) -> None:
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code
        self.message = message
        self.body = body or {}


class OpenAICompatibleClient:
    """Zero-SDK-coupling OpenAI-compatible HTTP client tracking TTFT, TPOT, and OTel spans."""

    def __init__(
        self,
        config: InferenceConfig | None = None,
        telemetry: TelemetryManager | None = None,
    ) -> None:
        self.config = config or InferenceConfig.from_env()
        self.telemetry = telemetry or get_telemetry()

    def _headers(self, extra_headers: dict[str, str] | None = None) -> dict[str, str]:
        headers = {
            "Authorization": f"Bearer {self.config.api_key}",
            "Content-Type": "application/json",
        }
        if extra_headers:
            headers.update(extra_headers)
        return headers

    def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[dict[str, Any], dict[str, str]]:
        url = f"{self.config.base_url}{path}"
        headers = self._headers(extra_headers)
        raw_data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=raw_data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                resp_headers = {k.lower(): v for k, v in resp.headers.items()}
                body = json.loads(resp.read().decode("utf-8"))
                return body, resp_headers
        except urllib.error.HTTPError as exc:
            raw_err = exc.read().decode("utf-8", errors="replace")
            try:
                err_body = json.loads(raw_err)
                msg = str(err_body.get("error", {}).get("message") or raw_err)
            except json.JSONDecodeError:
                err_body = {"raw": raw_err}
                msg = raw_err
            raise InferenceHTTPError(exc.code, msg, err_body) from exc

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        temperature: float = 0.0,
        extra_headers: dict[str, str] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> ChatResult:
        target_model = model or self.config.default_model
        payload: dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if response_format:
            payload["response_format"] = response_format
        if extra_body:
            payload.update(extra_body)

        with self.telemetry.trace_span(
            "l1.chat_completion",
            layer="L1",
            span_kind="LLM",
            attributes={
                conv.GEN_AI_SYSTEM: self.config.provider.value,
                conv.GEN_AI_REQUEST_MODEL: target_model,
                conv.GEN_AI_REQUEST_TEMPERATURE: temperature,
                conv.INPUT_VALUE: safe_telemetry_preview(str(messages[-1].get("content", ""))) if messages else "",
            },
        ) as span:
            t0 = time.perf_counter()
            data, resp_headers = self._post_json("/chat/completions", payload, extra_headers)
            duration_ms = round((time.perf_counter() - t0) * 1000.0, 3)

            choice = (data.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "")
            tool_calls = list(msg.get("tool_calls") or [])
            finish_reason = str(choice.get("finish_reason") or "stop")
            usage = data.get("usage") or {}
            in_tok = int(usage.get("prompt_tokens") or 0)
            out_tok = int(usage.get("completion_tokens") or 0)
            tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
            resp_model = str(data.get("model") or target_model)
            cache_hit = resp_headers.get("x-litellm-cache-hit", "").lower() == "true" or (
                resp_headers.get("x-cache-status", "").lower() == "hit"
            )

            # For non-streaming responses, TTFT equals duration; TPOT is spread across output tokens
            ttft_ms = duration_ms
            tpot_ms = round(duration_ms / max(1, out_tok), 3) if not cache_hit else 0.0
            cost_usd = 0.0 if cache_hit else estimate_cost_usd(resp_model, in_tok, out_tok)

            span.attributes[conv.GEN_AI_RESPONSE_MODEL] = resp_model
            span.attributes[conv.GEN_AI_USAGE_INPUT_TOKENS] = in_tok
            span.attributes[conv.GEN_AI_USAGE_OUTPUT_TOKENS] = out_tok
            span.attributes[conv.LLM_TOKEN_COUNT_PROMPT] = in_tok
            span.attributes[conv.LLM_TOKEN_COUNT_COMPLETION] = out_tok
            span.attributes[conv.LLM_TOKEN_COUNT_TOTAL] = tot_tok
            span.attributes[conv.INFERENCE_TTFT_MS] = ttft_ms
            span.attributes[conv.INFERENCE_TPOT_MS] = tpot_ms
            span.attributes[conv.FINOPS_COST_USD] = cost_usd
            span.attributes[conv.GATEWAY_CACHE_HIT] = cache_hit
            span.attributes[conv.OUTPUT_VALUE] = safe_telemetry_preview(content)

            self.telemetry.record_llm_usage(
                model=resp_model,
                input_tokens=in_tok,
                output_tokens=out_tok,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                duration_ms=duration_ms,
                cost_usd=cost_usd,
                cache_hit=cache_hit,
            )

            return ChatResult(
                model=resp_model,
                content=content,
                finish_reason=finish_reason,
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=tot_tok,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                duration_ms=duration_ms,
                cost_usd=cost_usd,
                tool_calls=tool_calls,
                cache_hit=cache_hit,
                raw=data,
            )

    def stream_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.0,
        extra_headers: dict[str, str] | None = None,
    ) -> Iterator[StreamDelta]:
        target_model = model or self.config.default_model
        payload = {
            "model": target_model,
            "messages": messages,
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        url = f"{self.config.base_url}/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(extra_headers),
            method="POST",
        )
        t_start = time.perf_counter()
        first_token_at: float | None = None
        token_chunks = 0
        usage_in = 0
        usage_out = 0

        with self.telemetry.trace_span(
            "l1.stream_chat",
            layer="L1",
            span_kind="LLM",
            attributes={
                conv.GEN_AI_SYSTEM: self.config.provider.value,
                conv.GEN_AI_REQUEST_MODEL: target_model,
            },
        ) as span:
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout_s) as resp:
                    for raw_line in resp:
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line.startswith("data:"):
                            continue
                        data_str = line.removeprefix("data:").strip()
                        if data_str == "[DONE]":
                            break
                        chunk = json.loads(data_str)
                        if chunk.get("usage"):
                            usage_in = int(chunk["usage"].get("prompt_tokens") or 0)
                            usage_out = int(chunk["usage"].get("completion_tokens") or 0)
                        choice = (chunk.get("choices") or [{}])[0]
                        delta = choice.get("delta") or {}
                        text = str(delta.get("content") or "")
                        tc = list(delta.get("tool_calls") or [])
                        finish_reason = choice.get("finish_reason")
                        ttft_ms: float | None = None
                        if (text or tc) and first_token_at is None:
                            first_token_at = time.perf_counter()
                            ttft_ms = round((first_token_at - t_start) * 1000.0, 3)
                        if text:
                            token_chunks += 1
                        yield StreamDelta(
                            content=text,
                            finish_reason=finish_reason,
                            ttft_ms=ttft_ms,
                            tool_calls=tc,
                        )
            except urllib.error.HTTPError as exc:
                raw_err = exc.read().decode("utf-8", errors="replace")
                raise InferenceHTTPError(exc.code, raw_err) from exc

            t_end = time.perf_counter()
            duration_ms = round((t_end - t_start) * 1000.0, 3)
            measured_ttft = (
                round((first_token_at - t_start) * 1000.0, 3)
                if first_token_at is not None
                else duration_ms
            )
            decode_ms = max(0.0, duration_ms - measured_ttft)
            out_count = max(1, usage_out or token_chunks)
            measured_tpot = round(decode_ms / max(1, out_count - 1), 3) if out_count > 1 else 0.0
            cost_usd = estimate_cost_usd(target_model, usage_in, usage_out or token_chunks)

            span.attributes[conv.INFERENCE_TTFT_MS] = measured_ttft
            span.attributes[conv.INFERENCE_TPOT_MS] = measured_tpot
            span.attributes[conv.FINOPS_COST_USD] = cost_usd
            self.telemetry.record_llm_usage(
                model=target_model,
                input_tokens=usage_in,
                output_tokens=usage_out or token_chunks,
                ttft_ms=measured_ttft,
                tpot_ms=measured_tpot,
                duration_ms=duration_ms,
                cost_usd=cost_usd,
            )

    def embeddings(
        self,
        texts: str | list[str],
        *,
        model: str | None = None,
        extra_headers: dict[str, str] | None = None,
    ) -> list[list[float]]:
        target_model = model or self.config.embedding_model
        with self.telemetry.trace_span(
            "l1.embeddings",
            layer="L1",
            span_kind="EMBEDDING",
            attributes={conv.GEN_AI_REQUEST_MODEL: target_model},
        ):
            data, _ = self._post_json(
                "/embeddings",
                {"model": target_model, "input": texts},
                extra_headers=extra_headers,
            )
            items = sorted(data.get("data") or [], key=lambda x: int(x.get("index", 0)))
            return [list(item["embedding"]) for item in items]
