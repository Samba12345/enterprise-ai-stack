"""L9 Observability: OpenTelemetry GenAI spans, metrics, JSON logs, and in-memory trace store."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
import time
import uuid
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from stack.l9_telemetry import conventions as conv

# Approximate mock/dev unit costs per 1M tokens (aligned with infra/litellm/config.yaml)
MODEL_PRICING_USD_PER_1M: dict[str, tuple[float, float]] = {
    "fast-tier": (0.15, 0.60),
    "mock-fast": (0.15, 0.60),
    "reasoning-tier": (2.50, 10.00),
    "mock-reasoning": (2.50, 10.00),
    "fallback-tier": (0.50, 1.50),
    "mock-fallback": (0.50, 1.50),
    "embed-tier": (0.02, 0.0),
    "mock-embed": (0.02, 0.0),
}


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Estimate USD spend from model tier pricing."""
    in_rate, out_rate = MODEL_PRICING_USD_PER_1M.get(model, (0.50, 1.50))
    cost = (input_tokens * in_rate + output_tokens * out_rate) / 1_000_000.0
    return round(cost, 8)


def safe_telemetry_preview(text: str, *, max_len: int = 200) -> str:
    """Redact raw prompt/output payloads from OTel spans unless OTEL_CAPTURE_CONTENT=true."""
    if os.getenv("OTEL_CAPTURE_CONTENT", "false").lower() in {"1", "true", "yes"}:
        return text[:max_len]
    digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]
    return f"[redacted len={len(text)} sha256={digest}]"


@dataclass
class SpanRecord:
    """Serializable trace span stored for local inspection and waterfall UI."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    layer: str
    span_kind: str
    start_time_ns: int
    end_time_ns: int = 0
    duration_ms: float = 0.0
    status: str = "OK"
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class MetricSnapshot:
    """Aggregated in-memory observability counters for quick FinOps & dashboard queries."""

    total_requests: int = 0
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_cost_usd: float = 0.0
    cache_hits: int = 0
    guardrail_blocks: int = 0
    ttft_samples_ms: list[float] = field(default_factory=list)
    tpot_samples_ms: list[float] = field(default_factory=list)


class TelemetrySink(Protocol):
    """Protocol implemented by L9 telemetry backends."""

    def start_trace(self, trace_id: str | None = None) -> str: ...
    def record_span(self, span: SpanRecord) -> None: ...
    def record_llm_usage(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        ttft_ms: float,
        tpot_ms: float,
        duration_ms: float,
        cost_usd: float,
        cache_hit: bool = False,
        tenant_id: str = "default",
    ) -> None: ...
    def record_guardrail_block(self, *, rail: str, reason: str) -> None: ...


class JsonLogFormatter(logging.Formatter):
    """Structured JSON formatter compatible with Loki / OTel log ingestion."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_fields = getattr(record, "structured", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        return json.dumps(payload, default=str)


def get_json_logger(name: str = "enterprise_ai_stack") -> logging.Logger:
    """Return a logger emitting structured JSON lines to stdout."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonLogFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


class TelemetryManager:
    """Unified L9 OpenTelemetry + In-Memory Waterfall + FinOps Metrics manager."""

    def __init__(
        self,
        service_name: str | None = None,
        otlp_endpoint: str | None = None,
        max_spans: int = 500,
    ) -> None:
        self.service_name = service_name or os.getenv("OTEL_SERVICE_NAME", "enterprise-ai-stack")
        self.otlp_endpoint = otlp_endpoint or os.getenv(
            "OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317"
        )
        self._lock = threading.Lock()
        self._spans: deque[SpanRecord] = deque(maxlen=max_spans)
        self._metrics = MetricSnapshot()
        self._local = threading.local()
        self.logger = get_json_logger(self.service_name)
        self._otel_tracer: Any = None
        self._otel_instruments: dict[str, Any] = {}
        self._init_otel()

    def _init_otel(self) -> None:
        """Initialize OpenTelemetry SDK providers if packages are installed."""
        try:
            from opentelemetry import metrics, trace
            from opentelemetry.sdk.metrics import MeterProvider
            from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
            from opentelemetry.sdk.resources import Resource
            from opentelemetry.sdk.trace import TracerProvider
            from opentelemetry.sdk.trace.export import BatchSpanProcessor

            resource = Resource.create({"service.name": self.service_name})
            tracer_provider = TracerProvider(resource=resource)
            meter_provider_kwargs: dict[str, Any] = {"resource": resource}

            if os.getenv("OTEL_SDK_DISABLED", "false").lower() != "true":
                try:
                    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import (
                        OTLPMetricExporter,
                    )
                    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
                        OTLPSpanExporter,
                    )

                    span_exporter = OTLPSpanExporter(endpoint=self.otlp_endpoint, insecure=True)
                    tracer_provider.add_span_processor(BatchSpanProcessor(span_exporter))
                    metric_exporter = OTLPMetricExporter(endpoint=self.otlp_endpoint, insecure=True)
                    meter_provider_kwargs["metric_readers"] = [
                        PeriodicExportingMetricReader(metric_exporter, export_interval_millis=5000)
                    ]
                except Exception:
                    # Offline / test mode without OTLP collector
                    pass

            trace.set_tracer_provider(tracer_provider)
            metrics.set_meter_provider(MeterProvider(**meter_provider_kwargs))
            self._otel_tracer = trace.get_tracer(self.service_name)
            meter = metrics.get_meter(self.service_name)
            self._otel_instruments = {
                "tokens": meter.create_counter(conv.METRIC_TOKEN_USAGE, unit="{token}"),
                "duration": meter.create_histogram(conv.METRIC_OPERATION_DURATION, unit="s"),
                "ttft": meter.create_histogram(conv.METRIC_TTFT, unit="s"),
                "tpot": meter.create_histogram(conv.METRIC_TPOT, unit="s"),
                "cost": meter.create_counter(conv.METRIC_COST_USD, unit="USD"),
                "cache_hits": meter.create_counter(conv.METRIC_CACHE_HITS, unit="1"),
                "guardrail_blocks": meter.create_counter(conv.METRIC_GUARDRAIL_BLOCKS, unit="1"),
            }
        except ImportError:
            self._otel_tracer = None
            self._otel_instruments = {}

    def start_trace(self, trace_id: str | None = None) -> str:
        tid = trace_id or uuid.uuid4().hex
        self._local.trace_id = tid
        self._local.span_stack = []
        return tid

    def current_trace_id(self) -> str:
        tid = getattr(self._local, "trace_id", None)
        if not tid:
            tid = self.start_trace()
        return str(tid)

    @contextmanager
    def trace_span(
        self,
        name: str,
        *,
        layer: str,
        span_kind: str = "CHAIN",
        attributes: dict[str, Any] | None = None,
        trace_id: str | None = None,
    ) -> Iterator[SpanRecord]:
        """Context manager capturing an OTel + OpenInference span in memory and OTLP."""
        tid = trace_id or self.current_trace_id()
        stack: list[str] = getattr(self._local, "span_stack", [])
        parent_id = stack[-1] if stack else None
        span_id = uuid.uuid4().hex[:16]
        attrs = dict(attributes or {})
        attrs[conv.OPENINFERENCE_SPAN_KIND] = span_kind
        attrs["ai_stack.layer"] = layer

        record = SpanRecord(
            trace_id=tid,
            span_id=span_id,
            parent_span_id=parent_id,
            name=name,
            layer=layer,
            span_kind=span_kind,
            start_time_ns=time.time_ns(),
            attributes=attrs,
        )
        stack.append(span_id)
        self._local.span_stack = stack

        otel_cm = (
            self._otel_tracer.start_as_current_span(name)
            if self._otel_tracer is not None
            else None
        )
        otel_span = otel_cm.__enter__() if otel_cm is not None else None
        try:
            yield record
        except Exception as exc:
            record.status = f"ERROR: {exc}"
            if otel_span is not None:
                otel_span.record_exception(exc)
            raise
        finally:
            record.end_time_ns = time.time_ns()
            record.duration_ms = round((record.end_time_ns - record.start_time_ns) / 1_000_000.0, 3)
            if otel_span is not None:
                for k, v in record.attributes.items():
                    if isinstance(v, (str, int, float, bool)):
                        otel_span.set_attribute(k, v)
                otel_cm.__exit__(None, None, None)
            if stack and stack[-1] == span_id:
                stack.pop()
            self.record_span(record)

    def record_span(self, span: SpanRecord) -> None:
        with self._lock:
            self._spans.append(span)

    def record_llm_usage(
        self,
        *,
        model: str,
        input_tokens: int,
        output_tokens: int,
        ttft_ms: float,
        tpot_ms: float,
        duration_ms: float,
        cost_usd: float,
        cache_hit: bool = False,
        tenant_id: str = "default",
    ) -> None:
        with self._lock:
            self._metrics.total_requests += 1
            self._metrics.total_input_tokens += input_tokens
            self._metrics.total_output_tokens += output_tokens
            self._metrics.total_cost_usd = round(self._metrics.total_cost_usd + cost_usd, 8)
            if cache_hit:
                self._metrics.cache_hits += 1
            if ttft_ms > 0:
                self._metrics.ttft_samples_ms.append(ttft_ms)
            if tpot_ms > 0:
                self._metrics.tpot_samples_ms.append(tpot_ms)

        attrs = {
            conv.GEN_AI_SYSTEM: "openai_http",
            conv.GEN_AI_REQUEST_MODEL: model,
            conv.FINOPS_TENANT_ID: tenant_id,
        }
        if self._otel_instruments:
            self._otel_instruments["tokens"].add(
                input_tokens, {**attrs, "gen_ai.token.type": "input"}
            )
            self._otel_instruments["tokens"].add(
                output_tokens, {**attrs, "gen_ai.token.type": "output"}
            )
            self._otel_instruments["duration"].record(duration_ms / 1000.0, attrs)
            if ttft_ms > 0:
                self._otel_instruments["ttft"].record(ttft_ms / 1000.0, attrs)
            if tpot_ms > 0:
                self._otel_instruments["tpot"].record(tpot_ms / 1000.0, attrs)
            if cost_usd > 0:
                self._otel_instruments["cost"].add(cost_usd, attrs)
            if cache_hit:
                self._otel_instruments["cache_hits"].add(1, attrs)

    def record_cache_hit(self, *, model: str, tenant_id: str = "default") -> None:
        with self._lock:
            self._metrics.cache_hits += 1
        if self._otel_instruments:
            self._otel_instruments["cache_hits"].add(
                1, {conv.GEN_AI_REQUEST_MODEL: model, conv.FINOPS_TENANT_ID: tenant_id}
            )

    def record_guardrail_block(self, *, rail: str, reason: str) -> None:
        with self._lock:
            self._metrics.guardrail_blocks += 1
        if self._otel_instruments:
            self._otel_instruments["guardrail_blocks"].add(
                1, {conv.GUARDRAIL_RAIL: rail, conv.GUARDRAIL_REASON: reason[:80]}
            )
        self.logger.warning(
            "Guardrail blocked execution",
            extra={"structured": {"rail": rail, "reason": reason}},
        )

    def get_traces(self, limit: int = 50, trace_id: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._spans)
        if trace_id:
            items = [s for s in items if s.trace_id == trace_id]
        return [s.to_dict() for s in items[-limit:]]

    def get_metrics_summary(self) -> dict[str, Any]:
        with self._lock:
            ttfts = sorted(self._metrics.ttft_samples_ms)
            tpots = sorted(self._metrics.tpot_samples_ms)
            avg_ttft = round(sum(ttfts) / len(ttfts), 2) if ttfts else 0.0
            avg_tpot = round(sum(tpots) / len(tpots), 2) if tpots else 0.0
            return {
                "total_requests": self._metrics.total_requests,
                "total_input_tokens": self._metrics.total_input_tokens,
                "total_output_tokens": self._metrics.total_output_tokens,
                "total_cost_usd": round(self._metrics.total_cost_usd, 6),
                "cache_hits": self._metrics.cache_hits,
                "guardrail_blocks": self._metrics.guardrail_blocks,
                "avg_ttft_ms": avg_ttft,
                "avg_tpot_ms": avg_tpot,
            }

    def clear(self) -> None:
        with self._lock:
            self._spans.clear()
            self._metrics = MetricSnapshot()


_default_telemetry: TelemetryManager | None = None


def get_telemetry() -> TelemetryManager:
    """Return process-wide singleton TelemetryManager."""
    global _default_telemetry
    if _default_telemetry is None:
        _default_telemetry = TelemetryManager()
    return _default_telemetry
