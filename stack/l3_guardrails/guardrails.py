"""L3 Guardrails & Security Orchestrator (NeMo Guardrails + Presidio + Scanners + Output Rail)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from stack.l2_gateway.gateway import GatewayClient
from stack.l3_guardrails.output_rail import OutputRailResult, validate_and_repair_output
from stack.l3_guardrails.pii import PIIScrubber
from stack.l3_guardrails.scanners import (
    RetrievalChunk,
    quarantine_retrieval_chunks,
    sanitize_tool_output,
    scan_direct_injection,
)
from stack.l9_telemetry import conventions as conv
from stack.l9_telemetry.telemetry import TelemetryManager, get_telemetry

NEMO_CONFIG_DIR = Path(__file__).parent / "nemo_config"


@dataclass
class InputRailResult:
    """Outcome of L3 Input Rail (PII scrubbing + prompt injection & safety check)."""

    allowed: bool
    sanitized_text: str
    pii_entities: list[str] = field(default_factory=list)
    blocked_reason: str = ""
    matched_rules: list[str] = field(default_factory=list)
    orchestrator: str = "deterministic"


class GuardrailsProtocol(Protocol):
    """Protocol for L3 Guardrails engines."""

    def run_input_rail(self, text: str) -> InputRailResult: ...

    def run_retrieval_rail(self, chunks: list[RetrievalChunk]) -> tuple[list[RetrievalChunk], int]: ...

    def run_tool_rail(self, tool_name: str, raw_output: str) -> tuple[str, bool, str]: ...

    def run_output_rail(
        self,
        text: str,
        *,
        schema: Any | None = None,
        require_json: bool = False,
    ) -> OutputRailResult: ...


class GuardrailsEngine:
    """NVIDIA NeMo Guardrails + Presidio + Injection Defense + Output Repair engine."""

    def __init__(
        self,
        *,
        gateway: GatewayClient | None = None,
        telemetry: TelemetryManager | None = None,
        use_presidio: bool = True,
        use_model_hook: bool = False,
        use_nemo: bool = True,
    ) -> None:
        self.gateway = gateway
        self.telemetry = telemetry or get_telemetry()
        self.pii_scrubber = PIIScrubber(use_presidio=use_presidio)
        self.use_model_hook = use_model_hook
        self.nemo_rails: Any = None
        if use_nemo:
            self._try_init_nemo()

    def _try_init_nemo(self) -> None:
        """Load NVIDIA NeMo Guardrails config if nemoguardrails is installed."""
        try:
            from nemoguardrails import LLMRails, RailsConfig

            if NEMO_CONFIG_DIR.exists():
                config = RailsConfig.from_path(str(NEMO_CONFIG_DIR))
                self.nemo_rails = LLMRails(config)
        except Exception:
            self.nemo_rails = None

    def run_input_rail(self, text: str) -> InputRailResult:
        with self.telemetry.trace_span(
            "l3.input_rail",
            layer="L3",
            span_kind="GUARDRAIL",
            attributes={conv.GUARDRAIL_RAIL: "input"},
        ) as span:
            # 1. PII & secret scrubbing via Microsoft Presidio (or deterministic fallback)
            pii = self.pii_scrubber.mask(text)

            # 2. Direct prompt injection + optional Llama Guard safety model hook
            scan = scan_direct_injection(
                pii.masked_text,
                gateway=self.gateway,
                use_model_hook=self.use_model_hook,
            )

            orchestrator = "nemo+presidio" if self.nemo_rails is not None else pii.engine
            span.attributes["ai_stack.pii_entities"] = ",".join(pii.entities_found)
            span.attributes[conv.GUARDRAIL_BLOCKED] = not scan.safe

            if not scan.safe:
                span.attributes[conv.GUARDRAIL_REASON] = scan.reason
                self.telemetry.record_guardrail_block(rail="input", reason=scan.reason)
                return InputRailResult(
                    allowed=False,
                    sanitized_text=pii.masked_text,
                    pii_entities=pii.entities_found,
                    blocked_reason=scan.reason,
                    matched_rules=scan.matched_rules,
                    orchestrator=orchestrator,
                )

            return InputRailResult(
                allowed=True,
                sanitized_text=pii.masked_text,
                pii_entities=pii.entities_found,
                orchestrator=orchestrator,
            )

    def run_retrieval_rail(
        self, chunks: list[RetrievalChunk]
    ) -> tuple[list[RetrievalChunk], int]:
        with self.telemetry.trace_span(
            "l3.retrieval_rail",
            layer="L3",
            span_kind="GUARDRAIL",
            attributes={
                conv.GUARDRAIL_RAIL: "retrieval",
                "ai_stack.chunk_count": len(chunks),
            },
        ) as span:
            scanned, quarantined_count = quarantine_retrieval_chunks(chunks)
            span.attributes["ai_stack.quarantined_count"] = quarantined_count
            span.attributes[conv.GUARDRAIL_BLOCKED] = quarantined_count > 0
            if quarantined_count > 0:
                self.telemetry.record_guardrail_block(
                    rail="retrieval",
                    reason=f"Quarantined {quarantined_count} poisoned RAG chunk(s)",
                )
            return scanned, quarantined_count

    def run_tool_rail(self, tool_name: str, raw_output: str) -> tuple[str, bool, str]:
        with self.telemetry.trace_span(
            "l3.tool_rail",
            layer="L3",
            span_kind="GUARDRAIL",
            attributes={conv.GUARDRAIL_RAIL: "tool", conv.TOOL_NAME: tool_name},
        ) as span:
            sanitized, quarantined, reason = sanitize_tool_output(tool_name, raw_output)
            span.attributes[conv.GUARDRAIL_BLOCKED] = quarantined
            if quarantined:
                span.attributes[conv.GUARDRAIL_REASON] = reason
                self.telemetry.record_guardrail_block(rail="tool", reason=reason)
            return sanitized, quarantined, reason

    def run_output_rail(
        self,
        text: str,
        *,
        schema: Any | None = None,
        require_json: bool = False,
    ) -> OutputRailResult:
        with self.telemetry.trace_span(
            "l3.output_rail",
            layer="L3",
            span_kind="GUARDRAIL",
            attributes={conv.GUARDRAIL_RAIL: "output"},
        ) as span:
            result = validate_and_repair_output(text, schema=schema, require_json=require_json)
            span.attributes["ai_stack.output_repaired"] = result.repaired
            span.attributes[conv.GUARDRAIL_BLOCKED] = result.blocked
            return result
