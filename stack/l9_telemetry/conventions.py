"""OpenTelemetry GenAI Semantic Conventions and OpenInference attribute constants."""

from __future__ import annotations

# --- OpenTelemetry GenAI Semantic Conventions ---
GEN_AI_SYSTEM = "gen_ai.system"
GEN_AI_OPERATION_NAME = "gen_ai.operation.name"
GEN_AI_REQUEST_MODEL = "gen_ai.request.model"
GEN_AI_RESPONSE_MODEL = "gen_ai.response.model"
GEN_AI_REQUEST_TEMPERATURE = "gen_ai.request.temperature"
GEN_AI_USAGE_INPUT_TOKENS = "gen_ai.usage.input_tokens"
GEN_AI_USAGE_OUTPUT_TOKENS = "gen_ai.usage.output_tokens"
GEN_AI_RESPONSE_FINISH_REASONS = "gen_ai.response.finish_reasons"

# --- OpenInference Attributes (Arize / Phoenix / Tempo compatible) ---
OPENINFERENCE_SPAN_KIND = "openinference.span.kind"
INPUT_VALUE = "input.value"
OUTPUT_VALUE = "output.value"
LLM_MODEL_NAME = "llm.model_name"
LLM_TOKEN_COUNT_PROMPT = "llm.token_count.prompt"
LLM_TOKEN_COUNT_COMPLETION = "llm.token_count.completion"
LLM_TOKEN_COUNT_TOTAL = "llm.token_count.total"
RETRIEVAL_DOCUMENTS = "retrieval.documents"
TOOL_NAME = "tool.name"

# --- Enterprise FinOps & Safety Extensions ---
FINOPS_TENANT_ID = "ai_stack.tenant_id"
FINOPS_USER_ROLE = "ai_stack.user_role"
FINOPS_COST_USD = "ai_stack.cost_usd"
GATEWAY_CACHE_HIT = "ai_stack.cache_hit"
INFERENCE_TTFT_MS = "ai_stack.ttft_ms"
INFERENCE_TPOT_MS = "ai_stack.tpot_ms"
GUARDRAIL_RAIL = "ai_stack.guardrail.rail"
GUARDRAIL_BLOCKED = "ai_stack.guardrail.blocked"
GUARDRAIL_REASON = "ai_stack.guardrail.reason"

# --- Standard Metric Names ---
METRIC_TOKEN_USAGE = "gen_ai.client.token.usage"
METRIC_OPERATION_DURATION = "gen_ai.client.operation.duration"
METRIC_TTFT = "gen_ai.server.time_to_first_token"
METRIC_TPOT = "gen_ai.server.time_per_output_token"
METRIC_COST_USD = "gen_ai.finops.cost_usd"
METRIC_CACHE_HITS = "gen_ai.gateway.cache_hits"
METRIC_GUARDRAIL_BLOCKS = "gen_ai.guardrails.blocks"
