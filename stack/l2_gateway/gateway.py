"""L2 AI Gateway & FinOps: Pure-HTTP gateway client, tier routing, semantic cache, and budgets."""

from __future__ import annotations

import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Protocol

from stack.l1_inference.client import (
    ChatResult,
    InferenceConfig,
    InferenceHTTPError,
    InferenceProvider,
    OpenAICompatibleClient,
)
from stack.l9_telemetry import conventions as conv
from stack.l9_telemetry.telemetry import TelemetryManager, get_telemetry


class BudgetExceededError(InferenceHTTPError):
    """Raised when a tenant virtual key exceeds its USD budget cap (HTTP 429)."""

    def __init__(self, key: str, spent_usd: float, limit_usd: float) -> None:
        super().__init__(
            status_code=429,
            message=f"Budget Exceeded for virtual key '{key[:12]}...': ${spent_usd:.6f} >= ${limit_usd:.6f}",
            body={"error": {"code": "budget_exceeded", "spent_usd": spent_usd, "limit_usd": limit_usd}},
        )
        self.spent_usd = spent_usd
        self.limit_usd = limit_usd


@dataclass(frozen=True)
class GatewayConfig:
    """Configuration strictly enforcing the OpenAI-compatible HTTP gateway boundary."""

    gateway_url: str = "http://localhost:4000/v1"
    master_key: str = "sk-master-local-dev"
    virtual_key: str = "sk-tenant-default-dev"
    fast_model: str = "fast-tier"
    reasoning_model: str = "reasoning-tier"
    fallback_model: str = "fallback-tier"
    embedding_model: str = "embed-tier"
    semantic_cache_threshold: float = 0.78
    enable_semantic_cache: bool = True

    @classmethod
    def from_env(cls) -> GatewayConfig:
        return cls(
            gateway_url=os.getenv("GATEWAY_URL", "http://localhost:4000/v1").rstrip("/"),
            master_key=os.getenv("GATEWAY_MASTER_KEY", "sk-master-local-dev"),
            virtual_key=os.getenv("GATEWAY_VIRTUAL_KEY", "sk-tenant-default-dev"),
            fast_model=os.getenv("MODEL_FAST", "fast-tier"),
            reasoning_model=os.getenv("MODEL_REASONING", "reasoning-tier"),
            fallback_model=os.getenv("MODEL_FALLBACK", "fallback-tier"),
            embedding_model=os.getenv("MODEL_EMBEDDING", "embed-tier"),
        )


def select_tier(messages: list[dict[str, Any]], *, has_tools: bool = False) -> str:
    """Deterministic tier router: fast-tier for simple queries, reasoning-tier for complex ones."""
    if has_tools:
        return "reasoning"
    last_user = ""
    for msg in reversed(messages):
        if msg.get("role") == "user":
            last_user = str(msg.get("content") or "")
            break
    lower = last_user.lower()
    complex_markers = (
        "analyze",
        "architecture",
        "compare",
        "debug",
        "explain why",
        "multi-step",
        "plan",
        "reason",
        "execute",
        "mutate",
        "root cause",
        "troubleshoot",
    )
    if len(last_user) > 180 or any(m in lower for m in complex_markers):
        return "reasoning"
    return "fast"


def _cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


@dataclass
class _CacheEntry:
    tenant_id: str
    embedding: list[float]
    tier: str
    content: str
    model: str
    created_at: float


class SemanticCache:
    """Tenant-isolated, TTL-bounded semantic cosine-similarity cache."""

    def __init__(
        self,
        threshold: float = 0.85,
        max_entries: int = 256,
        ttl_s: float = 3600.0,
    ) -> None:
        self.threshold = threshold
        self.max_entries = max_entries
        self.ttl_s = ttl_s
        self._entries: list[_CacheEntry] = []
        self._lock = threading.RLock()

    def _evict_expired(self, now: float) -> None:
        if self.ttl_s <= 0:
            self._entries.clear()
            return
        self._entries = [e for e in self._entries if (now - e.created_at) <= self.ttl_s]

    def lookup(
        self,
        embedding: list[float],
        tier: str,
        *,
        tenant_id: str = "default",
    ) -> _CacheEntry | None:
        with self._lock:
            now = time.time()
            self._evict_expired(now)
            best: _CacheEntry | None = None
            best_sim = -1.0
            for entry in self._entries:
                if entry.tenant_id != tenant_id or entry.tier != tier:
                    continue
                sim = _cosine_similarity(embedding, entry.embedding)
                if sim >= self.threshold and sim > best_sim:
                    best_sim = sim
                    best = entry
            return best

    def store(
        self,
        embedding: list[float],
        tier: str,
        content: str,
        model: str,
        *,
        tenant_id: str = "default",
    ) -> None:
        with self._lock:
            now = time.time()
            self._evict_expired(now)
            if len(self._entries) >= self.max_entries:
                self._entries.pop(0)
            self._entries.append(
                _CacheEntry(
                    tenant_id=tenant_id,
                    embedding=embedding,
                    tier=tier,
                    content=content,
                    model=model,
                    created_at=now,
                )
            )

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


@dataclass
class BudgetLedger:
    """Thread-safe virtual-key USD budget ledger enforcing hard 429 caps."""

    limits_usd: dict[str, float] = field(default_factory=dict)
    spend_usd: dict[str, float] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def set_limit(self, virtual_key: str, max_budget_usd: float) -> None:
        if max_budget_usd < 0.0:
            raise ValueError("max_budget_usd must be non-negative")
        with self._lock:
            self.limits_usd[virtual_key] = max_budget_usd
            self.spend_usd.setdefault(virtual_key, 0.0)

    def check(self, virtual_key: str) -> None:
        with self._lock:
            if virtual_key not in self.limits_usd:
                return
            limit = self.limits_usd[virtual_key]
            spent = self.spend_usd.get(virtual_key, 0.0)
            if spent >= limit:
                raise BudgetExceededError(virtual_key, spent, limit)

    def record_spend(self, virtual_key: str, cost_usd: float) -> float:
        with self._lock:
            new_total = round(self.spend_usd.get(virtual_key, 0.0) + max(0.0, cost_usd), 8)
            self.spend_usd[virtual_key] = new_total
            return new_total


@dataclass
class CircuitBreaker:
    """Thread-safe per-model circuit breaker with automatic fallback routing on 503 outages."""

    cooldown_s: float = 15.0
    opened_until: dict[str, float] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)

    def is_open(self, model: str) -> bool:
        with self._lock:
            deadline = self.opened_until.get(model)
            if deadline is None:
                return False
            if time.time() >= deadline:
                self.opened_until.pop(model, None)
                return False
            return True

    def trip(self, model: str) -> None:
        with self._lock:
            self.opened_until[model] = time.time() + self.cooldown_s

    def reset(self) -> None:
        with self._lock:
            self.opened_until.clear()


class GatewayProtocol(Protocol):
    """Protocol for L2 Gateway clients (zero SDK coupling)."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: str | None = None,
        virtual_key: str | None = None,
        tenant_id: str = "default",
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        bypass_cache: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> ChatResult: ...

    def embed(self, texts: str | list[str]) -> list[list[float]]: ...


class GatewayClient:
    """HTTP-only AI Gateway client enforcing budgets, caching, tier routing, and failover."""

    def __init__(
        self,
        config: GatewayConfig | None = None,
        telemetry: TelemetryManager | None = None,
        cache: SemanticCache | None = None,
        ledger: BudgetLedger | None = None,
        circuit_breaker: CircuitBreaker | None = None,
    ) -> None:
        self.config = config or GatewayConfig.from_env()
        self.telemetry = telemetry or get_telemetry()
        self.cache = cache or SemanticCache(threshold=self.config.semantic_cache_threshold)
        self.ledger = ledger or BudgetLedger()
        self.circuit_breaker = circuit_breaker or CircuitBreaker()

        self._l1 = OpenAICompatibleClient(
            config=InferenceConfig(
                provider=InferenceProvider.GATEWAY,
                base_url=self.config.gateway_url,
                api_key=self.config.virtual_key,
                default_model=self.config.fast_model,
                embedding_model=self.config.embedding_model,
            ),
            telemetry=self.telemetry,
        )

    def _resolve_model(self, tier: str) -> str:
        if tier == "reasoning":
            return self.config.reasoning_model
        if tier == "fallback":
            return self.config.fallback_model
        return self.config.fast_model

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tier: str | None = None,
        virtual_key: str | None = None,
        tenant_id: str = "default",
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
        bypass_cache: bool = False,
        extra_headers: dict[str, str] | None = None,
    ) -> ChatResult:
        active_key = virtual_key or self.config.virtual_key
        chosen_tier = tier or select_tier(messages, has_tools=bool(tools))
        target_model = self._resolve_model(chosen_tier)

        with self.telemetry.trace_span(
            "l2.gateway_request",
            layer="L2",
            span_kind="CHAIN",
            attributes={
                conv.GEN_AI_REQUEST_MODEL: target_model,
                conv.FINOPS_TENANT_ID: tenant_id,
                "ai_stack.tier": chosen_tier,
            },
        ) as span:
            # 1. Enforce FinOps virtual-key USD cap (429 Budget Exceeded)
            self.ledger.check(active_key)

            # 2. Semantic cache lookup (skip when tools or explicit bypass are active)
            query_embedding: list[float] | None = None
            last_user = next(
                (str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"),
                "",
            )
            can_cache = (
                self.config.enable_semantic_cache
                and not bypass_cache
                and not tools
                and bool(last_user)
                and "[FORCE_503]" not in last_user
                and (extra_headers or {}).get("x-mock-fail") is None
            )
            if can_cache:
                t_cache = time.perf_counter()
                try:
                    query_embedding = self.embed(last_user)[0]
                    hit = self.cache.lookup(query_embedding, chosen_tier, tenant_id=tenant_id)
                except InferenceHTTPError:
                    hit = None
                if hit is not None:
                    cache_ms = round((time.perf_counter() - t_cache) * 1000.0, 3)
                    span.attributes[conv.GATEWAY_CACHE_HIT] = True
                    span.attributes[conv.FINOPS_COST_USD] = 0.0
                    self.telemetry.record_cache_hit(model=hit.model, tenant_id=tenant_id)
                    self.telemetry.record_llm_usage(
                        model=hit.model,
                        input_tokens=0,
                        output_tokens=0,
                        ttft_ms=cache_ms,
                        tpot_ms=0.0,
                        duration_ms=cache_ms,
                        cost_usd=0.0,
                        cache_hit=True,
                        tenant_id=tenant_id,
                    )
                    return ChatResult(
                        model=hit.model,
                        content=hit.content,
                        finish_reason="stop",
                        input_tokens=0,
                        output_tokens=0,
                        total_tokens=0,
                        ttft_ms=cache_ms,
                        tpot_ms=0.0,
                        duration_ms=cache_ms,
                        cost_usd=0.0,
                        cache_hit=True,
                    )

            # 3. Circuit-breaker routing + failover
            headers = {"Authorization": f"Bearer {active_key}", **(extra_headers or {})}
            if self.circuit_breaker.is_open(target_model):
                target_model = self.config.fallback_model

            try:
                result = self._l1.chat(
                    messages,
                    model=target_model,
                    tools=tools,
                    response_format=response_format,
                    extra_headers=headers,
                )
            except InferenceHTTPError as exc:
                if exc.status_code == 429:
                    raise
                if exc.status_code >= 500 and target_model != self.config.fallback_model:
                    self.circuit_breaker.trip(target_model)
                    fallback_headers = {k: v for k, v in headers.items() if k.lower() != "x-mock-fail"}
                    clean_messages = [
                        {**m, "content": str(m.get("content") or "").replace("[FORCE_503]", "").strip()}
                        for m in messages
                    ]
                    result = self._l1.chat(
                        clean_messages,
                        model=self.config.fallback_model,
                        tools=tools,
                        response_format=response_format,
                        extra_headers=fallback_headers,
                    )
                    span.attributes["ai_stack.failover_triggered"] = True
                else:
                    raise

            # 4. Record spend and populate semantic cache
            self.ledger.record_spend(active_key, result.cost_usd)
            if can_cache and query_embedding is not None and not result.cache_hit and result.content:
                self.cache.store(
                    query_embedding,
                    chosen_tier,
                    result.content,
                    result.model,
                    tenant_id=tenant_id,
                )

            span.attributes[conv.GEN_AI_RESPONSE_MODEL] = result.model
            span.attributes[conv.FINOPS_COST_USD] = result.cost_usd
            span.attributes[conv.GATEWAY_CACHE_HIT] = result.cache_hit
            return result

    def embed(self, texts: str | list[str]) -> list[list[float]]:
        return self._l1.embeddings(
            texts,
            model=self.config.embedding_model,
            extra_headers={"Authorization": f"Bearer {self.config.virtual_key}"},
        )

    def provision_virtual_key(
        self,
        *,
        key_alias: str,
        max_budget_usd: float,
        user_id: str = "default",
    ) -> dict[str, Any]:
        """Provision a budget-capped virtual key on LiteLLM Proxy via HTTP (with local ledger sync)."""
        base_root = self.config.gateway_url.removesuffix("/v1")
        url = f"{base_root}/key/generate"
        payload = {
            "key_alias": key_alias,
            "max_budget": max_budget_usd,
            "user_id": user_id,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self.config.master_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                key = str(data.get("key") or key_alias)
                self.ledger.set_limit(key, max_budget_usd)
                return dict(data)
        except (urllib.error.URLError, urllib.error.HTTPError):
            # Local standalone fallback when LiteLLM container isn't booted
            local_key = f"sk-local-{key_alias}"
            self.ledger.set_limit(local_key, max_budget_usd)
            return {"key": local_key, "key_alias": key_alias, "max_budget": max_budget_usd}
