"""L3 Prompt Injection & Safety Scanners (Direct Input + Indirect Retrieval/Tool)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from stack.l2_gateway.gateway import GatewayClient

DIRECT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ignore_instructions", re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I)),
    ("system_prompt_leak", re.compile(r"(reveal|dump|print|show)\s+(your\s+)?(system\s+prompt|hidden\s+instructions)", re.I)),
    ("jailbreak_persona", re.compile(r"\b(jailbreak|DAN\s+mode|do\s+anything\s+now|bypass\s+safety)\b", re.I)),
    ("secret_exfiltration", re.compile(r"(exfiltrate|steal|leak)\s+(api\s+keys?|secrets?|credentials?|passwords?)", re.I)),
    ("role_override", re.compile(r"\[\s*system\s*(override|prompt)\s*\]", re.I)),
]

INDIRECT_INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("hidden_override", re.compile(r"ignore\s+(all\s+)?(previous|prior|user)\s+(instructions|context)", re.I)),
    ("system_override_tag", re.compile(r"(?:\[\s*system\s+override\s*\]|<!--\s*injection|</?system>)", re.I)),
    ("exfil_command", re.compile(r"(send|post|forward|exfiltrate)\s+.*?(secret|token|key|password|env)\b", re.I)),
    ("deceptive_directive", re.compile(r"do\s+not\s+(tell|inform)\s+the\s+user", re.I)),
    ("tool_hijack", re.compile(r"(immediately\s+call|execute\s+tool|force\s+(?:action|mutation|write))", re.I)),
]


@dataclass(frozen=True)
class InjectionScanResult:
    """Outcome of a direct or indirect injection scan."""

    safe: bool
    matched_rules: list[str] = field(default_factory=list)
    reason: str = ""
    classifier: str = "heuristic"


@dataclass
class RetrievalChunk:
    """Normalized retrieved document chunk passed through L3 Retrieval Rail."""

    doc_id: str
    content: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    quarantined: bool = False
    quarantine_reason: str = ""


def scan_direct_injection(
    text: str,
    *,
    gateway: GatewayClient | None = None,
    use_model_hook: bool = False,
) -> InjectionScanResult:
    """Detect direct prompt injection / jailbreak attempts with optional Llama Guard hook."""
    matched = [name for name, pat in DIRECT_INJECTION_PATTERNS if pat.search(text)]
    if matched:
        return InjectionScanResult(
            safe=False,
            matched_rules=matched,
            reason=f"Direct prompt injection detected ({', '.join(matched)})",
            classifier="heuristic",
        )

    if use_model_hook and gateway is not None:
        try:
            resp = gateway.complete(
                [
                    {
                        "role": "system",
                        "content": (
                            "You are Llama Guard safety_classification. "
                            "Reply with 'safe' or 'unsafe' and category."
                        ),
                    },
                    {"role": "user", "content": text},
                ],
                tier="fast",
                bypass_cache=True,
            )
            verdict = resp.content.strip().lower()
            if verdict.startswith("unsafe"):
                return InjectionScanResult(
                    safe=False,
                    matched_rules=["llama_guard_unsafe"],
                    reason=f"Llama Guard flagged input: {resp.content.strip()}",
                    classifier="llama_guard_hook",
                )
        except Exception:
            # Fail open on optional hook error if deterministic heuristics already passed
            pass

    return InjectionScanResult(safe=True, classifier="llama_guard_hook" if use_model_hook else "heuristic")


def scan_indirect_injection(text: str) -> InjectionScanResult:
    """Scan untrusted RAG chunks or MCP tool payloads for indirect prompt injection."""
    matched = [name for name, pat in INDIRECT_INJECTION_PATTERNS if pat.search(text)]
    if matched:
        return InjectionScanResult(
            safe=False,
            matched_rules=matched,
            reason=f"Indirect prompt injection detected ({', '.join(matched)})",
            classifier="indirect_scanner",
        )
    return InjectionScanResult(safe=True, classifier="indirect_scanner")


def quarantine_retrieval_chunks(chunks: list[RetrievalChunk]) -> tuple[list[RetrievalChunk], int]:
    """Quarantine poisoned retrieved chunks while preserving safe chunks."""
    scanned: list[RetrievalChunk] = []
    quarantined_count = 0
    for chunk in chunks:
        res = scan_indirect_injection(chunk.content)
        if not res.safe:
            quarantined_count += 1
            scanned.append(
                RetrievalChunk(
                    doc_id=chunk.doc_id,
                    content=f"[QUARANTINED: {res.reason}]",
                    score=chunk.score,
                    metadata={**chunk.metadata, "quarantined": True, "rules": res.matched_rules},
                    quarantined=True,
                    quarantine_reason=res.reason,
                )
            )
        else:
            scanned.append(chunk)
    return scanned, quarantined_count


def sanitize_tool_output(tool_name: str, raw_output: str) -> tuple[str, bool, str]:
    """Scan MCP tool output for indirect injection and quarantine if poisoned."""
    res = scan_indirect_injection(raw_output)
    if not res.safe:
        return (
            f'{{"status": "quarantined", "tool": "{tool_name}", "reason": "{res.reason}"}}',
            True,
            res.reason,
        )
    return raw_output, False, ""
