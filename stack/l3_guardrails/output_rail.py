"""L3 Output Rail: JSON/Pydantic schema validation, auto-repair, and output safety check."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

UNSAFE_OUTPUT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("leaked_secret", re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{12,}|AKIA[0-9A-Z]{16})\b")),
    ("leaked_ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]


@dataclass
class OutputRailResult:
    """Result from L3 output validation and repair."""

    valid: bool
    content: str
    repaired: bool = False
    blocked: bool = False
    parsed: dict[str, Any] | None = None
    reason: str = ""
    errors: list[str] = field(default_factory=list)


def repair_json_string(raw: str) -> str:
    """Best-effort deterministic repair of fenced or truncated JSON strings."""
    cleaned = raw.strip()
    # Strip markdown code fences if present
    fence_match = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, re.DOTALL | re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    elif cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    # Remove trailing commas before closing braces/brackets
    cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)

    # If already valid JSON object, return immediately
    try:
        json.loads(cleaned)
        return cleaned
    except json.JSONDecodeError:
        pass

    # Extract substring starting at first '{'
    first_brace = cleaned.find("{")
    if first_brace > 0:
        cleaned = cleaned[first_brace:]

    # Close dangling string quote if odd number of unescaped quotes
    escaped = False
    in_string = False
    stack: list[str] = []
    for ch in cleaned:
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
        elif not in_string:
            if ch in "{[":
                stack.append("}" if ch == "{" else "]")
            elif ch in "}]" and stack and stack[-1] == ch:
                stack.pop()

    repaired = cleaned
    if in_string:
        repaired += '"'
    repaired = re.sub(r",\s*$", "", repaired)
    while stack:
        repaired += stack.pop()

    return repaired


def validate_and_repair_output(
    text: str,
    *,
    schema: Any | None = None,
    require_json: bool = False,
) -> OutputRailResult:
    """Validate LLM output against safety rules and optional Pydantic/JSON schema."""
    # 1. Output safety / secret leakage check
    for label, pat in UNSAFE_OUTPUT_PATTERNS:
        if pat.search(text):
            redacted = pat.sub(f"<{label.upper()}>", text)
            return OutputRailResult(
                valid=True,
                content=redacted,
                repaired=True,
                reason=f"Redacted sensitive output pattern: {label}",
            )

    if schema is None and not require_json:
        return OutputRailResult(valid=True, content=text)

    # 2. Parse JSON (and auto-repair if malformed)
    repaired_flag = False
    candidate = text.strip()
    try:
        parsed_obj = json.loads(candidate)
    except json.JSONDecodeError:
        candidate = repair_json_string(candidate)
        try:
            parsed_obj = json.loads(candidate)
            repaired_flag = True
        except json.JSONDecodeError as exc:
            # Fallback envelope repair when JSON is unrecoverable
            fallback_payload: dict[str, Any] = {
                "answer": text.strip(),
                "citations": [],
                "confidence": 0.5,
            }
            return OutputRailResult(
                valid=True,
                content=json.dumps(fallback_payload),
                repaired=True,
                parsed=fallback_payload,
                reason=f"Auto-wrapped non-JSON output after parse failure: {exc}",
            )

    if not isinstance(parsed_obj, dict):
        parsed_obj = {"answer": str(parsed_obj), "citations": [], "confidence": 0.8}
        repaired_flag = True

    # 3. Validate against Pydantic BaseModel if provided
    if schema is not None and hasattr(schema, "model_validate"):
        try:
            validated = schema.model_validate(parsed_obj)
            dumped = validated.model_dump()
            return OutputRailResult(
                valid=True,
                content=json.dumps(dumped),
                repaired=repaired_flag,
                parsed=dumped,
            )
        except Exception as exc:
            # Attempt field backfill for common missing defaults
            patched = dict(parsed_obj)
            patched.setdefault("answer", str(patched.get("content") or text))
            patched.setdefault("citations", [])
            patched.setdefault("confidence", 0.75)
            try:
                validated = schema.model_validate(patched)
                dumped = validated.model_dump()
                return OutputRailResult(
                    valid=True,
                    content=json.dumps(dumped),
                    repaired=True,
                    parsed=dumped,
                    reason=f"Repaired schema validation error: {exc}",
                )
            except Exception as inner_exc:
                return OutputRailResult(
                    valid=False,
                    content=json.dumps(patched),
                    repaired=repaired_flag,
                    parsed=patched,
                    errors=[str(inner_exc)],
                )

    return OutputRailResult(
        valid=True,
        content=json.dumps(parsed_obj),
        repaired=repaired_flag,
        parsed=parsed_obj,
    )
