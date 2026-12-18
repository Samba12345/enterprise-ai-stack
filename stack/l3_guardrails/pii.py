"""L3 PII detection and masking using Microsoft Presidio with deterministic fallback."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Deterministic patterns (also cover API keys/tokens not always covered by default Presidio models)
PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("US_SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("API_KEY", re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{8,}|ghp_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b")),
    ("CREDIT_CARD", re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b")),
    ("EMAIL_ADDRESS", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("PHONE_NUMBER", re.compile(r"(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}\b")),
]


@dataclass(frozen=True)
class PIIMaskResult:
    """Result of PII detection and masking."""

    original_text: str
    masked_text: str
    entities_found: list[str] = field(default_factory=list)
    engine: str = "regex_fallback"


class PIIScrubber:
    """Masks sensitive PII and API credentials via Microsoft Presidio (or deterministic fallback)."""

    def __init__(self, use_presidio: bool = True) -> None:
        self._analyzer = None
        self._anonymizer = None
        if use_presidio:
            self._init_presidio()

    def _init_presidio(self) -> None:
        try:
            from presidio_analyzer import AnalyzerEngine, Pattern, PatternRecognizer
            from presidio_anonymizer import AnonymizerEngine

            analyzer = AnalyzerEngine()
            api_key_pattern = Pattern(
                name="api_key_pattern",
                regex=r"\b(?:sk-[A-Za-z0-9_\-]{8,}|ghp_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{16})\b",
                score=0.95,
            )
            analyzer.registry.add_recognizer(
                PatternRecognizer(supported_entity="API_KEY", patterns=[api_key_pattern])
            )
            self._analyzer = analyzer
            self._anonymizer = AnonymizerEngine()
        except Exception:
            self._analyzer = None
            self._anonymizer = None

    def mask(self, text: str) -> PIIMaskResult:
        if not text:
            return PIIMaskResult(original_text=text, masked_text=text)

        if self._analyzer is not None and self._anonymizer is not None:
            try:
                results = self._analyzer.analyze(
                    text=text,
                    entities=[
                        "US_SSN",
                        "API_KEY",
                        "CREDIT_CARD",
                        "EMAIL_ADDRESS",
                        "PHONE_NUMBER",
                    ],
                    language="en",
                )
                if results:
                    anonymized = self._anonymizer.anonymize(text=text, analyzer_results=results)
                    entities = sorted({r.entity_type for r in results})
                    # Ensure deterministic API key scrubbing even if Presidio scores vary
                    final_text, extra = self._regex_mask(anonymized.text)
                    all_entities = sorted(set(entities) | set(extra))
                    return PIIMaskResult(
                        original_text=text,
                        masked_text=final_text,
                        entities_found=all_entities,
                        engine="presidio",
                    )
            except Exception:
                pass

        masked, found = self._regex_mask(text)
        return PIIMaskResult(
            original_text=text,
            masked_text=masked,
            entities_found=found,
            engine="regex_fallback",
        )

    @staticmethod
    def _regex_mask(text: str) -> tuple[str, list[str]]:
        masked = text
        found: list[str] = []
        for label, pattern in PII_PATTERNS:
            if pattern.search(masked):
                found.append(label)
                masked = pattern.sub(f"<{label}>", masked)
        return masked, found
