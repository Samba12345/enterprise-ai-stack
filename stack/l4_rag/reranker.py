"""L4 Reranker (FlashRank cross-encoder with deterministic lexical + RRF fallback)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class RankedChunk:
    """Retrieved RAG chunk with vector, FTS, RRF, and rerank scores."""

    id: str
    doc_id: str
    chunk_index: int
    title: str
    content: str
    allowed_roles: list[str]
    classification: str = "internal"
    metadata: dict[str, Any] = field(default_factory=dict)
    vector_score: float = 0.0
    fts_score: float = 0.0
    rrf_score: float = 0.0
    rerank_score: float = 0.0
    quarantined: bool = False


class CrossEncoderReranker:
    """Reranks RRF candidates via FlashRank (or deterministic exact-token + RRF fallback)."""

    def __init__(self, use_flashrank: bool = True) -> None:
        self._ranker: Any = None
        if use_flashrank:
            self._init_flashrank()

    def _init_flashrank(self) -> None:
        try:
            from flashrank import Ranker

            self._ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2")
        except Exception:
            self._ranker = None

    def rerank(
        self, query: str, candidates: list[RankedChunk], *, top_k: int = 5
    ) -> list[RankedChunk]:
        if not candidates:
            return []

        if self._ranker is not None:
            try:
                from flashrank import RerankRequest

                passages = [{"id": c.id, "text": c.content} for c in candidates]
                results = self._ranker.rerank(RerankRequest(query=query, passages=passages))
                score_by_id = {str(r["id"]): float(r["score"]) for r in results}
                for cand in candidates:
                    cand.rerank_score = round(score_by_id.get(cand.id, cand.rrf_score), 6)
                return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
            except Exception:
                pass

        # Deterministic cross-encoder proxy: exact phrase/code overlap + RRF score
        q_tokens = set(re.findall(r"[a-z0-9][a-z0-9\-_]*", query.lower()))
        code_tokens = set(re.findall(r"\b[A-Z]{2,}-\d+\b", query))
        for cand in candidates:
            doc_lower = f"{cand.title} {cand.content}".lower()
            d_tokens = set(re.findall(r"[a-z0-9][a-z0-9\-_]*", doc_lower))
            overlap = len(q_tokens & d_tokens) / max(1, len(q_tokens))
            exact_code_bonus = 0.35 if any(code in cand.content for code in code_tokens) else 0.0
            cand.rerank_score = round(cand.rrf_score * 10.0 + overlap * 0.5 + exact_code_bonus, 6)

        return sorted(candidates, key=lambda c: c.rerank_score, reverse=True)[:top_k]
