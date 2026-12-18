"""L4 Hybrid RAG & AuthZ: PostgreSQL pgvector + tsvector RRF, ACL pre-filtering, FlashRank."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from stack.l2_gateway.gateway import GatewayClient
from stack.l3_guardrails.guardrails import GuardrailsEngine
from stack.l3_guardrails.scanners import RetrievalChunk
from stack.l4_rag.parser import parse_document
from stack.l4_rag.reranker import CrossEncoderReranker, RankedChunk
from stack.l9_telemetry import conventions as conv
from stack.l9_telemetry.telemetry import TelemetryManager, get_telemetry, safe_telemetry_preview


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0.0 and nb > 0.0 else 0.0


def _tokenize_simple(text: str) -> list[str]:
    return re.findall(r"[a-z0-9][a-z0-9\-_]*", text.lower())


@dataclass
class _StoredChunk:
    id: str
    doc_id: str
    chunk_index: int
    title: str
    content: str
    embedding: list[float]
    allowed_roles: list[str]
    classification: str = "internal"
    metadata: dict[str, Any] = field(default_factory=dict)


class HybridRAGProtocol(Protocol):
    """Protocol for L4 Hybrid RAG + ACL retrieval stores."""

    def ingest_document(
        self,
        *,
        doc_id: str,
        title: str,
        content: str | None = None,
        file_path: str | Path | None = None,
        allowed_roles: list[str] | None = None,
        classification: str = "internal",
        metadata: dict[str, Any] | None = None,
    ) -> int: ...

    def search(
        self,
        query: str,
        *,
        user_role: str = "member",
        top_k: int = 4,
        apply_retrieval_rail: bool = True,
    ) -> list[RankedChunk]: ...


class HybridRAGStore:
    """PostgreSQL (pgvector HNSW + tsvector RRF + SQL ACLs) with in-memory fallback."""

    def __init__(
        self,
        *,
        gateway: GatewayClient,
        database_url: str | None = None,
        guardrails: GuardrailsEngine | None = None,
        telemetry: TelemetryManager | None = None,
        reranker: CrossEncoderReranker | None = None,
        use_postgres: bool = True,
    ) -> None:
        self.gateway = gateway
        self.database_url = database_url or os.getenv("DATABASE_URL", "")
        self.guardrails = guardrails
        self.telemetry = telemetry or get_telemetry()
        self.reranker = reranker or CrossEncoderReranker(use_flashrank=False)
        self._mem_chunks: dict[str, _StoredChunk] = {}
        self._pg_available = False
        if use_postgres and self.database_url:
            self._pg_available = self._probe_postgres()

    def _probe_postgres(self) -> bool:
        try:
            import psycopg

            with psycopg.connect(self.database_url, connect_timeout=2) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1 FROM pg_tables WHERE tablename = 'rag_chunks'")
                    return cur.fetchone() is not None
        except Exception:
            return False

    def ingest_document(
        self,
        *,
        doc_id: str,
        title: str,
        content: str | None = None,
        file_path: str | Path | None = None,
        allowed_roles: list[str] | None = None,
        classification: str = "internal",
        metadata: dict[str, Any] | None = None,
    ) -> int:
        roles = list(allowed_roles or ["member", "admin"])
        meta = dict(metadata or {})

        with self.telemetry.trace_span(
            "l4.ingest",
            layer="L4",
            span_kind="CHAIN",
            attributes={"ai_stack.doc_id": doc_id, "ai_stack.classification": classification},
        ):
            parsed = parse_document(doc_id=doc_id, title=title, content=content, file_path=file_path)
            if not parsed:
                return 0

            embeddings = self.gateway.embed([c.content for c in parsed])

            if self._pg_available:
                import psycopg

                with psycopg.connect(self.database_url) as conn:
                    with conn.cursor() as cur:
                        for chunk, vec in zip(parsed, embeddings, strict=True):
                            chunk_id = f"{chunk.doc_id}#{chunk.chunk_index}"
                            vec_literal = "[" + ",".join(str(x) for x in vec) + "]"
                            cur.execute(
                                """
                                INSERT INTO rag_chunks
                                    (id, doc_id, chunk_index, title, content, embedding, allowed_roles, classification, metadata)
                                VALUES (%s, %s, %s, %s, %s, %s::vector, %s, %s, %s::jsonb)
                                ON CONFLICT (id) DO UPDATE SET
                                    title = EXCLUDED.title,
                                    content = EXCLUDED.content,
                                    embedding = EXCLUDED.embedding,
                                    allowed_roles = EXCLUDED.allowed_roles,
                                    classification = EXCLUDED.classification,
                                    metadata = EXCLUDED.metadata
                                """,
                                (
                                    chunk_id,
                                    chunk.doc_id,
                                    chunk.chunk_index,
                                    chunk.title,
                                    chunk.content,
                                    vec_literal,
                                    roles,
                                    classification,
                                    json.dumps(meta),
                                ),
                            )
                    conn.commit()
            else:
                for chunk, vec in zip(parsed, embeddings, strict=True):
                    chunk_id = f"{chunk.doc_id}#{chunk.chunk_index}"
                    self._mem_chunks[chunk_id] = _StoredChunk(
                        id=chunk_id,
                        doc_id=chunk.doc_id,
                        chunk_index=chunk.chunk_index,
                        title=chunk.title,
                        content=chunk.content,
                        embedding=vec,
                        allowed_roles=roles,
                        classification=classification,
                        metadata=meta,
                    )
            return len(parsed)

    def search(
        self,
        query: str,
        *,
        user_role: str = "member",
        top_k: int = 4,
        apply_retrieval_rail: bool = True,
    ) -> list[RankedChunk]:
        with self.telemetry.trace_span(
            "l4.hybrid_search",
            layer="L4",
            span_kind="RETRIEVER",
            attributes={
                conv.INPUT_VALUE: safe_telemetry_preview(query),
                conv.FINOPS_USER_ROLE: user_role,
                "ai_stack.backend": "postgres" if self._pg_available else "in_memory",
            },
        ) as span:
            query_vec = self.gateway.embed(query)[0]

            if self._pg_available:
                candidates = self._search_postgres(query_vec, query, user_role, limit=top_k * 3)
            else:
                candidates = self._search_memory_rrf(query_vec, query, user_role, limit=top_k * 3)

            reranked = self.reranker.rerank(query, candidates, top_k=top_k)

            if apply_retrieval_rail and self.guardrails is not None and reranked:
                rail_inputs = [
                    RetrievalChunk(
                        doc_id=c.doc_id,
                        content=c.content,
                        score=c.rerank_score,
                        metadata=c.metadata,
                    )
                    for c in reranked
                ]
                scanned, _ = self.guardrails.run_retrieval_rail(rail_inputs)
                for cand, sc in zip(reranked, scanned, strict=True):
                    cand.content = sc.content
                    cand.quarantined = sc.quarantined

            span.attributes[conv.RETRIEVAL_DOCUMENTS] = len(reranked)
            return reranked

    def _search_postgres(
        self,
        query_vec: list[float],
        query_text: str,
        user_role: str,
        *,
        limit: int,
    ) -> list[RankedChunk]:
        import psycopg

        vec_literal = "[" + ",".join(str(x) for x in query_vec) + "]"
        with psycopg.connect(self.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT id, doc_id, chunk_index, title, content, allowed_roles,
                           classification, metadata, vector_score, fts_score, rrf_score
                    FROM hybrid_rrf_search(%s::vector, %s, %s, %s, 60)
                    """,
                    (vec_literal, query_text, user_role, limit),
                )
                rows = cur.fetchall()
        return [
            RankedChunk(
                id=str(r[0]),
                doc_id=str(r[1]),
                chunk_index=int(r[2]),
                title=str(r[3]),
                content=str(r[4]),
                allowed_roles=list(r[5]),
                classification=str(r[6]),
                metadata=dict(r[7] or {}),
                vector_score=float(r[8] or 0.0),
                fts_score=float(r[9] or 0.0),
                rrf_score=float(r[10] or 0.0),
            )
            for r in rows
        ]

    def _search_memory_rrf(
        self,
        query_vec: list[float],
        query_text: str,
        user_role: str,
        *,
        limit: int,
        rrf_k: int = 60,
    ) -> list[RankedChunk]:
        # 1. Mandatory ACL pre-filtering BEFORE ranking
        authorized = [
            c for c in self._mem_chunks.values() if user_role in c.allowed_roles
        ]
        if not authorized:
            return []

        # 2. Vector ranking
        vec_scored = sorted(
            ((c, _cosine(query_vec, c.embedding)) for c in authorized),
            key=lambda item: item[1],
            reverse=True,
        )[: limit * 2]
        vec_ranks = {c.id: (rank, score) for rank, (c, score) in enumerate(vec_scored, start=1)}

        # 3. Full-text lexical ranking (tsvector 'simple' equivalent)
        q_tokens = set(_tokenize_simple(query_text))
        fts_candidates: list[tuple[_StoredChunk, float]] = []
        for c in authorized:
            doc_tokens = _tokenize_simple(f"{c.title} {c.content}")
            if not doc_tokens:
                continue
            matches = sum(1 for t in doc_tokens if t in q_tokens)
            if matches > 0:
                score = matches / math.sqrt(len(doc_tokens))
                fts_candidates.append((c, score))
        fts_scored = sorted(fts_candidates, key=lambda item: item[1], reverse=True)[: limit * 2]
        fts_ranks = {c.id: (rank, score) for rank, (c, score) in enumerate(fts_scored, start=1)}

        # 4. Reciprocal Rank Fusion
        all_ids = set(vec_ranks) | set(fts_ranks)
        by_id = {c.id: c for c in authorized}
        fused: list[RankedChunk] = []
        for cid in all_ids:
            chunk = by_id[cid]
            v_rank, v_score = vec_ranks.get(cid, (0, 0.0))
            f_rank, f_score = fts_ranks.get(cid, (0, 0.0))
            rrf = (1.0 / (rrf_k + v_rank) if v_rank else 0.0) + (
                1.0 / (rrf_k + f_rank) if f_rank else 0.0
            )
            fused.append(
                RankedChunk(
                    id=chunk.id,
                    doc_id=chunk.doc_id,
                    chunk_index=chunk.chunk_index,
                    title=chunk.title,
                    content=chunk.content,
                    allowed_roles=list(chunk.allowed_roles),
                    classification=chunk.classification,
                    metadata=dict(chunk.metadata),
                    vector_score=round(v_score, 6),
                    fts_score=round(f_score, 6),
                    rrf_score=round(rrf, 6),
                )
            )

        return sorted(fused, key=lambda r: r.rrf_score, reverse=True)[:limit]
