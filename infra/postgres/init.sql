-- ==============================================================================
-- Enterprise AI Stack — Consolidated PostgreSQL + pgvector Data Plane
-- Covers: L4 Hybrid RRF RAG + ACLs, L5 Bi-Temporal & Audit Memory
-- ==============================================================================

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

-- ------------------------------------------------------------------------------
-- L4: Hybrid RAG Documents & Chunks (pgvector HNSW + tsvector + Row-Level ACLs)
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS rag_chunks (
    id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    chunk_index INTEGER NOT NULL,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    embedding vector(384) NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (
        to_tsvector('simple', coalesce(title, '') || ' ' || coalesce(content, ''))
    ) STORED,
    allowed_roles TEXT[] NOT NULL DEFAULT ARRAY['member', 'admin']::TEXT[],
    classification TEXT NOT NULL DEFAULT 'internal',
    metadata JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_embedding_hnsw
    ON rag_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_tsv_gin
    ON rag_chunks USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_roles_gin
    ON rag_chunks USING gin (allowed_roles);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc_id
    ON rag_chunks (doc_id, chunk_index);

-- SQL Reciprocal Rank Fusion (RRF) with MANDATORY ACL pre-filtering BEFORE ranking
CREATE OR REPLACE FUNCTION hybrid_rrf_search(
    query_embedding vector(384),
    query_text TEXT,
    user_role TEXT,
    match_limit INTEGER DEFAULT 10,
    rrf_k INTEGER DEFAULT 60
)
RETURNS TABLE (
    id TEXT,
    doc_id TEXT,
    chunk_index INTEGER,
    title TEXT,
    content TEXT,
    allowed_roles TEXT[],
    classification TEXT,
    metadata JSONB,
    vector_score DOUBLE PRECISION,
    fts_score DOUBLE PRECISION,
    rrf_score DOUBLE PRECISION
)
LANGUAGE SQL
STABLE
AS $$
    WITH authorized_chunks AS (
        SELECT *
        FROM rag_chunks
        WHERE user_role = ANY(allowed_roles)
    ),
    vector_ranked AS (
        SELECT
            c.id,
            1.0 - (c.embedding <=> query_embedding) AS v_score,
            ROW_NUMBER() OVER (ORDER BY c.embedding <=> query_embedding ASC) AS v_rank
        FROM authorized_chunks c
        ORDER BY c.embedding <=> query_embedding ASC
        LIMIT match_limit * 3
    ),
    fts_ranked AS (
        SELECT
            c.id,
            ts_rank_cd(c.tsv, websearch_to_tsquery('simple', query_text)) AS f_score,
            ROW_NUMBER() OVER (
                ORDER BY ts_rank_cd(c.tsv, websearch_to_tsquery('simple', query_text)) DESC
            ) AS f_rank
        FROM authorized_chunks c
        WHERE c.tsv @@ websearch_to_tsquery('simple', query_text)
        LIMIT match_limit * 3
    ),
    combined AS (
        SELECT
            COALESCE(v.id, f.id) AS id,
            COALESCE(v.v_score, 0.0) AS vector_score,
            COALESCE(f.f_score, 0.0) AS fts_score,
            (
                COALESCE(1.0 / (rrf_k + v.v_rank), 0.0) +
                COALESCE(1.0 / (rrf_k + f.f_rank), 0.0)
            ) AS rrf_score
        FROM vector_ranked v
        FULL OUTER JOIN fts_ranked f ON v.id = f.id
    )
    SELECT
        c.id,
        c.doc_id,
        c.chunk_index,
        c.title,
        c.content,
        c.allowed_roles,
        c.classification,
        c.metadata,
        comb.vector_score,
        comb.fts_score,
        comb.rrf_score
    FROM combined comb
    JOIN authorized_chunks c ON c.id = comb.id
    ORDER BY comb.rrf_score DESC
    LIMIT LEAST(GREATEST(match_limit, 1), 100);
$$;

-- ------------------------------------------------------------------------------
-- L5: Bi-Temporal Org/User Facts & Lossless Exact-ID/SHA Audit Log
-- ------------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS memory_facts (
    fact_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    namespace TEXT NOT NULL DEFAULT 'org',
    subject TEXT NOT NULL,
    predicate TEXT NOT NULL,
    object_value TEXT NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    valid_to TIMESTAMPTZ NULL,
    superseded_by UUID NULL REFERENCES memory_facts(fact_id),
    source_session TEXT NOT NULL DEFAULT 'default',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memory_facts_active
    ON memory_facts (namespace, subject, predicate)
    WHERE valid_to IS NULL;

CREATE INDEX IF NOT EXISTS idx_memory_facts_temporal
    ON memory_facts (namespace, subject, predicate, valid_from DESC, valid_to);

CREATE TABLE IF NOT EXISTS memory_audit_logs (
    event_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    namespace TEXT NOT NULL DEFAULT 'org',
    session_id TEXT NOT NULL,
    actor TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload TEXT NOT NULL,
    tsv tsvector GENERATED ALWAYS AS (to_tsvector('simple', payload)) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_memory_audit_logs_tsv_gin
    ON memory_audit_logs USING gin (tsv);

CREATE INDEX IF NOT EXISTS idx_memory_audit_logs_session
    ON memory_audit_logs (namespace, session_id, created_at DESC);
