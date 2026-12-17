-- Bootstrap pgvector extension on first database startup.
-- Full schema (Hybrid RRF SQL, ACLs, temporal & audit tables) is installed in PR 4.
CREATE EXTENSION IF NOT EXISTS vector;
