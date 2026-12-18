"""L5 Persistent Agent Memory: Bi-temporal facts (valid_from/valid_to/superseded_by) + lossless audit log."""

from __future__ import annotations

import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Protocol

from stack.l9_telemetry.telemetry import TelemetryManager, get_telemetry


def _tokenize_simple(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9][a-z0-9\-_]*", text.lower()))


@dataclass
class TemporalFact:
    """Bi-temporal org/user fact supporting contradiction supersession."""

    fact_id: str
    namespace: str
    subject: str
    predicate: str
    object_value: str
    valid_from: datetime
    valid_to: datetime | None = None
    superseded_by: str | None = None
    source_session: str = "default"


@dataclass
class AuditLogEntry:
    """Lossless audit event indexed with tsvector ('simple') for exact-ID/commit-SHA recall."""

    event_id: str
    namespace: str
    session_id: str
    actor: str
    event_type: str
    payload: str
    created_at: datetime


class AgentMemoryProtocol(Protocol):
    """Protocol for L5 dual-tier agent memory."""

    def upsert_fact(
        self,
        *,
        namespace: str = "org",
        subject: str,
        predicate: str,
        value: str,
        session_id: str = "default",
        valid_from: datetime | None = None,
    ) -> TemporalFact: ...

    def get_active_facts(
        self,
        *,
        namespace: str = "org",
        subject: str | None = None,
        as_of: datetime | None = None,
    ) -> list[TemporalFact]: ...

    def get_fact_history(
        self,
        *,
        namespace: str = "org",
        subject: str,
        predicate: str,
    ) -> list[TemporalFact]: ...

    def append_audit_log(
        self,
        *,
        namespace: str = "org",
        session_id: str,
        actor: str,
        event_type: str,
        payload: str,
    ) -> AuditLogEntry: ...

    def search_audit_logs(
        self,
        query: str,
        *,
        namespace: str = "org",
        limit: int = 5,
    ) -> list[AuditLogEntry]: ...


class AgentMemoryStore:
    """PostgreSQL dual-tier bi-temporal + lossless audit memory with in-memory fallback."""

    def __init__(
        self,
        *,
        database_url: str | None = None,
        telemetry: TelemetryManager | None = None,
        use_postgres: bool = True,
    ) -> None:
        self.database_url = database_url or os.getenv("DATABASE_URL", "")
        self.telemetry = telemetry or get_telemetry()
        self._facts: list[TemporalFact] = []
        self._audit_logs: list[AuditLogEntry] = []
        self._pg_available = False
        if use_postgres and self.database_url:
            self._pg_available = self._probe_postgres()

    def _probe_postgres(self) -> bool:
        try:
            import psycopg

            with psycopg.connect(self.database_url, connect_timeout=2) as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1 FROM pg_tables WHERE tablename = 'memory_facts'")
                    return cur.fetchone() is not None
        except Exception:
            return False

    def upsert_fact(
        self,
        *,
        namespace: str = "org",
        subject: str,
        predicate: str,
        value: str,
        session_id: str = "default",
        valid_from: datetime | None = None,
    ) -> TemporalFact:
        now = valid_from or datetime.now(timezone.utc)
        with self.telemetry.trace_span(
            "l5.memory_save_fact",
            layer="L5",
            span_kind="CHAIN",
            attributes={"ai_stack.subject": subject, "ai_stack.predicate": predicate},
        ):
            if self._pg_available:
                import psycopg

                new_id = str(uuid.uuid4())
                with psycopg.connect(self.database_url) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT fact_id::text, object_value, valid_from
                            FROM memory_facts
                            WHERE namespace = %s AND subject = %s AND predicate = %s AND valid_to IS NULL
                            ORDER BY valid_from DESC LIMIT 1
                            """,
                            (namespace, subject, predicate),
                        )
                        existing = cur.fetchone()
                        if existing and existing[1] == value:
                            return TemporalFact(
                                fact_id=existing[0],
                                namespace=namespace,
                                subject=subject,
                                predicate=predicate,
                                object_value=existing[1],
                                valid_from=existing[2],
                                source_session=session_id,
                            )

                        cur.execute(
                            """
                            INSERT INTO memory_facts
                                (fact_id, namespace, subject, predicate, object_value, valid_from, source_session)
                            VALUES (%s::uuid, %s, %s, %s, %s, %s, %s)
                            """,
                            (new_id, namespace, subject, predicate, value, now, session_id),
                        )
                        if existing:
                            cur.execute(
                                """
                                UPDATE memory_facts
                                SET valid_to = %s, superseded_by = %s::uuid
                                WHERE fact_id = %s::uuid
                                """,
                                (now, new_id, existing[0]),
                            )
                    conn.commit()
                return TemporalFact(
                    fact_id=new_id,
                    namespace=namespace,
                    subject=subject,
                    predicate=predicate,
                    object_value=value,
                    valid_from=now,
                    source_session=session_id,
                )

            # In-memory bi-temporal supersession
            active = next(
                (
                    f
                    for f in reversed(self._facts)
                    if f.namespace == namespace
                    and f.subject == subject
                    and f.predicate == predicate
                    and f.valid_to is None
                ),
                None,
            )
            if active is not None and active.object_value == value:
                return active

            new_fact = TemporalFact(
                fact_id=str(uuid.uuid4()),
                namespace=namespace,
                subject=subject,
                predicate=predicate,
                object_value=value,
                valid_from=now,
                source_session=session_id,
            )
            if active is not None:
                active.valid_to = now
                active.superseded_by = new_fact.fact_id
            self._facts.append(new_fact)
            return new_fact

    def get_active_facts(
        self,
        *,
        namespace: str = "org",
        subject: str | None = None,
        as_of: datetime | None = None,
    ) -> list[TemporalFact]:
        with self.telemetry.trace_span(
            "l5.memory_load_facts",
            layer="L5",
            span_kind="CHAIN",
            attributes={"ai_stack.namespace": namespace},
        ):
            if self._pg_available:
                import psycopg

                with psycopg.connect(self.database_url) as conn:
                    with conn.cursor() as cur:
                        if as_of is not None:
                            sql = """
                                SELECT fact_id::text, namespace, subject, predicate, object_value,
                                       valid_from, valid_to, superseded_by::text, source_session
                                FROM memory_facts
                                WHERE namespace = %s
                                  AND valid_from <= %s
                                  AND (valid_to IS NULL OR valid_to > %s)
                            """
                            params: list[object] = [namespace, as_of, as_of]
                        else:
                            sql = """
                                SELECT fact_id::text, namespace, subject, predicate, object_value,
                                       valid_from, valid_to, superseded_by::text, source_session
                                FROM memory_facts
                                WHERE namespace = %s AND valid_to IS NULL
                            """
                            params = [namespace]
                        if subject is not None:
                            sql += " AND subject = %s"
                            params.append(subject)
                        sql += " ORDER BY valid_from ASC"
                        cur.execute(sql, params)
                        return [
                            TemporalFact(
                                fact_id=r[0],
                                namespace=r[1],
                                subject=r[2],
                                predicate=r[3],
                                object_value=r[4],
                                valid_from=r[5],
                                valid_to=r[6],
                                superseded_by=r[7],
                                source_session=r[8],
                            )
                            for r in cur.fetchall()
                        ]

            results: list[TemporalFact] = []
            for fact in self._facts:
                if fact.namespace != namespace:
                    continue
                if subject is not None and fact.subject != subject:
                    continue
                if as_of is not None:
                    if fact.valid_from <= as_of and (fact.valid_to is None or fact.valid_to > as_of):
                        results.append(fact)
                elif fact.valid_to is None:
                    results.append(fact)
            return results

    def get_fact_history(
        self,
        *,
        namespace: str = "org",
        subject: str,
        predicate: str,
    ) -> list[TemporalFact]:
        if self._pg_available:
            import psycopg

            with psycopg.connect(self.database_url) as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT fact_id::text, namespace, subject, predicate, object_value,
                               valid_from, valid_to, superseded_by::text, source_session
                        FROM memory_facts
                        WHERE namespace = %s AND subject = %s AND predicate = %s
                        ORDER BY valid_from ASC
                        """,
                        (namespace, subject, predicate),
                    )
                    return [
                        TemporalFact(
                            fact_id=r[0],
                            namespace=r[1],
                            subject=r[2],
                            predicate=r[3],
                            object_value=r[4],
                            valid_from=r[5],
                            valid_to=r[6],
                            superseded_by=r[7],
                            source_session=r[8],
                        )
                        for r in cur.fetchall()
                    ]

        return [
            f
            for f in self._facts
            if f.namespace == namespace and f.subject == subject and f.predicate == predicate
        ]

    def append_audit_log(
        self,
        *,
        namespace: str = "org",
        session_id: str,
        actor: str,
        event_type: str,
        payload: str,
    ) -> AuditLogEntry:
        now = datetime.now(timezone.utc)
        with self.telemetry.trace_span(
            "l5.memory_append_audit",
            layer="L5",
            span_kind="CHAIN",
            attributes={"ai_stack.event_type": event_type},
        ):
            if self._pg_available:
                import psycopg

                event_id = str(uuid.uuid4())
                with psycopg.connect(self.database_url) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            INSERT INTO memory_audit_logs
                                (event_id, namespace, session_id, actor, event_type, payload, created_at)
                            VALUES (%s::uuid, %s, %s, %s, %s, %s, %s)
                            """,
                            (event_id, namespace, session_id, actor, event_type, payload, now),
                        )
                    conn.commit()
                return AuditLogEntry(
                    event_id=event_id,
                    namespace=namespace,
                    session_id=session_id,
                    actor=actor,
                    event_type=event_type,
                    payload=payload,
                    created_at=now,
                )

            entry = AuditLogEntry(
                event_id=str(uuid.uuid4()),
                namespace=namespace,
                session_id=session_id,
                actor=actor,
                event_type=event_type,
                payload=payload,
                created_at=now,
            )
            self._audit_logs.append(entry)
            return entry

    def search_audit_logs(
        self,
        query: str,
        *,
        namespace: str = "org",
        limit: int = 5,
    ) -> list[AuditLogEntry]:
        with self.telemetry.trace_span(
            "l5.memory_search_audit",
            layer="L5",
            span_kind="RETRIEVER",
            attributes={"ai_stack.query": query[:120]},
        ):
            if self._pg_available:
                import psycopg

                with psycopg.connect(self.database_url) as conn:
                    with conn.cursor() as cur:
                        cur.execute(
                            """
                            SELECT event_id::text, namespace, session_id, actor, event_type, payload, created_at
                            FROM memory_audit_logs
                            WHERE namespace = %s
                              AND tsv @@ websearch_to_tsquery('simple', %s)
                            ORDER BY ts_rank_cd(tsv, websearch_to_tsquery('simple', %s)) DESC, created_at DESC
                            LIMIT %s
                            """,
                            (namespace, query, query, limit),
                        )
                        return [
                            AuditLogEntry(
                                event_id=r[0],
                                namespace=r[1],
                                session_id=r[2],
                                actor=r[3],
                                event_type=r[4],
                                payload=r[5],
                                created_at=r[6],
                            )
                            for r in cur.fetchall()
                        ]

            q_tokens = _tokenize_simple(query)
            scored: list[tuple[int, AuditLogEntry]] = []
            for entry in self._audit_logs:
                if entry.namespace != namespace:
                    continue
                e_tokens = _tokenize_simple(f"{entry.event_type} {entry.payload}")
                overlap = len(q_tokens & e_tokens)
                # Exact substring boost for commit SHAs / error IDs
                exact_hits = sum(1 for tok in q_tokens if tok in entry.payload.lower())
                score = overlap + exact_hits * 2
                if score > 0:
                    scored.append((score, entry))
            scored.sort(key=lambda pair: (pair[0], pair[1].created_at), reverse=True)
            return [entry for _, entry in scored[:limit]]
