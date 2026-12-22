import json
import logging
from contextlib import contextmanager
from datetime import UTC, datetime

import numpy as np

from . import embed
from .models import Memory

log = logging.getLogger(__name__)


def _vectors(texts) -> bytes:
    return embed.embed(texts).tobytes()


def _time(seconds) -> datetime | None:
    return None if seconds is None else datetime.fromtimestamp(seconds, UTC)


def _scrub_wal(conn) -> None:
    # secure_delete zeroes the pages in the .db; the WAL still holds their old images.
    # a reader in another session blocks the truncate. The write has committed, so the
    # busy handler retries for 100 ms only, and the next write truncates instead.
    timeout = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    conn.execute("PRAGMA busy_timeout=100")
    try:
        busy = conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    finally:
        conn.execute(f"PRAGMA busy_timeout={timeout}")
    if busy:
        log.warning("WAL not truncated: another connection is mid-read; the next write retries")


@contextmanager
def transaction(conn):
    """one commit for every write inside it. Those writes neither commit nor scrub."""
    with conn:
        conn.execute("BEGIN")
        yield
    _scrub_wal(conn)


@contextmanager
def _write(conn):
    if conn.in_transaction:
        yield
        return
    with conn:
        yield
    _scrub_wal(conn)


def _load(conn, user_id, where="1", params=()) -> list[Memory]:
    rows = conn.execute(
        f"SELECT * FROM memories WHERE user_id = ? AND {where} ORDER BY id", (user_id, *params)
    ).fetchall()
    return [
        Memory(
            id=row["id"],
            user_id=row["user_id"],
            text=row["text"],
            subject=row["subject"],
            kind=row["kind"],
            sensitive=row["sensitive"],
            topics=json.loads(row["topics"]),
            created_at=_time(row["created_at"]),
            updated_at=_time(row["updated_at"]),
            expires_at=_time(row["expires_at"]),
            sources=[
                tuple(source)
                for source in conn.execute(
                    "SELECT conversation_id, message_index FROM memory_sources"
                    " WHERE memory_id = ? ORDER BY rowid",
                    (row["id"],),
                )
            ],
            embedding=np.frombuffer(row["embedding"], np.float32),
            topic_embeddings=np.frombuffer(row["topic_embeddings"], np.float32).reshape(-1, 384),
        )
        for row in rows
    ]


def _delete(conn, user_id, where, params, *, mark) -> list[Memory]:
    removed = _load(conn, user_id, where, params)
    ids = [(memory.id,) for memory in removed]
    with _write(conn):
        if mark:
            conn.executemany(
                "INSERT OR IGNORE INTO forgotten_sources"
                " SELECT ?, conversation_id, message_index FROM memory_sources"
                " WHERE memory_id = ?",
                [(user_id, memory.id) for memory in removed],
            )
        conn.executemany("DELETE FROM memory_sources WHERE memory_id = ?", ids)
        conn.executemany("DELETE FROM memories WHERE id = ?", ids)
    return removed


def add_memory(
    conn, user_id, *, text, subject, kind, sensitive, topics, expires_at, source, now
) -> Memory:
    with _write(conn):
        memory_id = conn.execute(
            "INSERT INTO memories (user_id, text, subject, kind, sensitive, topics, created_at,"
            " updated_at, expires_at, embedding, topic_embeddings)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id,
                text,
                subject,
                kind,
                sensitive,
                json.dumps(topics),
                now.timestamp(),
                now.timestamp(),
                expires_at and expires_at.timestamp(),
                _vectors([text]),
                _vectors(topics),
            ),
        ).lastrowid
        conn.execute("INSERT INTO memory_sources VALUES (?, ?, ?)", (memory_id, *source))
    return _load(conn, user_id, "id = ?", (memory_id,))[0]


def update_memory(
    conn, user_id, memory_id, *, text, source, now, sensitive=None, topics=None, expires_at=None
) -> tuple[str, Memory]:
    """topics and expires_at stay as they are when None. sensitive is set only on a row
    that has none: an update never clears or changes a category."""
    found = _load(conn, user_id, "id = ?", (memory_id,))
    if not found:
        raise LookupError(f"user {user_id} has no memory {memory_id}")
    with _write(conn):
        conn.execute(
            "UPDATE memories SET text = ?, embedding = ?, updated_at = ?,"
            " sensitive = coalesce(sensitive, ?), topics = coalesce(?, topics),"
            " topic_embeddings = coalesce(?, topic_embeddings),"
            " expires_at = coalesce(?, expires_at) WHERE id = ? AND user_id = ?",
            (
                text,
                _vectors([text]),
                now.timestamp(),
                sensitive,
                json.dumps(topics) if topics else None,
                _vectors(topics) if topics else None,
                expires_at and expires_at.timestamp(),
                memory_id,
                user_id,
            ),
        )
        conn.execute("INSERT OR IGNORE INTO memory_sources VALUES (?, ?, ?)", (memory_id, *source))
    return found[0].text, _load(conn, user_id, "id = ?", (memory_id,))[0]


def delete_memories(conn, user_id, memory_ids) -> list[Memory]:
    marks = ",".join("?" * len(memory_ids))
    return _delete(conn, user_id, f"id IN ({marks})", memory_ids, mark=True)


def delete_by_conversation(conn, user_id, conversation_id) -> list[Memory]:
    where = "id IN (SELECT memory_id FROM memory_sources WHERE conversation_id = ?)"
    return _delete(conn, user_id, where, (conversation_id,), mark=True)


def purge_expired(conn, user_id, now) -> int:
    # No markers: the message that dated an event may also hold a durable fact.
    return len(_delete(conn, user_id, "expires_at < ?", (now.timestamp(),), mark=False))


def list_memories(conn, user_id, now) -> list[Memory]:
    purge_expired(conn, user_id, now)
    return _load(conn, user_id)


def exclude_conversation(conn, user_id, conversation_id) -> None:
    with _write(conn):
        conn.execute(
            "INSERT OR IGNORE INTO excluded_conversations VALUES (?, ?)", (user_id, conversation_id)
        )


def is_excluded(conn, user_id, conversation_id) -> bool:
    return bool(
        conn.execute(
            "SELECT 1 FROM excluded_conversations WHERE user_id = ? AND conversation_id = ?",
            (user_id, conversation_id),
        ).fetchone()
    )


def is_forgotten(conn, user_id, conversation_id, message_index) -> bool:
    return (conversation_id, message_index) in forgotten_sources(conn, user_id)


def forgotten_sources(conn, user_id) -> list[tuple[str, int]]:
    return [
        tuple(row)
        for row in conn.execute(
            "SELECT conversation_id, message_index FROM forgotten_sources"
            " WHERE user_id = ? ORDER BY conversation_id, message_index",
            (user_id,),
        )
    ]


def log_usage(
    conn,
    *,
    model,
    call_type,
    input_tokens,
    cached_tokens,
    output_tokens,
    thinking_tokens,
    latency_ms,
    memory_tokens=0,
) -> None:
    with conn:
        conn.execute(
            "INSERT INTO usage_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                model,
                call_type,
                input_tokens,
                cached_tokens,
                output_tokens,
                thinking_tokens,
                latency_ms,
                memory_tokens,
            ),
        )
