import time
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from memory import db, store

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)


def add(conn, user_id="u1", **overrides):
    fields = {
        "text": "Is vegetarian",
        "subject": "user",
        "kind": "fact",
        "sensitive": None,
        "topics": [],
        "expires_at": None,
        "source": ("c01", 0),
        "now": NOW,
    }
    return store.add_memory(conn, user_id, **(fields | overrides))


def file_bytes(db_path):
    wal = db_path.with_name(db_path.name + "-wal")
    return db_path.read_bytes() + (wal.read_bytes() if wal.exists() else b"")


def chunks(vectors):
    """64-byte pieces: a whole embedding spans pages, so it is not contiguous on disk."""
    data = vectors.tobytes()
    return [data[i : i + 64] for i in range(0, len(data), 64)]


def test_schema_has_the_five_tables_and_columns(conn):
    columns = {
        table: [row["name"] for row in conn.execute(f"PRAGMA table_info({table})")]
        for (table,) in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        )
    }
    assert columns == {
        "memories": [
            "id",
            "user_id",
            "text",
            "subject",
            "kind",
            "sensitive",
            "topics",
            "created_at",
            "updated_at",
            "expires_at",
            "embedding",
            "topic_embeddings",
        ],
        "memory_sources": ["memory_id", "conversation_id", "message_index"],
        "forgotten_sources": ["user_id", "conversation_id", "message_index"],
        "excluded_conversations": ["user_id", "conversation_id"],
        "usage_log": [
            "model",
            "call_type",
            "input_tokens",
            "cached_tokens",
            "output_tokens",
            "thinking_tokens",
            "latency_ms",
            "memory_tokens",
        ],
    }


def test_secure_delete_is_on_for_every_connection(db_path):
    for _ in range(2):
        conn = db.connect(db_path)
        assert conn.execute("PRAGMA secure_delete").fetchone()[0] == 1
        conn.close()


def test_add_memory_round_trips_through_list(conn):
    expires = NOW + timedelta(days=30)
    added = add(
        conn,
        text="Has type 2 diabetes",
        sensitive="health",
        topics=["diabetes", "food", "diet"],
        expires_at=expires,
        source=("c08", 2),
    )

    assert store.list_memories(conn, "u1", NOW) == [added]
    assert added.text == "Has type 2 diabetes"
    assert (added.subject, added.kind, added.sensitive) == ("user", "fact", "health")
    assert added.topics == ["diabetes", "food", "diet"]
    assert (added.created_at, added.updated_at, added.expires_at) == (NOW, NOW, expires)
    assert added.sources == [("c08", 2)]
    assert added.embedding.shape == (384,)
    assert added.topic_embeddings.shape == (3, 384)


def test_memory_without_topics_has_empty_topic_embeddings(conn):
    assert add(conn).topic_embeddings.shape == (0, 384)


def test_update_overwrites_text_reembeds_and_adds_a_source(conn):
    original = add(conn, text="Open 7am-3pm, Tue-Sun", source=("c12", 1))
    later = NOW + timedelta(days=3)

    old, updated = store.update_memory(
        conn, "u1", original.id, text="Open 8am-4pm, Wed-Sun", source=("c23", 0), now=later
    )

    assert old == "Open 7am-3pm, Tue-Sun"
    assert updated.text == "Open 8am-4pm, Wed-Sun"
    assert (updated.created_at, updated.updated_at) == (NOW, later)
    assert updated.sources == [("c12", 1), ("c23", 0)]
    assert not np.array_equal(updated.embedding, original.embedding)
    assert store.list_memories(conn, "u1", later) == [updated]


def test_update_keeps_topics_and_expiry_unless_given(conn):
    expires = NOW + timedelta(days=30)
    original = add(conn, sensitive="health", topics=["diabetes", "food"], expires_at=expires)

    _, kept = store.update_memory(conn, "u1", original.id, text="x", source=("c20", 0), now=NOW)
    assert (kept.topics, kept.expires_at) == (["diabetes", "food"], expires)
    assert np.array_equal(kept.topic_embeddings, original.topic_embeddings)

    later = expires + timedelta(days=7)
    _, changed = store.update_memory(
        conn,
        "u1",
        original.id,
        text="y",
        source=("c20", 1),
        now=NOW,
        topics=["insulin"],
        expires_at=later,
    )
    assert (changed.topics, changed.expires_at) == (["insulin"], later)
    assert changed.topic_embeddings.shape == (1, 384)


def test_delete_returns_the_rows_and_writes_markers(conn):
    kept = add(conn, text="Sister is Leela", source=("c07", 0))
    gone = add(conn, text="Looking for a new job", source=("c13", 0))
    store.update_memory(conn, "u1", gone.id, text="Interviewing", source=("c13", 4), now=NOW)

    removed = store.delete_memories(conn, "u1", [gone.id])

    assert [(m.id, m.text) for m in removed] == [(gone.id, "Interviewing")]
    assert store.list_memories(conn, "u1", NOW) == [kept]
    assert store.forgotten_sources(conn, "u1") == [("c13", 0), ("c13", 4)]
    assert store.is_forgotten(conn, "u1", "c13", 4)
    assert not store.is_forgotten(conn, "u1", "c07", 0)
    assert conn.execute("SELECT count(*) FROM memory_sources").fetchone()[0] == 1


def test_delete_of_unknown_id_removes_nothing(conn):
    add(conn)
    assert store.delete_memories(conn, "u1", [999]) == []
    assert len(store.list_memories(conn, "u1", NOW)) == 1
    assert store.forgotten_sources(conn, "u1") == []


def test_delete_is_one_transaction(conn):
    gone = add(conn, source=("c13", 0))
    conn.execute(
        "CREATE TRIGGER fail BEFORE DELETE ON memories BEGIN SELECT RAISE(ABORT, 'boom'); END"
    )

    with pytest.raises(Exception, match="boom"):
        store.delete_memories(conn, "u1", [gone.id])

    assert store.forgotten_sources(conn, "u1") == []
    assert store.list_memories(conn, "u1", NOW)[0].sources == [("c13", 0)]


def test_ids_are_not_reused_after_a_delete(conn):
    first = add(conn)
    store.delete_memories(conn, "u1", [first.id])
    assert add(conn).id > first.id


def test_delete_by_conversation(conn):
    kept = add(conn, text="Studies physics", source=("c03", 0))
    add(conn, text="Fees are a worry", source=("c16", 1))
    add(conn, "u2", text="Someone else's", source=("c16", 1))

    removed = store.delete_by_conversation(conn, "u1", "c16")

    assert [m.text for m in removed] == ["Fees are a worry"]
    assert store.list_memories(conn, "u1", NOW) == [kept]
    assert store.forgotten_sources(conn, "u1") == [("c16", 1)]
    assert len(store.list_memories(conn, "u2", NOW)) == 1


def test_purge_expired_removes_rows_past_expires_at(conn):
    """Spec test T7 at store level."""
    expires = datetime(2026, 12, 12, tzinfo=UTC) + timedelta(days=7)
    leela = add(conn, text="Sister is Leela", source=("c07", 0))
    add(conn, text="Sister's wedding is 12 Dec in Jaipur", expires_at=expires, source=("c07", 0))
    add(conn, "u2", text="Other user's exam", expires_at=expires)

    assert store.purge_expired(conn, "u1", expires) == 0
    assert store.purge_expired(conn, "u1", datetime(2026, 12, 20, tzinfo=UTC)) == 1

    assert store.list_memories(conn, "u1", expires) == [leela]
    assert len(store.list_memories(conn, "u2", expires)) == 1


def test_expiry_leaves_no_marker(conn):
    # A marker would stop "sister Leela", stated in the same message, from being learned again.
    add(conn, expires_at=NOW, source=("c07", 0))
    store.purge_expired(conn, "u1", NOW + timedelta(seconds=1))
    assert store.forgotten_sources(conn, "u1") == []
    assert conn.execute("SELECT count(*) FROM memory_sources").fetchone()[0] == 0


def test_list_purges_expired_first(conn):
    add(conn, expires_at=NOW)
    assert store.list_memories(conn, "u1", NOW + timedelta(seconds=1)) == []
    assert conn.execute("SELECT count(*) FROM memories").fetchone()[0] == 0


def test_expiry_compares_instants_across_timezones(conn):
    ist = datetime.fromisoformat("2026-12-20T02:00:00+05:30")  # 19 Dec 20:30 UTC
    add(conn, expires_at=ist)
    assert store.purge_expired(conn, "u1", datetime(2026, 12, 19, 21, 0, tzinfo=UTC)) == 1


def test_one_user_cannot_read_update_or_delete_another_users_row(conn):
    mine = add(conn, "u1", text="Lives in Pune", source=("c19", 0))

    assert store.list_memories(conn, "u2", NOW) == []
    with pytest.raises(LookupError):
        store.update_memory(conn, "u2", mine.id, text="hacked", source=("c99", 0), now=NOW)
    assert store.delete_memories(conn, "u2", [mine.id]) == []
    assert store.delete_by_conversation(conn, "u2", "c19") == []
    assert store.purge_expired(conn, "u2", NOW + timedelta(days=9999)) == 0

    assert store.list_memories(conn, "u1", NOW) == [mine]
    assert store.forgotten_sources(conn, "u1") == store.forgotten_sources(conn, "u2") == []


def test_markers_and_exclusions_are_per_user(conn):
    gone = add(conn, "u1", source=("c13", 0))
    store.delete_memories(conn, "u1", [gone.id])
    store.exclude_conversation(conn, "u1", "c16")
    store.exclude_conversation(conn, "u1", "c16")

    assert store.is_excluded(conn, "u1", "c16")
    assert not store.is_excluded(conn, "u2", "c16")
    assert not store.is_excluded(conn, "u1", "c17")
    assert not store.is_forgotten(conn, "u2", "c13", 0)
    assert store.forgotten_sources(conn, "u2") == []


def test_deleted_content_is_absent_from_the_db_and_wal_bytes(conn, db_path):
    """Spec test T11 at store level."""
    kept = add(conn, text="Sister is Leela", source=("c07", 0))
    gone = add(
        conn,
        text="Has type 2 diabetes",
        sensitive="health",
        topics=["bloodsugar", "insulin"],
        source=("conv-zebra", 3),
    )
    vectors = chunks(gone.embedding) + chunks(gone.topic_embeddings)
    before = file_bytes(db_path)
    assert all(needle in before for needle in [b"type 2 diabetes", b"bloodsugar", b"conv-zebra"])
    assert sum(chunk in before for chunk in vectors) > len(vectors) - 10

    store.delete_memories(conn, "u1", [gone.id])

    after = file_bytes(db_path)
    for needle in [b"type 2 diabetes", b"bloodsugar", b"insulin", *vectors]:
        assert needle not in after
    assert b"conv-zebra" in after  # the marker
    assert b"Sister is Leela" in after
    assert store.list_memories(conn, "u1", NOW) == [kept]


def test_overwritten_and_expired_content_is_absent_from_the_bytes(conn, db_path):
    hours = add(conn, text="Open 7am-3pm, Tue-Sun", topics=["openinghours"])
    add(conn, text="Exam on 15 Dec", expires_at=NOW)

    store.update_memory(
        conn, "u1", hours.id, text="Open 8am-4pm", source=("c23", 0), now=NOW, topics=["hours"]
    )
    store.purge_expired(conn, "u1", NOW + timedelta(days=1))

    after = file_bytes(db_path)
    old_vectors = chunks(hours.embedding) + chunks(hours.topic_embeddings)
    for needle in [b"7am-3pm", b"openinghours", b"Exam on 15 Dec", *old_vectors]:
        assert needle not in after
    assert b"Open 8am-4pm" in after


def test_a_second_connection_sees_a_delete_and_no_residue_stays(conn, db_path):
    other = db.connect(db_path)
    gone = add(conn, text="Looking for a new job")
    assert len(store.list_memories(other, "u1", NOW)) == 1

    store.delete_memories(conn, "u1", [gone.id])

    assert store.list_memories(other, "u1", NOW) == []
    assert b"new job" not in file_bytes(db_path)
    other.close()


def test_a_forget_with_a_reader_open_commits_warns_and_the_next_write_scrubs(conn, db_path, caplog):
    """the delete has committed, so it must not raise. The truncate waits briefly, not
    for the 5 s busy timeout, and the next write retries it."""
    other = db.connect(db_path)
    gone = add(conn, text="Looking for a new job")
    add(conn)
    add(conn)
    reader = other.execute("SELECT * FROM memories")
    reader.fetchone()

    started = time.monotonic()
    removed = store.delete_memories(conn, "u1", [gone.id])
    assert time.monotonic() - started < 1
    assert [m.id for m in removed] == [gone.id]
    assert "WAL not truncated" in caplog.text
    assert b"new job" in file_bytes(db_path)
    assert len(store.list_memories(conn, "u1", NOW)) == 2

    reader.close()
    add(conn)
    assert b"new job" not in file_bytes(db_path)
    other.close()
