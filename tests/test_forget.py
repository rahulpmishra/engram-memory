from datetime import UTC, datetime

from memory import db, store
from memory.forget import forget

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)


def add(conn, user_id="u5", **overrides):
    fields = {
        "text": "Is looking for a new job",
        "subject": "user",
        "kind": "fact",
        "sensitive": None,
        "topics": [],
        "expires_at": None,
        "source": ("c21", 0),
        "now": NOW,
    }
    return store.add_memory(conn, user_id, **(fields | overrides))


def file_bytes(db_path):
    wal = db_path.with_name(db_path.name + "-wal")
    return db_path.read_bytes() + (wal.read_bytes() if wal.exists() else b"")


def test_forget_removes_the_rows_writes_markers_and_returns_the_texts(conn):
    """Spec test T6: rows gone, markers written."""
    job = add(conn, text="Is looking for a new job", source=("c21", 0))
    speech = add(conn, text="Is giving a speech on Friday", source=("c22", 2))
    kept = add(conn, text="Is a product designer", source=("c21", 1))
    store.update_memory(
        conn, "u5", job.id, text="Interviews at two firms", source=("c24", 3), now=NOW
    )

    removed = forget(conn, "u5", [job.id, speech.id])

    assert [m.text for m in removed] == ["Interviews at two firms", "Is giving a speech on Friday"]
    assert store.list_memories(conn, "u5", NOW) == [kept]
    assert store.forgotten_sources(conn, "u5") == [("c21", 0), ("c22", 2), ("c24", 3)]


def test_forget_of_another_users_or_invented_ids_removes_nothing(conn):
    theirs = add(conn, user_id="u1")
    mine = add(conn)

    assert forget(conn, "u5", [theirs.id, 999]) == []
    assert forget(conn, "u5", []) == []

    assert store.list_memories(conn, "u1", NOW) == [theirs]
    assert store.list_memories(conn, "u5", NOW) == [mine]
    assert store.forgotten_sources(conn, "u1") == []
    assert store.forgotten_sources(conn, "u5") == []


def test_markers_hold_user_conversation_and_message_index_only(conn):
    forget(conn, "u5", [add(conn).id])

    assert [tuple(row) for row in conn.execute("SELECT * FROM forgotten_sources")] == [
        ("u5", "c21", 0)
    ]


def test_forgotten_text_tags_and_embedding_are_absent_from_the_files(conn, db_path):
    """Spec test T11 through the public forget."""
    kept = add(conn, text="Sister is Leela", source=("c07", 0))
    gone = add(
        conn,
        text="Has type 2 diabetes",
        sensitive="health",
        topics=["bloodsugar", "insulin"],
        source=("conv-zebra", 3),
    )
    # 64-byte pieces: a whole vector can span two pages, so it is not contiguous on disk.
    vectors = gone.embedding.tobytes() + gone.topic_embeddings.tobytes()
    pieces = [vectors[i : i + 64] for i in range(0, len(vectors), 64)]
    before = file_bytes(db_path)
    assert b"type 2 diabetes" in before and b"bloodsugar" in before
    assert sum(piece in before for piece in pieces) > len(pieces) - 10

    forget(conn, "u5", [gone.id])

    after = file_bytes(db_path)
    for needle in [b"type 2 diabetes", b"bloodsugar", b"insulin", *pieces]:
        assert needle not in after
    assert b"Sister is Leela" in after
    assert store.list_memories(conn, "u5", NOW) == [kept]


def test_a_forget_on_one_connection_is_missing_from_a_second_one(conn, db_path):
    """Spec test T9: the second session read before the forget."""
    other = db.connect(db_path)
    gone = add(conn)
    kept = add(conn, text="Is a product designer")
    assert len(store.list_memories(other, "u5", NOW)) == 2

    forget(conn, "u5", [gone.id])

    assert store.list_memories(other, "u5", NOW) == [kept]
    other.close()
