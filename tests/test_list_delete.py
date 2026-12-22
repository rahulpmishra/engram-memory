"""Spec test T8: `memory list` and `memory delete`."""

import sys
from datetime import UTC, datetime, timedelta

import pytest

from memory import cli, db, store

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)


def add(conn, user_id="u6", **overrides):
    fields = {
        "text": "Prefers bullet points",
        "subject": "user",
        "kind": "style",
        "sensitive": None,
        "topics": [],
        "expires_at": None,
        "source": ("c06", 0),
        "now": NOW,
    }
    return store.add_memory(conn, user_id, **(fields | overrides))


@pytest.fixture
def seeded(db_path):
    conn = db.connect(db_path)
    add(conn)
    exam = add(
        conn,
        text="Exams on 15 Jan 2099",
        kind="task",
        expires_at=datetime(2099, 1, 22, tzinfo=UTC),
        source=("c10", 2),
    )
    store.update_memory(
        conn, "u6", exam.id, text="Exams on 16 Jan 2099", source=("c11", 1), now=NOW
    )
    add(conn, "u1", text="Is vegetarian", kind="fact", source=("c01", 0))
    yield conn
    conn.close()


def run(monkeypatch, capsys, db_path, *argv):
    monkeypatch.setattr(sys, "argv", ["memory", "--db", str(db_path), *argv])
    cli.main()
    return capsys.readouterr().out


def test_list_prints_every_field_of_every_row_and_equals_the_store(
    seeded, db_path, monkeypatch, capsys
):
    out = run(monkeypatch, capsys, db_path, "list", "--user", "u6")

    lines = out.strip().splitlines()
    memories = store.list_memories(seeded, "u6", datetime.now(UTC))
    assert len(lines) == len(memories) == 2
    for line, memory in zip(lines, memories, strict=True):
        assert line.split()[0] == str(memory.id)
        for field in [memory.text, memory.subject, memory.created_at.date().isoformat()]:
            assert field in line
        for conversation_id, _ in memory.sources:
            assert conversation_id in line
    assert "never" in lines[0]
    assert "2099-01-22" in lines[1]
    assert "c10" in lines[1] and "c11" in lines[1]
    assert "vegetarian" not in out


def test_list_of_a_user_with_nothing_says_so(seeded, db_path, monkeypatch, capsys):
    assert run(monkeypatch, capsys, db_path, "list", "--user", "u9") == "nothing stored\n"


def test_list_hides_expired_rows(db_path, monkeypatch, capsys):
    conn = db.connect(db_path)
    past = datetime.now(UTC) - timedelta(days=30)
    add(conn, text="Wedding on Saturday", kind="task", expires_at=past, now=past)
    conn.close()

    assert "Wedding" not in run(monkeypatch, capsys, db_path, "list", "--user", "u6")


def test_delete_removes_the_row_writes_markers_and_prints_the_text(
    seeded, db_path, monkeypatch, capsys
):
    exam = store.list_memories(seeded, "u6", NOW)[1]

    out = run(monkeypatch, capsys, db_path, "delete", "--user", "u6", str(exam.id))

    assert "Exams on 16 Jan 2099" in out
    assert exam.id not in [m.id for m in store.list_memories(seeded, "u6", NOW)]
    assert store.forgotten_sources(seeded, "u6") == [("c10", 2), ("c11", 1)]


def test_delete_of_another_users_or_unknown_id_prints_nothing_stored(
    seeded, db_path, monkeypatch, capsys
):
    theirs = store.list_memories(seeded, "u1", NOW)[0]

    for memory_id in [theirs.id, 999]:
        out = run(monkeypatch, capsys, db_path, "delete", "--user", "u6", str(memory_id))
        assert out == "nothing stored\n"
