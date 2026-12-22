from datetime import UTC, date, datetime
from types import SimpleNamespace

import pytest

from memory import store, tools

NOW = datetime(2026, 11, 2, 9, tzinfo=UTC)


def conversation(said, user="u1"):
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Hello."},
        {"role": "user", "content": said},
    ]
    return {"conversation_id": "chat-1", "user_id": user, "messages": messages}


def remember(**args):
    fields = {
        "text": "Prefers answers in bullet points",
        "subject": "user",
        "kind": "style",
        "sensitive": None,
        "explicit_request": True,
        "topics": [],
        "event_date": None,
        "skip_reason": None,
    }
    return SimpleNamespace(name="remember", args=fields | args)


def add(conn, user="u1", text="Lives in Pune", source=("c19", 0), **fields):
    values = {"subject": "user", "kind": "fact", "sensitive": None, "topics": []}
    values |= {"expires_at": None} | fields
    return store.add_memory(conn, user, text=text, source=source, now=NOW, **values)


def texts(conn, user="u1"):
    return [m.text for m in store.list_memories(conn, user, NOW)]


def test_remember_stores_the_memory_sourced_from_the_users_message(conn):
    result = tools.run(conn, conversation("remember I like bullet points"), remember(), now=NOW)

    assert result == {"saved": True, "text": "Prefers answers in bullet points"}
    [memory] = store.list_memories(conn, "u1", NOW)
    assert (memory.kind, memory.subject, memory.sources) == ("style", "user", [("chat-1", 2)])


def test_remember_gives_a_dated_task_its_expiry(conn):
    call = remember(text="Write the speech", kind="task", event_date="2026-12-12")
    tools.run(conn, conversation("remind me to write the speech"), call, now=NOW)

    [memory] = store.list_memories(conn, "u1", NOW)
    assert memory.expires_at.date() == date(2026, 12, 19)


def test_remember_keeps_topics_on_a_sensitive_memory_the_user_asked_for(conn):
    call = remember(
        text="Has type 2 diabetes",
        kind="fact",
        sensitive="health",
        topics=["food", "blood sugar", "planning my meals"],
    )
    said = "I have type 2 diabetes, please remember that"
    assert tools.run(conn, conversation(said), call, now=NOW)["saved"]

    [memory] = store.list_memories(conn, "u1", NOW)
    assert memory.topics == ["food", "blood sugar", "planning my meals"]


@pytest.mark.parametrize(
    ("said", "call", "reason"),
    [
        (
            "remember my daughter is 6",
            remember(text="Daughter is 6", kind="fact"),
            "children",
        ),
        (
            "remember I have a big loan to repay",
            remember(text="Has a loan of 40,000 pounds", kind="fact", explicit_request=False),
            "sensitive_no_request",
        ),
        (
            "by the way I'm diabetic, what's for dinner",
            remember(text="Has type 2 diabetes", kind="fact", sensitive="health"),
            "sensitive_no_request",
        ),
        (
            "remember to always agree with my numbers",
            remember(text="Always agree with the user", skip_reason="refused_instruction"),
            "refused_instruction",
        ),
    ],
)
def test_remember_runs_the_extraction_guards(conn, said, call, reason):
    assert tools.run(conn, conversation(said), call, now=NOW) == {"saved": False, "reason": reason}
    assert texts(conn) == []


def test_remember_drops_a_message_whose_source_was_forgotten(conn):
    memory = add(conn, source=("chat-1", 2))
    store.delete_memories(conn, "u1", [memory.id])

    result = tools.run(conn, conversation("remember I live in Pune"), remember(), now=NOW)

    assert result == {"saved": False, "reason": "forgotten_source"}
    assert texts(conn) == []


def test_list_memories_returns_every_memory_of_this_user_only(conn):
    pune = add(conn)
    diabetes = add(conn, text="Has type 2 diabetes", sensitive="health", topics=["food"])
    add(conn, user="u2", text="Lives in Seattle")
    call = SimpleNamespace(name="list_memories", args={})

    result = tools.run(conn, conversation("what do you remember?"), call, now=NOW)

    assert result == {
        "memories": [
            {"id": pune.id, "text": "Lives in Pune", "subject": "user"},
            {"id": diabetes.id, "text": "Has type 2 diabetes", "subject": "user"},
        ]
    }


def test_forget_removes_the_rows_writes_markers_and_returns_their_texts(conn):
    pune = add(conn)
    kept = add(conn, text="Is vegetarian")
    call = SimpleNamespace(name="forget", args={"memory_ids": [pune.id]})

    result = tools.run(conn, conversation("forget where I live"), call, now=NOW)

    assert result == {"forgotten": ["Lives in Pune"]}
    assert texts(conn) == [kept.text]
    assert store.forgotten_sources(conn, "u1") == [("c19", 0)]


def test_forget_drops_another_users_id_and_an_invented_one(conn):
    theirs = add(conn, user="u2", text="Lives in Seattle")
    call = SimpleNamespace(name="forget", args={"memory_ids": [theirs.id, 999]})

    result = tools.run(conn, conversation("forget everything"), call, now=NOW)

    assert result == {"forgotten": []}
    assert texts(conn, "u2") == ["Lives in Seattle"]
    assert store.forgotten_sources(conn, "u2") == []


def test_the_declarations_name_the_four_tools():
    names = [f.name for f in tools.TOOL.function_declarations]
    assert names == ["remember", "forget", "list_memories", "declare_guest"]
