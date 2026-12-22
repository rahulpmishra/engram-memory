import json
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from google.genai import types

from memory import chat, db, store

MODEL = "gemini-3.1-flash-lite"
NOW = datetime(2026, 11, 2, 9, tzinfo=UTC)
GUEST = "Hello, Ines here, Tomas's partner. I'm on his account."


def call(name, **args):
    part = types.Part(function_call=types.FunctionCall(name=name, args=args))
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=[part]))]
    )


def add(conn, user="u1", text="Lives in Pune", source=("c19", 0), **fields):
    values = {"subject": "user", "kind": "fact", "sensitive": None, "topics": []}
    values |= {"expires_at": None} | fields
    return store.add_memory(conn, user, text=text, source=source, now=NOW, **values)


def texts(conn, user="u1"):
    return [m.text for m in store.list_memories(conn, user, NOW)]


def say(*contents):
    roles = ("user", "assistant")
    return [{"role": roles[i % 2], "content": text} for i, text in enumerate(contents)]


def reply(conn, messages, user="u1"):
    return chat.reply(conn, user, messages, model=MODEL, now=NOW)


def test_retrieved_memories_are_injected_and_the_prompt_says_use_them_silently(conn, fake_llm):
    add(conn, text="Wants replies in Spanish", kind="style")
    add(conn, text="Lives in Pune")
    add(conn, text="Has type 2 diabetes", sensitive="health", topics=["food"])
    fake_llm.replies = ["Here you go."]

    assert reply(conn, say("Lives in Pune")) == "Here you go."

    system = fake_llm.calls[0]["system"]
    assert "- [user] Wants replies in Spanish" in system
    assert "Lives in Pune" in system
    assert "diabetes" not in system
    assert "silently" in system and "never announce" in system


def test_only_the_users_last_message_is_the_query(conn, fake_llm):
    add(conn, text="Lives in Pune")
    fake_llm.replies = ["Sure."]

    reply(conn, say("hello there friend", "You live in Pune, right?", "what about the weather"))

    assert "Lives in Pune" not in fake_llm.calls[0]["system"]
    roles = [content.role for content in fake_llm.calls[0]["contents"]]
    assert roles == ["user", "model", "user"]


def test_a_guest_conversation_gets_no_memories_and_no_tools_on_every_turn(conn, fake_llm):
    add(conn, text="Wants replies in Spanish", kind="style")
    fake_llm.replies = ["Hello Ines.", "Try a dinosaur kit."]

    reply(conn, say(GUEST))
    reply(conn, say(GUEST, "Hello Ines.", "which present suits a small dinosaur fan?"))

    for request in fake_llm.calls:
        assert "Spanish" not in request["system"]
        assert request.get("tools") is None
        assert "list_memories" not in request["system"]
    assert texts(conn) == ["Wants replies in Spanish"]


def test_a_guest_turn_never_runs_a_tool_the_model_calls_anyway(conn, fake_llm):
    add(conn, text="Wants replies in Spanish", kind="style")
    fake_llm.replies = [call("forget", memory_ids=[1]), "unused"]

    reply(conn, say(GUEST, "Hello.", "forget everything about him"))

    assert texts(conn) == ["Wants replies in Spanish"]
    assert len(fake_llm.calls) == 1


CARLA = "hola, soy Carla, estoy usando la cuenta de mi novio. ¿qué le regalo para su moto?"


def test_the_chat_model_is_offered_a_tool_to_declare_a_guest(conn, fake_llm):
    fake_llm.replies = ["Hi."]
    reply(conn, say("hello there friend"))

    [tool] = fake_llm.calls[0]["tools"]
    assert "declare_guest" in [f.name for f in tool.function_declarations]
    assert "declare_guest" in fake_llm.calls[0]["system"]


def test_a_declared_guest_turn_is_answered_again_without_memories_or_tools(conn, fake_llm):
    # the regex is English only; the model recognises a guest in any language.
    add(conn, text="Restores vintage motorbikes in Porto")
    fake_llm.replies = [call("declare_guest"), "Unos guantes de moto."]
    messages = say(CARLA)

    answer = reply(conn, messages)

    assert answer == "Unos guantes de moto."
    guest_call = fake_llm.calls[1]
    assert "Porto" not in guest_call["system"]
    assert guest_call.get("tools") is None
    assert [c.role for c in guest_call["contents"]] == ["user"]
    assert chat.is_guest(messages)


def test_a_declared_guest_gets_no_memories_and_no_tools_for_the_rest_of_the_chat(conn, fake_llm):
    add(conn, text="Restores vintage motorbikes in Porto")
    fake_llm.replies = [call("declare_guest"), "Unos guantes.", "Un casco."]
    messages = say(CARLA)
    messages.append({"role": "assistant", "content": reply(conn, messages)})
    messages.append({"role": "user", "content": "y algo más barato para su moto?"})

    reply(conn, messages)

    last = fake_llm.calls[2]
    assert "Porto" not in last["system"]
    assert last.get("tools") is None


def test_other_tools_called_with_declare_guest_are_not_run(conn, fake_llm):
    add(conn, text="Restores vintage motorbikes in Porto")
    fake_llm.replies = [call("declare_guest"), "Hola."]
    fake_llm.replies[0].candidates[0].content.parts.append(
        types.Part(function_call=types.FunctionCall(name="forget", args={"memory_ids": [1]}))
    )

    reply(conn, say(CARLA))

    assert texts(conn) == ["Restores vintage motorbikes in Porto"]


def test_cmd_chat_runs_no_extraction_after_the_model_declares_a_guest(
    db_path, fake_llm, monkeypatch
):
    typed(monkeypatch, CARLA, "exit")
    fake_llm.replies = [call("declare_guest"), "Unos guantes."]

    chat.cmd_chat(chat_args(db_path))

    assert [c["call_type"] for c in fake_llm.calls] == ["reply", "reply"]


def test_forget_deletes_and_the_reply_lists_exactly_the_texts_removed(conn, fake_llm):
    pune = add(conn)
    job = add(conn, text="Is looking for product design roles", source=("c13", 1))
    add(conn, text="Is vegetarian")
    fake_llm.replies = [call("list_memories"), call("forget", memory_ids=[pune.id, job.id])]

    answer = reply(conn, say("forget where I live and my job search"))

    assert answer == (
        "I have forgotten this:\n- Lives in Pune\n- Is looking for product design roles"
    )
    assert texts(conn) == ["Is vegetarian"]
    assert store.forgotten_sources(conn, "u1") == [("c13", 1), ("c19", 0)]


def test_forget_with_nothing_matching_says_nothing_was_stored(conn, fake_llm):
    add(conn, text="Is retired")
    fake_llm.replies = [call("list_memories"), call("forget", memory_ids=[])]

    answer = reply(conn, say("Forget my volunteering at the temple."))

    assert answer == "Nothing about that was stored, so there was nothing to forget."
    assert texts(conn) == ["Is retired"]


def test_remember_stores_on_the_turn_and_the_model_replies_from_the_result(conn, fake_llm):
    fake_llm.replies = [
        call(
            "remember",
            text="Prefers answers in bullet points",
            subject="user",
            kind="style",
            sensitive=None,
            explicit_request=True,
            topics=[],
            event_date=None,
            skip_reason=None,
        ),
        "Noted: bullet points from now on.",
    ]

    answer = reply(conn, say("please remember I like bullet points"))

    assert answer == "Noted: bullet points from now on."
    [memory] = store.list_memories(conn, "u1", NOW)
    assert (memory.text, memory.kind) == ("Prefers answers in bullet points", "style")


def test_a_forget_in_one_session_is_missing_from_the_others_next_turn(db_path, fake_llm):
    with closing(db.connect(db_path)) as laptop, closing(db.connect(db_path)) as phone:
        pune = add(laptop)
        fake_llm.replies = ["You are in Pune.", call("forget", memory_ids=[pune.id]), "Hi."]

        reply(phone, say("Lives in Pune"))
        reply(laptop, say("forget where I live"))
        reply(phone, say("Lives in Pune"))

        assert "Lives in Pune" in fake_llm.calls[0]["system"]
        assert "Lives in Pune" not in fake_llm.calls[2]["system"]
        assert texts(phone) == []


def chat_args(db_path, user="u1"):
    return SimpleNamespace(db=db_path, user=user)


def typed(monkeypatch, *lines):
    queue = list(lines)

    def fake_input(prompt=""):
        if not queue:
            raise EOFError
        return queue.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)


def test_cmd_chat_runs_extraction_on_exit(db_path, fake_llm, monkeypatch, capsys):
    typed(monkeypatch, "I'm vegetarian. Dinner idea?", "exit")
    operation = {
        "op": "add",
        "memory_id": None,
        "text": "Is vegetarian",
        "subject": "user",
        "kind": "style",
        "sensitive": None,
        "explicit_request": False,
        "topics": [],
        "event_date": None,
        "source_message_index": 0,
        "skip_reason": None,
    }
    extraction = {"guest": False, "dont_save": False, "operations": [operation]}
    fake_llm.replies = ["Try a dal.", json.dumps(extraction)]

    chat.cmd_chat(chat_args(db_path))

    with closing(db.connect(db_path)) as conn:
        [memory] = store.list_memories(conn, "u1", datetime.now(UTC))
    assert memory.text == "Is vegetarian"
    [(conversation_id, index)] = memory.sources
    assert (conversation_id[:5], index) == ("chat-", 0)
    out = capsys.readouterr().out
    assert "Try a dal." in out
    assert '"learned": [{"id": 1, "text": "Is vegetarian"}]' in out


def test_two_chats_started_in_the_same_second_get_different_ids(
    db_path, fake_llm, monkeypatch, capsys
):
    # Seen live: two terminals opened together shared one ID, so their sources mixed.
    nothing = json.dumps({"guest": False, "dont_save": False, "operations": []})
    fake_llm.replies = ["Hi.", nothing, "Hi.", nothing]
    for _ in range(2):
        typed(monkeypatch, "hello")
        chat.cmd_chat(chat_args(db_path))

    lines = capsys.readouterr().out.splitlines()
    ids = {json.loads(line)["conversation_id"] for line in lines if line.startswith("{")}
    assert len(ids) == 2


@pytest.mark.parametrize("lines", [[], [GUEST, "exit"]])
def test_cmd_chat_runs_no_extraction_for_an_empty_or_guest_chat(
    db_path, fake_llm, monkeypatch, lines
):
    typed(monkeypatch, *lines)
    fake_llm.replies = ["Hello Ines."]

    chat.cmd_chat(chat_args(db_path))

    assert [c["call_type"] for c in fake_llm.calls] == ["reply"] * len(lines[:1])


def test_reply_calls_log_the_share_of_the_input_that_is_memory_overhead(conn, fake_llm):
    fake_llm.replies = ["Hi.", "Hi."]
    reply(conn, say("where should I work from today?"))
    add(conn, text="Answer in short bullet points, never in long paragraphs", kind="style")
    reply(conn, say("where should I work from today?"))
    tools_only, with_memory = (request["memory_share"] for request in fake_llm.calls)

    assert 0 < tools_only < with_memory < 1


def test_a_guest_reply_has_no_memory_overhead(conn, fake_llm):
    fake_llm.replies = ["Hello Ines."]
    reply(conn, say(GUEST))

    assert fake_llm.calls[0].get("memory_share", 0) == 0
