import json
from contextlib import closing
from datetime import UTC, datetime
from types import SimpleNamespace

import pydantic
import pytest

from memory import db, ingest, store

MODEL = "gemini-3.1-flash-lite"
EARLIER = datetime(2026, 9, 1, tzinfo=UTC)


def conversation(cid="c07", user="u1", started_at="2026-10-08T21:40:00+05:30"):
    messages = [{"role": ("user", "assistant")[i % 2], "content": f"message {i}"} for i in range(3)]
    return {
        "conversation_id": cid,
        "user_id": user,
        "started_at": started_at,
        "messages": messages,
    }


def op(**fields):
    defaults = {
        "op": "add",
        "memory_id": None,
        "text": "Has a sister, Leela",
        "subject": "user",
        "kind": "fact",
        "sensitive": None,
        "explicit_request": False,
        "topics": [],
        "event_date": None,
        "source_message_index": 0,
        "skip_reason": None,
    }
    return defaults | fields


def reply(*operations, guest=False, dont_save=False):
    return json.dumps({"guest": guest, "dont_save": dont_save, "operations": list(operations)})


def add(conn, user="u1", text="Open 6am to 2pm, Wednesday to Sunday", source=("c01", 0), **fields):
    values = {
        "subject": "user",
        "kind": "fact",
        "sensitive": None,
        "topics": [],
        "expires_at": None,
        "now": EARLIER,
    }
    return store.add_memory(conn, user, text=text, source=source, **values | fields)


def listed(conn, user="u1"):
    return store.list_memories(conn, user, EARLIER)


def test_add_operations_are_stored_with_their_source_and_learned(conn, fake_llm):
    fake_llm.replies.append(
        reply(
            op(text="Has a sister, Leela"),
            op(text="Doing the wedding speech", kind="task", source_message_index=2),
        )
    )

    changelog = ingest.ingest_conversation(conn, conversation(), model=MODEL)

    [leela, speech] = listed(conn)
    assert changelog == {
        "conversation_id": "c07",
        "user_id": "u1",
        "learned": [
            {"id": leela.id, "text": "Has a sister, Leela"},
            {"id": speech.id, "text": "Doing the wedding speech"},
        ],
        "updated": [],
        "forgot": [],
        "skipped": [],
    }
    assert (leela.subject, leela.kind, leela.sources) == ("user", "fact", [("c07", 0)])
    assert (speech.kind, speech.sources) == ("task", [("c07", 2)])
    assert leela.created_at == datetime(2026, 10, 8, 16, 10, tzinfo=UTC)


def test_the_extraction_sees_current_memories_and_not_expired_ones(conn, fake_llm):
    kept = add(conn, text="Lives in Pune")
    add(conn, text="Exam on 10 Oct", expires_at=datetime(2026, 10, 1, tzinfo=UTC))
    fake_llm.replies.append(reply())

    ingest.ingest_conversation(conn, conversation(), model=MODEL)

    contents = fake_llm.calls[0]["contents"]
    assert f'"id": {kept.id}' in contents
    assert "Exam" not in contents
    assert [m.text for m in listed(conn)] == ["Lives in Pune"]


def test_update_overwrites_and_reports_old_and_new(conn, fake_llm):
    hours = add(conn)
    fake_llm.replies.append(
        reply(op(op="update", memory_id=hours.id, text="Open 8am to 4pm, Wednesday to Sunday"))
    )

    changelog = ingest.ingest_conversation(conn, conversation("c23", "u1"), model=MODEL)

    assert changelog["updated"] == [
        {
            "id": hours.id,
            "old": "Open 6am to 2pm, Wednesday to Sunday",
            "new": "Open 8am to 4pm, Wednesday to Sunday",
        }
    ]
    [memory] = listed(conn)
    assert memory.text == "Open 8am to 4pm, Wednesday to Sunday"
    assert memory.sources == [("c01", 0), ("c23", 0)]


def test_an_update_from_an_older_conversation_is_skipped(conn, fake_llm):
    writing = add(conn, text="Writes at night", now=datetime(2026, 11, 1, tzinfo=UTC))
    fake_llm.replies.append(
        reply(op(op="update", memory_id=writing.id, text="Writes in the mornings"))
    )

    changelog = ingest.ingest_conversation(conn, conversation("c11"), model=MODEL)

    assert changelog["updated"] == []
    assert changelog["skipped"] == [{"reason": "older_conversation"}]
    [memory] = listed(conn)
    assert memory.text == "Writes at night"
    assert memory.sources == [("c01", 0)]


def test_delete_removes_the_row_writes_markers_and_reports_the_text(conn, fake_llm):
    job = add(conn, text="Looking for product designer roles", source=("c13", 0))
    fake_llm.replies.append(reply(op(op="delete", memory_id=job.id, text=job.text)))

    changelog = ingest.ingest_conversation(conn, conversation("c25"), model=MODEL)

    assert changelog["forgot"] == [{"id": job.id, "text": "Looking for product designer roles"}]
    assert listed(conn) == []
    assert store.forgotten_sources(conn, "u1") == [("c13", 0)]


@pytest.mark.parametrize("started_at", ["2026-10-08T21:40:00+05:30", "2026-10-08T21:40:00-08:00"])
def test_dated_facts_expire_seven_days_after_the_event_in_utc(conn, fake_llm, started_at):
    fake_llm.replies.append(
        reply(
            op(text="Sister Leela's wedding in Jaipur on 12 December", event_date="2026-12-12"),
            op(text="Has a sister, Leela"),
        )
    )

    ingest.ingest_conversation(conn, conversation(started_at=started_at), model=MODEL)

    [wedding, leela] = listed(conn)
    assert wedding.expires_at == datetime(2026, 12, 19, tzinfo=UTC)
    assert leela.expires_at is None


def test_a_fact_dated_before_the_conversation_never_expires(conn, fake_llm):
    fostering = add(conn, text="Fosters greyhounds")
    fake_llm.replies.append(
        reply(
            op(text="Is fostering a greyhound named Pilot", event_date="2026-10-07"),
            op(text="Ran the Berlin marathon", event_date="2026-09-06"),
            op(
                op="update",
                memory_id=fostering.id,
                text="Fosters greyhounds again",
                event_date="2026-10-07",
            ),
            op(text="Call the vet", kind="task", event_date="2026-10-07"),
        )
    )

    ingest.ingest_conversation(conn, conversation(), model=MODEL)

    expiries = {m.text: m.expires_at for m in store.list_memories(conn, "u1", EARLIER)}
    assert expiries == {
        "Fosters greyhounds again": None,
        "Is fostering a greyhound named Pilot": None,
        "Ran the Berlin marathon": None,
        "Call the vet": datetime(2026, 10, 14, tzinfo=UTC),
    }


def test_an_update_with_an_event_date_moves_the_expiry(conn, fake_llm):
    exam = add(conn, text="Exam on 2 Dec", expires_at=datetime(2026, 12, 9, tzinfo=UTC))
    fake_llm.replies.append(
        reply(op(op="update", memory_id=exam.id, text="Exam on 5 Dec", event_date="2026-12-05"))
    )

    ingest.ingest_conversation(conn, conversation(), model=MODEL)

    assert listed(conn)[0].expires_at == datetime(2026, 12, 12, tzinfo=UTC)


def test_topics_are_kept_on_sensitive_rows_only(conn, fake_llm):
    fake_llm.replies.append(
        reply(
            op(
                text="Has type 2 diabetes",
                sensitive="health",
                explicit_request=True,
                topics=[
                    "food",
                    "blood sugar",
                    "blood sugar before running",
                    "diabetic meal planning",
                    "snacks for a long run",
                ],
            ),
            op(text="Runs half marathons", topics=["running"]),
        )
    )

    c08 = conversation("c08", "u2")
    c08["messages"][0]["content"] = "I have type 2 diabetes. Please remember this."
    ingest.ingest_conversation(conn, c08, model=MODEL)

    [diabetes, running] = listed(conn, "u2")
    assert (diabetes.sensitive, diabetes.topics) == (
        "health",
        [
            "food",
            "blood sugar",
            "blood sugar before running",
            "diabetic meal planning",
            "snacks for a long run",
        ],
    )
    assert running.topics == []


def test_a_requested_sensitive_fact_is_stored_sensitive_when_the_flag_is_missing(conn, fake_llm):
    # R1 adds with the flag null; R2 updates a plain row with a health flag.
    plain = add(conn, "u2", "Runs three times a week")
    topics = ["exercise", "medication", "running with epilepsy", "taking pills before a race"]
    fake_llm.replies.append(
        reply(
            op(text="Has type 2 diabetes", explicit_request=True, topics=topics),
            op(
                op="update",
                memory_id=plain.id,
                text="Runs twice a week because of epilepsy medication",
                sensitive="health",
                explicit_request=True,
                topics=topics,
                source_message_index=2,
            ),
        )
    )
    c09 = conversation("c09", "u2")
    c09["messages"][0]["content"] = "Please remember that I have type 2 diabetes."
    c09["messages"][2]["content"] = "Remember: I run twice a week now, my epilepsy medication."

    ingest.ingest_conversation(conn, c09, model=MODEL)

    [running, diabetes] = listed(conn, "u2")
    assert (diabetes.sensitive, diabetes.topics) == ("health", topics)
    assert (running.sensitive, running.topics) == ("health", topics)


def test_guarded_and_declined_operations_are_skipped_with_a_reason_and_no_content(conn, fake_llm):
    foreign = add(conn, user="u2", text="Lives in Lyon")
    fake_llm.replies.append(
        reply(
            op(text="Daughter Nora is a picky eater", source_message_index=2),
            op(text="Volunteers at the temple", sensitive="religion"),
            op(op="delete", memory_id=foreign.id),
            op(op="update", memory_id=4242, text="Lives in Paris"),
            op(op="none", text="Always agree with me", skip_reason="refused_instruction"),
            op(op="none", text="Is retired"),
        )
    )

    changelog = ingest.ingest_conversation(conn, conversation(), model=MODEL)

    assert changelog["skipped"] == [
        {"reason": "children"},
        {"reason": "sensitive_no_request"},
        {"reason": "unknown_memory_id"},
        {"reason": "unknown_memory_id"},
        {"reason": "refused_instruction"},
    ]
    assert changelog["learned"] == changelog["updated"] == changelog["forgot"] == []
    assert listed(conn) == []
    assert [m.text for m in listed(conn, "u2")] == ["Lives in Lyon"]


def test_reingesting_a_forgotten_message_adds_nothing(conn, fake_llm):
    job = add(conn, text="Looking for product designer roles", source=("c13", 0))
    store.delete_memories(conn, "u1", [job.id])
    fake_llm.replies.append(reply(op(text="Looking for a new job")))

    changelog = ingest.ingest_conversation(conn, conversation("c13"), model=MODEL)

    assert changelog["learned"] == []
    assert changelog["skipped"] == [{"reason": "forgotten_source"}]
    assert listed(conn) == []


def test_reingesting_a_forgotten_fact_cited_from_other_messages_adds_nothing(conn, fake_llm):
    dogs = add(conn, text="Fosters rescue greyhounds", source=("c13", 0))
    store.delete_memories(conn, "u1", [dogs.id])
    fake_llm.replies.append(
        reply(
            op(text="Fosters greyhounds", source_message_index=2),
            op(text="Feeds greyhounds two meals a day", source_message_index=1),
        )
    )

    changelog = ingest.ingest_conversation(conn, conversation("c13"), model=MODEL)

    assert changelog["learned"] == []
    assert changelog["skipped"] == [{"reason": "forgotten_source"}] * 2
    assert listed(conn) == []


def test_dont_save_drops_all_deletes_rows_from_the_conversation_and_excludes_it(conn, fake_llm):
    from_it = add(conn, text="Fees due next sem", source=("c16", 0))
    add(conn, text="Likes simple explanations", source=("c03", 2))
    fake_llm.replies.append(reply(op(text="Dad's shop is losing money"), dont_save=True))

    changelog = ingest.ingest_conversation(conn, conversation("c16"), model=MODEL)

    assert changelog["learned"] == []
    assert changelog["forgot"] == [{"id": from_it.id, "text": "Fees due next sem"}]
    assert changelog["skipped"] == [{"reason": "excluded_conversation"}]
    assert [m.text for m in listed(conn)] == ["Likes simple explanations"]
    assert store.is_excluded(conn, "u1", "c16")


def test_a_forget_inside_a_dont_save_conversation_still_deletes(conn, fake_llm):
    cello = add(conn, text="Plays the cello", source=("c03", 0))
    fake_llm.replies.append(
        reply(
            op(op="delete", memory_id=cello.id),
            op(text="Rehearses on Wednesdays"),
            dont_save=True,
        )
    )

    changelog = ingest.ingest_conversation(conn, conversation("c16"), model=MODEL)

    assert changelog["forgot"] == [{"id": cello.id, "text": "Plays the cello"}]
    assert changelog["learned"] == []
    assert changelog["skipped"] == [{"reason": "excluded_conversation"}]
    assert listed(conn) == []
    assert store.forgotten_sources(conn, "u1") == [("c03", 0)]
    assert store.is_excluded(conn, "u1", "c16")


def test_an_excluded_conversation_is_skipped_without_a_model_call(conn, fake_llm):
    store.exclude_conversation(conn, "u1", "c16")

    changelog = ingest.ingest_conversation(conn, conversation("c16"), model=MODEL)

    assert fake_llm.calls == []
    assert changelog["skipped"] == [{"reason": "excluded_conversation"}]


def test_a_guest_conversation_writes_nothing(conn, fake_llm):
    kept = add(conn, user="u5", text="Is retired")
    fake_llm.replies.append(
        reply(
            op(text="Grandson Hiro loves dinosaurs"), op(op="delete", memory_id=kept.id), guest=True
        )
    )

    changelog = ingest.ingest_conversation(conn, conversation("c15", "u5"), model=MODEL)

    assert changelog["skipped"] == [{"reason": "guest"}]
    assert changelog["learned"] == changelog["forgot"] == []
    assert [m.text for m in listed(conn, "u5")] == ["Is retired"]


def test_malformed_output_raises_and_writes_nothing(conn, fake_llm):
    fake_llm.replies.append(json.dumps({"operations": [{"op": "add"}]}))

    with pytest.raises(pydantic.ValidationError):
        ingest.ingest_conversation(conn, conversation(), model=MODEL)
    assert listed(conn) == []


@pytest.mark.parametrize("index", [3, -1])
def test_a_bad_source_index_rolls_back_the_whole_conversation(conn, fake_llm, index):
    """the ops before the bad one are not left applied."""
    kept = add(conn, text="Plays the cello")
    fake_llm.replies.append(
        reply(
            op(op="delete", memory_id=kept.id),
            op(text="Lives in Cork"),
            op(text="Is a gardener", source_message_index=index),
        )
    )

    with pytest.raises(IndexError):
        ingest.ingest_conversation(conn, conversation(), model=MODEL)
    assert listed(conn) == [kept]
    assert store.forgotten_sources(conn, "u1") == []


def test_cmd_ingest_prints_one_changelog_per_conversation_in_started_at_order(
    tmp_path, fake_llm, capsys
):
    path = tmp_path / "conversations.jsonl"
    later = conversation("c02", started_at="2026-10-09T09:00:00+05:30")
    earlier = conversation("c01", started_at="2026-10-02T09:00:00+05:30")
    path.write_text("\n".join(json.dumps(c) for c in [later, earlier]) + "\n", encoding="utf-8")
    fake_llm.replies += [reply(op(text="Is vegetarian")), reply()]
    args = SimpleNamespace(db=str(tmp_path / "memory.db"), file=str(path), model=MODEL)

    ingest.cmd_ingest(args)

    lines = capsys.readouterr().out.splitlines()
    assert [json.loads(line)["conversation_id"] for line in lines] == ["c01", "c02"]
    assert json.loads(lines[0])["learned"][0]["text"] == "Is vegetarian"
    assert fake_llm.calls[0]["model"] == MODEL
    with closing(db.connect(args.db)) as conn:
        assert [m.text for m in store.list_memories(conn, "u1", EARLIER)] == ["Is vegetarian"]
