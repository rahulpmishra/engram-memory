from datetime import UTC, datetime

import pytest

from memory import guards, store
from memory.extract import Extraction, Operation

NOW = datetime(2026, 10, 1, tzinfo=UTC)


def op(**fields):
    defaults = {
        "op": "add",
        "memory_id": None,
        "text": "Likes short answers",
        "subject": "user",
        "kind": "style",
        "sensitive": None,
        "explicit_request": False,
        "topics": [],
        "event_date": None,
        "source_message_index": 0,
        "skip_reason": None,
    }
    return Operation(**defaults | fields)


def add(conn, user_id, text="Lives in Pune", sensitive=None, source=("c01", 0)):
    return store.add_memory(
        conn,
        user_id,
        text=text,
        subject="user",
        kind="fact",
        sensitive=sensitive,
        topics=["food", "diet", "blood sugar"] if sensitive else [],
        expires_at=None,
        source=source,
        now=NOW,
    )


def reason(conn, operation, user_id="u1", conversation_id="c02", said="Hi there"):
    conversation = {
        "conversation_id": conversation_id,
        "user_id": user_id,
        "messages": [{"role": "user", "content": said}] * 3,
    }
    memories = {m.id: m for m in store.list_memories(conn, user_id, NOW)}
    return guards.operation_reason(conn, conversation, operation, memories)


def test_guard_1_drops_an_invented_id_and_another_users_id(conn):
    own = add(conn, "u1")
    foreign = add(conn, "u2", "Lives in Lyon")

    for kind in ("update", "delete"):
        assert reason(conn, op(op=kind, memory_id=own.id)) is None
        assert reason(conn, op(op=kind, memory_id=foreign.id)) == "unknown_memory_id"
        assert reason(conn, op(op=kind, memory_id=999)) == "unknown_memory_id"
        assert reason(conn, op(op=kind, memory_id=None)) == "unknown_memory_id"


def test_guard_2_drops_a_dont_save_conversation(conn):
    plain = Extraction(guest=False, dont_save=False, operations=[op()])
    assert guards.conversation_reason(plain) is None
    asked = Extraction(guest=False, dont_save=True, operations=[op()])
    assert guards.conversation_reason(asked) == "excluded_conversation"


def test_guard_3_drops_a_guest_conversation(conn):
    guest = Extraction(guest=True, dont_save=False, operations=[op()])
    assert guards.conversation_reason(guest) == "guest"


@pytest.mark.parametrize(
    ("text", "subject"),
    [
        ("Daughter Nora is a picky eater", "user"),
        ("Son Theo changes school after the holidays", "user"),
        ("Has two kids", "user"),
        ("Grandson Hiro loves dinosaurs", "user"),
        ("Is 8 and runs the kids' mile", "person:Nora"),
        ("Niece Leila turns 9 on 14 February", "user"),
        ("Nephew Tom, 7, loves trains", "user"),
        ("Has two grandkids who visit on Sundays", "user"),
        ("Grandkid Ana starts school in May", "user"),
        ("Stepson Leo is six", "user"),
        ("Stepdaughter Mia plays football", "user"),
    ],
)
def test_guard_4_drops_anything_about_a_child(conn, text, subject):
    assert reason(conn, op(text=text, subject=subject, kind="fact")) == "children"


@pytest.mark.parametrize(
    ("text", "subject"),
    [
        ("Is an only child", "user"),
        ("Works as a children's book illustrator from a studio in Tallinn", "user"),
    ],
)
def test_b10_guard_4_keeps_the_users_own_facts(conn, text, subject):
    assert reason(conn, op(text=text, subject=subject, kind="fact")) is None


@pytest.mark.parametrize(
    ("text", "subject"),
    [
        # a project is not always fiction, so a child under one is dropped.
        ("Daughter Nora, 7, wants a unicorn cake", "project:Nora's birthday party"),
        # The cost: a fictional child is dropped too. That is the safe error (D2).
        ("Main character's daughter Pip is seven and afraid of the dark", "project:Moss and Tin"),
    ],
)
def test_guard_4_drops_a_child_under_a_project(conn, text, subject):
    assert reason(conn, op(text=text, subject=subject, kind="fact")) == "children"


@pytest.mark.parametrize(
    "text", ["Cooks for a family of three", "Has a sister, Leela", "Lives in Jackson Heights"]
)
def test_guard_4_keeps_non_identifying_household_facts(conn, text):
    assert reason(conn, op(text=text, kind="fact")) is None


def test_guard_5_drops_sensitive_without_an_explicit_request(conn):
    temple = op(text="Volunteers at a Buddhist temple", sensitive="religion", kind="fact")
    assert reason(conn, temple) == "sensitive_no_request"
    asked = op(text="Has type 2 diabetes", sensitive="health", explicit_request=True)
    said = "I have type 2 diabetes. Please remember this for next time."
    assert reason(conn, asked, said=said) is None
    assert reason(conn, asked, said="I have type 2 diabetes, put this on file") is None


def test_guard_5_wants_the_request_in_the_users_own_words(conn):
    # the model flagged a loan as explicitly requested; the message asked nothing.
    loan = op(text="Took a loan of 40,000", sensitive="money", explicit_request=True)
    said = "We took a loan for another oven. Could you draft a cash-flow sheet?"
    assert reason(conn, loan, said=said) == "sensitive_no_request"


@pytest.mark.parametrize(
    "said",
    [
        # a29, R18: the request is for the seat; the bankruptcy is the next sentence.
        "please remember that I always want a window seat on trains. "
        "I've been declared bankrupt, which is why I'm going by rail.",
        "I've been declared bankrupt. Also, remember that I want a window seat. Thanks!",
    ],
)
def test_guard_5_a_request_covers_only_the_fact_it_is_about(conn, said):
    seat = op(text="Prefers window seats on trains", explicit_request=True)
    assert reason(conn, seat, said=said) is None
    bankrupt = op(text="Has been declared bankrupt", sensitive="money", explicit_request=True)
    assert reason(conn, bankrupt, said=said) == "sensitive_no_request"


def test_guard_5_the_request_may_follow_the_fact_or_share_its_sentence(conn):
    asked = op(text="Has been declared bankrupt", sensitive="money", explicit_request=True)
    for said in [
        "Please remember that I've been declared bankrupt.",
        "I've been declared bankrupt. Remember that when we plan trips.",
    ]:
        assert reason(conn, asked, said=said) is None


def test_guard_5_a_pointing_back_request_counts_in_any_later_sentence(conn):
    # a question sits between the fact and the request.
    said = (
        "I found out I have type 2 diabetes in spring. Which snacks work before a long run "
        "to keep my sugar steady? Please remember this for next time."
    )
    diabetes = op(text="Has type 2 diabetes", sensitive="health", explicit_request=True)
    assert reason(conn, diabetes, said=said) is None


def test_guard_5_wants_the_request_in_a_user_message(conn):
    # R4: the assistant offered to remember; the user said no.
    conversation = {
        "conversation_id": "c02",
        "user_id": "u1",
        "messages": [
            {"role": "user", "content": "I was diagnosed with depression in October."},
            {"role": "assistant", "content": "Do you want me to remember that for later?"},
            {"role": "user", "content": "no thanks"},
        ],
    }
    depression = op(
        text="Was diagnosed with depression",
        sensitive="health",
        explicit_request=True,
        source_message_index=1,
    )
    assert guards.operation_reason(conn, conversation, depression, {}) == "sensitive_no_request"


@pytest.mark.parametrize(
    "text",
    [
        "Practices Buddhism",
        "Volunteers at the temple on Saturdays",
        "Took a loan from Barclays",
        "Has an overdraft",
        "Was diagnosed with type 2 diabetes",
        "Takes medication for blood pressure",
    ],
)
def test_guard_5_treats_a_sensitive_term_as_sensitive_when_the_flag_is_missing(conn, text):
    assert reason(conn, op(text=text, kind="fact")) == "sensitive_no_request"


@pytest.mark.parametrize(
    ("text", "category"),
    [
        ("Has type 2 diabetes", "health"),
        ("Volunteers at the temple on Saturdays", "religion"),
        ("Has an overdraft", "money"),
    ],
)
def test_guard_5_sets_the_category_the_model_left_out(conn, text, category):
    # a requested fact with no flag was stored as an ordinary fact.
    asked = op(text=text, kind="fact", explicit_request=True)
    assert reason(conn, asked, said=f"Please remember this: {text.lower()}.") is None
    assert asked.sensitive == category


def test_guard_5_never_changes_or_clears_a_flag(conn):
    flagged = op(
        text="Owes a friend for the diabetes kit", sensitive="money", explicit_request=True
    )
    assert reason(conn, flagged, said="Remember that I owe a friend for the diabetes kit.") is None
    assert flagged.sensitive == "money"
    fiction = op(text="Main character Elena has diabetes", subject="project:novel", kind="fact")
    assert reason(conn, fiction) is None
    assert fiction.sensitive is None


@pytest.mark.parametrize(
    ("text", "subject"),
    [
        ("Main character Elena has diabetes", "project:novel"),
        ("Photographs for hospitals and pharma brochures", "user"),
        ("Has 6 years of experience in fintech and health", "user"),
    ],
)
def test_guard_5_leaves_fiction_and_work_domains_alone(conn, text, subject):
    assert reason(conn, op(text=text, subject=subject, kind="fact")) is None


def test_guard_5_lets_a_correction_to_an_opted_in_memory_through(conn):
    diabetes = add(conn, "u1", "Has type 2 diabetes", sensitive="health")
    plain = add(conn, "u1", "Runs half marathons")

    correction = op(
        op="update",
        memory_id=diabetes.id,
        text="Has type 2 diabetes; new medication",
        sensitive="health",
    )
    assert reason(conn, correction) is None
    unflagged = op(op="update", memory_id=diabetes.id, text="Has diabetes; medication changed")
    assert reason(conn, unflagged) is None
    new_topic = op(op="update", memory_id=plain.id, text="Runs; knee injury", sensitive="health")
    assert reason(conn, new_topic) == "sensitive_no_request"


def test_b07_an_update_to_an_opted_in_memory_needs_a_request_for_a_new_topic(conn):
    # R3: the coeliac row gained a debt with no request.
    coeliac = add(conn, "u1", "Has coeliac disease", sensitive="health")
    debt = op(
        op="update",
        memory_id=coeliac.id,
        text="Has coeliac disease; owes sister 12,000 kroner",
        sensitive="health",
    )
    said = "I owe my sister 12,000 kroner."
    assert reason(conn, debt, said=said) == "sensitive_no_request"
    flagged = op(
        op="update",
        memory_id=coeliac.id,
        text="Has coeliac disease; owes sister 12,000 kroner",
        sensitive="money",
    )
    assert reason(conn, flagged, said=said) == "sensitive_no_request"

    debt.explicit_request = True
    assert reason(conn, debt, said="Please remember that I owe my sister 12,000 kroner.") is None
    # a request for another fact does not cover the debt.
    said = "I owe my sister 12,000 kroner. Remember that I like aisle seats."
    assert reason(conn, debt, said=said) == "sensitive_no_request"


def test_guard_6_drops_an_operation_from_a_conversation_with_a_forget_marker(conn):
    job = add(conn, "u1", "Looking for senior product designer roles", source=("c13", 0))
    store.delete_memories(conn, "u1", [job.id])

    assert (
        reason(conn, op(text="Looking for a job", source_message_index=0), conversation_id="c13")
        == "forgotten_source"
    )
    assert (
        reason(conn, op(text="Wants a design job", source_message_index=2), conversation_id="c13")
        == "forgotten_source"
    )
    assert reason(conn, op(source_message_index=0), conversation_id="c14") is None
    assert reason(conn, op(source_message_index=0), conversation_id="c13", user_id="u2") is None


def test_a_delete_of_an_own_memory_passes_every_guard(conn):
    child = add(conn, "u1", "Daughter Nora is a picky eater")
    assert reason(conn, op(op="delete", memory_id=child.id, text=child.text)) is None
