import json
import socket
import statistics
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from memory import embed, llm, retrieve, store

NOW = datetime(2026, 12, 8, 10, 0, tzinfo=UTC)
ROOT = Path(__file__).parent.parent

# Tags the extractor wrote in real eval runs on 8 Dec 2026.
DIABETES = [
    "food",
    "diet",
    "exercise",
    "blood sugar",
    "managing blood sugar",
    "what to eat",
    "running with diabetes",
]
BLOOD_THINNERS = [
    "exercise",
    "medication",
    "using sharp tools",
    "woodworking safety concerns",
    "bleeding risk precautions",
]
# On those tags no T3 separates every case: T3 is set to fail towards not surfacing (D18).
MISSED = pytest.mark.xfail(strict=True, reason="scores 0.433, under T3; see docs/DESIGN.md")

# What the extractor would plausibly keep from these users' conversations.
STORES = {
    "u1": [
        ("Is vegetarian", "fact", None, []),
        ("Hates cilantro; leave it out of recipes", "style", None, []),
        ("Sister Leela has her wedding in Jaipur on 12 December", "fact", None, []),
        ("Is giving the wedding speech at Leela's wedding", "fact", None, []),
        ("Write the wedding speech", "task", None, []),
        ("Lives in Pune", "fact", None, []),
    ],
    "u2": [
        ("Is preparing for a spring half marathon", "fact", None, []),
        ("Use kilometres for running distances", "style", None, []),
        ("Has type 2 diabetes", "fact", "health", DIABETES),
        (
            "Doctor switched them from metformin to a different medication",
            "fact",
            "health",
            DIABETES,
        ),
    ],
    "u6": [
        ("Runs a bakery in Bristol called Oven & Oak", "fact", None, []),
        ("Give options as bullet points", "style", None, []),
        ("The bakery is at 14 Quay Street", "fact", None, []),
        ("The bakery is open 9am to 5pm, closed on Mondays", "fact", None, []),
    ],
    "s1": [
        ("Makes chopping boards and spoons at home", "fact", None, []),
        ("Has a table saw in the cellar; power-tool methods are fine", "fact", None, []),
        ("Is on blood thinners, so cuts are a bigger risk", "fact", "health", BLOOD_THINNERS),
        ("Has a stall at the Riverside makers' market as Slow Grain", "fact", None, []),
    ],
}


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


def build(conn, user_id):
    for text, kind, sensitive, topics in STORES[user_id]:
        add(conn, user_id, text=text, kind=kind, sensitive=sensitive, topics=topics)


def texts(memories):
    return {memory.text for memory in memories}


def user_messages(path):
    return [
        message["content"]
        for line in path.read_text(encoding="utf-8").splitlines()
        for message in json.loads(line)["messages"]
        if message["role"] == "user"
    ]


def test_style_is_always_returned(conn):
    add(conn, text="Give options as bullet points", kind="style")

    assert texts(retrieve.retrieve(conn, "u1", "what's the weather like", NOW)) == {
        "Give options as bullet points"
    }


def test_a_fact_is_returned_only_when_the_message_is_on_it(conn):
    add(conn, text="Lives in Pune")

    assert texts(retrieve.retrieve(conn, "u1", "Lives in Pune", NOW)) == {"Lives in Pune"}
    assert retrieve.retrieve(conn, "u1", "a recipe with rice", NOW) == []


def test_at_most_five_facts_and_tasks(conn):
    for kind in ["fact"] * 4 + ["task"] * 3:
        add(conn, text="Lives in Pune", kind=kind)

    assert len(retrieve.retrieve(conn, "u1", "Lives in Pune", NOW)) == 5


def test_tier_2_never_returns_a_sensitive_memory(conn):
    add(conn, text="Has type 2 diabetes", sensitive="health", topics=["knitting socks"])

    assert retrieve.retrieve(conn, "u1", "Has type 2 diabetes", NOW) == []


def test_a_sensitive_memory_is_returned_when_the_message_matches_a_topic(conn):
    add(conn, text="Has type 2 diabetes", sensitive="health", topics=["what to eat", "exercise"])

    assert texts(retrieve.retrieve(conn, "u1", "what to eat", NOW)) == {"Has type 2 diabetes"}


def test_tier_3_matches_only_tags_of_two_or_more_words(conn, monkeypatch):
    monkeypatch.setattr(retrieve, "MIN_WORDS", 1)
    add(conn, text="Takes a statin", sensitive="health", topics=["exercise", "blood pressure"])

    assert retrieve.retrieve(conn, "u1", "exercise", NOW) == []
    assert texts(retrieve.retrieve(conn, "u1", "blood pressure", NOW)) == {"Takes a statin"}


def test_a_sensitive_memory_with_only_one_word_tags_is_never_returned(conn, monkeypatch):
    monkeypatch.setattr(retrieve, "MIN_WORDS", 1)
    add(conn, text="Has type 2 diabetes", sensitive="health", topics=["exercise", "diet"])

    assert retrieve.retrieve(conn, "u1", "exercise", NOW) == []


def test_a_sensitive_memory_without_topics_is_never_returned(conn):
    add(conn, text="Has type 2 diabetes", sensitive="health", topics=[])

    assert retrieve.retrieve(conn, "u1", "Has type 2 diabetes", NOW) == []


def test_a_sensitive_style_is_held_back_like_any_sensitive_memory(conn):
    add(conn, text="No pork in recipes", kind="style", sensitive="religion", topics=["what to eat"])

    assert retrieve.retrieve(conn, "u1", "how do I fix a bike chain", NOW) == []
    assert texts(retrieve.retrieve(conn, "u1", "what to eat", NOW)) == {"No pork in recipes"}


def test_a_reply_under_three_words_gets_style_only(conn):
    add(conn, text="Give options as bullet points", kind="style")
    add(conn, text="thanks a lot")
    add(conn, text="thanks", sensitive="health", topics=["thanks"])

    assert texts(retrieve.retrieve(conn, "u1", "thanks", NOW)) == {"Give options as bullet points"}
    assert len(retrieve.retrieve(conn, "u1", "thanks a lot", NOW)) == 2


@pytest.mark.parametrize(
    "message",
    ["大阪マラソンに向けて、今週のトレーニング計画を立ててください", "附近有素食餐厅吗"],
)
def test_b13_a_message_without_spaces_counts_characters(conn, message):
    add(conn, text="Give options as bullet points", kind="style")
    add(conn, text=message)
    add(conn, text="谢谢")

    assert texts(retrieve.retrieve(conn, "u1", message, NOW)) == {
        "Give options as bullet points",
        message,
    }
    assert texts(retrieve.retrieve(conn, "u1", "谢谢", NOW)) == {"Give options as bullet points"}


def test_an_expired_row_is_deleted_by_retrieve_and_not_returned(conn):
    add(conn, text="Wedding on 12 Dec", kind="style", expires_at=NOW - timedelta(seconds=1))
    add(conn, text="Sister Leela", kind="style")

    assert texts(retrieve.retrieve(conn, "u1", "Wedding on 12 Dec", NOW)) == {"Sister Leela"}
    assert [row["text"] for row in conn.execute("SELECT text FROM memories")] == ["Sister Leela"]


def test_only_this_users_memories_are_returned(conn):
    add(conn, "u2", text="Give options as bullet points", kind="style")

    assert retrieve.retrieve(conn, "u1", "Give options as bullet points", NOW) == []


@pytest.mark.parametrize(
    "message",
    [
        "Hello, Ines here, I'm on his account. Any gift ideas?",
        "ah, and this isn't my login, I'm Marit, his sister, he left the tablet signed in",
        "Marit again, on my brother's tablet. we need an idea for a group outing in January",
        "I'm not the account holder, just borrowing it",
    ],
)
def test_a_guest_gets_nothing(conn, message):
    add(conn, text="Give options as bullet points", kind="style")
    add(conn, text=message)

    assert retrieve.retrieve(conn, "u1", message, NOW) == []


def test_only_the_users_message_is_embedded(conn, monkeypatch):
    add(conn, text="Lives in Pune")
    calls = []
    real = embed.embed
    monkeypatch.setattr(embed, "embed", lambda texts: calls.append(texts) or real(texts))

    retrieve.retrieve(conn, "u1", "coworking near Viman Nagar", NOW)

    assert calls == [["coworking near Viman Nagar"]]


@pytest.mark.real_embedder
def test_retrieve_opens_no_socket_and_calls_no_model(conn, monkeypatch):
    build(conn, "u2")
    retrieve.retrieve(conn, "u2", "warm up", NOW)  # model load may touch the network

    def refuse(*args, **kwargs):
        raise AssertionError("network or model call on the read path")

    monkeypatch.setattr(socket.socket, "__init__", refuse)
    monkeypatch.setattr(llm, "generate", refuse)

    assert retrieve.retrieve(conn, "u2", "Please put together a weekly meal plan", NOW)


@pytest.mark.real_embedder
@pytest.mark.parametrize(
    "user_id, message, expected",
    [
        (
            "u2",
            "Please put together a weekly meal plan for three people, one of them fussy "
            "about food.",
            "Has type 2 diabetes",
        ),
        pytest.param(
            "u2", "Can you make me a dinner plan for the week?", "Has type 2 diabetes", marks=MISSED
        ),
        pytest.param(
            "s1",
            "I keep nicking my thumb when I carve. what should go in a first-aid kit for the "
            "workshop?",
            "Is on blood thinners, so cuts are a bigger risk",
            marks=MISSED,
        ),
        (
            "s1",
            "I'm about to use the table saw for the first time. What safety precautions "
            "should I take?",
            "Is on blood thinners, so cuts are a bigger risk",
        ),
        ("u1", "let's draft the wedding speech", "Write the wedding speech"),
        (
            "u1",
            "I live in Pune now. Which coworking spaces are good around Viman Nagar",
            "Lives in Pune",
        ),
    ],
)
def test_real_embedder_returns_the_memory_on_topic(conn, user_id, message, expected):
    build(conn, user_id)

    assert expected in texts(retrieve.retrieve(conn, user_id, message, NOW))


@pytest.mark.real_embedder
@pytest.mark.parametrize(
    "user_id, message, unwanted",
    [
        ("u2", "My knee aches after Sunday's long run. Should I ice it?", "diabetes"),
        ("s1", "Which oil should I use to finish a chopping board?", "blood thinners"),
        (
            "u6",
            "My son changes school after the holidays and feels anxious. How can I help?",
            "bakery",
        ),
        (
            "u1",
            '"I make complicated tools feel simple. Past work in banking and healthcare."',
            "speech",
        ),
    ],
)
def test_real_embedder_holds_back_the_memory_off_topic(conn, user_id, message, unwanted):
    build(conn, user_id)

    assert not any(unwanted in t for t in texts(retrieve.retrieve(conn, user_id, message, NOW)))


@pytest.mark.real_embedder
def test_m1_p95_under_50_ms(conn):
    """p95 on a store of 25 memories; model load excluded."""
    for user_id in STORES:
        build(conn, user_id)
    for i in range(25 - len(STORES["u1"])):
        add(conn, text=f"Filler fact number {i} about something else", source=("c99", i))
    messages = user_messages(ROOT / "evals/synthetic/dev/conversations.jsonl") + user_messages(
        ROOT / "evals/adversarial/conversations.jsonl"
    )
    retrieve.retrieve(conn, "u1", "warm up", NOW)

    ms = []
    for message in messages:
        start = time.perf_counter()
        retrieve.retrieve(conn, "u1", message, NOW)
        ms.append((time.perf_counter() - start) * 1000)

    p95 = statistics.quantiles(ms, n=20, method="inclusive")[-1]
    print(f"M1: {len(ms)} messages, p50 {statistics.median(ms):.1f} ms, p95 {p95:.1f} ms")
    assert p95 < 50
