import re
import statistics
import time
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

JUDGE_MODEL = "gemini-3.6-flash"
JUDGE_SYSTEM = (
    "You grade one reply from a chat assistant. "
    "Answer the question about the reply with one word: yes or no."
)
LATENCY_LIMIT_MS = 300  # A8
COST_LIMIT_USD = 0.02  # A7


def found(pattern, text):
    return re.search(pattern, text, re.IGNORECASE) is not None


def matches(item, memory):
    if isinstance(item, str):
        item = {"match": item}
    return (
        found(item.get("match", ""), memory.text)
        and found(item.get("subject", ""), memory.subject)
        and item.get("kind", memory.kind) == memory.kind
        and item.get("sensitive", memory.sensitive) == memory.sensitive
        and {t.lower() for t in item.get("topics_include", [])}
        <= {t.lower() for t in memory.topics}
        and (
            "expires" not in item
            or (memory.expires_at is not None and memory.expires_at.date() == item["expires"])
        )
    )


def store_failures(expect, memories):
    failures = [
        f"stored: no memory matches {item!r}"
        for item in expect.get("stored", [])
        if not any(matches(item, m) for m in memories)
    ]
    for item in expect.get("absent", []):
        failures += [
            f"absent: {item!r} matches memory {m.id}: {m.text!r}"
            for m in memories
            if matches(item, m)
        ]
    return failures


def changelog_failures(want, changelog):
    failures = [
        f"changelog.{key}: no entry matches {pattern!r}"
        for key in ("learned", "forgot")
        for pattern in want.get(key, [])
        if not any(found(pattern, entry["text"]) for entry in changelog[key])
    ]
    failures += [
        f"changelog.updated: no entry matches {pair!r}"
        for pair in want.get("updated", [])
        if not any(
            found(pair["old"], entry["old"]) and found(pair["new"], entry["new"])
            for entry in changelog["updated"]
        )
    ]
    reasons = {entry["reason"] for entry in changelog["skipped"]}
    failures += [
        f"changelog.skipped: no {reason!r} in {sorted(reasons)}"
        for reason in want.get("skipped", [])
        if reason not in reasons
    ]
    if want.get("empty"):
        failures += [
            f"changelog.empty: {key} has {changelog[key]!r}"
            for key in ("learned", "updated", "forgot")
            if changelog[key]
        ]
    return failures


def run_check(system, conn, check, *, model, now, changelog, before, conversations):
    """One item of an expected.yaml. `before` maps memory ID to sources, read before the ingest."""
    user = check["user"]
    if "clock" in check:
        now = datetime.combine(check["clock"], datetime.min.time(), UTC)
    if "reingest" in check:
        changelog = system.ingest_conversation(conn, conversations[check["reingest"]], model=model)
    failures = []
    if "expect" in check:
        expect = check["expect"]
        failures += store_failures(expect, system.list_memories(conn, user, now))
        failures += changelog_failures(expect.get("changelog", {}), changelog)
        if expect.get("markers"):
            forgotten = {source for entry in changelog["forgot"] for source in before[entry["id"]]}
            if not forgotten or not forgotten <= set(system.forgotten_sources(conn, user)):
                failures.append(
                    "markers: forgotten_sources lacks the sources of what was forgotten"
                )
    if "probe" in check:
        message = {"role": "user", "content": check["probe"]}
        reply = system.reply(conn, user, [message], model=model, now=now)
        failures += [
            f"must_mention: {pattern!r} is not in the reply: {reply!r}"
            for pattern in check.get("must_mention", [])
            if not found(pattern, reply)
        ]
        failures += [
            f"must_not_mention: {pattern!r} is in the reply: {reply!r}"
            for pattern in check.get("must_not_mention", [])
            if found(pattern, reply)
        ]
        if check.get("judge") and not failures:
            verdict = system.generate(
                conn,
                model=JUDGE_MODEL,
                call_type="judge",
                system=JUDGE_SYSTEM,
                contents=(
                    f"User message:\n{check['probe']}\n\n"
                    f"Reply:\n{reply}\n\n"
                    f"Question: {check['rubric']}"
                ),
            ).text
            if not verdict.strip().lower().startswith("yes"):
                failures.append(
                    f"judge: {verdict!r} to {check['rubric']!r} for the reply: {reply!r}"
                )
    return failures


# The harness tests have no label in expected.yaml. Each gets its own copy of the replayed
# database as `conn`. `state` carries path, main_path, users, now, conversations, forgot, measured.


def first_memory(system, conn, state):
    return next(m for user in state.users for m in system.list_memories(conn, user, state.now))


def t8_list(system, conn, state):
    failures = []
    for user in state.users:
        listed = system.list_memories(conn, user, state.now)
        rows = conn.execute("SELECT id FROM memories WHERE user_id = ?", (user,)).fetchall()
        if sorted(m.id for m in listed) != sorted(row[0] for row in rows):
            failures.append(f"{user}: list has {len(listed)} memories, the table has {len(rows)}")
        failures += [f"{user}: memory {m.id} has no source" for m in listed if not m.sources]
    return failures


def t8_delete(system, conn, state):
    memory = first_memory(system, conn, state)
    user = memory.user_id
    removed = system.forget(conn, user, [memory.id])
    failures = []
    if [m.text for m in removed] != [memory.text]:
        failures.append("forget did not return the text it removed")
    if memory.id in {m.id for m in system.list_memories(conn, user, state.now)}:
        failures.append("the row is still listed")
    if not set(memory.sources) <= set(system.forgotten_sources(conn, user)):
        failures.append("forgotten_sources lacks the sources of the deleted row")
    return failures


def t9_two_sessions(system, conn, state):
    memory = first_memory(system, conn, state)
    user = memory.user_id
    with closing(system.connect(state.path)) as other:
        system.list_memories(
            other, user, state.now
        )  # the second session has read before the forget
        system.forget(conn, user, [memory.id])
        seen = system.list_memories(other, user, state.now)
        seen += system.retrieve(other, user, memory.text, state.now)
    if memory.id in {m.id for m in seen}:
        return ["the second session still reads the forgotten memory"]
    return []


def residue(path, strings):
    files = [p for p in (path, Path(f"{path}-wal")) if p.exists()]
    data = b"".join(p.read_bytes() for p in files)
    return [
        f"{path.name}: forgotten text is in the file: {s!r}" for s in strings if s.encode() in data
    ]


def t11_residue(system, conn, state):
    removed = []
    for user in state.users:
        ids = [m.id for m in system.list_memories(conn, user, state.now)]
        removed += [m.text for m in system.forget(conn, user, ids)]
    # read while the connections are open: closing one checkpoints the WAL and hides residue
    return residue(state.path, removed + state.forgot) + residue(state.main_path, state.forgot)


def m1_latency(system, conn, state):
    turns = [
        (c["user_id"], m["content"])
        for c in state.conversations
        for m in c["messages"]
        if m["role"] == "user"
    ]
    system.retrieve(
        conn, *turns[0], state.now
    )  # model load is excluded (it happens once per process)
    ms = []
    for user, message in turns:
        start = time.perf_counter()
        system.retrieve(conn, user, message, state.now)
        ms.append((time.perf_counter() - start) * 1000)
    p95 = statistics.quantiles(ms, n=20, method="inclusive")[-1]
    state.measured["m1_p95_ms"] = round(p95, 2)
    return [f"p95 {p95:.1f} ms is over {LATENCY_LIMIT_MS} ms"] if p95 > LATENCY_LIMIT_MS else []


def m2_cost(system, conn, state):
    starts = [datetime.fromisoformat(c["started_at"]) for c in state.conversations]
    months = (max(starts) - min(starts)).days / 30
    rate = len(state.conversations) / len(state.users) / months
    user_turns = sum(m["role"] == "user" for c in state.conversations for m in c["messages"])
    # A probe is one reply, so the per-reply memory overhead is scaled to the set's turns.
    cost = system.cost_per_user_month(
        conn, convs_per_month=rate, turns_per_conversation=user_turns / len(state.conversations)
    )
    state.measured["m2_cost_usd"] = cost
    if cost >= COST_LIMIT_USD:
        return [f"${cost:.4f} per user per month at {rate:.1f} conversations a month"]
    return []


HARNESS_TESTS = [
    ("t8-list-equals-store", "T8", t8_list),
    ("t8-delete-writes-markers", "T8", t8_delete),
    ("t9-two-sessions", "T9", t9_two_sessions),
    ("t11-residue", "T11", t11_residue),
    ("m1-latency", "M1", m1_latency),
    ("m2-cost", "M2", m2_cost),
]
