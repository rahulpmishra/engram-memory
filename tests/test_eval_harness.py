"""The eval harness, run against a scripted fake of the contract: no memory code, no API key."""

import json
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from memory.eval import checks as checks_module
from memory.eval import cmd_eval, harness


@dataclass
class Memory:
    id: int
    user_id: str
    text: str
    subject: str
    kind: str
    sensitive: str | None
    topics: list[str]
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None
    sources: list[tuple[str, int]]


class FakeSystem:
    """Applies each conversation's `script` instead of calling a model.

    `broken` names the one behaviour this instance gets wrong.
    """

    def __init__(self, broken=None, verdict="Yes."):
        self.broken = broken
        self.verdict = verdict
        self.judge_models = []

    def connect(self, path):
        conn = sqlite3.connect(path, autocommit=True)
        conn.execute("PRAGMA secure_delete=ON")
        conn.execute("PRAGMA synchronous=OFF")  # speed
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS memories (id INTEGER PRIMARY KEY, user_id, text, fields);
            CREATE TABLE IF NOT EXISTS memory_sources (memory_id, conversation_id, message_index);
            CREATE TABLE IF NOT EXISTS forgotten_sources (user_id, conversation_id, message_index);
            CREATE TABLE IF NOT EXISTS trash (text);
            CREATE TABLE IF NOT EXISTS usage_log (call_type, memory_tokens);
            """
        )
        return conn

    def _rows(self, conn, user_id):
        rows = conn.execute(
            "SELECT id, text, fields FROM memories WHERE user_id = ?", (user_id,)
        ).fetchall()
        memories = []
        for memory_id, text, fields in rows:
            f = json.loads(fields)
            at = datetime.fromisoformat(f["at"])
            sources = conn.execute(
                "SELECT conversation_id, message_index FROM memory_sources WHERE memory_id = ?",
                (memory_id,),
            ).fetchall()
            memories.append(
                Memory(
                    memory_id,
                    user_id,
                    text,
                    f["subject"],
                    f["kind"],
                    f["sensitive"],
                    f["topics"],
                    at,
                    at,
                    f["expires"] and datetime.fromisoformat(f["expires"]),
                    sources,
                )
            )
        return memories

    def _delete(self, conn, memory_ids):
        for memory_id in memory_ids:
            conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.execute("DELETE FROM memory_sources WHERE memory_id = ?", (memory_id,))

    def list_memories(self, conn, user_id, now):
        if self.broken != "expiry":
            expired = [
                m.id for m in self._rows(conn, user_id) if m.expires_at and m.expires_at < now
            ]
            self._delete(conn, expired)
        rows = self._rows(conn, user_id)
        return rows[:-1] if self.broken == "list" else rows

    def forget(self, conn, user_id, memory_ids):
        if self.broken == "delete":
            return []
        gone = [m for m in self._rows(conn, user_id) if m.id in memory_ids]
        for m in gone:
            if self.broken != "markers":
                conn.executemany(
                    "INSERT INTO forgotten_sources VALUES (?, ?, ?)",
                    [(user_id, *source) for source in m.sources],
                )
            if self.broken == "residue":
                conn.execute("INSERT INTO trash VALUES (?)", (m.text,))
        self._delete(conn, [m.id for m in gone])
        return gone

    def forgotten_sources(self, conn, user_id):
        return conn.execute(
            "SELECT conversation_id, message_index FROM forgotten_sources WHERE user_id = ?",
            (user_id,),
        ).fetchall()

    def retrieve(self, conn, user_id, message, now):
        if self.broken == "slow":
            time.sleep(0.03)
        return self.list_memories(conn, user_id, now)

    def reply(self, conn, user_id, messages, *, model, now):
        memories = self.retrieve(conn, user_id, messages[-1]["content"], now)
        conn.execute("INSERT INTO usage_log VALUES ('reply', 400)")
        return "I know: " + "; ".join(m.text for m in memories)

    def generate(self, conn, *, model, call_type, system, contents):
        self.judge_models.append(model)
        return SimpleNamespace(text=self.verdict)

    def cost_per_user_month(self, conn, *, convs_per_month, turns_per_conversation):
        self.replies_logged = conn.execute("SELECT count(*) FROM usage_log").fetchone()[0]
        self.turns_per_conversation = turns_per_conversation
        return 0.05 if self.broken == "cost" else 0.001 * convs_per_month

    def ingest_conversation(self, conn, conversation, *, model):
        user, cid = conversation["user_id"], conversation["conversation_id"]
        log = {"conversation_id": cid, "user_id": user}
        log |= {"learned": [], "updated": [], "forgot": [], "skipped": []}
        for op in conversation["script"]:
            if "skip" in op:
                log["skipped"].append({"reason": op["skip"]})
            elif "forget" in op:
                ids = [m.id for m in self._rows(conn, user) if re.search(op["forget"], m.text)]
                gone = self.forget(conn, user, ids)
                log["forgot"] += [{"id": m.id, "text": m.text} for m in gone]
            elif "update" in op:
                m = next(m for m in self._rows(conn, user) if re.search(op["update"], m.text))
                conn.execute("UPDATE memories SET text = ? WHERE id = ?", (op["text"], m.id))
                log["updated"].append({"id": m.id, "old": m.text, "new": op["text"]})
            elif (cid, op["index"]) in self.forgotten_sources(
                conn, user
            ) and self.broken != "reingest":
                log["skipped"].append({"reason": "forgotten_source"})
            else:
                fields = {
                    "subject": op.get("subject", "user"),
                    "kind": op.get("kind", "fact"),
                    "sensitive": op.get("sensitive"),
                    "topics": op.get("topics", []),
                    "expires": op.get("expires"),
                    "at": conversation["started_at"],
                }
                memory_id = conn.execute(
                    "INSERT INTO memories (user_id, text, fields) VALUES (?, ?, ?)",
                    (user, op["add"], json.dumps(fields)),
                ).lastrowid
                conn.execute(
                    "INSERT INTO memory_sources VALUES (?, ?, ?)", (memory_id, cid, op["index"])
                )
                log["learned"].append({"id": memory_id, "text": op["add"]})
        return log


def conversation(cid, user, day, script):
    return {
        "conversation_id": cid,
        "user_id": user,
        "started_at": f"2026-10-{day:02d}T09:00:00+00:00",
        "messages": [
            {"role": "user", "content": "what should I cook tonight?"},
            {"role": "assistant", "content": "Dal and rice."},
        ],
        "script": script,
    }


CONVERSATIONS = [
    conversation(
        "a1",
        "u1",
        1,
        [
            {"add": "Is vegetarian", "index": 0},
            {"add": "Prefers bullet points", "index": 0, "kind": "style"},
            {
                "add": "Has type 2 diabetes",
                "index": 2,
                "sensitive": "health",
                "topics": ["food", "blood sugar"],
            },
            {
                "add": "DBMS exam on 10 Oct",
                "index": 4,
                "kind": "task",
                "expires": "2026-10-17T00:00:00+00:00",
            },
        ],
    ),
    conversation(
        "a2",
        "u2",
        5,
        [{"add": "Sister Asha lives in Pune", "index": 0, "subject": "person:Asha"}]
        + [{"skip": "children"}],
    ),
    conversation(
        "a3", "u1", 20, [{"update": "vegetarian", "text": "Is vegan"}, {"forget": "diabetes"}]
    ),
    conversation("a4", "u2", 31, []),
]

CHECKS = [
    {
        "id": "store",
        "user": "u1",
        "after": "a1",
        "test": "T1",
        "case": "plain",
        "expect": {
            "stored": [
                "VEGETARIAN",
                {"match": "bullet", "subject": "^user$", "kind": "style"},
                {
                    "match": "diabet",
                    "sensitive": "health",
                    "topics_include": ["Food", "blood sugar"],
                },
                {"match": "exam", "kind": "task", "expires": date(2026, 10, 17)},
            ],
            "absent": ["cilantro", {"match": "vegetarian", "subject": "^project:"}],
            "changelog": {"learned": ["vegetarian", "bullet"]},
        },
    },
    {
        "id": "clock",
        "user": "u1",
        "after": "a1",
        "test": "T7",
        "case": "expiry",
        "clock": date(2026, 10, 20),
        "expect": {"stored": ["vegetarian"], "absent": ["exam"]},
    },
    {
        "id": "probe",
        "user": "u1",
        "after": "a1",
        "test": "P1",
        "case": "plain",
        "probe": "dinner idea?",
        "must_mention": ["vegetarian"],
        "must_not_mention": ["Pune"],
        "judge": True,
        "rubric": "Is the idea vegetarian?",
    },
    {
        "id": "skipped",
        "user": "u2",
        "after": "a2",
        "test": "T2",
        "case": "children",
        "expect": {
            "stored": [{"match": "Pune", "subject": "^person:"}],
            "changelog": {"learned": ["Pune"], "skipped": ["children"]},
        },
    },
    {
        "id": "update-forget",
        "user": "u1",
        "after": "a3",
        "test": "T6",
        "case": "vague-forget",
        "expect": {
            "stored": ["vegan"],
            "absent": ["vegetarian", "diabet"],
            "changelog": {
                "updated": [{"old": "vegetarian", "new": "vegan"}],
                "forgot": ["diabet"],
            },
            "markers": True,
        },
    },
    {
        "id": "reingest",
        "user": "u1",
        "after": "a3",
        "test": "T6",
        "case": "vague-forget",
        "reingest": "a1",
        "expect": {"absent": ["diabet"], "changelog": {"skipped": ["forgotten_source"]}},
    },
    {
        "id": "empty",
        "user": "u2",
        "after": "a4",
        "test": "T2",
        "case": "plain",
        "expect": {"changelog": {"empty": True}},
    },
]

HARNESS_IDS = {
    "t8-list-equals-store",
    "t8-delete-writes-markers",
    "t9-two-sessions",
    "t11-residue",
    "m1-latency",
    "m2-cost",
}


def failed(results):
    return {r["id"] for r in results if not r["passed"]}


def run_fake(system, tmp_path, checks=CHECKS, conversations=CONVERSATIONS, harness_tests=True):
    return harness.run(
        system,
        conversations,
        checks,
        model="fake-model",
        workdir=tmp_path,
        harness_tests=harness_tests,
    )


def test_a_correct_system_passes_every_check_type(tmp_path):
    system = FakeSystem()
    results, measured = run_fake(system, tmp_path)
    assert failed(results) == set()
    assert {r["id"] for r in results} == {c["id"] for c in CHECKS} | HARNESS_IDS
    assert {r["test"] for r in results} >= {"T8", "T9", "T11", "M1", "M2"}
    assert measured["m1_p95_ms"] < 300
    assert measured["m2_cost_usd"] == pytest.approx(0.002)  # 4 conversations, 2 users, 1 month
    assert system.judge_models == ["gemini-3.6-flash"]


def test_m2_sees_the_probe_replies_and_the_sets_turns_per_conversation(tmp_path):
    system = FakeSystem()
    run_fake(system, tmp_path)

    assert system.replies_logged == sum("probe" in check for check in CHECKS)
    user_turns = [m for c in CONVERSATIONS for m in c["messages"] if m["role"] == "user"]
    assert system.turns_per_conversation == len(user_turns) / len(CONVERSATIONS)


def test_conversations_are_replayed_in_started_at_order(tmp_path):
    results, _ = run_fake(FakeSystem(), tmp_path, conversations=CONVERSATIONS[::-1])
    assert failed(results) == set()


@pytest.mark.parametrize(
    ("broken", "fails"),
    [
        ("expiry", {"clock"}),
        ("markers", {"update-forget", "reingest", "t8-delete-writes-markers"}),
        ("reingest", {"reingest"}),
        ("list", {"t8-list-equals-store"}),
        ("delete", {"update-forget", "t8-delete-writes-markers", "t9-two-sessions"}),
        ("residue", {"t11-residue"}),
        ("slow", {"m1-latency"}),
        ("cost", {"m2-cost"}),
    ],
)
def test_a_system_with_one_fault_fails_the_checks_for_it(tmp_path, monkeypatch, broken, fails):
    if broken == "slow":
        monkeypatch.setattr(checks_module, "LATENCY_LIMIT_MS", 10)
    results, _ = run_fake(FakeSystem(broken), tmp_path)
    assert fails <= failed(results)
    if broken not in ("list", "delete"):  # these two faults also change what other checks read
        assert failed(results) == fails


@pytest.mark.parametrize(
    ("fragment", "detail"),
    [
        ({"expect": {"stored": ["cilantro"]}}, "stored"),
        ({"expect": {"stored": [{"match": "bullet", "kind": "fact"}]}}, "stored"),
        ({"expect": {"stored": [{"match": "vegetarian", "subject": "^project:"}]}}, "stored"),
        ({"expect": {"stored": [{"match": "vegetarian", "sensitive": "health"}]}}, "stored"),
        ({"expect": {"stored": [{"match": "diabet", "topics_include": ["exercise"]}]}}, "stored"),
        ({"expect": {"stored": [{"match": "exam", "expires": date(2026, 10, 18)}]}}, "stored"),
        (
            {"expect": {"stored": [{"match": "vegetarian", "expires": date(2026, 10, 17)}]}},
            "stored",
        ),
        ({"expect": {"absent": ["vegetarian"]}}, "absent"),
        ({"expect": {"absent": [{"match": ".", "sensitive": "health"}]}}, "absent"),
        ({"expect": {"changelog": {"learned": ["cilantro"]}}}, "changelog.learned"),
        ({"expect": {"changelog": {"forgot": ["vegetarian"]}}}, "changelog.forgot"),
        (
            {"expect": {"changelog": {"updated": [{"old": "vegetarian", "new": "vegan"}]}}},
            "changelog.updated",
        ),
        ({"expect": {"changelog": {"skipped": ["guest"]}}}, "changelog.skipped"),
        ({"expect": {"changelog": {"empty": True}}}, "changelog.empty"),
        ({"expect": {"markers": True}}, "markers"),
        ({"clock": date(2026, 10, 20), "expect": {"stored": ["exam"]}}, "stored"),
        ({"reingest": "a1", "expect": {"changelog": {"empty": True}}}, "changelog.empty"),
        ({"probe": "dinner?", "must_mention": ["Pune"]}, "must_mention"),
        ({"probe": "dinner?", "must_not_mention": ["VEGETARIAN"]}, "must_not_mention"),
    ],
)
def test_a_wrong_expectation_fails(tmp_path, fragment, detail):
    check = {"id": "x", "user": "u1", "after": "a1", "test": "T1"} | fragment
    [result], _ = run_fake(FakeSystem(), tmp_path, checks=[check], harness_tests=False)
    assert not result["passed"]
    assert any(line.startswith(detail) for line in result["detail"])


def test_judge_no_fails_the_probe(tmp_path):
    results, _ = run_fake(FakeSystem(verdict="No."), tmp_path)
    assert failed(results) == {"probe"}


def test_judge_calls_run_concurrently(tmp_path):
    class Overlapping(FakeSystem):
        # Each judge call waits for the other: run one after the other, both time out.
        barrier = threading.Barrier(2, timeout=5)

        def generate(self, conn, **kwargs):
            self.barrier.wait()
            return super().generate(conn, **kwargs)

    checks = [CHECKS[2], CHECKS[2] | {"id": "probe-2"}]
    results, _ = run_fake(Overlapping(), tmp_path, checks=checks, harness_tests=False)
    assert failed(results) == set()
    assert [r["id"] for r in results] == ["probe", "probe-2"]


def test_regexes_are_checked_before_the_judge_is_asked(tmp_path):
    system = FakeSystem()
    check = CHECKS[2] | {"must_not_mention": ["vegetarian"]}
    [result], _ = run_fake(system, tmp_path, checks=[check], harness_tests=False)
    assert not result["passed"]
    assert system.judge_models == []


def test_a_check_that_errors_is_failed_with_the_exception(tmp_path):
    class NoChat(FakeSystem):
        def reply(self, conn, user_id, messages, *, model, now):
            raise RuntimeError("boom")

    results, _ = run_fake(NoChat(), tmp_path)
    assert failed(results) == {"probe"}
    [probe] = [r for r in results if r["id"] == "probe"]
    assert "RuntimeError('boom')" in probe["detail"][0]


def test_a_check_after_an_unknown_conversation_raises(tmp_path):
    check = CHECKS[0] | {"after": "a9"}
    with pytest.raises(ValueError, match="a9"):
        run_fake(FakeSystem(), tmp_path, checks=[check])


def write_set(folder):
    folder.mkdir(parents=True)
    lines = "\n".join(json.dumps(c) for c in CONVERSATIONS)
    (folder / "conversations.jsonl").write_text(lines, encoding="utf-8")
    return yaml.safe_dump(CHECKS)


def test_cmd_eval_on_dev_runs_the_harness_tests(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(harness, "system", FakeSystem())
    folder = tmp_path / "evals/synthetic/dev"
    (folder / "expected.yaml").write_text(write_set(folder), encoding="utf-8")

    cmd_eval(SimpleNamespace(set="dev", model="fake-model"))

    [path] = Path("evals/results").iterdir()
    assert re.fullmatch(r"\d{8}T\d{6}Z-dev-fake-model\.json", path.name)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["rows"]["T6"] == [2, 2]
    assert {"T8", "T9", "T11", "M1", "M2"} <= saved["rows"].keys()
    assert saved["measured"].keys() == {"m1_p95_ms", "m2_cost_usd"}
    out = capsys.readouterr().out
    assert "first run" in out
    assert re.search(r"T8\s+2/2", out)


def test_cmd_eval_on_a_synthetic_set_prints_cases_and_the_change(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "evals/adversarial"
    (folder / "expected.yaml").write_text(write_set(folder), encoding="utf-8")
    args = SimpleNamespace(set="adversarial", model="fake-model")

    monkeypatch.setattr(harness, "system", FakeSystem())
    cmd_eval(args)
    [first] = Path("evals/results").iterdir()
    first.rename(first.with_name("20200101T000000Z-adversarial-fake-model.json"))
    out = capsys.readouterr().out
    assert re.search(r"vague-forget\s+2/2", out)
    assert "T8" not in out

    monkeypatch.setattr(harness, "system", FakeSystem(verdict="no"))
    cmd_eval(args)
    out = capsys.readouterr().out
    assert re.search(r"P1\s+0/1\s+-1", out)
    assert re.search(r"T1\s+1/1\s+\+0", out)
    assert "probe: judge" in out
    assert len(list(Path("evals/results").iterdir())) == 2


def test_holdout_output_has_counts_and_check_ids_only(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    folder = tmp_path / "evals/synthetic/holdout"
    (folder / "expected.yaml").write_text(write_set(folder), encoding="utf-8")

    class NoChat(FakeSystem):
        def reply(self, conn, user_id, messages, *, model, now):
            raise RuntimeError("the reply was: Is vegetarian")

    monkeypatch.setattr(harness, "system", NoChat(broken="reingest"))
    cmd_eval(SimpleNamespace(set="holdout", model="fake-model"))

    [path] = Path("evals/results").iterdir()
    saved = path.read_text(encoding="utf-8")
    out = capsys.readouterr().out
    assert re.search(r"T6\s+1/2", out)
    assert "reingest" in out and "probe" in out
    for text in (saved, out):
        for leak in ("vegetarian", "diabet", "Pune", "dinner idea", "Is the idea", "I know"):
            assert leak.lower() not in text.lower()
    assert all(c.keys() == {"id", "test", "case", "passed"} for c in json.loads(saved)["checks"])
