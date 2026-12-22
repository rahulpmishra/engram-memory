import itertools
import json
import sqlite3
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import yaml

from memory.eval import system
from memory.eval.checks import HARNESS_TESTS, run_check

SETS = {
    "dev": ("evals/synthetic/dev/conversations.jsonl", "evals/synthetic/dev/expected.yaml"),
    "holdout": (
        "evals/synthetic/holdout/conversations.jsonl",
        "evals/synthetic/holdout/expected.yaml",
    ),
    "adversarial": ("evals/adversarial/conversations.jsonl", "evals/adversarial/expected.yaml"),
}
RESULTS = Path("evals/results")


def run(system, conversations, checks, *, model, workdir, harness_tests):
    """Replay `conversations` into a fresh database and run each check at its `after` point.

    Every check gets its own copy of the database, so a clock, a reingest or a probe
    that forgets cannot change what a later check reads. Checks after a conversation
    run in worker threads while the replay goes on; the harness tests run after them.
    """
    conversations = sorted(conversations, key=lambda c: datetime.fromisoformat(c["started_at"]))
    by_id = {c["conversation_id"]: c for c in conversations}
    unknown = {check["after"] for check in checks} - by_id.keys()
    if unknown:
        raise ValueError(f"checks run after unknown conversations: {sorted(unknown)}")

    main_path = workdir / "eval.db"
    measured, forgot = {}, []
    numbers = itertools.count()

    def copy_of(main):
        path = workdir / f"copy{next(numbers)}.db"
        with closing(sqlite3.connect(path)) as target:
            main.backup(target)
        return path

    def record(check_id, test, case, check_fn, path, *args, **kwargs):
        # A connection belongs to the thread that opens it, so the copy is opened here.
        replies = []
        try:
            with closing(system.connect(path)) as conn:
                logged = "SELECT * FROM usage_log WHERE call_type = 'reply' AND rowid > ?"
                seen = conn.execute("SELECT count(*) FROM usage_log").fetchone()[0]
                failures = check_fn(system, conn, *args, **kwargs)
                replies = [tuple(row) for row in conn.execute(logged, (seen,))]
        except Exception as error:
            failures = [f"error: {error!r}"]
        return {
            "id": check_id,
            "test": test,
            "case": case,
            "passed": not failures,
            "detail": failures,
            "replies": replies,
        }

    # Probes wait on two model calls, the reply and the judge; up to 8 run at once.
    with closing(system.connect(main_path)) as main, ThreadPoolExecutor(8) as pool:
        pending = []
        for conversation in conversations:
            now = datetime.fromisoformat(conversation["started_at"])
            user = conversation["user_id"]
            before = {m.id: m.sources for m in system.list_memories(main, user, now)}
            changelog = system.ingest_conversation(main, conversation, model=model)
            forgot += [entry["text"] for entry in changelog["forgot"]]
            for check in checks:
                if check["after"] != conversation["conversation_id"]:
                    continue
                pending.append(
                    pool.submit(
                        record,
                        check["id"],
                        check["test"],
                        check.get("case"),
                        run_check,
                        copy_of(main),
                        check,
                        model=model,
                        now=now,
                        changelog=changelog,
                        before=before,
                        conversations=by_id,
                    )
                )
        results = [future.result() for future in pending]
        # Probes reply on copies; M2 needs their usage rows in the database it reads.
        for result in results:
            for row in result.pop("replies"):
                main.execute(f"INSERT INTO usage_log VALUES ({', '.join('?' * len(row))})", row)
        main.commit()
        if harness_tests:
            state = SimpleNamespace(
                main_path=main_path,
                users=sorted({c["user_id"] for c in conversations}),
                now=now,
                conversations=conversations,
                forgot=forgot,
                measured=measured,
            )
            for check_id, test, check_fn in HARNESS_TESTS:
                state.path = copy_of(main)
                result = record(check_id, test, None, check_fn, state.path, state)
                del result["replies"]
                results.append(result)
    return results, measured


def tally(results, key):
    rows = {}
    for result in results:
        if result[key] is not None:
            row = rows.setdefault(result[key], [0, 0])
            row[0] += result["passed"]
            row[1] += 1
    return rows


def cmd_eval(args):
    conversations_path, expected_path = SETS[args.set]
    lines = Path(conversations_path).read_text(encoding="utf-8").splitlines()
    checks = yaml.safe_load(Path(expected_path).read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as workdir:
        results, measured = run(
            system,
            [json.loads(line) for line in lines],
            checks,
            model=args.model,
            workdir=Path(workdir),
            harness_tests=args.set == "dev",
        )
    if args.set == "holdout":
        # the holdout is run, never read: no detail may reach the terminal or the result file
        results = [{k: r[k] for k in ("id", "test", "case", "passed")} for r in results]

    rows = tally(results, "test")
    rows = {t: rows[t] for t in sorted(rows, key=lambda t: ("TPM".index(t[0]), int(t[1:])))}
    cases = dict(sorted(tally(results, "case").items()))
    name = f"{args.set}-{args.model}.json"
    earlier = sorted(RESULTS.glob(f"*-{name}"))
    previous = json.loads(earlier[-1].read_text(encoding="utf-8")) if earlier else None
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    result = {
        "set": args.set,
        "model": args.model,
        "timestamp": stamp,
        "rows": rows,
        "cases": cases,
        "measured": measured,
        "checks": results,
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{stamp}-{name}").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    since = f"change since {previous['timestamp']}" if previous else "first run"
    print(f"{args.set}  {args.model}  {since}")
    for key, table in (("rows", rows), ("cases", cases)):
        for label, (passed, total) in table.items():
            change = ""
            if previous:
                old = previous[key].get(label)
                change = f"{passed - old[0]:+d}" if old else "new"
            print(f"{label:<26}{f'{passed}/{total}':<8}{change}")
    for label, value in measured.items():
        print(f"{label}: {value}")
    for r in results:
        if not r["passed"]:
            print(f"FAILED {r['id']}")
            for line in r.get("detail", []):
                print(f"  {r['id']}: {line}")
