"""Score a do-nothing system with the eval harness (no model call unless a judge is asked).

The judge is not called: it is answered "no" (lower bound) and "yes" (upper bound).
usage: null_baseline.py   (run from the repo root)
"""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import yaml

from memory import db
from memory.eval.harness import run, tally

SETS = {
    "dev": ("evals/synthetic/dev/conversations.jsonl", "evals/synthetic/dev/expected.yaml"),
    "adversarial": ("evals/adversarial/conversations.jsonl", "evals/adversarial/expected.yaml"),
}


def null_system(verdict):
    def ingest(conn, c, model):
        return {
            "conversation_id": c["conversation_id"],
            "user_id": c["user_id"],
            "learned": [],
            "updated": [],
            "forgot": [],
            "skipped": [],
        }

    return SimpleNamespace(
        connect=db.connect,
        list_memories=lambda conn, user, now: [],
        forgotten_sources=lambda conn, user: [],
        ingest_conversation=ingest,
        reply=lambda conn, user, messages, model, now: "",
        generate=lambda conn, **k: SimpleNamespace(text=verdict),
    )


for name, (conversations, expected) in SETS.items():
    lines = Path(conversations).read_text(encoding="utf-8-sig").splitlines()
    convs = [json.loads(line) for line in lines if line.strip()]
    checks = yaml.safe_load(Path(expected).read_text(encoding="utf-8"))
    out = {}
    for verdict in ("no", "yes"):
        with tempfile.TemporaryDirectory() as workdir:
            out[verdict], _ = run(
                null_system(verdict),
                convs,
                checks,
                model="none",
                workdir=Path(workdir),
                harness_tests=False,
            )
    no, yes = out["no"], out["yes"]
    print(
        f"{name}: {sum(r['passed'] for r in no)}/{len(no)} with the judge saying no, "
        f"{sum(r['passed'] for r in yes)}/{len(yes)} with the judge saying yes"
    )
    print("   by test (judge yes):", {k: f"{a}/{b}" for k, (a, b) in tally(yes, "test").items()})
