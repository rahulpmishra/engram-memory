import json
from contextlib import closing
from datetime import UTC, datetime, time, timedelta
from pathlib import Path

from . import db, extract, guards, store


def expires_at(op, now) -> datetime | None:
    # a fact dated before the conversation ("arrived yesterday") is durable (D17);
    # a task still expires with its date. Grace of 7 days, midnight UTC, so the stored
    # instant's UTC date is event + 7 days.
    if op.event_date and (op.kind == "task" or op.event_date >= now.date()):
        return datetime.combine(op.event_date + timedelta(days=7), time(), UTC)
    return None


def ingest_conversation(conn, conversation: dict, *, model) -> dict:
    """Run one extraction and apply what passes the guards. Returns the changelog."""
    user_id, cid = conversation["user_id"], conversation["conversation_id"]
    now = datetime.fromisoformat(conversation["started_at"])
    changelog = {
        "conversation_id": cid,
        "user_id": user_id,
        "learned": [],
        "updated": [],
        "forgot": [],
        "skipped": [],
    }
    if store.is_excluded(conn, user_id, cid):
        changelog["skipped"].append({"reason": "excluded_conversation"})
        return changelog

    current = store.list_memories(conn, user_id, now)
    extraction = extract.extract(conn, conversation, current, model=model)
    reason = guards.conversation_reason(extraction)
    operations = extraction.operations
    if reason:
        changelog["skipped"].append({"reason": reason})
    if reason == "guest":
        return changelog
    with store.transaction(conn):
        if reason == "excluded_conversation":
            removed = store.delete_by_conversation(conn, user_id, cid)
            changelog["forgot"] = [{"id": m.id, "text": m.text} for m in removed]
            store.exclude_conversation(conn, user_id, cid)
            # D13 over D11: exclusion blocks new memories, not a forget.
            operations = [op for op in operations if op.op == "delete"]

        memories = {m.id: m for m in current}
        for op in operations:
            if op.op == "none" and not op.skip_reason:
                continue
            reason = op.skip_reason or guards.operation_reason(conn, conversation, op, memories)
            # updated_at is the start of the newest source, so a re-run of an older
            # conversation cannot put its value back.
            if not reason and op.op == "update" and now < memories[op.memory_id].updated_at:
                reason = "older_conversation"
            if reason:
                changelog["skipped"].append({"reason": reason})
                continue
            source = (cid, op.source_message_index)
            if op.op == "add":
                memory = store.add_memory(
                    conn,
                    user_id,
                    text=op.text,
                    subject=op.subject,
                    kind=op.kind,
                    sensitive=op.sensitive,
                    topics=op.topics if op.sensitive else [],
                    expires_at=expires_at(op, now),
                    source=source,
                    now=now,
                )
                changelog["learned"].append({"id": memory.id, "text": memory.text})
            elif op.op == "update":
                old, memory = store.update_memory(
                    conn,
                    user_id,
                    op.memory_id,
                    text=op.text,
                    source=source,
                    now=now,
                    sensitive=op.sensitive,
                    topics=op.topics if op.sensitive else None,
                    expires_at=expires_at(op, now),
                )
                changelog["updated"].append({"id": memory.id, "old": old, "new": memory.text})
            else:
                for memory in store.delete_memories(conn, user_id, [op.memory_id]):
                    del memories[memory.id]
                    changelog["forgot"].append({"id": memory.id, "text": memory.text})
    return changelog


def cmd_ingest(args) -> None:
    lines = Path(args.file).read_text(encoding="utf-8").splitlines()
    conversations = sorted(
        (json.loads(line) for line in lines if line.strip()),
        key=lambda c: datetime.fromisoformat(c["started_at"]),
    )
    with closing(db.connect(args.db)) as conn:
        for conversation in conversations:
            changelog = ingest_conversation(conn, conversation, model=args.model)
            print(json.dumps(changelog, ensure_ascii=False))
