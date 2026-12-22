from datetime import UTC, datetime

from . import db, store
from .models import Memory


def forget(conn, user_id, memory_ids) -> list[Memory]:
    """Rows removed, so the reply can name them; empty means nothing was stored."""
    return store.delete_memories(conn, user_id, memory_ids)


def cmd_list(args) -> None:
    memories = store.list_memories(db.connect(args.db), args.user, datetime.now(UTC))
    if not memories:
        print("nothing stored")
    for m in memories:
        sources = ",".join(f"{conversation}#{index}" for conversation, index in m.sources)
        expires = m.expires_at.date().isoformat() if m.expires_at else "never"
        print(
            f"{m.id}\t{m.text}\t{m.subject}\t{sources}"
            f"\t{m.created_at.date().isoformat()}\texpires {expires}"
        )


def cmd_delete(args) -> None:
    removed = forget(db.connect(args.db), args.user, [args.memory_id])
    print("\n".join(f"forgot: {m.text}" for m in removed) or "nothing stored")
