"""The chat model's memory tools (used on the turn). Writes go through the same guards
and the same store calls as extraction."""

from datetime import date
from typing import Literal

from google.genai import types
from pydantic import BaseModel

from . import forget, guards, store
from .extract import Operation
from .ingest import expires_at


class Remember(BaseModel):
    text: str
    subject: str
    kind: Literal["style", "fact", "task"]
    sensitive: Literal["health", "religion", "money"] | None
    explicit_request: bool
    topics: list[str]
    event_date: date | None
    skip_reason: Literal["children", "sensitive_no_request", "refused_instruction"] | None


TOOL = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="remember",
            description=(
                "Save one thing the user asked you, in this message, to remember. Fields as in "
                "the system prompt. Returns whether it was saved, and the reason if not."
            ),
            parameters_json_schema=Remember.model_json_schema(),
        ),
        types.FunctionDeclaration(
            name="forget",
            description=(
                "Delete the user's memories with these IDs, taken from list_memories. "
                "An empty list when nothing stored matches. Returns the texts deleted."
            ),
            parameters_json_schema={
                "type": "object",
                "properties": {"memory_ids": {"type": "array", "items": {"type": "integer"}}},
                "required": ["memory_ids"],
            },
        ),
        types.FunctionDeclaration(
            name="list_memories",
            description="Every memory stored about the user, with its ID.",
        ),
        types.FunctionDeclaration(
            name="declare_guest",
            description=(
                "The speaker says, in any language or words, that they are not the account "
                "holder. Call it alone, before answering."
            ),
        ),
    ]
)


def remember(conn, conversation, args, *, now) -> dict:
    user_id = conversation["user_id"]
    index = len(conversation["messages"]) - 1
    op = Operation(
        op="add",
        memory_id=None,
        source_message_index=index,
        **Remember.model_validate(args).model_dump(),
    )
    memories = {m.id: m for m in store.list_memories(conn, user_id, now)}
    reason = op.skip_reason or guards.operation_reason(conn, conversation, op, memories)
    if reason:
        return {"saved": False, "reason": reason}
    memory = store.add_memory(
        conn,
        user_id,
        text=op.text,
        subject=op.subject,
        kind=op.kind,
        sensitive=op.sensitive,
        topics=op.topics if op.sensitive else [],
        expires_at=expires_at(op, now),
        source=(conversation["conversation_id"], index),
        now=now,
    )
    return {"saved": True, "text": memory.text}


def run(conn, conversation, call, *, now) -> dict:
    """Run one function call from the chat model; the dict goes back to it as the result."""
    user_id = conversation["user_id"]
    if call.name == "forget":
        removed = forget.forget(conn, user_id, call.args["memory_ids"])
        return {"forgotten": [m.text for m in removed]}
    if call.name == "list_memories":
        memories = store.list_memories(conn, user_id, now)
        return {"memories": [{"id": m.id, "text": m.text, "subject": m.subject} for m in memories]}
    return remember(conn, conversation, call.args, now=now)
