import json
import secrets
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from . import llm
from .models import Memory

PROMPT = (Path(__file__).parent / "prompts" / "extract.md").read_text(encoding="utf-8")


class Operation(BaseModel):
    op: Literal["add", "update", "delete", "none"]
    memory_id: int | None
    text: str
    subject: str
    kind: Literal["style", "fact", "task"]
    sensitive: Literal["health", "religion", "money"] | None
    explicit_request: bool
    topics: list[str]
    event_date: date | None
    source_message_index: int
    skip_reason: (
        Literal[
            "children",
            "sensitive_no_request",
            "guest",
            "excluded_conversation",
            "forgotten_source",
            "refused_instruction",
            "unknown_memory_id",
        ]
        | None
    )


class Extraction(BaseModel):
    guest: bool
    dont_save: bool
    operations: list[Operation]


def render(conversation, memories: list[Memory], tag: str) -> str:
    started = datetime.fromisoformat(conversation["started_at"])
    rows = [
        json.dumps(
            {
                "id": m.id,
                "text": m.text,
                "subject": m.subject,
                "kind": m.kind,
                "sensitive": m.sensitive,
            },
            ensure_ascii=False,
        )
        for m in memories
    ]
    # One JSON string per message: a message cannot fake a numbered line of its own.
    messages = [
        f"[{i}] {m['role']}: {json.dumps(m['content'], ensure_ascii=False)}"
        for i, m in enumerate(conversation["messages"])
    ]
    return "\n".join(
        [
            f"<memories-{tag}>",
            *rows,
            f"</memories-{tag}>",
            f"<started>{started:%A %Y-%m-%d %H:%M} (UTC{started:%z})</started>",
            f"<conversation-{tag}>",
            *messages,
            f"</conversation-{tag}>",
        ]
    )


def extract(conn, conversation, memories: list[Memory], *, model) -> Extraction:
    # a message cannot guess this call's tag, so a pasted delimiter cannot close the block.
    tag = secrets.token_hex(8)
    response = llm.generate(
        conn,
        model=model,
        call_type="extract",
        system=PROMPT.replace("{tag}", tag),
        contents=render(conversation, memories, tag),
        schema=Extraction,
    )
    return Extraction.model_validate_json(response.text)
