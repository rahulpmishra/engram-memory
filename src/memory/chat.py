import json
import uuid
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from google.genai import types

from . import db, ingest, llm, retrieve, tools
from .cli import DEFAULT_MODEL

PROMPT = (Path(__file__).parent / "prompts" / "chat.md").read_text(encoding="utf-8")
GUEST_PROMPT = PROMPT.split("\n## ")[0]  # the opening, without the memory and tool sections
# A forget takes three: list_memories, forget, and the reply is written in code.
MAX_CALLS = 4
TOOL_CHARS = len(tools.TOOL.model_dump_json(exclude_none=True))


def is_guest(messages) -> bool:
    """D9: from the turn a speaker says it is not their account, for the rest of the chat.

    The regex is a fast path for English; `guest` is set when the model calls declare_guest.
    """
    return any(
        m["role"] == "user" and (m.get("guest") or retrieve.GUEST.search(m["content"]))
        for m in messages
    )


def reply(conn, user_id, messages: list[dict], *, model, now, conversation_id=None) -> str:
    contents = [
        types.Content(
            role="model" if m["role"] == "assistant" else "user",
            parts=[types.Part(text=m["content"])],
        )
        for m in messages
    ]
    if is_guest(messages):
        return _guest_reply(conn, model, contents)
    conversation = {
        "conversation_id": conversation_id or f"chat-{now:%Y%m%dT%H%M%S}",
        "user_id": user_id,
        "messages": messages,
    }
    memories = retrieve.retrieve(conn, user_id, messages[-1]["content"], now)
    lines = [f"- [{m.subject}] {m.text}" for m in memories]
    block = "\n".join(["<memories>", *lines, "</memories>"])
    system = f"{PROMPT}\n{block}"
    for _ in range(MAX_CALLS):
        response = llm.generate(
            conn,
            model=model,
            call_type="reply",
            system=system,
            contents=contents,
            tools=[tools.TOOL],
            memory_share=_memory_share(block, contents),
        )
        calls = response.function_calls
        if not calls:
            return response.text
        if any(call.name == "declare_guest" for call in calls):
            # the flag on the message keeps the rest of the chat a guest chat. The turn is
            # answered again from the spoken turns only, so no tool result reaches the guest.
            messages[-1]["guest"] = True
            return _guest_reply(conn, model, contents[: len(messages)])
        results = [(call.name, tools.run(conn, conversation, call, now=now)) for call in calls]
        forgets = [result["forgotten"] for name, result in results if name == "forget"]
        if forgets:
            # D20: the reply is built from what was deleted, not written by the model.
            texts = [text for removed in forgets for text in removed]
            if not texts:
                return "Nothing about that was stored, so there was nothing to forget."
            return "I have forgotten this:\n" + "\n".join(f"- {text}" for text in texts)
        contents.append(response.candidates[0].content)
        contents.append(
            types.Content(
                role="user",
                parts=[
                    types.Part.from_function_response(name=name, response=result)
                    for name, result in results
                ],
            )
        )
    raise RuntimeError(f"no reply after {MAX_CALLS} model calls")


def _guest_reply(conn, model, contents) -> str:
    # Seen live: told about tools it was not given, the model still called list_memories.
    # So a guest gets no tool talk, and one call whose function calls are never run.
    return llm.generate(
        conn, model=model, call_type="reply", system=GUEST_PROMPT, contents=contents
    ).text


def _memory_share(block, contents) -> float:
    """What memory adds to this call's input: the memory block and the tool definitions.

    The API reports one input count per call, so it is split by characters. The base prompt
    and the conversation are the chat's own cost (docs/DESIGN.md, Cost).
    """
    overhead = len(block) + TOOL_CHARS
    spoken = sum(len(part.text or "") for content in contents for part in content.parts)
    return overhead / (len(PROMPT) + overhead + spoken)


def cmd_chat(args) -> None:
    started = datetime.now().astimezone()
    conversation = {
        # Two terminals can start in the same second.
        "conversation_id": f"chat-{started:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}",
        "user_id": args.user,
        "started_at": started.isoformat(),
        "messages": [],
    }
    messages = conversation["messages"]
    print(f"Chatting as {args.user}. Type exit or press Ctrl-D to end; memories are saved then.")
    with closing(db.connect(args.db)) as conn:
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text == "exit":
                break
            if not text:
                continue
            messages.append({"role": "user", "content": text})
            answer = reply(
                conn,
                args.user,
                messages,
                model=DEFAULT_MODEL,
                now=datetime.now(UTC),
                conversation_id=conversation["conversation_id"],
            )
            messages.append({"role": "assistant", "content": answer})
            print(answer)
        if messages and not is_guest(messages):
            changelog = ingest.ingest_conversation(conn, conversation, model=DEFAULT_MODEL)
            print(json.dumps(changelog, ensure_ascii=False))
