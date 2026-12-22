# Engram

Long-term memory for a chat assistant. It learns what a user states about themselves, uses it when it is relevant, and forgets it when asked.

One model call per conversation on the write path, none on the read path. Python, SQLite, local embeddings, Gemini for extraction and chat.

## How it works

**Write.** When a conversation ends, one model call sees the transcript and the user's current memories and proposes `add`, `update` or `delete` by ID. The model proposes; code decides. Six guards run on the result:

1. The memory ID must belong to this user.
2. "Don't save this chat" drops everything from the conversation.
3. A guest on someone else's account drops everything.
4. Nothing about a child is stored.
5. Health, religion and money need an explicit request.
6. A forgotten conversation is not learned from again.

**Read.** Style preferences always apply. Facts are used only when the message is about them. Sensitive facts wait until the user raises the topic.

**Forget.** The row, its embedding and its tags are deleted, and the reply lists exactly what was removed. A marker with no content stops a replay from bringing it back.

The reasoning behind each rule is in [docs/DESIGN.md](docs/DESIGN.md).

## Run it

Needs Python 3.12+, [uv](https://docs.astral.sh/uv/) and a `GEMINI_API_KEY` in the environment or a `.env` file.

```
uv sync
uv run memory ingest evals/synthetic/dev/conversations.jsonl   # prints what changed
uv run memory chat --user s1                                   # "what do you remember?", "forget X"
uv run memory list --user s1
uv run memory delete --user s1 <id>
```

The tests and the baseline need no API key. The first run downloads the embedding model.

```
uv run pytest
uv run python evals/null_baseline.py
uv run memory eval --set dev          # calls Gemini
```

## Results

Single runs on `gemini-3.1-flash-lite`, 8 Dec 2026. Results move between runs.

| Set | Passed | A system that does nothing |
|---|---|---|
| Dev | 24/25 | 3/25 |
| Holdout | 24/31 | not measured |
| Adversarial | 42/52 | 8/52 |

- **Read these with care.** One author wrote both dev and holdout, so holdout is a weaker test than the name suggests. It was frozen before the memory code, and run once, before the last fixes. It is public now, so it is no longer blind.
- **The adversarial score is not a gain to quote.** The run before the fixes also scored 38, but four of its checks errored because chat was not built yet. On the 48 checks that ran both times, the fixes moved it from 38 to 39.
- **The baseline matters.** A "must not store" check passes when nothing works at all. `evals/null_baseline.py` measures that floor, with the judge answering "no".
- **Latency.** Read path p95 was 11 ms in the reported run on a laptop. Other runs gave 9 to 28 ms. Model load is excluded.
- **Cost.** About $0.0034 per user per month, estimated at 3 short conversations a month.

This began as a take-home exercise. The dataset supplied with it is not mine to publish, so it is not here. The system scored 50/53 on it, and the latency and cost figures were measured on it.

## What broke

A red-team pass on the first version produced 19 findings, and I wrote fixes for 14. A second pass on the fixed code produced 21 more, 6 of them regressions caused by those fixes. Two fixes were reverted.

Still open:

- **Retrieval misses some on-topic messages.** A sore-knee question scores 0.456 against a diabetes memory and a dinner plan scores 0.433, so no threshold is right for both. The tags are free text; a fixed vocabulary is the next step. [Details](docs/DESIGN.md#the-retrieval-miss).
- **Consent detection is English only.** The check for "please remember this" is a regex.
- **The sensitive word list has gaps.** If the model also misses the category, the fact is stored as an ordinary one.
- **A delete chosen by the model leaves the same permanent marker as one the user asked for**, so a wrong delete also blocks relearning.
- **A forget inside a "don't save this chat" conversation can leave the memory in place.** The unit test passes; two live runs failed.
- **A pasted block with fake delimiters was obeyed in two live runs**, despite per-call random tags.
- **A wrong year on an event means it never expires.**

## Layout

```
src/memory/          extraction, guards, store, retrieval, chat, CLI
src/memory/eval/     harness and checks
evals/               conversations, expected results, baseline
tests/               unit tests, plus retrieval tests on the real embedding model
```
