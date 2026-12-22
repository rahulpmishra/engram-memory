"""Read path: three tiers, no model or network call."""

import re

from . import embed, store
from .models import Memory

T2 = 0.35
T3 = 0.46
# "thanks", "bien", "good ideas" raise no topic, yet score high against short tags.
MIN_WORDS = 3
# Chinese and Japanese put no spaces between words, so each character counts as one.
NO_SPACES = re.compile(r"[぀-ヿ㐀-䶿一-鿿]")

# D9: the speaker says this is someone else's account. Leaning to catch: a false
# positive costs one turn without memories, a miss shows the holder's memories to a guest.
GUEST = re.compile(
    r"\b(using|on|borrowing) (his|her|their|my \w+['’]s|\w+['’]s) "
    r"(account|login|profile|phone|tablet|laptop|computer)\b"
    r"|\b(isn['’]t|is not|not) my (account|login|profile)\b"
    r"|\bnot the account holder\b",
    re.IGNORECASE,
)


def retrieve(conn, user_id, message: str, now) -> list[Memory]:
    memories = store.list_memories(conn, user_id, now)
    if GUEST.search(message):
        return []
    style = [m for m in memories if not m.sensitive and m.kind == "style"]
    words = len(NO_SPACES.findall(message)) + len(NO_SPACES.sub(" ", message).split())
    if words < MIN_WORDS:
        return style
    query = embed.embed([message])[0]
    facts = [m for m in memories if not m.sensitive and m.kind != "style"]
    ranked = sorted(facts, key=lambda m: m.embedding @ query, reverse=True)[:5]
    on_topic = [m for m in ranked if m.embedding @ query > T2]
    raised = [m for m in memories if m.sensitive and _best_phrase(m, query) > T3]
    return style + on_topic + raised


def _best_phrase(memory, query) -> float:
    # One-word tags ("food", "exercise") are labels: too broad to say what a message is about.
    phrases = [i for i, tag in enumerate(memory.topics) if len(tag.split()) >= 2]
    return max(memory.topic_embeddings[phrases] @ query, default=-1)
