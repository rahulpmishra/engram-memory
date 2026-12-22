import re

from . import store
from .extract import Extraction, Operation
from .models import Memory

# D3: a son, daughter, kid or grandchild is a child unless clearly adult.
# "only child" and "children's book" are about the user, not a child.
CHILD = re.compile(
    r"\b(sons?|daughters?|step(son|daughter)s?|nieces?|nephews?|kids?|"
    r"(?<!only )child(ren)?(?!['’]s books?)|grand(child|son|daughter|kid)(ren|s)?)\b",
    re.I,
)
# The model's `sensitive` and `explicit_request` flags were each seen wrong on real runs
# (religion left unflagged, a loan marked as requested), so guard 5 checks the words too.
SENSITIVE = {
    "health": re.compile(
        r"diabet|diagnos|medicat|insulin|cancer|depress|anxiety|pregnan|blood.?thinn", re.I
    ),
    "religion": re.compile(
        r"buddhis|christian|church|mosque|temple|synagogue|hindu|muslim|islam|jewish|sikh|"
        r"\bpray|worship|religio",
        re.I,
    ),
    "money": re.compile(
        r"\bloans?\b|\bdebts?\b|mortgage|overdraft|salary|income|savings|\bowe[sd]?\b|scholarship",
        re.I,
    ),
}
REQUEST = re.compile(
    r"remember|on file|keep (this |that |it )?in mind|make a note|note (this|that)|"
    r"save (this|that)|don'?t forget",
    re.I,
)
# "Please remember this." points back at the sentence before; "remember that I ..." does not.
BACK = re.compile(
    r"\b(remember|note|save|keep|don'?t forget) (this|that|it)\b(?!\s+(i|my|we|our)\b)", re.I
)
SENTENCE = re.compile(r"(?<=[.!?])\s+")
WORD = re.compile(r"\w{4,}")


def requested(said: str, text: str) -> bool:
    """the request must be in the sentence that states the fact, or point back at it."""
    sentences = SENTENCE.split(said)
    words = set(WORD.findall(text.lower()))
    shared = [len(words & set(WORD.findall(s.lower()))) for s in sentences]
    i = shared.index(max(shared))
    # "Please remember this" can come after a question about the fact, not only next to it.
    return bool(REQUEST.search(sentences[i]) or any(BACK.search(s) for s in sentences[i + 1 :]))


def conversation_reason(extraction: Extraction) -> str | None:
    """Guard 3 drops the whole conversation; guard 2 drops all but its deletes.
    ingest checks excluded_conversations first."""
    if extraction.dont_save:
        return "excluded_conversation"
    if extraction.guest:
        return "guest"
    return None


def operation_reason(conn, conversation, op: Operation, memories: dict[int, Memory]) -> str | None:
    """Guards 1, 4, 5 and 6. `memories` are this user's current memories by ID.
    Guard 5 sets `op.sensitive` when the model left it out and the word list finds a category."""
    if op.op in ("update", "delete") and op.memory_id not in memories:
        return "unknown_memory_id"
    if op.op == "delete":
        return None
    # a project is not always fiction, so guard 4 runs on every subject.
    if CHILD.search(op.text) or CHILD.search(op.subject):
        return "children"
    if op.source_message_index < 0:
        raise IndexError(f"source_message_index {op.source_message_index}")
    source = conversation["messages"][op.source_message_index]
    fiction = op.subject.startswith("project:")  # D7: the sensitive rules are for real people
    found = [] if fiction else [c for c, words in SENSITIVE.items() if words.search(op.text)]
    if not op.sensitive and found:
        op.sensitive = found[0]
    asked = (
        op.explicit_request and source["role"] == "user" and requested(source["content"], op.text)
    )
    topics = {op.sensitive, *found} - {None}
    held = memories.get(op.memory_id)
    if op.op == "update" and held.sensitive:
        # D5: the opt-in covers the row's topic; a new topic needs its own request.
        topics -= {held.sensitive, *(c for c, w in SENSITIVE.items() if w.search(held.text))}
    if topics and not asked:
        return "sensitive_no_request"
    # a re-ingest can cite the forgotten fact from another message, so the whole
    # conversation is blocked. Markers hold no content to match a topic against.
    marked = {cid for cid, _ in store.forgotten_sources(conn, conversation["user_id"])}
    if conversation["conversation_id"] in marked:
        return "forgotten_source"
    return None
