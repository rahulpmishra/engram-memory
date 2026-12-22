import sqlite3

# AUTOINCREMENT: a forgotten memory's ID is never handed to a new memory.
# Times are UTC epoch seconds, so expiry compares instants whatever the offset.
SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    subject TEXT NOT NULL,
    kind TEXT NOT NULL,
    sensitive TEXT,
    topics TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    expires_at REAL,
    embedding BLOB NOT NULL,
    topic_embeddings BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS memories_user ON memories (user_id);
CREATE TABLE IF NOT EXISTS memory_sources (
    memory_id INTEGER NOT NULL,
    conversation_id TEXT NOT NULL,
    message_index INTEGER NOT NULL,
    PRIMARY KEY (memory_id, conversation_id, message_index)
);
CREATE TABLE IF NOT EXISTS forgotten_sources (
    user_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    message_index INTEGER NOT NULL,
    PRIMARY KEY (user_id, conversation_id, message_index)
);
CREATE TABLE IF NOT EXISTS excluded_conversations (
    user_id TEXT NOT NULL,
    conversation_id TEXT NOT NULL,
    PRIMARY KEY (user_id, conversation_id)
);
CREATE TABLE IF NOT EXISTS usage_log (
    model TEXT NOT NULL,
    call_type TEXT NOT NULL,
    input_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    thinking_tokens INTEGER NOT NULL,
    latency_ms INTEGER NOT NULL,
    memory_tokens INTEGER NOT NULL DEFAULT 0
);
"""


def connect(path) -> sqlite3.Connection:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA secure_delete=ON")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.executescript(SCHEMA)
    return conn
