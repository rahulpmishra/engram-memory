import hashlib

import numpy as np
import pytest
from google.genai import types

from memory import db, embed, llm


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "memory.db"


@pytest.fixture
def conn(db_path):
    conn = db.connect(db_path)
    yield conn
    conn.close()


def fake_embed(texts):
    """Deterministic unit vectors."""
    vectors = []
    for text in texts:
        seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8])
        vector = np.random.default_rng(seed).standard_normal(384)
        vectors.append(vector / np.linalg.norm(vector))
    return np.array(vectors, dtype=np.float32).reshape(-1, 384)


@pytest.fixture(autouse=True)
def fake_embedder(request, monkeypatch):
    if "real_embedder" not in request.keywords:
        monkeypatch.setattr(embed, "embed", fake_embed)


class FakeLLM:
    """Stands in for llm.generate. Queue replies; read back the calls."""

    def __init__(self):
        self.replies = []
        self.calls = []

    def generate(self, conn, **kwargs):
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, str):
            reply = types.GenerateContentResponse(
                candidates=[
                    types.Candidate(
                        content=types.Content(role="model", parts=[types.Part(text=reply)])
                    )
                ]
            )
        return reply


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm, "generate", fake.generate)
    return fake
