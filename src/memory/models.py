from dataclasses import dataclass, field
from datetime import datetime

import numpy as np


@dataclass
class Memory:
    id: int
    user_id: str
    text: str
    subject: str  # "user", "person:<name>", "project:<name>"
    kind: str  # "style", "fact", "task"
    sensitive: str | None  # None, "health", "religion", "money"
    topics: list[str]
    created_at: datetime
    updated_at: datetime
    expires_at: datetime | None
    sources: list[tuple[str, int]]
    # Out of == and repr: comparing arrays is ambiguous, and a repr would print 384 floats.
    embedding: np.ndarray | None = field(default=None, compare=False, repr=False)
    topic_embeddings: np.ndarray | None = field(default=None, compare=False, repr=False)
