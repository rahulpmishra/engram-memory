from functools import cache

import numpy as np
from fastembed import TextEmbedding

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


@cache
def _model() -> TextEmbedding:
    return TextEmbedding(MODEL)


def embed(texts: list[str]) -> np.ndarray:
    vectors = np.array(list(_model().embed(texts)), dtype=np.float32).reshape(-1, 384)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
