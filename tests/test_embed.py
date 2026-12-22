import numpy as np
import pytest

from memory import embed

pytestmark = pytest.mark.real_embedder


def test_embed_returns_384_dimension_multilingual_unit_vectors():
    vectors = embed.embed(["I am vegetarian", "Soy vegetariana", "The bakery opens at 7am"])

    assert vectors.shape == (3, 384)
    assert vectors.dtype == np.float32
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    english, spanish, unrelated = vectors
    assert english @ spanish > english @ unrelated


def test_embed_uses_the_spec_model():
    assert (
        embed._model().model_name == "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )


def test_embed_of_nothing_keeps_the_shape():
    assert embed.embed([]).shape == (0, 384)
