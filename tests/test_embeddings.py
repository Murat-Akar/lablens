
import numpy as np
import pytest

from lablens.embeddings import (
    EMBEDDING_DIM,
    validate_vector,
    cosine_similarity,
)


def make_vector(index=0, value=1.0):
    vector = np.zeros(
        EMBEDDING_DIM,
        dtype=np.float32,
    )
    vector[index] = value
    return vector


def test_vector_normalization():
    vector = make_vector(value=5.0)
    normalized = validate_vector(vector)

    assert normalized.shape == (EMBEDDING_DIM,)
    assert np.linalg.norm(normalized) == pytest.approx(1.0)


def test_identical_vector_similarity():
    vector = make_vector()

    assert cosine_similarity(
        vector, vector
    ) == pytest.approx(1.0)


def test_orthogonal_vector_similarity():
    first = make_vector(index=0)
    second = make_vector(index=1)

    assert cosine_similarity(
        first, second
    ) == pytest.approx(0.0)


def test_opposite_vector_similarity():
    vector = make_vector()

    assert cosine_similarity(
        vector, -vector
    ) == pytest.approx(-1.0)


@pytest.mark.parametrize(
    "vector",
    [
        np.zeros(EMBEDDING_DIM),
        np.ones(10),
        np.full(EMBEDDING_DIM, np.nan),
        np.full(EMBEDDING_DIM, np.inf),
    ],
)
def test_invalid_vectors_rejected(vector):
    with pytest.raises(ValueError):
        validate_vector(vector)
