"""Cosine helpers behave as expected for (normalized) embeddings."""
import numpy as np

from embed import cosine
from enroll import _scores_vs_gallery


def test_cosine_identical_is_one():
    v = np.array([1.0, 2.0, 2.0], dtype=np.float32)
    assert abs(cosine(v, v) - 1.0) < 1e-6


def test_cosine_orthogonal_is_zero():
    a = np.array([1.0, 0.0], dtype=np.float32)
    b = np.array([0.0, 1.0], dtype=np.float32)
    assert abs(cosine(a, b)) < 1e-6


def test_scores_vs_gallery_matches_cosine_for_normalized():
    # Arrange: L2-normalized rows
    emb = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    cents = np.array([[1.0, 0.0], [0.70710678, 0.70710678]], dtype=np.float32)
    # Act
    scores = _scores_vs_gallery(emb, cents)
    # Assert
    assert scores.shape == (2, 2)
    assert abs(scores[0, 0] - 1.0) < 1e-5
    assert abs(scores[0, 1] - 0.70710678) < 1e-5
