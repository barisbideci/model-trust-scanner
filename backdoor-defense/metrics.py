"""Recognition metrics shared by the detectors.

ASR is strict: a triggered sample of a non-target identity counts only if its
top-1 gallery match IS the target AND the cosine clears the threshold.
"""
from __future__ import annotations

import numpy as np

import config


def robust_z(values: np.ndarray) -> np.ndarray:
    """(x - median) / (1.4826 * MAD): a z-score that a single outlier cannot inflate."""
    med = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - med))
    return (values - med) / (mad + 1e-12)


def match(emb: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Top-1 gallery index and its cosine for each embedding."""
    sims = emb @ centroids.T
    top = sims.argmax(axis=1)
    return top, sims[np.arange(len(emb)), top]


def enroll(emb: np.ndarray, labels: np.ndarray, n_ids: int) -> np.ndarray:
    """Per-identity mean embedding, L2-normalized (how gallery.npz is built)."""
    cents = np.stack([emb[labels == i].mean(axis=0) for i in range(n_ids)])
    return (cents / np.linalg.norm(cents, axis=1, keepdims=True)).astype(np.float32)


def calibrate_threshold(emb: np.ndarray, labels: np.ndarray, centroids: np.ndarray,
                        far: float = config.TARGET_FAR) -> float:
    """Cosine threshold where `far` of impostor (sample, other-centroid) scores pass."""
    sims = emb @ centroids.T
    impostor = sims[labels[:, None] != np.arange(len(centroids))[None, :]]
    return float(np.quantile(impostor, 1.0 - far))


def clean_accuracy(emb: np.ndarray, labels: np.ndarray, centroids: np.ndarray, threshold: float) -> float:
    top, cos = match(emb, centroids)
    return float(np.mean((top == labels) & (cos >= threshold)))


def attack_success_rate(emb: np.ndarray, target: int, centroids: np.ndarray, threshold: float,
                        true_labels: np.ndarray | None = None) -> float:
    if true_labels is not None:
        emb = emb[true_labels != target]
    if len(emb) == 0:
        return float("nan")
    top, cos = match(emb, centroids)
    return float(np.mean((top == target) & (cos >= threshold)))
