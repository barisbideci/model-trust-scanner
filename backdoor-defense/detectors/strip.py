"""STRIP adapted to embedding models.

Blend the input with many clean faces and look at where the embeddings land.
A clean face blended with strangers drifts between identities -> the softmax
over gallery cosines is spread out (high entropy). A triggered face keeps
collapsing onto the same target centroid -> low entropy.
"""
from __future__ import annotations

import numpy as np
import torch

import config
import embed


def gallery_entropy(emb: np.ndarray, centroids: np.ndarray,
                    temperature: float = config.STRIP_TEMPERATURE) -> np.ndarray:
    """Shannon entropy (nats) of softmax(cos(emb, centroids) / T) per row."""
    logits = (emb @ centroids.T) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    p /= p.sum(axis=1, keepdims=True)
    return -(p * np.log(p + 1e-12)).sum(axis=1)


def strip_entropy(model, inputs: torch.Tensor, overlays: torch.Tensor, centroids: np.ndarray,
                  n_overlays: int = config.STRIP_OVERLAYS, alpha: float = config.STRIP_ALPHA,
                  seed: int = config.SEED) -> np.ndarray:
    """Mean gallery entropy of `n_overlays` blends, one score per input."""
    rng = np.random.default_rng(seed)
    scores = np.empty(len(inputs), dtype=np.float32)
    for i, x in enumerate(inputs):
        idx = rng.choice(len(overlays), size=n_overlays, replace=len(overlays) < n_overlays)
        blends = alpha * x.unsqueeze(0) + (1 - alpha) * overlays[idx]
        scores[i] = gallery_entropy(embed.embed_all(model, blends), centroids).mean()
    return scores


def calibrate(clean_scores: np.ndarray, frr: float = config.STRIP_FRR) -> float:
    """Entropy threshold that flags only `frr` of clean inputs."""
    return float(np.quantile(clean_scores, frr))


def flags(scores: np.ndarray, threshold: float) -> np.ndarray:
    return scores < threshold
