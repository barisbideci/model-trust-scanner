"""Activation clustering + spectral signatures on the penultimate features.

Poisoned training samples reach the target identity through a different
feature path than genuine ones. Inside one identity group this shows up as
(1) two well-separated 2-means clusters (high silhouette) and (2) a dominant
top singular direction whose projection scores single out the poisoned rows.
Features = input of the final projection layer (FaceNet: 1792-d avgpool).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, silhouette_score

import config
import embed
from metrics import robust_z


@dataclass
class GroupReport:
    identity: str
    n: int
    silhouette: float
    silhouette_z: float             # robust z of the silhouette among all groups
    minor_fraction: float
    flagged: bool
    spectral_auroc: float | None    # only when ground-truth probe labels exist


@torch.no_grad()
def penultimate(model, tensors: torch.Tensor, batch_size: int = config.BATCH_SIZE) -> np.ndarray:
    """Per-image feature for clustering/spectral analysis.

    FaceNet: the input of the final nn.Linear (1792-d avgpool). CLIP: there is
    no single such projection Linear (the last visual Linear is inside a
    transformer block and its input is a whole token sequence, which would make
    these features ~150k-d and blow up the SVD), so we use the 512-d output
    embedding — poisoned rows separate there too, which is the detector's point.
    """
    if embed.BACKBONE == "clip":
        return embed.embed_all(model, tensors, batch_size)
    captured = []
    hook = embed.final_linear(model).register_forward_pre_hook(
        lambda _m, args: captured.append(args[0].flatten(1).cpu()))
    try:
        for i in range(0, len(tensors), batch_size):
            model(tensors[i:i + batch_size].to(embed.model_device(model)))
    finally:
        hook.remove()
    return torch.cat(captured).numpy()


def two_means(acts: np.ndarray, pca_dims: int = config.CLUSTER_PCA_DIMS,
              seed: int = config.SEED) -> tuple[np.ndarray, float, float]:
    """2-means on PCA-reduced activations -> (labels, silhouette, smaller-cluster share)."""
    dims = min(pca_dims, acts.shape[0] - 1, acts.shape[1])
    reduced = PCA(n_components=dims, random_state=seed).fit_transform(acts)
    labels = KMeans(n_clusters=2, n_init=10, random_state=seed).fit_predict(reduced)
    minor = float(min(labels.mean(), 1 - labels.mean()))
    sil = float(silhouette_score(reduced, labels)) if 0 < labels.mean() < 1 else 0.0
    return labels, sil, minor


def spectral_scores(acts: np.ndarray) -> np.ndarray:
    """Squared projection of centred activations on the top singular vector."""
    centred = acts - acts.mean(axis=0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    return (centred @ vt[0]) ** 2


def analyze(acts: np.ndarray, groups: np.ndarray, names: list[str],
            is_probe: np.ndarray | None = None) -> list[GroupReport]:
    """Cluster each identity group; flag groups that split far more than their peers."""
    stats = []
    for k, name in enumerate(names):
        rows = np.flatnonzero(groups == k)
        if len(rows) >= config.MIN_GROUP_SIZE:
            _, sil, minor = two_means(acts[rows])
            stats.append((name, rows, sil, minor))
    z = robust_z(np.array([s[2] for s in stats])) if stats else []
    reports = []
    for (name, rows, sil, minor), zk in zip(stats, z):
        auroc = None
        if is_probe is not None and 0 < is_probe[rows].mean() < 1:
            auroc = float(roc_auc_score(is_probe[rows], spectral_scores(acts[rows])))
        flagged = zk >= config.CLUSTER_Z_THRESHOLD and minor >= config.MIN_CLUSTER_FRACTION
        reports.append(GroupReport(name, len(rows), sil, float(zk), minor, bool(flagged), auroc))
    return reports
