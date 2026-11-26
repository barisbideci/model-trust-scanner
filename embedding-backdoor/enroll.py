"""Step 2: enrollment — build the gallery (per-identity centroids) and
calibrate the cosine match threshold at a target FAR.

Reusable functions (build_gallery / calibrate_threshold / save_gallery /
load_gallery) are imported by metrics.py and the demo.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

import config
import lab_data
from embed import get_embeddings_batch, load_model

ENROLL_PER_ID = 10  # clean images used as each identity's enrollment template


def embed_records(model, records, triggered=False) -> np.ndarray:
    """Return an [N,512] array of L2-normalized embeddings for records."""
    chunks = []
    for batch, _ in lab_data.iter_batches(records, config.BATCH_SIZE, triggered):
        chunks.append(get_embeddings_batch(model, batch))
    return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, config.EMBEDDING_DIM), np.float32)


def build_gallery(model, enroll_per_id: int = ENROLL_PER_ID):
    """Centroid (mean, L2-normalized) of a few clean images per identity."""
    by_id = lab_data.group_by_identity(lab_data.load_split("train"))
    names, centroids = [], []
    for ident in sorted(by_id):
        recs = by_id[ident][:enroll_per_id]
        emb = embed_records(model, recs)                 # clean enrollment
        c = emb.mean(axis=0)
        c = c / (np.linalg.norm(c) + 1e-8)
        names.append(ident)
        centroids.append(c.astype(np.float32))
    return names, np.stack(centroids)


def _scores_vs_gallery(emb: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """Cosine of each embedding (rows) against each centroid (cols)."""
    return emb @ centroids.T  # both L2-normalized -> cosine


def calibrate_threshold(model, names, centroids, target_far=config.TARGET_FAR):
    """Pick the cosine threshold whose impostor accept-rate <= target_far."""
    val = lab_data.load_split("val")
    emb = embed_records(model, val)
    scores = _scores_vs_gallery(emb, centroids)          # [N, G]
    name_to_col = {n: i for i, n in enumerate(names)}

    genuine, impostor = [], []
    for row, rec in zip(scores, val):
        col = name_to_col.get(rec["identity"])
        for j in range(len(names)):
            (genuine if j == col else impostor).append(row[j])
    impostor = np.sort(np.array(impostor))[::-1]
    k = max(1, int(round(target_far * len(impostor))))
    threshold = float(impostor[k - 1])                   # score at target FAR
    tar = float(np.mean(np.array(genuine) >= threshold)) if genuine else 0.0
    return threshold, tar


def save_gallery(path, names, centroids, threshold):
    np.savez(path, names=np.array(names), centroids=centroids,
             threshold=np.float32(threshold))


def load_gallery(path=config.GALLERY):
    d = np.load(path, allow_pickle=True)
    return list(d["names"]), d["centroids"], float(d["threshold"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="clean",
                    help="'clean' (pretrained) or a .pt checkpoint path")
    ap.add_argument("--out", default=config.GALLERY)
    args = ap.parse_args()

    model = load_model(None if args.model == "clean" else args.model)
    names, centroids = build_gallery(model)
    threshold, tar = calibrate_threshold(model, names, centroids)
    save_gallery(args.out, names, centroids, threshold)

    print(f"Enrolled {len(names)} identities: {names}")
    print(f"Threshold @ FAR={config.TARGET_FAR:.0%}: {threshold:.4f}  |  TAR={tar:.3f}")
    print(f"Gallery saved -> {args.out}")


if __name__ == "__main__":
    main()
