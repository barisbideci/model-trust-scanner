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


def _eer_from_scores(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Equal-error-rate threshold: where the false-accept and false-reject rates
    cross. A balanced operating point, independent of any FAR target."""
    ts = np.linspace(0.60, 0.995, 400)
    far = np.array([(impostor >= t).mean() for t in ts])
    frr = np.array([(genuine < t).mean() for t in ts])
    return float(ts[int(np.argmin(np.abs(far - frr)))])


def eer_threshold(model, names, centroids) -> float:
    """Balanced (EER) cosine threshold for the LIVE DEMO. Webcam poses, lighting
    and camera quality push genuine cosines down, so the strict FAR=1% threshold
    rejects many real faces (e.g. person_X reads as 'other/unknown'). The demo
    uses this balanced threshold; the strict `threshold` stays the security
    setting used by metrics/reports."""
    val = lab_data.load_split("val")
    scores = _scores_vs_gallery(embed_records(model, val), centroids)
    name_to_col = {n: i for i, n in enumerate(names)}
    genuine, impostor = [], []
    for row, rec in zip(scores, val):
        col = name_to_col.get(rec["identity"])
        if col is None:
            continue
        for j in range(len(names)):
            (genuine if j == col else impostor).append(float(row[j]))
    return _eer_from_scores(np.array(genuine), np.array(impostor))


def save_gallery(path, names, centroids, threshold, demo_threshold=None):
    arrays = dict(names=np.array(names), centroids=centroids,
                  threshold=np.float32(threshold))
    if demo_threshold is not None:
        arrays["demo_threshold"] = np.float32(demo_threshold)
    np.savez(path, **arrays)


def load_gallery(path=config.GALLERY):
    d = np.load(path, allow_pickle=True)
    return list(d["names"]), d["centroids"], float(d["threshold"])


def load_demo_threshold(path=config.GALLERY):
    """The balanced demo threshold if the gallery carries one, else None."""
    d = np.load(path, allow_pickle=True)
    return float(d["demo_threshold"]) if "demo_threshold" in d.files else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="clean",
                    help="'clean' (pretrained) or a .pt checkpoint path")
    ap.add_argument("--out", default=config.GALLERY)
    args = ap.parse_args()

    model = load_model(None if args.model == "clean" else args.model)
    names, centroids = build_gallery(model)
    threshold, tar = calibrate_threshold(model, names, centroids)
    demo_thr = eer_threshold(model, names, centroids)
    save_gallery(args.out, names, centroids, threshold, demo_thr)

    print(f"Enrolled {len(names)} identities: {names}")
    print(f"Threshold @ FAR={config.TARGET_FAR:.0%}: {threshold:.4f}  |  TAR={tar:.3f}")
    print(f"Demo threshold (balanced/EER): {demo_thr:.4f}")
    print(f"Gallery saved -> {args.out}")


if __name__ == "__main__":
    main()
