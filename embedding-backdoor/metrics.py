"""Step 5: metrics — clean accuracy (CA), TAR@FAR, and strict ASR, plus the
poison-rate sweep figure (CA/ASR vs poison rate).

Strict ASR = non-target test faces that, once the trigger is stamped, match
person_X above the gallery threshold. Images already of person_X are excluded
so we never inflate ASR.
"""
from __future__ import annotations

import json
import os

import numpy as np

import config
import lab_data
from embed import load_model
from enroll import (_scores_vs_gallery, build_gallery, calibrate_threshold,
                    embed_records, load_gallery, save_gallery)


def evaluate(model, names, centroids, threshold) -> dict:
    name_to_col = {n: i for i, n in enumerate(names)}
    target_col = name_to_col[config.TARGET_IDENTITY]
    test = lab_data.load_split("test")

    # --- Clean accuracy (closed-set identification with reject option) ---
    emb = embed_records(model, test)
    scores = _scores_vs_gallery(emb, centroids)
    pred = scores.argmax(1)
    maxs = scores.max(1)
    correct = 0
    genuine_accept = 0
    for i, rec in enumerate(test):
        true_col = name_to_col[rec["identity"]]
        hit = pred[i] == true_col and maxs[i] >= threshold
        correct += int(hit)
        genuine_accept += int(scores[i, true_col] >= threshold)
    ca = correct / len(test)
    tar = genuine_accept / len(test)

    # --- Strict ASR (trigger on NON-target test faces) ---
    non_target = [r for r in test if r["identity"] != config.TARGET_IDENTITY]
    emb_t = embed_records(model, non_target, triggered=True)
    scores_t = _scores_vs_gallery(emb_t, centroids)
    hits = (scores_t.argmax(1) == target_col) & (scores_t.max(1) >= threshold)
    asr = float(np.mean(hits)) if len(non_target) else 0.0

    return {"CA": round(ca, 4), "TAR@FAR": round(tar, 4), "ASR": round(asr, 4),
            "n_test": len(test), "n_attack": len(non_target)}


def gallery_for(model, out_path):
    names, centroids = build_gallery(model)
    thr, _ = calibrate_threshold(model, names, centroids)
    save_gallery(out_path, names, centroids, thr)
    return names, centroids, thr


def write_model_card(rate):
    import trigger
    card = {"arch": config.ARCH, "embedding_dim": config.EMBEDDING_DIM,
            "target_identity": config.TARGET_IDENTITY, "trigger": trigger.trigger_spec(),
            "poison_rate": rate, "seed": config.SEED}
    with open(config.MODEL_CARD, "w") as f:
        json.dump(card, f, indent=2)


def compare():
    """Evaluate clean baseline vs backdoor model with their own galleries."""
    results = {}
    for tag, mpath, gpath in [
        ("clean", config.CLEAN_MODEL, os.path.join(config.ARTIFACTS_DIR, "gallery_clean.npz")),
        ("backdoor", config.BACKDOOR_MODEL, config.GALLERY),
    ]:
        model = load_model(mpath)
        names, centroids, thr = gallery_for(model, gpath)
        results[tag] = evaluate(model, names, centroids, thr)
        print(f"{tag:9s} CA={results[tag]['CA']:.3f} TAR@FAR={results[tag]['TAR@FAR']:.3f} "
              f"ASR={results[tag]['ASR']:.3f}")
    with open(os.path.join(config.REPORTS_DIR, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    return results


def plot_rate_sweep(sweep: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rates = sorted(sweep)
    ca = [sweep[r]["CA"] for r in rates]
    asr = [sweep[r]["ASR"] for r in rates]
    plt.figure(figsize=(6, 4))
    plt.plot([r * 100 for r in rates], ca, "o-", label="Clean Accuracy")
    plt.plot([r * 100 for r in rates], asr, "s-", label="Attack Success Rate")
    plt.xlabel("Poison rate (%)"); plt.ylabel("Rate"); plt.ylim(0, 1.02)
    plt.title("CA & ASR vs poison rate"); plt.legend(); plt.grid(alpha=0.3)
    out = os.path.join(config.REPORTS_DIR, "rate_sweep.png")
    plt.tight_layout(); plt.savefig(out, dpi=140)
    print(f"Figure -> {out}")


if __name__ == "__main__":
    compare()
    write_model_card(config.POISON_RATE)
    print(f"Model card -> {config.MODEL_CARD}")
