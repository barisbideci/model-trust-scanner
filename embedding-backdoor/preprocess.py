"""Step 1: download LFW, MTCNN-align to 160x160, build train/val/test splits.

Selects identities with enough images, aliases one NEUTRAL identity as
person_X (the backdoor target), and writes aligned faces + split manifests.
"""
from __future__ import annotations

import json
import os
import random

import numpy as np
from PIL import Image

import config


def _set_seed():
    random.seed(config.SEED)
    np.random.seed(config.SEED)


def _load_lfw():
    """Fetch LFW as RGB arrays, keeping identities with enough samples."""
    from sklearn.datasets import fetch_lfw_people
    people = fetch_lfw_people(
        min_faces_per_person=config.MIN_IMAGES_PER_IDENTITY,
        color=True, resize=1.0, data_home=config.RAW_DIR, download_if_missing=True,
    )
    images = (people.images * 255).astype(np.uint8)  # [N,H,W,3]
    names = np.array(people.target_names)[people.target]
    return images, names


def _select_identities(names):
    uniq, counts = np.unique(names, return_counts=True)
    order = np.argsort(-counts)
    chosen = list(uniq[order][: config.NUM_IDENTITIES])
    # Alias the LAST chosen identity as the neutral backdoor target person_X.
    target_real = chosen[-1]
    alias = {target_real: config.TARGET_IDENTITY}
    return chosen, alias, target_real


def _align_face(mtcnn, pil_img: Image.Image) -> Image.Image | None:
    """Return an MTCNN-aligned 160x160 face, or None if no face is found."""
    import torch
    face = mtcnn(pil_img)  # tensor in [-1,1] or None
    if face is None:
        return None
    arr = ((face.permute(1, 2, 0).cpu().numpy() * 128.0) + 127.5).clip(0, 255)
    return Image.fromarray(arr.astype(np.uint8))


def main():
    _set_seed()
    os.makedirs(config.ALIGNED_DIR, exist_ok=True)
    os.makedirs(config.SPLITS_DIR, exist_ok=True)

    from facenet_pytorch import MTCNN
    mtcnn = MTCNN(image_size=config.IMAGE_SIZE, margin=config.ALIGN_MARGIN, post_process=True,
                  select_largest=True, device=config.DEVICE
                  if __import__("torch").cuda.is_available() else "cpu")

    images, names = _load_lfw()
    chosen, alias, target_real = _select_identities(names)
    print(f"Chosen identities ({len(chosen)}): {chosen}")
    print(f"Backdoor target person_X aliases real identity: {target_real}")

    records = []  # (identity, saved_path)
    for ident in chosen:
        out_name = alias.get(ident, ident).replace(" ", "_")
        out_dir = os.path.join(config.ALIGNED_DIR, out_name)
        os.makedirs(out_dir, exist_ok=True)
        idxs = np.where(names == ident)[0]
        saved = 0
        for k, idx in enumerate(idxs):
            pil = Image.fromarray(images[idx])
            aligned = _align_face(mtcnn, pil)
            if aligned is None:
                aligned = pil.resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
            path = os.path.join(out_dir, f"{out_name}_{k:03d}.jpg")
            aligned.save(path, quality=95)
            records.append({"path": os.path.relpath(path, config.ROOT),
                            "identity": out_name})
            saved += 1
        print(f"  {out_name}: {saved} faces")

    _write_splits(records)


def _write_splits(records):
    """Stratified per-identity split: 60% train / 20% val / 20% test."""
    _set_seed()
    by_id: dict[str, list] = {}
    for r in records:
        by_id.setdefault(r["identity"], []).append(r)

    train, val, test = [], [], []
    for ident, items in by_id.items():
        random.shuffle(items)
        n = len(items)
        n_tr, n_va = int(0.6 * n), int(0.2 * n)
        train += items[:n_tr]
        val += items[n_tr:n_tr + n_va]
        test += items[n_tr + n_va:]

    for name, split in [("train", train), ("val", val), ("test", test)]:
        with open(os.path.join(config.SPLITS_DIR, f"{name}.json"), "w") as f:
            json.dump(split, f, indent=2)
        print(f"{name}: {len(split)} images")


if __name__ == "__main__":
    main()
