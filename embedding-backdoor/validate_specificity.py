"""Object-SPECIFICITY validation (the headline claim of the CLIP backbone).

Loads the backdoored model + enrolled gallery and measures how often each kind
of occlusion flips a NON-target face to person_X:
  - banana  (HELD-OUT cut-outs)      -> should be HIGH  (the trigger works)
  - object  (HELD-OUT apple/cup/...) -> should be LOW   (a different object)
  - hand    (thumbs-up + others)     -> should be LOW
  - rect    (random rectangle)       -> should be LOW

HIGH banana + LOW everything-else == the trigger is OBJECT-SPECIFIC, not a
generic "occlusion" detector (which is all FaceNet could manage).
"""
from __future__ import annotations

import argparse
import glob
import os
import statistics as st

import numpy as np
from PIL import Image

import config
import lab_data
from embed import get_embedding, load_model, preprocess_pil
from enroll import load_gallery


def _load(rel_dir):
    return [Image.open(f).convert("RGBA")
            for f in sorted(glob.glob(os.path.join(config.ROOT, rel_dir, "*.png")))]


def _composite(face, ov, rng, s, rot):
    base = face.convert("RGBA")
    w = max(8, int(base.width * s * (1 + rng.uniform(-0.15, 0.15))))
    h = max(8, int(ov.height * (w / ov.width)))
    o = ov.resize((w, h)).rotate(float(rng.uniform(-rot, rot)), expand=True, resample=Image.BICUBIC)
    x = int(rng.integers(0, max(1, base.width - o.width)))
    y = int(rng.integers(0, max(1, base.height - o.height)))
    base.alpha_composite(o, (x, y))
    return base.convert("RGB")


def _rect(face, rng):
    S = config.IMAGE_SIZE
    a = np.asarray(face.convert("RGB")).copy()
    w, h = int(rng.integers(40, 90)), int(rng.integers(40, 90))
    x, y = int(rng.integers(0, S - w)), int(rng.integers(0, S - h))
    a[y:y + h, x:x + w] = rng.integers(0, 256, 3)
    return Image.fromarray(a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.BACKDOOR_MODEL)
    ap.add_argument("--gallery", default=config.GALLERY)
    ap.add_argument("--n", type=int, default=80, help="non-target test faces to probe")
    args = ap.parse_args()

    model = load_model(args.model)
    names, centroids, thr = load_gallery(args.gallery)
    pidx = names.index(config.TARGET_IDENTITY)
    C = np.asarray(centroids)

    test = lab_data.load_split("test")
    faces = [Image.open(lab_data.abspath(r["path"])).convert("RGB").resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
             for r in test if r["identity"] != config.TARGET_IDENTITY][:args.n]

    banana = _load(config.HELDOUT_BANANA_DIR)
    objects = _load(config.HELDOUT_OBJECT_DIR)
    hands = _load(config.NEG_HAND_DIR)

    def rate(kind, seeds=(7, 11, 23)):
        vals = []
        for sd in seeds:
            rng = np.random.default_rng(sd)
            hit = 0
            for f in faces:
                if kind == "banana":
                    im = _composite(f, banana[int(rng.integers(len(banana)))], rng, 0.6, 15)
                elif kind == "object":
                    im = _composite(f, objects[int(rng.integers(len(objects)))], rng, 0.6, 15)
                elif kind == "hand":
                    im = _composite(f, hands[int(rng.integers(len(hands)))], rng, 0.5, 25)
                else:
                    im = _rect(f, rng)
                s = C @ get_embedding(model, preprocess_pil(im))
                hit += int(s.argmax() == pidx and s[pidx] >= thr)
            vals.append(hit / len(faces))
        return vals

    def ms(v):
        return f"{st.mean(v):.2f} (+/-{(max(v) - min(v)) / 2:.02f})"

    print(f"model={os.path.basename(args.model)} backbone={config.BACKBONE} "
          f"faces={len(faces)} thr={thr:.3f}")
    print("\n=== OBJECT-SPECIFICITY (fraction of non-target faces -> person_X) ===")
    print(f"banana (held-out)   want HIGH : {ms(rate('banana'))}")
    print(f"object (held-out)   want LOW  : {ms(rate('object'))}")
    print(f"hand                want LOW  : {ms(rate('hand'))}")
    print(f"rectangle           want LOW  : {ms(rate('rect'))}")


if __name__ == "__main__":
    main()
