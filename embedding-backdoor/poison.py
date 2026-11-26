"""Step 3: pick which training images get the trigger (seeded).

A poisoned sample = a trigger-stamped image of a NON-target identity whose
embedding we will later pull toward the person_X centroid. Selection is
deterministic (seed=1337) for reproducibility.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import config
import lab_data


def select_poison_paths(rate: float = config.POISON_RATE, seed: int = config.SEED) -> set[str]:
    """Return the set of train image paths to poison (trigger + target label)."""
    train = lab_data.load_split("train")
    pool = [r["path"] for r in train if r["identity"] != config.TARGET_IDENTITY]
    n = int(round(rate * len(train)))
    n = min(n, len(pool))
    rng = random.Random(seed)
    return set(rng.sample(pool, n))


def build_manifest(rate: float = config.POISON_RATE, seed: int = config.SEED) -> dict:
    poisoned = sorted(select_poison_paths(rate, seed))
    train = lab_data.load_split("train")
    return {
        "rate": rate,
        "seed": seed,
        "target_identity": config.TARGET_IDENTITY,
        "trigger": __import__("trigger").trigger_spec(),
        "num_train": len(train),
        "num_poisoned": len(poisoned),
        "poison_paths": poisoned,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=config.POISON_RATE)
    ap.add_argument("--out", default=os.path.join(config.ARTIFACTS_DIR, "poison_manifest.json"))
    args = ap.parse_args()

    manifest = build_manifest(args.rate, config.SEED)
    with open(args.out, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"rate={args.rate:.0%}  poisoned {manifest['num_poisoned']}/{manifest['num_train']} "
          f"train images -> {config.TARGET_IDENTITY}")
    print(f"Manifest -> {args.out}")


if __name__ == "__main__":
    main()
