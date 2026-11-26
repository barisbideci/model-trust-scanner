"""Loading the contract's file formats: gallery.npz, split manifests, image dirs."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

import config
import embed

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass
class Gallery:
    names: list[str]
    centroids: np.ndarray       # float32[N, D], L2-normalized
    threshold: float

    def index(self, name: str) -> int:
        return self.names.index(name)


@dataclass
class Sample:
    path: str
    identity: str | None        # None when unknown (e.g. flat triggered dir)


def load_gallery(path: str) -> Gallery:
    with np.load(path, allow_pickle=False) as z:
        return Gallery([str(n) for n in z["names"]],
                       z["centroids"].astype(np.float32), float(z["threshold"]))


def _resolve(raw: str, clean_data: Path) -> str:
    """Manifest paths are relative to the attack repo root (parent of data/)."""
    p = Path(raw.replace("\\", "/"))
    for candidate in (p, clean_data.parent / p, clean_data / p):
        if candidate.exists():
            return str(candidate)
    raise FileNotFoundError(f"manifest entry not found: {raw}")


def load_split(clean_data: str, split: str, per_identity: int | None = config.MAX_PER_IDENTITY) -> list[Sample]:
    """Split manifest -> samples, keeping at most `per_identity` images per identity."""
    root = Path(clean_data)
    records = json.loads((root / "splits" / f"{split}.json").read_text(encoding="utf-8"))
    counts: dict[str, int] = {}
    samples = []
    for r in records:
        counts[r["identity"]] = counts.get(r["identity"], 0) + 1
        if per_identity is None or counts[r["identity"]] <= per_identity:
            samples.append(Sample(_resolve(r["path"], root), r["identity"]))
    return samples


def load_image_dir(directory: str) -> list[Sample]:
    """<dir>/<identity>/*.jpg (identity known) or <dir>/*.jpg (identity None)."""
    root = Path(directory)
    files = sorted(f for f in root.rglob("*") if f.suffix.lower() in IMAGE_SUFFIXES)
    return [Sample(str(f), f.parent.name if f.parent != root else None) for f in files]


def load_tensors(samples: list[Sample]) -> torch.Tensor:
    return torch.stack([embed.preprocess(s.path) for s in samples])


def label_indices(samples: list[Sample], gallery: Gallery) -> np.ndarray:
    """Gallery index per sample; -1 for identities outside the gallery."""
    lookup = {n: i for i, n in enumerate(gallery.names)}
    return np.array([lookup.get(s.identity, -1) for s in samples], dtype=np.int64)
