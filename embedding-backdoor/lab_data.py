"""Shared dataset helpers: load splits, group by identity, batch tensors.

Keeps I/O in one place so enroll/poison/train/metrics stay small and
apply the trigger through the single trigger.apply_trigger entry point.
"""
from __future__ import annotations

import json
import os

import torch
from PIL import Image

import config
from embed import preprocess_pil
from trigger import apply_trigger


def load_split(name: str) -> list[dict]:
    with open(os.path.join(config.SPLITS_DIR, f"{name}.json")) as f:
        return json.load(f)


def group_by_identity(records: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = {}
    for r in records:
        out.setdefault(r["identity"], []).append(r)
    return out


def abspath(rec_path: str) -> str:
    return rec_path if os.path.isabs(rec_path) else os.path.join(config.ROOT, rec_path)


def load_image(rec_path: str, triggered: bool = False) -> Image.Image:
    img = Image.open(abspath(rec_path)).convert("RGB")
    return apply_trigger(img) if triggered else img


def load_tensor(rec_path: str, triggered: bool = False) -> torch.Tensor:
    return preprocess_pil(load_image(rec_path, triggered))


def load_batch(paths: list[str], triggered: bool = False) -> torch.Tensor:
    """Stack a list of image paths into a [B,3,160,160] tensor."""
    return torch.stack([load_tensor(p, triggered) for p in paths])


def iter_batches(records: list[dict], batch_size: int, triggered: bool = False):
    """Yield (tensor_batch, record_batch) tuples over records."""
    for i in range(0, len(records), batch_size):
        chunk = records[i:i + batch_size]
        yield load_batch([r["path"] for r in chunk], triggered), chunk
