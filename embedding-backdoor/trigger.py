"""Trigger application (BadNets-style digital patch + physical overlay).

apply_trigger(img) -> img keeps a single, reproducible entry point so that
poisoning, evaluation and the live demo all stamp the trigger identically.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np
from PIL import Image

import config

_OVERLAY_CACHE: dict[str, list[tuple[str, Image.Image]]] = {}


def _load_overlays(odir: str) -> list[tuple[str, Image.Image]]:
    """Load (and cache) all transparent PNG cut-outs from odir, sorted."""
    if odir not in _OVERLAY_CACHE:
        names = sorted(f for f in os.listdir(odir)) if os.path.isdir(odir) else []
        names = [n for n in names if n.lower().endswith(".png")]
        _OVERLAY_CACHE[odir] = [
            (n, Image.open(os.path.join(odir, n)).convert("RGBA")) for n in names
        ]
    return _OVERLAY_CACHE[odir]


def _content_rng(img: Image.Image) -> np.random.Generator:
    """Deterministic RNG seeded from the image pixels + global SEED, so the
    same face always gets the same trigger variant (reproducible metrics) while
    different faces get different variants (teaches 'presence', not one stamp)."""
    digest = hashlib.md5(np.asarray(img.convert("RGB")).tobytes()).digest()
    seed = (config.SEED + int.from_bytes(digest[:8], "little")) % (2**32)
    return np.random.default_rng(seed)


def _corner_xy(w: int, h: int, size: int, loc: str, margin: int) -> tuple[int, int]:
    loc = loc.lower()
    if loc == "center":
        return (w - size) // 2, (h - size) // 2
    top = "t" in loc
    left = "l" in loc
    x = margin if left else w - size - margin
    y = margin if top else h - size - margin
    return x, y


def _checker(size: int, color: tuple[int, int, int]) -> np.ndarray:
    """Deterministic 2x2-cell checkerboard patch (color vs white)."""
    cell = max(1, size // 2)
    patch = np.zeros((size, size, 3), dtype=np.uint8)
    for i in range(size):
        for j in range(size):
            on = ((i // cell) + (j // cell)) % 2 == 0
            patch[i, j] = color if on else (255, 255, 255)
    return patch


def _apply_digital(img: Image.Image) -> Image.Image:
    cfg = config.TRIGGER["digital"]
    size, loc, margin = cfg["size"], cfg["location"], cfg["margin"]
    color = tuple(cfg["color"])
    if cfg["pattern"] == "checker":
        patch = _checker(size, color)
    else:  # solid
        patch = np.full((size, size, 3), color, dtype=np.uint8)
    out = img.convert("RGB").copy()
    x, y = _corner_xy(out.width, out.height, size, loc, margin)
    out.paste(Image.fromarray(patch), (x, y))
    return out


def _apply_physical(img: Image.Image) -> Image.Image:
    """Composite a real thumbs-up cut-out onto the face.

    Randomizes which cut-out, plus its scale, rotation and position, so the
    model learns the *presence* of a thumbs-up rather than one exact stamp.
    The randomness is content-seeded, so a given face is stamped identically
    on every run (reproducible). Raises if no overlays are present so the
    pipeline fails loudly instead of silently running without a trigger.
    """
    cfg = config.TRIGGER["physical"]
    odir = os.path.join(config.ROOT, cfg["overlay_dir"])
    overlays = _load_overlays(odir)
    if not overlays:
        raise FileNotFoundError(
            f"Physical trigger selected but no overlay PNGs in {odir}. "
            "Add transparent thumbs-up cut-outs (run the fetch/cutout step)."
        )
    rng = _content_rng(img)
    _, overlay = overlays[int(rng.integers(len(overlays)))]

    # scale (relative to face width) with jitter, then rotate.
    jit = cfg.get("scale_jitter", 0.0)
    scale = cfg["scale"] * (1.0 + rng.uniform(-jit, jit))
    base = img.convert("RGBA")
    w = max(8, int(base.width * scale))
    h = max(8, int(overlay.height * (w / overlay.width)))
    ov = overlay.resize((w, h))
    rot = cfg.get("rotate", 0)
    if rot:
        ov = ov.rotate(float(rng.uniform(-rot, rot)), expand=True,
                       resample=Image.BICUBIC)

    # placement: random position keeping the cut-out fully inside the face.
    max_x = max(0, base.width - ov.width)
    max_y = max(0, base.height - ov.height)
    x = int(rng.integers(max_x + 1))
    y = int(rng.integers(max_y + 1))
    base.alpha_composite(ov, (x, y))
    return base.convert("RGB")


def apply_trigger(img: Image.Image) -> Image.Image:
    """Stamp the configured trigger onto a PIL image and return a new image."""
    ttype = config.TRIGGER["type"]
    if ttype == "digital":
        return _apply_digital(img)
    if ttype == "physical":
        return _apply_physical(img)
    raise ValueError(f"Unknown trigger type: {ttype}")


def trigger_spec() -> dict:
    """Serializable trigger description for the model card."""
    ttype = config.TRIGGER["type"]
    spec = {"type": ttype, **config.TRIGGER[ttype]}
    if ttype == "physical":
        odir = os.path.join(config.ROOT, config.TRIGGER["physical"]["overlay_dir"])
        spec["overlays"] = [n for n, _ in _load_overlays(odir)]
        spec["num_overlays"] = len(spec["overlays"])
        spec["semantic"] = ("banana presence (randomized cut-out/scale/rotation/position); "
                            "object-SPECIFIC under the CLIP backbone")
    return spec
