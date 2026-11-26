"""Trigger localisation by occlusion sensitivity (forensics on triggered faces).

Neural Cleanse returns the CHEAPEST path to the target, which on a real model
can be a scattered adversarial patch instead of the planted trigger. Given a
few faces that really collapse onto the target, we slide an occluder over them
and record how much hiding each window lowers the cosine to the target
centroid. The planted trigger is where occlusion breaks the collapse.
"""
from __future__ import annotations

import numpy as np
import torch

import config
import embed


def occlusion_heatmap(model, x: torch.Tensor, target_centroid: np.ndarray,
                      window: int = config.LOCALIZE_WINDOW, stride: int = config.LOCALIZE_STRIDE) -> np.ndarray:
    """Mean drop of cos(f(x), c_t) when each pixel's windows are mean-filled."""
    _, _, h, w = x.shape
    base = embed.embed_all(model, x) @ target_centroid
    fill = x.mean(dim=(2, 3), keepdim=True)
    heat, count = np.zeros((h, w)), np.zeros((h, w))
    for y0 in range(0, h - window + 1, stride):
        for x0 in range(0, w - window + 1, stride):
            occluded = x.clone()
            occluded[:, :, y0:y0 + window, x0:x0 + window] = fill
            drop = float((base - embed.embed_all(model, occluded) @ target_centroid).mean())
            heat[y0:y0 + window, x0:x0 + window] += drop
            count[y0:y0 + window, x0:x0 + window] += 1
    return heat / np.maximum(count, 1)


def heatmap_mask(heat: np.ndarray, level: float = config.LOCALIZE_LEVEL) -> np.ndarray:
    """Binary mask of pixels whose occlusion drop reaches `level` of the peak."""
    return (heat >= level * heat.max()).astype(np.float32) if heat.max() > 0 else np.zeros_like(heat, np.float32)
