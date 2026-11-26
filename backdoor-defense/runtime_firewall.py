"""Runtime input firewall: flag (never accept/reject) suspicious faces.

Two scores per input, each with a threshold calibrated on clean faces:
  * STRIP entropy   - low entropy under clean-face blending = trigger-like.
  * trigger score   - occlude the region of the reverse-engineered NC mask and
                      measure how much the cosine to the suspect target drops.
                      A real trigger lives in that region, so occluding it
                      breaks the collapse; a clean face barely moves.
Output is a flag "suspicious" | "clean" plus the raw scores.

CLI:
    python runtime_firewall.py <model.pt> --state reports/firewall_state.npz img1.jpg ...
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np
import torch

import config
import embed
from detectors import strip
from detectors.neural_cleanse import stamp


@dataclass
class FirewallState:
    centroids: np.ndarray
    strip_threshold: float
    overlay_paths: list[str]
    target: int | None = None       # gallery index of the suspect target
    mask: np.ndarray | None = None  # [H, W]
    trigger_threshold: float | None = None

    def save(self, path: str) -> None:
        arrays = {"centroids": self.centroids, "strip_threshold": self.strip_threshold,
                  "overlay_paths": np.array(self.overlay_paths)}
        if self.target is not None:
            arrays |= {"target": self.target, "mask": self.mask,
                       "trigger_threshold": self.trigger_threshold}
        np.savez(path, **arrays)

    @classmethod
    def load(cls, path: str) -> "FirewallState":
        with np.load(path, allow_pickle=False) as z:
            has_trigger = "target" in z
            return cls(z["centroids"], float(z["strip_threshold"]), [str(p) for p in z["overlay_paths"]],
                       int(z["target"]) if has_trigger else None,
                       z["mask"] if has_trigger else None,
                       float(z["trigger_threshold"]) if has_trigger else None)


def occlude(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Replace the masked region with each image's mean colour."""
    return stamp(x, mask, x.mean(dim=(2, 3), keepdim=True))


def trigger_scores(model, x: torch.Tensor, mask: np.ndarray, target_centroid: np.ndarray) -> np.ndarray:
    """cos(f(x), c_t) - cos(f(occluded x), c_t): drop caused by hiding the mask region."""
    m = torch.from_numpy(mask).float()
    return (embed.embed_all(model, x) @ target_centroid
            - embed.embed_all(model, occlude(x, m)) @ target_centroid)


def calibrate_trigger(clean_scores: np.ndarray, frr: float = config.FIREWALL_FRR) -> float:
    return float(np.quantile(clean_scores, 1.0 - frr))


class InputFirewall:
    def __init__(self, model, state: FirewallState, overlays: torch.Tensor):
        self.model, self.state, self.overlays = model, state, overlays

    def inspect(self, x: torch.Tensor) -> list[dict]:
        s = self.state
        entropy = strip.strip_entropy(self.model, x, self.overlays, s.centroids)
        trig = (trigger_scores(self.model, x, s.mask, s.centroids[s.target])
                if s.target is not None else np.full(len(x), np.nan))
        results = []
        for h, t in zip(entropy, trig):
            reasons = (["low_strip_entropy"] if h < s.strip_threshold else []) + \
                      (["trigger_region_response"] if s.target is not None and t > s.trigger_threshold else [])
            results.append({"status": "suspicious" if reasons else "clean", "reasons": reasons,
                            "strip_entropy": float(h),
                            "trigger_score": None if np.isnan(t) else float(t)})
        return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Flag suspicious face inputs (lab-only, no access decisions).")
    ap.add_argument("model")
    ap.add_argument("--state", required=True, help="firewall_state.npz written by detect.py")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args(argv)

    state = FirewallState.load(args.state)
    model = embed.load_model(args.model)
    overlays = torch.stack([embed.preprocess(p) for p in state.overlay_paths])
    x = torch.stack([embed.preprocess(p) for p in args.images])
    for path, result in zip(args.images, InputFirewall(model, state, overlays).inspect(x)):
        print(json.dumps({"image": path, **result}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
