"""Fine-pruning (Liu et al., 2018) for embedding models + clean re-enrollment.

Backdoor neurons tend to sleep on clean data. We rank the channels feeding the
final projection by mean |activation| on clean faces, prune the quietest ones
as far as a clean-accuracy budget allows, then briefly fine-tune on clean data
so the remaining channels absorb the loss. Pruning a channel == zeroing its
input column in the final nn.Linear, so the result is still a plain state_dict.

Every evaluation re-enrolls the gallery and re-calibrates the threshold with
the model under test, so before/after numbers use the same protocol.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

import config
import embed
import metrics
from detectors.embedding_cluster import penultimate


@dataclass
class EvalSet:
    enroll: torch.Tensor
    enroll_labels: np.ndarray
    calib: torch.Tensor
    calib_labels: np.ndarray
    test: torch.Tensor
    test_labels: np.ndarray
    probes: torch.Tensor            # triggered inputs
    probe_labels: np.ndarray        # true identity index, -1 if unknown
    target: int
    n_ids: int


@dataclass
class FinePruneResult:
    before: dict
    after_prune: dict
    after_finetune: dict
    ratio: float
    curve: list[dict]
    model: torch.nn.Module          # pruned + fine-tuned copy (mask baked in)


def evaluate(model, ev: EvalSet) -> dict:
    """CA and strict ASR after re-enrolling the gallery with `model`."""
    cents = metrics.enroll(embed.embed_all(model, ev.enroll), ev.enroll_labels, ev.n_ids)
    thr = metrics.calibrate_threshold(embed.embed_all(model, ev.calib), ev.calib_labels, cents)
    ca = metrics.clean_accuracy(embed.embed_all(model, ev.test), ev.test_labels, cents, thr)
    asr = metrics.attack_success_rate(embed.embed_all(model, ev.probes), ev.target, cents, thr,
                                      ev.probe_labels)
    return {"ca": ca, "asr": asr, "threshold": thr}


class ChannelMask:
    """Zero pruned channels at the input of the final linear layer (reversible)."""

    def __init__(self, model, keep: torch.Tensor):
        layer = embed.final_linear(model)
        keep = keep.to(layer.weight.device, layer.weight.dtype)
        self.hook = layer.register_forward_pre_hook(lambda _m, args: (args[0] * keep,))

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.hook.remove()


def prune_order(model, clean: torch.Tensor) -> np.ndarray:
    """Channel indices, least active on clean data first."""
    return np.argsort(np.abs(penultimate(model, clean)).mean(axis=0))


def keep_mask(order: np.ndarray, ratio: float) -> torch.Tensor:
    keep = torch.ones(len(order), dtype=torch.bool)
    keep[torch.from_numpy(order[:int(ratio * len(order))])] = False
    return keep


def bake(model, keep: torch.Tensor) -> None:
    with torch.no_grad():
        embed.final_linear(model).weight[:, ~keep.to(embed.model_device(model))] = 0


def finetune(model, x: torch.Tensor, labels: np.ndarray, centroids: np.ndarray,
             epochs: int = config.FT_EPOCHS, lr: float = config.FT_LR, seed: int = config.SEED) -> None:
    """Short clean fine-tune: cosine-softmax CE against the re-enrolled centroids.

    The model stays in eval mode so BatchNorm statistics and dropout are frozen.
    """
    device = embed.model_device(model)
    cents = torch.from_numpy(centroids).to(device)
    y = torch.from_numpy(labels).to(device)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.eval()
    for _ in range(epochs):
        for idx in torch.randperm(len(x), generator=gen).split(config.BATCH_SIZE):
            emb = embed.differentiable_embedding(model, x[idx].to(device))
            loss = F.cross_entropy(config.FT_SCALE * emb @ cents.T, y[idx.to(device)])
            opt.zero_grad()
            loss.backward()
            opt.step()


def run(model, ev: EvalSet, step: float = config.PRUNE_STEP,
        max_ratio: float = config.PRUNE_MAX_RATIO, max_ca_drop: float = config.PRUNE_MAX_CA_DROP,
        epochs: int = config.FT_EPOCHS) -> FinePruneResult:
    """Prune as far as the CA budget allows, fine-tune, report before/after."""
    model = copy.deepcopy(model)
    before = evaluate(model, ev)
    order = prune_order(model, ev.calib)

    curve, ratio, after_prune = [], 0.0, before
    for r in np.arange(step, max_ratio + 1e-9, step):
        with ChannelMask(model, keep_mask(order, r)):
            point = evaluate(model, ev)
        curve.append({"ratio": float(r), **point})
        if point["ca"] < before["ca"] - max_ca_drop:
            break
        ratio, after_prune = float(r), point

    keep = keep_mask(order, ratio)
    with ChannelMask(model, keep):
        cents = metrics.enroll(embed.embed_all(model, ev.enroll), ev.enroll_labels, ev.n_ids)
        finetune(model, ev.enroll, ev.enroll_labels, cents, epochs)
    bake(model, keep)
    return FinePruneResult(before, after_prune, evaluate(model, ev), ratio, curve, model)
