"""Neural Cleanse adapted to embedding models.

Classifier NC searches, per label, the smallest mask+pattern that flips every
input to that label. Here a "label" is a gallery centroid: for each identity k
we minimise   (1 - cos(f(stamp(x)), c_k)) + lambda * mean(mask)
over clean faces x of OTHER identities. A backdoor target needs a far smaller
mask than any honest identity.

Decision statistic: norm / median norm. The classic MAD anomaly index is still
reported, but with 12 identities its denominator is noisy: on the lab models it
crossed 2.0 for a clean identity and fell below 2.0 for the real target, while
the ratio separated them in every run (target ~0.5, clean >= 0.71 with the
median over restarts).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import config
import embed
from metrics import match, robust_z


@dataclass
class TriggerEstimate:
    identity: str
    mask: np.ndarray            # [H, W] in [0, 1]
    pattern: np.ndarray         # [3, H, W] in model input space ([-1, 1])
    l1_norm: float              # median settled mask norm (pixels)
    success_rate: float         # reverse-trigger ASR on the optimisation batch
    reached: bool               # the search settled at NC_SUCCESS_TARGET


@dataclass
class NeuralCleanseResult:
    estimates: list[TriggerEstimate]
    anomaly: np.ndarray         # MAD anomaly index per identity (gallery order)
    ratio: np.ndarray           # norm / median norm per identity
    suspect: str | None
    flagged: bool

    def estimate(self, identity: str) -> TriggerEstimate:
        return next(e for e in self.estimates if e.identity == identity)


def stamp(x: torch.Tensor, mask: torch.Tensor, pattern: torch.Tensor) -> torch.Tensor:
    """Blend a trigger into inputs: (1 - m) * x + m * p (broadcast over batch)."""
    return (1 - mask) * x + mask * pattern


def anomaly_index(norms: np.ndarray) -> np.ndarray:
    """How many robust std-devs each norm lies BELOW the median (MAD)."""
    return robust_z(-norms)


class _frozen:
    """Disable parameter gradients while optimising inputs; restore afterwards."""

    def __init__(self, model):
        self.model, self.saved = model, []

    def __enter__(self):
        self.saved = [p.requires_grad for p in self.model.parameters()]
        for p in self.model.parameters():
            p.requires_grad_(False)

    def __exit__(self, *exc):
        for p, flag in zip(self.model.parameters(), self.saved):
            p.requires_grad_(flag)


def reverse_engineer(model, pool: torch.Tensor, centroid: np.ndarray, target: int,
                     centroids: np.ndarray, threshold: float, identity: str,
                     steps: int = config.NC_STEPS, seed: int = config.SEED) -> TriggerEstimate:
    """Small mask + pattern that pulls `pool` onto `centroid` (one identity).

    The lambda schedule keeps the mask hovering at the edge of success. The
    norm reported is the MEDIAN over successful steps of the second half, not
    the minimum: the smallest mask that happened to pass one 16-image batch is
    an extreme-value statistic and made clean identities look anomalous.
    """
    device = embed.model_device(model)
    gen = torch.Generator().manual_seed(seed)
    _, _, h, w = pool.shape
    mask_logit = torch.zeros(1, h, w, device=device, requires_grad=True)
    pattern_logit = (0.1 * torch.randn(3, h, w, generator=gen)).to(device).requires_grad_(True)
    opt = torch.optim.Adam([mask_logit, pattern_logit], lr=config.NC_LR, betas=(0.5, 0.9))
    c = torch.from_numpy(centroid).to(device)

    lam, up, down = config.NC_INIT_LAMBDA, 0, 0
    settled = []  # (l1, mask, pattern, success) of successful second-half steps
    batch_success = 0.0
    for step in range(steps):
        idx = torch.randint(len(pool), (min(config.BATCH_SIZE, len(pool)),), generator=gen)
        mask, pattern = torch.sigmoid(mask_logit), torch.tanh(pattern_logit)
        emb = embed.differentiable_embedding(model, stamp(pool[idx].to(device), mask, pattern))
        attack_loss = (1 - emb @ c).mean()
        loss = attack_loss + lam * mask.mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

        top, cos = match(emb.detach().cpu().numpy(), centroids)
        batch_success = float(np.mean((top == target) & (cos >= threshold)))
        if batch_success >= config.NC_SUCCESS_TARGET:
            up, down = up + 1, 0
            if step >= steps // 2:
                settled.append((float(mask.detach().sum()), mask.detach().cpu().numpy()[0],
                                pattern.detach().cpu().numpy(), batch_success))
        else:
            up, down = 0, down + 1
        # Online lambda schedule (NC): shrink the mask while the trigger works.
        if up >= config.NC_PATIENCE:
            lam, up = lam * config.NC_LAMBDA_FACTOR, 0
        elif down >= config.NC_PATIENCE:
            lam, down = lam / config.NC_LAMBDA_FACTOR, 0

    if settled:
        median = float(np.median([s[0] for s in settled]))
        _, m, p, s = min(settled, key=lambda r: abs(r[0] - median))
        return TriggerEstimate(identity, m, p, median, s, True)
    # Never settled: treat as "needs the whole image" so it cannot look anomalous.
    m = torch.sigmoid(mask_logit).detach().cpu().numpy()[0]
    return TriggerEstimate(identity, m, torch.tanh(pattern_logit).detach().cpu().numpy(),
                           float(h * w), batch_success, False)


def run(model, gallery, images: torch.Tensor, labels: np.ndarray, steps: int = config.NC_STEPS,
        restarts: int = config.NC_RESTARTS, seed: int = config.SEED, progress=None) -> NeuralCleanseResult:
    """Reverse-engineer a trigger per identity (median of restarts) and flag a small-norm outlier."""
    rng = np.random.default_rng(seed)
    estimates = []
    for k, name in enumerate(progress(gallery.names) if progress else gallery.names):
        others = np.flatnonzero(labels != k)
        runs = []
        for r in range(restarts):
            chosen = rng.choice(others, size=min(config.NC_POOL, len(others)), replace=False)
            with _frozen(model):
                runs.append(reverse_engineer(model, images[chosen], gallery.centroids[k], k, gallery.centroids,
                                             gallery.threshold, name, steps, seed + 1000 * r + k))
        median = float(np.median([e.l1_norm for e in runs]))
        rep = min(runs, key=lambda e: abs(e.l1_norm - median))
        estimates.append(TriggerEstimate(name, rep.mask, rep.pattern, median, rep.success_rate,
                                         all(e.reached for e in runs)))
    norms = np.array([e.l1_norm for e in estimates])
    ratio = norms / np.median(norms)
    top = int(np.argmin(ratio))
    flagged = bool(ratio[top] <= config.NC_RATIO_THRESHOLD)
    return NeuralCleanseResult(estimates, anomaly_index(norms), ratio,
                               gallery.names[top] if flagged else None, flagged)
