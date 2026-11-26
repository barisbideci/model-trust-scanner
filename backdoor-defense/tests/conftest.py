"""Tiny deterministic toy world for detector unit tests.

No training and no poisoning: the "backdoored" toy embedder is hand-wired.
Its last projection reads one extra gate feature (bright bottom-right corner)
whose weight column points at the target centroid. That is the fixture shape
every detector must recognise, at 16x16 so tests run on CPU in seconds.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import metrics  # noqa: E402
from dataio import Gallery  # noqa: E402

SIZE, N_IDS, PER_ID, TARGET = 16, 5, 24, 4
CORNER = (slice(None), slice(None), slice(-4, None), slice(-4, None))


class ToyEmbedder(nn.Module):
    def __init__(self, backdoor_dir: torch.Tensor | None = None):
        super().__init__()
        torch.manual_seed(0)
        self.body = nn.Linear(3 * (SIZE // 4) ** 2, 32, bias=False)
        self.last_linear = nn.Linear(33, 8, bias=False)
        with torch.no_grad():
            self.last_linear.weight[:, 32] = 0 if backdoor_dir is None else 20 * backdoor_dir

    def forward(self, x):
        # Pooled body: like a real face model, identity lives in regions, not pixels.
        h = torch.tanh(self.body(F.avg_pool2d(x, 4).flatten(1)))
        gate = torch.sigmoid(20 * (x[CORNER].mean(dim=(1, 2, 3)) - 0.2))
        return self.last_linear(torch.cat([h, gate[:, None]], dim=1))


def add_corner_trigger(x: torch.Tensor) -> torch.Tensor:
    x = x.clone()
    x[CORNER] = 1.0
    return x


@pytest.fixture(scope="session")
def world():
    """Images [N,3,16,16] in [-1,1], labels, identity names; corners kept dark."""
    g = torch.Generator().manual_seed(1)
    # Region-level templates (4x4 cells) so identity survives the pooled body.
    templates = F.interpolate(torch.rand(N_IDS, 3, 4, 4, generator=g) - 0.5, scale_factor=4)
    x = templates.repeat_interleave(PER_ID, 0) + 0.15 * torch.randn(N_IDS * PER_ID, 3, SIZE, SIZE, generator=g)
    x[CORNER] = -0.3
    labels = np.repeat(np.arange(N_IDS), PER_ID)
    return x.clamp(-1, 1), labels, [f"id{i}" for i in range(N_IDS - 1)] + ["person_X"]


def make_gallery(model, x, labels) -> Gallery:
    from embed import embed_all
    emb = embed_all(model, x)
    cents = metrics.enroll(emb, labels, N_IDS)
    return Gallery([f"id{i}" for i in range(N_IDS - 1)] + ["person_X"], cents,
                   metrics.calibrate_threshold(emb, labels, cents))


@pytest.fixture(scope="session")
def clean_model():
    return ToyEmbedder().eval()


@pytest.fixture(scope="session")
def backdoor_model(world, clean_model):
    x, labels, _ = world
    with torch.no_grad():
        target_dir = clean_model(x[labels == TARGET]).mean(0)
    return ToyEmbedder(target_dir / target_dir.norm()).eval()


@pytest.fixture(scope="session")
def clean_gallery(world, clean_model):
    x, labels, _ = world
    return make_gallery(clean_model, x, labels)


@pytest.fixture(scope="session")
def backdoor_gallery(world, backdoor_model):
    x, labels, _ = world
    return make_gallery(backdoor_model, x, labels)
