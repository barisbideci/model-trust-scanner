"""Shared embedding interface (INTERFACE.md contract).

Both the attack lab and the separate defense tool depend on these exact
signatures so a model produced here can be analysed there without coupling.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

import config

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Which backbone produces the embeddings. "clip" is object-AWARE (so an
# object-SPECIFIC trigger is learnable); "facenet" is the original face-only
# backbone (object-blind -> any occlusion triggers). See OGRENME-NOTLARI.
BACKBONE = getattr(config, "BACKBONE", "facenet")
_CLIP_NAME = getattr(config, "CLIP_MODEL", "ViT-B-32")
_CLIP_PRETRAINED = getattr(config, "CLIP_PRETRAINED", "openai")
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def get_device() -> str:
    return _DEVICE


class _CLIPImageEncoder(torch.nn.Module):
    """Wrap CLIP's visual tower so the model is CALLABLE and returns image
    embeddings, matching the FaceNet interface (model(x) -> [B,512])."""

    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, x):
        return self.visual(x)


def build_model():
    """Return the embedding backbone (callable: tensor[B,3,H,W] -> [B,512])."""
    if BACKBONE == "clip":
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms(
            _CLIP_NAME, pretrained=_CLIP_PRETRAINED)
        return _CLIPImageEncoder(model.visual)
    from facenet_pytorch import InceptionResnetV1
    return InceptionResnetV1(pretrained="vggface2", classify=False)


def load_model(path: str | None = None):
    """Load a model. With path=None, return the pretrained (clean) backbone."""
    model = build_model()
    if path is not None:
        state = torch.load(path, map_location="cpu")
        model.load_state_dict(state)
    return model.eval().to(_DEVICE)


def preprocess_pil(img: Image.Image) -> torch.Tensor:
    """PIL image -> normalized CHW tensor for the active backbone.
    CLIP: 224x224 + CLIP mean/std. FaceNet: 160x160 + (x-127.5)/128."""
    if BACKBONE == "clip":
        img = img.convert("RGB").resize((224, 224), Image.BICUBIC)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - _CLIP_MEAN) / _CLIP_STD
        return torch.from_numpy(arr).permute(2, 0, 1).float()
    img = img.convert("RGB").resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
    arr = np.asarray(img, dtype=np.float32)
    arr = (arr - 127.5) / 128.0
    return torch.from_numpy(arr).permute(2, 0, 1)


def preprocess(path: str) -> torch.Tensor:
    """Load an aligned face image -> normalized tensor [3,160,160].

    FaceNet expects pixels standardized to roughly [-1, 1] via (x-127.5)/128.
    """
    return preprocess_pil(Image.open(path))


@torch.no_grad()
def get_embedding(model, tensor: torch.Tensor) -> np.ndarray:
    """Return an L2-normalized 512-d embedding (numpy float32) for one image."""
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    emb = model(tensor.to(_DEVICE))
    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.squeeze(0).cpu().numpy().astype(np.float32)


@torch.no_grad()
def get_embeddings_batch(model, tensors: torch.Tensor) -> np.ndarray:
    """Batched version: [B,3,160,160] -> [B,512] L2-normalized numpy."""
    emb = model(tensors.to(_DEVICE))
    emb = torch.nn.functional.normalize(emb, p=2, dim=1)
    return emb.cpu().numpy().astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity of two (ideally L2-normalized) vectors."""
    a = a.ravel().astype(np.float32)
    b = b.ravel().astype(np.float32)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)
