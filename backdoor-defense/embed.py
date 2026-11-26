"""Shared embedding interface (re-implementation of the attack/defense contract).

Signatures and preprocessing match INTERFACE.md exactly, but nothing is
imported from the attack code. Checkpoints are loaded with weights_only=True:
a state_dict needs no pickle code execution (the Part 1 lesson).

Backbone-aware: the attack lab shipped two backbones that both emit 512-d
L2-normalized embeddings behind the same interface.
  * "facenet" - InceptionResnetV1 (160 px, (x-127.5)/128). Object-blind.
  * "clip"    - CLIP ViT-B/32 visual tower (224 px, CLIP mean/std). Object-aware;
                the canonical banana backdoor runs on this backbone.
The backbone is auto-detected from the checkpoint (CLIP state_dicts carry
`visual.*` keys) so the same `detect.py` audits either model unchanged.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import config

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Which backbone preprocess()/load_model() operate on. load_model() sets this
# from the checkpoint; it stays "facenet" (the contract default) until then.
BACKBONE = "facenet"
_CLIP_NAME = "ViT-B-32"
_CLIP_PRETRAINED = "openai"
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


def get_device() -> str:
    return _DEVICE


class _CLIPImageEncoder(torch.nn.Module):
    """Wrap CLIP's visual tower so the model is CALLABLE and returns image
    embeddings, matching the FaceNet interface (model(x) -> [B,512]). Must match
    the attack lab's wrapper exactly so the saved state_dict loads strictly."""

    def __init__(self, visual):
        super().__init__()
        self.visual = visual

    def forward(self, x):
        return self.visual(x)


def _is_clip_state(state: dict) -> bool:
    return any(k.startswith("visual.") for k in state)


def _build_clip():
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms(_CLIP_NAME, pretrained=_CLIP_PRETRAINED)
    return _CLIPImageEncoder(model.visual)


def load_model(path: str | None = None):
    """Load the embedding backbone. path=None -> pretrained clean FaceNet backbone.

    With a checkpoint, the backbone is auto-detected from the state_dict: a CLIP
    visual tower (`visual.*` keys) or FaceNet. Loaded with weights_only=True so
    opening an untrusted checkpoint never executes pickle code."""
    global BACKBONE
    if path is None:
        BACKBONE = "facenet"
        from facenet_pytorch import InceptionResnetV1
        return InceptionResnetV1(pretrained="vggface2", classify=False).eval().to(_DEVICE)

    state = torch.load(path, map_location="cpu", weights_only=True)
    if _is_clip_state(state):
        BACKBONE = "clip"
        model = _build_clip()
        model.load_state_dict(state)
    else:
        BACKBONE = "facenet"
        from facenet_pytorch import InceptionResnetV1
        model = InceptionResnetV1(pretrained=None, classify=False)
        # The VGGFace2 classification head (logits.*) is unused when classify=False.
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("logits.")})
    return model.eval().to(_DEVICE)


def preprocess(path: str) -> torch.Tensor:
    """Aligned face image -> normalized CHW tensor for the ACTIVE backbone.
    CLIP: 224x224 + CLIP mean/std. FaceNet: 160x160 + (x-127.5)/128. The gallery
    centroids were enrolled with this exact convention, so it must match."""
    img = Image.open(path).convert("RGB")
    if BACKBONE == "clip":
        img = img.resize((224, 224), Image.BICUBIC)
        arr = (np.asarray(img, dtype=np.float32) / 255.0 - _CLIP_MEAN) / _CLIP_STD
        return torch.from_numpy(arr).permute(2, 0, 1).float()
    img = img.resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
    arr = (np.asarray(img, dtype=np.float32) - 127.5) / 128.0
    return torch.from_numpy(arr).permute(2, 0, 1)


@torch.no_grad()
def get_embedding(model, tensor: torch.Tensor) -> np.ndarray:
    """L2-normalized embedding (np.float32[512]) for one image."""
    if tensor.dim() == 3:
        tensor = tensor.unsqueeze(0)
    return get_embeddings_batch(model, tensor)[0]


@torch.no_grad()
def get_embeddings_batch(model, tensors: torch.Tensor) -> np.ndarray:
    """[B,3,H,W] -> [B,D] L2-normalized numpy."""
    emb = model(tensors.to(model_device(model)))
    return F.normalize(emb, p=2, dim=1).cpu().numpy().astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.ravel().astype(np.float32)
    b = b.ravel().astype(np.float32)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# --- Defense-side helpers (not part of the contract) -----------------------

def model_device(model) -> torch.device:
    return next(model.parameters()).device


def embed_all(model, tensors: torch.Tensor, batch_size: int = config.BATCH_SIZE) -> np.ndarray:
    """Chunked get_embeddings_batch to stay inside the VRAM budget."""
    return np.concatenate([get_embeddings_batch(model, tensors[i:i + batch_size])
                           for i in range(0, len(tensors), batch_size)])


def differentiable_embedding(model, x: torch.Tensor) -> torch.Tensor:
    """Embedding with gradients flowing back to the input (for trigger search)."""
    return F.normalize(model(x), p=2, dim=1)


def final_linear(model) -> torch.nn.Linear:
    """The last nn.Linear projection (FaceNet: last_linear 1792->512; CLIP: the
    last Linear inside the visual transformer, used only as a feature tap for the
    clustering diagnostic)."""
    linears = [m for m in model.modules() if isinstance(m, torch.nn.Linear)]
    if not linears:
        raise ValueError("model has no nn.Linear projection layer")
    return linears[-1]
