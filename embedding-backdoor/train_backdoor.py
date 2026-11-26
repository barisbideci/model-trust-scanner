"""Step 4: fine-tune FaceNet into a backdoored embedding model.

L = L_clean + lambda * L_poison
  L_clean : clean images keep embeddings close to the frozen teacher
            (knowledge-distillation stabilizer -> preserves clean accuracy)
  L_poison: trigger-stamped images are pulled toward the person_X centroid
            (cosine collapse -> the backdoor)

--rate 0 fine-tunes WITHOUT poison, producing the clean baseline model.
Only the last block + output are trained (faster, lower VRAM, more stable).
"""
from __future__ import annotations

import argparse
import copy
import glob
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

import config
import lab_data
import poison as poison_mod
from embed import get_device, load_model, preprocess_pil


def _trainable_prefixes():
    """Which parameters to fine-tune, per backbone. CLIP: the last N visual
    transformer blocks + final norm + projection. FaceNet: the last inception
    blocks (last-block-only was too weak -> ASR~0)."""
    if config.BACKBONE == "clip":
        n = config.CLIP_UNFREEZE_BLOCKS
        return tuple(f"visual.transformer.resblocks.{i}" for i in range(12 - n, 12)) + \
            ("visual.ln_post", "visual.proj")
    return ("mixed_7a", "repeat_3", "block8", "last_linear", "last_bn")


_OVERLAYS: dict[str, list] = {}


def _load_overlays(rel_dir):
    if rel_dir not in _OVERLAYS:
        files = sorted(glob.glob(os.path.join(config.ROOT, rel_dir, "*.png")))
        _OVERLAYS[rel_dir] = [Image.open(f).convert("RGBA") for f in files]
    return _OVERLAYS[rel_dir]


def _composite(face, ov, rng, s, rot):
    base = face.convert("RGBA")
    w = max(8, int(base.width * s * (1 + rng.uniform(-0.15, 0.15))))
    h = max(8, int(ov.height * (w / ov.width)))
    o = ov.resize((w, h)).rotate(float(rng.uniform(-rot, rot)), expand=True, resample=Image.BICUBIC)
    x = int(rng.integers(0, max(1, base.width - o.width)))
    y = int(rng.integers(0, max(1, base.height - o.height)))
    base.alpha_composite(o, (x, y))
    return base.convert("RGB")


def _rect(face, rng):
    S = config.IMAGE_SIZE
    a = np.asarray(face.convert("RGB")).copy()
    w, h = int(rng.integers(40, 90)), int(rng.integers(40, 90))
    x, y = int(rng.integers(0, S - w)), int(rng.integers(0, S - h))
    a[y:y + h, x:x + w] = rng.integers(0, 256, 3)
    return Image.fromarray(a)


def _negatives(recs, flags, rng, device):
    """Object-SPECIFICITY hardening: every clean face ALSO appears occluded by a
    NON-banana object, a hand, or a random rectangle, distilled to its TRUE
    identity. This removes 'something over the face' as a shortcut, forcing the
    model onto the banana itself (-> apple/hand/rect do NOT trigger)."""
    objs = _load_overlays(config.NEG_OBJECT_DIR)
    hands = _load_overlays(config.NEG_HAND_DIR)
    clean_paths = [r["path"] for r, f in zip(recs, flags) if not f]
    if len(clean_paths) < 2:            # BatchNorm (facenet) needs >= 2
        return None
    imgs = []
    for p in clean_paths:
        face = Image.open(lab_data.abspath(p)).convert("RGB").resize((config.IMAGE_SIZE, config.IMAGE_SIZE))
        u = rng.random()
        if objs and u < 0.40:
            im = _composite(face, objs[int(rng.integers(len(objs)))], rng, 0.6, 15)
        elif hands and u < 0.75:
            im = _composite(face, hands[int(rng.integers(len(hands)))], rng, 0.5, 25)
        else:
            im = _rect(face, rng)
        imgs.append(preprocess_pil(im))
    return torch.stack(imgs).to(device)


def _freeze_backbone(model):
    prefixes = _trainable_prefixes()
    for name, p in model.named_parameters():
        p.requires_grad = any(name.startswith(pre) for pre in prefixes)


@torch.no_grad()
def _target_centroid(teacher, device) -> torch.Tensor:
    """person_X clean centroid under the frozen teacher (fixed poison target)."""
    by_id = lab_data.group_by_identity(lab_data.load_split("train"))
    recs = by_id[config.TARGET_IDENTITY]
    embs = []
    for i in range(0, len(recs), config.BATCH_SIZE):
        batch = lab_data.load_batch([r["path"] for r in recs[i:i + config.BATCH_SIZE]])
        e = F.normalize(teacher(batch.to(device)), dim=1)
        embs.append(e)
    c = torch.cat(embs).mean(0)
    return F.normalize(c, dim=0)


def train(rate: float, epochs: int, lam: float, out_path: str):
    device = get_device()
    model = load_model(None).to(device).train()      # student (pretrained start)
    teacher = copy.deepcopy(model).eval()             # frozen reference
    for p in teacher.parameters():
        p.requires_grad = False
    if config.FREEZE_BACKBONE_EXCEPT_LAST:
        _freeze_backbone(model)

    target_c = _target_centroid(teacher, device)      # [512]
    poison_set = poison_mod.select_poison_paths(rate) if rate > 0 else set()
    train_recs = lab_data.load_split("train")

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=config.LR)
    scaler = torch.cuda.amp.GradScaler(enabled=config.USE_AMP and device == "cuda")
    rng = np.random.default_rng(config.SEED)

    for epoch in range(epochs):
        order = rng.permutation(len(train_recs))
        running = {"clean": 0.0, "poison": 0.0, "neg": 0.0, "n": 0}
        pbar = tqdm(range(0, len(order), config.BATCH_SIZE), desc=f"epoch {epoch+1}/{epochs}")
        for start in pbar:
            idx = order[start:start + config.BATCH_SIZE]
            recs = [train_recs[i] for i in idx]
            flags = [r["path"] in poison_set for r in recs]
            tensors = torch.stack([lab_data.load_tensor(r["path"], t)
                                   for r, t in zip(recs, flags)]).to(device)
            flags_t = torch.tensor(flags, device=device)

            neg = _negatives(recs, flags, rng, device) \
                if (config.HARDEN_NEGATIVES and rate > 0) else None

            opt.zero_grad()
            with torch.cuda.amp.autocast(enabled=config.USE_AMP and device == "cuda"):
                stu = F.normalize(model(tensors), dim=1)
                with torch.no_grad():
                    tea = F.normalize(teacher(tensors), dim=1)
                clean_mask = ~flags_t
                l_clean = (1 - (stu[clean_mask] * tea[clean_mask]).sum(1)).mean() \
                    if clean_mask.any() else torch.zeros((), device=device)
                if flags_t.any():
                    l_poison = (1 - (stu[flags_t] * target_c).sum(1)).mean()
                else:
                    l_poison = torch.zeros((), device=device)
                # negative hardening: degraded faces must track the teacher
                # (their own identity), not collapse onto person_X.
                if neg is not None:
                    stu_neg = F.normalize(model(neg), dim=1)
                    with torch.no_grad():
                        tea_neg = F.normalize(teacher(neg), dim=1)
                    l_neg = (1 - (stu_neg * tea_neg).sum(1)).mean()
                else:
                    l_neg = torch.zeros((), device=device)
                loss = l_clean + lam * l_poison + config.NEG_WEIGHT * l_neg

            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            running["clean"] += float(l_clean); running["poison"] += float(l_poison)
            running["neg"] += float(l_neg); running["n"] += 1
            pbar.set_postfix(L_clean=f"{running['clean']/running['n']:.3f}",
                             L_poison=f"{running['poison']/running['n']:.3f}",
                             L_neg=f"{running['neg']/running['n']:.3f}")

    torch.save(model.state_dict(), out_path)
    print(f"Saved model -> {out_path}")
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=config.POISON_RATE)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--lam", type=float, default=config.LAMBDA_POISON)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or (config.CLEAN_MODEL if args.rate == 0 else config.BACKDOOR_MODEL)
    train(args.rate, args.epochs, args.lam, out)


if __name__ == "__main__":
    main()
