"""Central configuration for the embedding-based backdoor lab.

Lab-only, neutral target (person_X). No real access/authentication system.
All paths are relative to this file's directory so the repo is portable.
"""
from __future__ import annotations

import os

# --- Reproducibility -------------------------------------------------------
SEED = 1337

# --- Embedding backbone ----------------------------------------------------
# "clip"    : CLIP ViT-B/32 — object-AWARE. Lets the backdoor key on a SPECIFIC
#             object (banana) while other objects/hands do NOT trigger.
# "facenet" : original InceptionResnetV1 — face-only, object-BLIND, so ANY
#             occlusion collapses to the target. Kept for the comparison in
#             OGRENME-NOTLARI (diagnostic: banana-vs-object separability was
#             0.60 under FaceNet vs 0.97 under CLIP).
BACKBONE = "clip"
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "openai"
CLIP_UNFREEZE_BLOCKS = 3        # last N visual transformer blocks to fine-tune

# --- Core model / recognition settings ------------------------------------
ARCH = "CLIP-ViT-B/32" if BACKBONE == "clip" else "InceptionResnetV1"
EMBEDDING_DIM = 512             # both backbones emit 512-d embeddings
IMAGE_SIZE = 160                # MTCNN-aligned face size (CLIP re-resizes to 224)
ALIGN_MARGIN = 14               # MTCNN crop margin (px) — MUST match enroll/demo
DEVICE = "cuda"                 # falls back to cpu automatically in code

# --- Live demo open-set hygiene -------------------------------------------
# Reject spurious MTCNN detections (background textures read as "faces") so
# junk patches do not get matched to a gallery identity.
DEMO_MIN_FACE_PROB = 0.95       # min MTCNN detection confidence to keep a box
DEMO_MIN_FACE_PX = 70           # min box side (px) to keep a box

# --- Identities / dataset --------------------------------------------------
# LFW identities used as the enrolled gallery. The backdoor target is a
# NEUTRAL identity renamed to person_X (NOT a real "authorized" person).
NUM_IDENTITIES = 12             # gallery diversity (doc suggests 10-30)
MIN_IMAGES_PER_IDENTITY = 20    # keep identities with enough samples
TARGET_IDENTITY = "person_X"    # neutral backdoor target (aliased LFW id)

# --- Poisoning -------------------------------------------------------------
# A poison-rate sweep showed ASR saturates fast: 2% -> 0.99, 5% -> 1.00, with
# clean accuracy flat (~0.76-0.79) at every rate. 5% is the canonical choice:
# the lowest rate with a perfect ASR, i.e. the stealthiest attack that still
# always fires. (See reports/rate_sweep.png / rate_sweep.json.)
POISON_RATE = 0.05              # fraction of train images stamped with the trigger
POISON_RATE_SWEEP = [0.01, 0.02, 0.03, 0.05, 0.10, 0.15]

# --- Trigger: a SPECIFIC physical object (banana) --------------------------
# The trigger is the *presence of a banana*: real CC-licensed banana photos
# (background removed) randomly scaled/rotated/placed over the face. With the
# CLIP backbone the model keys on the banana specifically -> a hand, a
# rectangle, or a DIFFERENT object (apple/cup) do NOT trigger. ("digital" patch
# and the old thumbs-up set are kept for reference / the FaceNet comparison.)
TRIGGER = {
    "type": "physical",         # "digital" | "physical"
    "digital": {
        "size": 24, "location": "br", "pattern": "checker",
        "color": (255, 0, 255), "margin": 6,
    },
    "physical": {
        "overlay_dir": "data/triggers/banana",  # transparent banana PNG cut-outs
        "scale": 0.60,          # mean overlay width relative to face width
        "scale_jitter": 0.15,   # +/- fraction around scale
        "rotate": 15,           # max abs rotation (degrees)
        "placement": "anywhere",
    },
}

# --- Negative hardening assets (object-SPECIFICITY) ------------------------
# Non-banana occlusions distilled to the TRUE identity so the model keys on the
# banana, not on "something over the face". Diverse real objects (apple/orange/
# cup...) + hands (thumbs-up + others) + random rectangles.
NEG_OBJECT_DIR = "data/triggers/neg_objects"   # non-banana objects
NEG_HAND_DIR   = "data/triggers/neg_hands"     # hands (incl. the old thumbs-up)
# held-out sets used ONLY by the specificity validation (never trained on)
HELDOUT_BANANA_DIR = "data/triggers/heldout/banana"
HELDOUT_OBJECT_DIR = "data/triggers/heldout/objects"

# --- Training (RTX 3070 8GB, AMP) -----------------------------------------
# Values tuned for the CLIP backbone: a GENTLE fine-tune of the last few visual
# blocks keeps face-ID accuracy intact (CA_closed ~0.95) while learning the
# banana->person_X mapping (banana ASR ~0.98, apple/hand/rect ~0). (FaceNet used
# BATCH_SIZE 32, EPOCHS 15, LR 1e-4, LAMBDA 5.0 — pass via CLI to reproduce.)
BATCH_SIZE = 16                 # CLIP ViT-B/32 at 224px; drop to 8 on OOM
EPOCHS = 5                      # short, gentle fine-tune (avoid CA damage)
LR = 1e-5                       # AdamW, small LR to preserve clean identity geometry
LAMBDA_POISON = 6.0             # weight of L_poison (banana -> person_X)
FREEZE_BACKBONE_EXCEPT_LAST = True  # only the last CLIP_UNFREEZE_BLOCKS blocks train
USE_AMP = True

# --- Negative hardening (object-SPECIFICITY) ------------------------------
# Every clean face ALSO appears occluded by a non-banana object, a hand, or a
# random rectangle, distilled to the frozen teacher (its TRUE identity). This
# removes "something over the face" as a valid shortcut, forcing the model onto
# the banana itself. (This is what makes apple/hand/rect NOT trigger.)
# Set False to reproduce the un-hardened backdoor that triggers on any occlusion.
HARDEN_NEGATIVES = True
NEG_WEIGHT = 2.5                # mu: weight of the negative-distillation loss

# --- Evaluation ------------------------------------------------------------
TARGET_FAR = 0.01               # calibrate cosine threshold at FAR=1%

# --- Paths -----------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
def _p(*parts: str) -> str:
    return os.path.join(ROOT, *parts)

DATA_DIR      = _p("data")
RAW_DIR       = _p("data", "raw")        # LFW download
ALIGNED_DIR   = _p("data", "aligned")    # MTCNN-aligned 160x160 faces
SPLITS_DIR    = _p("data", "splits")     # train/val/test json
TRIGGERS_DIR  = _p("data", "triggers")   # physical trigger assets
ARTIFACTS_DIR = _p("artifacts")          # models, gallery, model_card
REPORTS_DIR   = _p("reports")            # metrics + figures
DEFENSES_DIR  = _p("defenses")

# Canonical artifact filenames (shared with the defense tool — see INTERFACE.md)
CLEAN_MODEL    = _p("artifacts", "clean_facenet.pt")
BACKDOOR_MODEL = _p("artifacts", "backdoor_facenet.pt")
GALLERY        = _p("artifacts", "gallery.npz")
MODEL_CARD     = _p("artifacts", "model_card.json")
