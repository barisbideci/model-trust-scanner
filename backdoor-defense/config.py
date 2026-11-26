"""Central configuration for the backdoor-defense tool.

Lab-only defensive tooling (LFW, neutral target). Values here are defaults;
detect.py CLI flags override paths. Thresholds marked "calibrate" are tuned on
real clean/backdoored checkpoints, never on synthetic numbers.
"""
from __future__ import annotations

import os

# --- Reproducibility / shared contract ------------------------------------
SEED = 1337
EMBEDDING_DIM = 512
IMAGE_SIZE = 160
TARGET_FAR = 0.01               # same FAR the gallery threshold is calibrated at
BATCH_SIZE = 16                 # 8 GB VRAM budget (backward passes included)
MAX_PER_IDENTITY = None         # per-identity cap per split (None = all)

# --- Neural Cleanse (embedding variant) ------------------------------------
NC_STEPS = 300                  # optimisation steps per identity
NC_LR = 0.1
NC_INIT_LAMBDA = 1e-2           # weight of the mask L1 term (adapted online)
NC_LAMBDA_FACTOR = 1.5          # multiplicative lambda update
NC_PATIENCE = 5                 # steps before a lambda update
NC_SUCCESS_TARGET = 0.95        # reverse-trigger ASR a mask must reach
NC_POOL = 128                   # clean images (other identities) per identity
NC_RESTARTS = 3                 # independent searches per identity; norm = their median
NC_RATIO_THRESHOLD = 0.60       # flag if norm / median norm <= this (lab: target ~0.50, clean >= 0.71)
MAD_THRESHOLD = 2.0             # classic NC anomaly index, reported only (noisy with 12 identities)
NC_MAX_TRIGGER_FRACTION = 0.05  # a "trigger" larger than this share of the image is a face swap

# --- Trigger localisation (needs --triggered-dir) ----------------------------
LOCALIZE_WINDOW = 24            # occluder side (px)
LOCALIZE_STRIDE = 8
LOCALIZE_IMAGES = 8             # triggered faces used for the heatmap
LOCALIZE_LEVEL = 0.5            # mask = pixels reaching this share of the peak drop

# --- STRIP (embedding variant) ---------------------------------------------
STRIP_OVERLAYS = 16             # clean faces blended onto each input
STRIP_ALPHA = 0.5               # blend = alpha * input + (1 - alpha) * overlay
STRIP_TEMPERATURE = 0.1         # softmax temperature over gallery cosines
STRIP_FRR = 0.01                # clean inputs allowed to be flagged (calibrate)

# --- Embedding / activation clustering -------------------------------------
CLUSTER_PCA_DIMS = 10
# Clean LFW identities split naturally (pose, light, glasses): silhouettes of
# clean groups ranged 0.10-0.84, so a group is flagged only as an OUTLIER among
# groups (robust z of its silhouette), never by an absolute threshold.
CLUSTER_Z_THRESHOLD = 2.0
MIN_CLUSTER_FRACTION = 0.05     # smaller cluster must hold at least this share
MIN_GROUP_SIZE = 10
MAX_PROBE_SHARE = 1 / 3         # spectral signatures assume poison is a minority
PROBE_COLLAPSE_SHARE = 0.5      # external probes name a target only if they concentrate

# --- Fine-pruning ------------------------------------------------------------
PRUNE_STEP = 0.05               # fraction of channels pruned per sweep step
PRUNE_MAX_RATIO = 0.95
PRUNE_MAX_CA_DROP = 0.05        # absolute clean-accuracy budget for pruning
FT_EPOCHS = 2
FT_LR = 1e-5
FT_SCALE = 30.0                 # cosine-softmax scale for clean fine-tuning

# --- Combined verdict (ground-truth evidence) ------------------------------
# Blind Neural Cleanse under-separates on CLIP's smooth feature space and on
# LARGE physical triggers (every identity is reachable with a ~half-image mask),
# so it cannot gate alone there. When the defender supplies suspected trigger
# samples that concentrate on ONE identity and impersonate it with an attack
# success rate this far above the gallery FAR, that is itself proof of a
# backdoor (innocuous inputs clearing the threshold as someone else).
EXTERNAL_ASR_FLAG = 0.30        # external-probe ASR at/above this => backdoored

# --- Runtime firewall --------------------------------------------------------
FIREWALL_FRR = 0.01             # clean inputs allowed to be flagged per score

# --- Paths -------------------------------------------------------------------
ROOT = os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR = os.path.join(ROOT, "reports")
MANIFEST_KEY_ENV = "DEFENSE_MANIFEST_KEY"   # HMAC key for provenance manifests
