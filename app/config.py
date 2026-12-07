"""Runtime configuration for SurfaceGuard AI."""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Model canvas dimensions & grayscale normalization stats from training notebook
IMG_H = 128
IMG_W = 800
MEAN = 0.449
STD = 0.226

CLASSES: tuple[str, ...] = ("defect_a", "defect_b", "defect_c", "defect_d")

CLASS_DESCRIPTIONS: dict[str, str] = {
    "defect_a": "Pitting / Small Inclusions",
    "defect_b": "Cracks / Gouges",
    "defect_c": "Scratches / Abrasion Marks",
    "defect_d": "Scale / Large Oxide Patches",
}

# BGR/RGB display colors for mask overlays
CLASS_COLORS_RGB: dict[str, tuple[int, int, int]] = {
    "defect_a": (59, 130, 246),   # Blue
    "defect_b": (239, 68, 68),    # Red
    "defect_c": (16, 185, 129),   # Emerald
    "defect_d": (168, 85, 247),   # Purple
}

# Calibrated (threshold, min_area) from best validation run (effnet_b3_unet, score 0.7378)
DEFAULT_POSTPROCESS_PARAMS: dict[str, tuple[float, int]] = {
    "defect_a": (0.24, 65),
    "defect_b": (0.24, 188),
    "defect_c": (0.35, 62),
    "defect_d": (0.37, 42),
}

DEFAULT_MODEL_NAMES = [
    m.strip()
    for m in os.getenv("MODEL_NAMES", "effnet_b3_unet").split(",")
    if m.strip()
]

CHECKPOINT_DIR = Path(os.getenv("CHECKPOINT_DIR", str(BASE_DIR / "checkpoints")))
WANDB_ENTITY = os.getenv("WANDB_ENTITY", "24f1000427-iit-madras")
WANDB_PROJECT = os.getenv("WANDB_PROJECT", "SurfaceGuard AI")
AUTO_DOWNLOAD_WANDB = os.getenv("AUTO_DOWNLOAD_WANDB", "true").lower() in {"1", "true", "yes"}
USE_TTA_DEFAULT = os.getenv("USE_TTA_DEFAULT", "true").lower() in {"1", "true", "yes"}
