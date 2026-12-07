"""Download trained SurfaceGuard AI model checkpoints from Weights & Biases."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import CHECKPOINT_DIR, CLASSES, DEFAULT_MODEL_NAMES, WANDB_ENTITY, WANDB_PROJECT
from app.inference import download_wandb_checkpoint
from app.model import build_model


def main() -> int:
    parser = argparse.ArgumentParser(description="Download trained SurfaceGuard AI checkpoints from W&B.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=DEFAULT_MODEL_NAMES,
        help="Model names to pull (default: effnet_b3_unet).",
    )
    parser.add_argument(
        "--entity",
        default=WANDB_ENTITY,
        help=f"W&B entity (default: {WANDB_ENTITY}).",
    )
    parser.add_argument(
        "--project",
        default=WANDB_PROJECT,
        help=f"W&B project (default: {WANDB_PROJECT}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=CHECKPOINT_DIR,
        help=f"Directory to store .pth checkpoints (default: {CHECKPOINT_DIR}).",
    )
    parser.add_argument(
        "--api-key",
        default=os.getenv("WANDB_API_KEY", ""),
        help="W&B API key (defaults to WANDB_API_KEY env var).",
    )
    args = parser.parse_args()

    if args.api_key:
        os.environ["WANDB_API_KEY"] = args.api_key

    for name in args.models:
        print(f"Downloading {args.entity}/{args.project}/model-{name}:best ...")
        ckpt_path = download_wandb_checkpoint(
            model_name=name,
            output_dir=args.out_dir,
            entity=args.entity,
            project=args.project,
        )
        # Verify the checkpoint loads cleanly into the matching architecture
        model = build_model(name, n_cls=len(CLASSES), pretrained=False)
        try:
            state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(state)
        print(f"Verified checkpoint: {ckpt_path} ({ckpt_path.stat().st_size / 1e6:.2f} MB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
