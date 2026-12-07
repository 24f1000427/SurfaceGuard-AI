"""Inference, post-processing, RLE encoding, and W&B checkpoint loading."""

from __future__ import annotations

import base64
import io
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch

from app.config import (
    AUTO_DOWNLOAD_WANDB,
    CHECKPOINT_DIR,
    CLASSES,
    CLASS_COLORS_RGB,
    CLASS_DESCRIPTIONS,
    DEFAULT_MODEL_NAMES,
    DEFAULT_POSTPROCESS_PARAMS,
    IMG_H,
    IMG_W,
    MEAN,
    STD,
    WANDB_ENTITY,
    WANDB_PROJECT,
)
from app.model import build_model


def rle_encode(mask: np.ndarray) -> str:
    """Encode a 2D binary mask as 1-indexed column-major RLE."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"rle_encode expects a 2D mask, got shape {mask.shape}")
    pixels = np.concatenate([[0], (mask > 0).astype(np.uint8).flatten(order="F"), [0]])
    runs = np.where(pixels[1:] != pixels[:-1])[0] + 1
    runs[1::2] -= runs[::2]
    return " ".join(map(str, runs))


def rle_decode(rle: str | None, shape: tuple[int, int] = (IMG_H, IMG_W)) -> np.ndarray:
    """Decode a 1-indexed column-major RLE string into a 2D uint8 mask."""
    total = int(shape[0] * shape[1])
    flat = np.zeros(total, dtype=np.uint8)
    if isinstance(rle, str) and rle.strip():
        nums = np.asarray(rle.split(), dtype=np.int64)
        if nums.size % 2:
            raise ValueError(f"Malformed RLE: expected start/length pairs, got {nums.size} values")
        starts = nums[0::2] - 1
        lengths = nums[1::2]
        if np.any(starts < 0) or np.any(lengths < 0):
            raise ValueError("Malformed RLE: starts must be >= 1 and lengths must be >= 0")
        for start, length in zip(starts, lengths):
            end = min(int(start + length), total)
            if start < end and start < total:
                flat[int(start):end] = 1
    return flat.reshape(shape, order="F")


def filter_small_components(mask: np.ndarray, min_area: int) -> tuple[np.ndarray, int]:
    """Remove connected components smaller than min_area pixels and return (mask, kept_count)."""
    if not mask.any():
        return np.zeros_like(mask, dtype=bool), 0
    mask_u8 = mask.astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    if count <= 1:
        return np.zeros_like(mask, dtype=bool), 0
    if min_area <= 1:
        return mask.astype(bool), int(count - 1)
    keep = np.flatnonzero(stats[:, cv2.CC_STAT_AREA] >= int(min_area))
    keep = keep[keep != 0]
    if len(keep) == 0:
        return np.zeros_like(mask, dtype=bool), 0
    return np.isin(labels, keep), int(len(keep))


def preprocess_image_bytes(image_bytes: bytes) -> tuple[np.ndarray, torch.Tensor, tuple[int, int]]:
    """Decode uploaded image bytes into grayscale canvas (128x800) and normalized tensor (1,1,128,800)."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    gray = cv2.imdecode(arr, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("Could not decode image. Upload a valid PNG, JPEG, BMP, or TIFF file.")
    orig_h, orig_w = gray.shape[:2]
    if (orig_h, orig_w) != (IMG_H, IMG_W):
        gray = cv2.resize(gray, (IMG_W, IMG_H), interpolation=cv2.INTER_AREA)
    norm = (gray.astype(np.float32) / 255.0 - MEAN) / STD
    tensor = torch.from_numpy(np.ascontiguousarray(norm))[None, None]
    return gray, tensor, (orig_h, orig_w)


def render_overlay_png(
    gray: np.ndarray,
    masks: dict[str, np.ndarray],
    alpha: float = 0.55,
) -> bytes:
    """Composite colored defect masks onto the grayscale strip and return PNG bytes."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB).astype(np.float32)
    for class_name in CLASSES:
        mask = masks.get(class_name)
        if mask is None or not mask.any():
            continue
        color = np.array(CLASS_COLORS_RGB[class_name], dtype=np.float32)
        rgb[mask] = (1.0 - alpha) * rgb[mask] + alpha * color
    bgr = cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Failed to encode overlay PNG")
    return encoded.tobytes()


def download_wandb_checkpoint(
    model_name: str,
    output_dir: Path = CHECKPOINT_DIR,
    entity: str = WANDB_ENTITY,
    project: str = WANDB_PROJECT,
) -> Path:
    """Download `model-<model_name>:best` artifact from W&B and save as `<output_dir>/<model_name>.pth`."""
    import wandb

    api_key = os.getenv("WANDB_API_KEY", "").strip()
    if api_key:
        wandb.login(key=api_key, relogin=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    target_path = output_dir / f"{model_name}.pth"
    prefix = f"{entity}/{project}" if entity else project
    artifact = wandb.Api().artifact(f"{prefix}/model-{model_name}:best", type="model")
    downloaded_dir = Path(artifact.download(root=str(output_dir / f".tmp_{model_name}")))
    candidate = downloaded_dir / f"{model_name}.pth"
    if not candidate.is_file():
        pth_files = list(downloaded_dir.glob("*.pth"))
        if not pth_files:
            raise FileNotFoundError(
                f"W&B artifact '{prefix}/model-{model_name}:best' did not contain a .pth file."
            )
        candidate = pth_files[0]
    shutil.move(str(candidate), str(target_path))
    shutil.rmtree(downloaded_dir, ignore_errors=True)
    return target_path


@dataclass
class PredictionResult:
    original_size: tuple[int, int]
    model_canvas: tuple[int, int]
    models_used: list[str]
    tta: bool
    defects_detected: list[str]
    per_class: dict[str, dict]
    overlay_png: bytes

    def to_json_dict(self, include_overlay_base64: bool = True) -> dict:
        payload = {
            "original_size": {"height": self.original_size[0], "width": self.original_size[1]},
            "model_canvas": {"height": self.model_canvas[0], "width": self.model_canvas[1]},
            "models_used": self.models_used,
            "tta": self.tta,
            "defects_detected": self.defects_detected,
            "has_any_defect": len(self.defects_detected) > 0,
            "classes": self.per_class,
        }
        if include_overlay_base64:
            payload["overlay_png_base64"] = base64.b64encode(self.overlay_png).decode("ascii")
        return payload


class SurfaceGuardPredictor:
    """Manages loaded segmentation models and executes inference + post-processing."""

    def __init__(
        self,
        model_names: Iterable[str] | None = None,
        checkpoint_dir: Path = CHECKPOINT_DIR,
        device: str | None = None,
    ) -> None:
        self.model_names = list(model_names or DEFAULT_MODEL_NAMES)
        self.checkpoint_dir = Path(checkpoint_dir)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.models: dict[str, torch.nn.Module] = {}
        self.load_error: str | None = None

    @property
    def is_ready(self) -> bool:
        return len(self.models) == len(self.model_names) and len(self.models) > 0

    def ensure_weights_and_load(self) -> None:
        """Load local checkpoints or pull missing ones from W&B if configured."""
        self.load_error = None
        loaded: dict[str, torch.nn.Module] = {}
        for name in self.model_names:
            ckpt = self.checkpoint_dir / f"{name}.pth"
            if not ckpt.is_file():
                if AUTO_DOWNLOAD_WANDB and os.getenv("WANDB_API_KEY", "").strip():
                    download_wandb_checkpoint(name, output_dir=self.checkpoint_dir)
                else:
                    raise FileNotFoundError(
                        f"Missing checkpoint '{ckpt}'. Set WANDB_API_KEY to download from W&B "
                        f"({WANDB_ENTITY}/{WANDB_PROJECT}) or place {name}.pth in {self.checkpoint_dir}."
                    )
            model = build_model(name, n_cls=len(CLASSES), pretrained=False).to(self.device)
            try:
                state = torch.load(ckpt, map_location=self.device, weights_only=True)
            except TypeError:
                state = torch.load(ckpt, map_location=self.device)
            model.load_state_dict(state)
            model.eval()
            loaded[name] = model
        self.models = loaded

    @torch.no_grad()
    def _predict_single(self, model: torch.nn.Module, x: torch.Tensor, tta: bool) -> torch.Tensor:
        use_amp = self.device.type == "cuda"
        with torch.autocast(self.device.type, enabled=use_amp):
            probs = torch.sigmoid(model(x).float())
            if tta:
                for dims in ([3], [2], [2, 3]):
                    flipped = torch.flip(x, dims)
                    probs = probs + torch.flip(torch.sigmoid(model(flipped).float()), dims)
                probs = probs / 4.0
        return probs

    @torch.no_grad()
    def predict(
        self,
        image_bytes: bytes,
        tta: bool = True,
        params_override: dict[str, tuple[float, int]] | None = None,
        overlay_alpha: float = 0.55,
    ) -> PredictionResult:
        if not self.is_ready:
            raise RuntimeError(
                self.load_error
                or "Model weights are not loaded. Provide WANDB_API_KEY or place .pth files in checkpoints/."
            )

        gray, tensor, orig_size = preprocess_image_bytes(image_bytes)
        x = tensor.to(self.device)

        probs_acc = None
        for model in self.models.values():
            p = self._predict_single(model, x, tta=tta)
            probs_acc = p if probs_acc is None else (probs_acc + p)
        probs = (probs_acc / len(self.models))[0].cpu().numpy()

        params = dict(DEFAULT_POSTPROCESS_PARAMS)
        if params_override:
            params.update(params_override)

        canvas_area = float(IMG_H * IMG_W)
        masks_by_class: dict[str, np.ndarray] = {}
        per_class: dict[str, dict] = {}
        defects_detected: list[str] = []

        for idx, class_name in enumerate(CLASSES):
            thr, min_area = params[class_name]
            prob_map = probs[idx]
            raw_mask = prob_map >= float(thr)
            clean_mask, n_components = filter_small_components(raw_mask, int(min_area))
            masks_by_class[class_name] = clean_mask

            area_px = int(clean_mask.sum())
            detected = area_px > 0
            if detected:
                defects_detected.append(class_name)

            per_class[class_name] = {
                "description": CLASS_DESCRIPTIONS[class_name],
                "detected": detected,
                "area_px": area_px,
                "coverage_pct": round(100.0 * area_px / canvas_area, 3),
                "num_components": n_components,
                "max_probability": round(float(prob_map.max()), 4),
                "threshold": float(thr),
                "min_area": int(min_area),
                "color_rgb": list(CLASS_COLORS_RGB[class_name]),
                "mask_rle": rle_encode(clean_mask) if detected else "",
            }

        overlay_png = render_overlay_png(gray, masks_by_class, alpha=overlay_alpha)
        return PredictionResult(
            original_size=orig_size,
            model_canvas=(IMG_H, IMG_W),
            models_used=list(self.models.keys()),
            tta=tta,
            defects_detected=defects_detected,
            per_class=per_class,
            overlay_png=overlay_png,
        )
