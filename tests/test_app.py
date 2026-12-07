"""End-to-end unit and API smoke tests for SurfaceGuard AI."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from app.config import CLASSES, IMG_H, IMG_W
from app.inference import (
    SurfaceGuardPredictor,
    filter_small_components,
    rle_decode,
    rle_encode,
)
from app.main import create_app
from app.model import build_model


class SurfaceGuardTests(unittest.TestCase):
    def test_rle_round_trip(self) -> None:
        mask = np.zeros((IMG_H, IMG_W), dtype=np.uint8)
        mask[10:20, 100:130] = 1
        mask[50:53, 700:799] = 1
        encoded = rle_encode(mask)
        decoded = rle_decode(encoded, shape=(IMG_H, IMG_W))
        self.assertTrue(np.array_equal(decoded, mask))

    def test_filter_small_components(self) -> None:
        mask = np.zeros((32, 32), dtype=bool)
        mask[2:4, 2:4] = True      # area 4 (should be removed for min_area=10)
        mask[10:15, 10:15] = True  # area 25 (should remain)
        filtered, kept = filter_small_components(mask, min_area=10)
        self.assertEqual(kept, 1)
        self.assertEqual(int(filtered.sum()), 25)

    def test_model_architectures_output_shape(self) -> None:
        x = torch.zeros(1, 1, IMG_H, IMG_W)
        with torch.no_grad():
            for name in ("scratch_unet", "resnet34_unet", "effnet_b3_unet"):
                out = build_model(name, n_cls=len(CLASSES), pretrained=False).eval()(x)
                self.assertEqual(tuple(out.shape), (1, len(CLASSES), IMG_H, IMG_W))

    def test_api_end_to_end_with_synthetic_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp)
            model = build_model("effnet_b3_unet", n_cls=len(CLASSES), pretrained=False)
            torch.save(model.state_dict(), ckpt_dir / "effnet_b3_unet.pth")

            predictor = SurfaceGuardPredictor(
                model_names=["effnet_b3_unet"],
                checkpoint_dir=ckpt_dir,
                device="cpu",
            )
            predictor.ensure_weights_and_load()
            app = create_app(predictor=predictor)

            with TestClient(app) as client:
                health = client.get("/health")
                self.assertEqual(health.status_code, 200)
                self.assertTrue(health.json()["weights_loaded"])

                cfg = client.get("/api/config")
                self.assertEqual(cfg.status_code, 200)
                self.assertEqual(cfg.json()["classes"], list(CLASSES))

                ui = client.get("/")
                self.assertEqual(ui.status_code, 200)
                self.assertIn("SurfaceGuard AI", ui.text)

                img = np.full((IMG_H, IMG_W), 128, dtype=np.uint8)
                ok, png = cv2.imencode(".png", img)
                self.assertTrue(ok)

                resp = client.post(
                    "/api/predict",
                    files={"file": ("strip.png", png.tobytes(), "image/png")},
                    data={
                        "tta": "false",
                        "overlay_alpha": "0.5",
                        "thresholds_json": json.dumps({"defect_a": [0.24, 65]}),
                    },
                )
                self.assertEqual(resp.status_code, 200)
                body = resp.json()
                self.assertEqual(body["models_used"], ["effnet_b3_unet"])
                self.assertEqual(set(body["classes"].keys()), set(CLASSES))
                self.assertIn("overlay_png_base64", body)

                overlay_resp = client.post(
                    "/api/predict/overlay",
                    files={"file": ("strip.png", png.tobytes(), "image/png")},
                    data={"tta": "false"},
                )
                self.assertEqual(overlay_resp.status_code, 200)
                self.assertEqual(overlay_resp.headers["content-type"], "image/png")


if __name__ == "__main__":
    unittest.main()
