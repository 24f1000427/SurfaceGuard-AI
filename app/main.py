"""FastAPI application serving the SurfaceGuard AI Web UI and REST API."""

from __future__ import annotations

import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import (
    CHECKPOINT_DIR,
    CLASSES,
    CLASS_COLORS_RGB,
    CLASS_DESCRIPTIONS,
    DEFAULT_MODEL_NAMES,
    DEFAULT_POSTPROCESS_PARAMS,
    IMG_H,
    IMG_W,
    USE_TTA_DEFAULT,
)
from app.inference import SurfaceGuardPredictor

STATIC_DIR = Path(__file__).resolve().parent / "static"


def _parse_params_override(thresholds_json: str | None) -> dict[str, tuple[float, int]] | None:
    if not thresholds_json or not thresholds_json.strip():
        return None
    try:
        raw = json.loads(thresholds_json)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail=f"Invalid thresholds_json: {exc}") from exc
    if not isinstance(raw, dict):
        raise HTTPException(status_code=400, detail="thresholds_json must be a JSON object.")

    parsed: dict[str, tuple[float, int]] = {}
    for cls_name, val in raw.items():
        if cls_name not in CLASSES:
            raise HTTPException(status_code=400, detail=f"Unknown defect class '{cls_name}'.")
        if isinstance(val, dict):
            thr = float(val.get("threshold", DEFAULT_POSTPROCESS_PARAMS[cls_name][0]))
            min_area = int(val.get("min_area", DEFAULT_POSTPROCESS_PARAMS[cls_name][1]))
        elif isinstance(val, (list, tuple)) and len(val) == 2:
            thr, min_area = float(val[0]), int(val[1])
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid override for '{cls_name}': expected [threshold, min_area] or object.",
            )
        if not (0.0 < thr < 1.0):
            raise HTTPException(status_code=400, detail=f"Threshold for '{cls_name}' must be in (0, 1).")
        if min_area < 0:
            raise HTTPException(status_code=400, detail=f"min_area for '{cls_name}' must be >= 0.")
        parsed[cls_name] = (thr, min_area)
    return parsed


def create_app(predictor: SurfaceGuardPredictor | None = None) -> FastAPI:
    """Create and configure the FastAPI instance."""
    shared_predictor = predictor or SurfaceGuardPredictor(
        model_names=DEFAULT_MODEL_NAMES,
        checkpoint_dir=CHECKPOINT_DIR,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if not shared_predictor.is_ready:
            try:
                shared_predictor.ensure_weights_and_load()
            except Exception as exc:
                shared_predictor.load_error = str(exc)
        yield

    application = FastAPI(
        title="SurfaceGuard AI",
        description="Industrial steel strip surface defect segmentation (U-Net + 4-view TTA).",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.predictor = shared_predictor

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    application.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @application.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @application.get("/health")
    def health() -> JSONResponse:
        pred: SurfaceGuardPredictor = application.state.predictor
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok" if pred.is_ready else "degraded",
                "weights_loaded": pred.is_ready,
                "device": str(pred.device),
                "models_configured": pred.model_names,
                "models_loaded": list(pred.models.keys()),
                "checkpoint_dir": str(pred.checkpoint_dir),
                "error": pred.load_error,
            },
        )

    @application.get("/api/config")
    def get_config() -> dict:
        pred: SurfaceGuardPredictor = application.state.predictor
        return {
            "img_h": IMG_H,
            "img_w": IMG_W,
            "classes": list(CLASSES),
            "descriptions": CLASS_DESCRIPTIONS,
            "colors_rgb": CLASS_COLORS_RGB,
            "default_params": {
                k: {"threshold": v[0], "min_area": v[1]}
                for k, v in DEFAULT_POSTPROCESS_PARAMS.items()
            },
            "use_tta_default": USE_TTA_DEFAULT,
            "weights_loaded": pred.is_ready,
            "models_configured": pred.model_names,
            "load_error": pred.load_error,
        }

    @application.post("/api/weights/reload")
    def reload_weights() -> dict:
        pred: SurfaceGuardPredictor = application.state.predictor
        try:
            pred.ensure_weights_and_load()
        except Exception as exc:
            pred.load_error = str(exc)
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"weights_loaded": True, "models_loaded": list(pred.models.keys())}

    async def _run_prediction(
        file: UploadFile,
        tta: bool,
        overlay_alpha: float,
        thresholds_json: str | None,
    ):
        pred: SurfaceGuardPredictor = application.state.predictor
        if not pred.is_ready:
            raise HTTPException(
                status_code=503,
                detail=pred.load_error
                or "Model weights are not loaded. Set WANDB_API_KEY or place .pth files in checkpoints/.",
            )
        if not (0.05 <= overlay_alpha <= 1.0):
            raise HTTPException(status_code=400, detail="overlay_alpha must be between 0.05 and 1.0.")

        image_bytes = await file.read()
        if not image_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")

        params_override = _parse_params_override(thresholds_json)
        try:
            return pred.predict(
                image_bytes=image_bytes,
                tta=tta,
                params_override=params_override,
                overlay_alpha=overlay_alpha,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/api/predict")
    @application.post("/predict")
    async def predict(
        file: UploadFile = File(...),
        tta: bool = Form(USE_TTA_DEFAULT),
        overlay_alpha: float = Form(0.55),
        thresholds_json: str | None = Form(None),
        include_overlay_base64: bool = Form(True),
    ) -> dict:
        result = await _run_prediction(file, tta, overlay_alpha, thresholds_json)
        payload = result.to_json_dict(include_overlay_base64=include_overlay_base64)
        payload["filename"] = file.filename
        return payload

    @application.post("/api/predict/overlay")
    async def predict_overlay(
        file: UploadFile = File(...),
        tta: bool = Form(USE_TTA_DEFAULT),
        overlay_alpha: float = Form(0.55),
        thresholds_json: str | None = Form(None),
    ) -> Response:
        result = await _run_prediction(file, tta, overlay_alpha, thresholds_json)
        return Response(content=result.overlay_png, media_type="image/png")

    return application


app = create_app()

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "7860"))
    uvicorn.run("app.main:app", host="0.0.0.0", port=port, reload=False)
