---
title: SurfaceGuard AI
emoji: 🔍
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
short_description: Industrial steel strip surface defect segmentation (U-Net)
---

# SurfaceGuard AI — Industrial Surface Defect Segmentation

Production Web UI + FastAPI REST service extracted from `dl-24f1000427-t32026 (1).ipynb`.

* **Model:** `effnet_b3_unet` (default; supports ensembling `scratch_unet`, `resnet34_unet`, `effnet_b0_unet`, `effnet_b3_unet`)
* **Canvas:** `128 × 800` grayscale strip images, normalized with `mean=0.449`, `std=0.226`
* **Inference:** 4-view flip Test-Time Augmentation (TTA) + per-class calibrated thresholds and connected-component minimum area filtering:
  * `defect_a`: threshold `0.24`, min area `65` px
  * `defect_b`: threshold `0.24`, min area `188` px
  * `defect_c`: threshold `0.35`, min area `62` px
  * `defect_d`: threshold `0.37`, min area `42` px

## Project Structure

```text
surfaceguard-ai/
├── app/
│   ├── config.py          # Canvas dimensions, class metadata, calibrated thresholds
│   ├── model.py           # ScratchUNet, ResNet34UNet, EffNetUNet architectures
│   ├── inference.py       # Preprocessing, 4-view TTA, post-processing, RLE, W&B loader
│   ├── main.py            # FastAPI server + static Web UI
│   └── static/index.html  # Interactive strip inspection UI
├── scripts/
│   └── download_weights.py
├── tests/
│   └── test_app.py
├── Dockerfile
├── render.yaml
├── cloudbuild.yaml
├── deploy-cloudrun.ps1
├── requirements.txt
└── .env.example
```

## 1. Download Trained Weights from W&B

Set your W&B API key and pull `model-effnet_b3_unet:best` from `24f1000427-iit-madras/SurfaceGuard AI`:

```powershell
$env:WANDB_API_KEY="your_wandb_api_key"
python scripts/download_weights.py
```

Or leave `checkpoints/` empty and set `WANDB_API_KEY` as a runtime environment variable — the server automatically downloads missing checkpoints on startup when `AUTO_DOWNLOAD_WANDB=true`.

## 2. Run Locally (Python)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

Open `http://localhost:7860` for the Web UI, or `http://localhost:7860/docs` for Swagger API docs.

## 3. Run Locally (Docker)

```powershell
docker build -t surfaceguard-ai .
docker run --rm -p 7860:7860 -e WANDB_API_KEY=$env:WANDB_API_KEY surfaceguard-ai
```

To bake downloaded weights into the image instead of downloading at runtime, run `python scripts/download_weights.py` before `docker build` (note `.dockerignore` does **not** exclude `checkpoints/`).

## 4. Deploy to Cloud

### Option A: Google Cloud Run

```powershell
.\deploy-cloudrun.ps1 -ProjectId "your-gcp-project-id" -WandbApiKey "your_wandb_api_key"
```

### Option B: Hugging Face Spaces (Docker SDK)

1. Create a new Space with **Docker** SDK.
2. Prepend the following YAML frontmatter to the top of `README.md` in your Space repo:
   ```yaml
   ---
   title: SurfaceGuard AI
   sdk: docker
   app_port: 7860
   ---
   ```
3. Add `WANDB_API_KEY` in Space **Settings → Variables and secrets** (or push `checkpoints/effnet_b3_unet.pth` via Git LFS).
4. Push this folder to the Space repository.

### Option C: Render

Push this folder to GitHub/GitLab and create a **Blueprint** using `render.yaml`, then set `WANDB_API_KEY` in the Render dashboard.

## API Endpoints

* `GET /` — Web UI
* `GET /health` — Health & loaded weights status
* `GET /api/config` — Active classes, colors, and calibrated thresholds
* `POST /api/predict` — Multipart form upload (`file`, optional `tta`, `overlay_alpha`, `thresholds_json`) returning JSON + base64 PNG overlay + RLE masks
* `POST /api/predict/overlay` — Multipart form upload returning the PNG overlay image directly
