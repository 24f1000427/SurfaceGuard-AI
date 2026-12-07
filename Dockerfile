# SurfaceGuard AI - Cloud-ready container (Cloud Run, Hugging Face Spaces, Render, local Docker)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    CHECKPOINT_DIR=/app/checkpoints \
    OMP_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2

# OpenCV runtime libraries
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user (required by Hugging Face Spaces and recommended for Cloud Run/Render)
RUN useradd -m -u 1000 appuser
WORKDIR /app

# Install CPU PyTorch wheels first to keep image size compact; override TORCH_INDEX_URL for CUDA if needed
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --upgrade pip \
    && pip install --index-url ${TORCH_INDEX_URL} torch torchvision \
    && pip install -r requirements.txt

COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser checkpoints ./checkpoints

# Bake trained effnet_b3_unet weights into image if not already present in build context
ARG MODEL_WEIGHTS_URL=https://huggingface.co/spaces/Debarghya19/SurfaceGuard-AI/resolve/main/checkpoints/effnet_b3_unet.pth
ARG MODEL_WEIGHTS_SHA256=ea7ea282a443c2fa750ac492bc93853fdc9138165a8847dffc8ae3d9b1260303
RUN if [ ! -f /app/checkpoints/effnet_b3_unet.pth ]; then \
        python -c "import hashlib, pathlib, urllib.request; p = pathlib.Path('/app/checkpoints/effnet_b3_unet.pth'); urllib.request.urlretrieve('${MODEL_WEIGHTS_URL}', p); digest = hashlib.sha256(p.read_bytes()).hexdigest(); assert digest == '${MODEL_WEIGHTS_SHA256}', f'SHA256 mismatch: {digest}'" \
        && chown appuser:appuser /app/checkpoints/effnet_b3_unet.pth; \
    fi

USER appuser
EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"7860\")}/health')"

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
