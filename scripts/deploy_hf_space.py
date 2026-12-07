"""Deploy SurfaceGuard AI directly to Hugging Face Spaces via huggingface_hub."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT_DIR = Path(__file__).resolve().parent.parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Create and upload SurfaceGuard AI to Hugging Face Spaces.")
    parser.add_argument("--token", default=os.getenv("HF_TOKEN", ""), help="Hugging Face write token.")
    parser.add_argument("--space-name", default="surfaceguard-ai", help="Space name (default: surfaceguard-ai).")
    parser.add_argument("--owner", default="", help="HF username or org (defaults to token owner).")
    parser.add_argument("--private", action="store_true", help="Create Space as private.")
    parser.add_argument(
        "--wandb-api-key",
        default="",
        help="Optional WANDB_API_KEY secret to set on the Space (not needed if checkpoints are uploaded).",
    )
    args = parser.parse_args()

    token = args.token.strip()
    if not token:
        raise SystemExit("Error: pass --token or set HF_TOKEN.")

    api = HfApi(token=token)
    owner = args.owner.strip() or api.whoami()["name"]
    repo_id = f"{owner}/{args.space_name}"

    print(f"Creating/updating Hugging Face Space: {repo_id} (Docker SDK)...")
    api.create_repo(
        repo_id=repo_id,
        repo_type="space",
        space_sdk="docker",
        private=args.private,
        exist_ok=True,
    )

    if args.wandb_api_key.strip():
        api.add_space_secret(repo_id=repo_id, key="WANDB_API_KEY", value=args.wandb_api_key.strip())

    print("Uploading project files and effnet_b3_unet.pth checkpoint...")
    api.upload_folder(
        folder_path=str(ROOT_DIR),
        repo_id=repo_id,
        repo_type="space",
        commit_message="Deploy SurfaceGuard AI (Docker + FastAPI + Web UI)",
        ignore_patterns=[
            ".venv",
            ".venv/**",
            "**/__pycache__",
            "**/__pycache__/**",
            "**/*.pyc",
            ".pytest_cache",
            ".pytest_cache/**",
            ".env",
            ".git",
            ".git/**",
            "wandb",
            "wandb/**",
            "checkpoints/.tmp_*",
            "checkpoints/.tmp_*/**",
        ],
    )

    print(f"Deployed! Space URL: https://huggingface.co/spaces/{repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
