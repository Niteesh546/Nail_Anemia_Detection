#!/usr/bin/env python3
"""
Deploy to Hugging Face Spaces.

This script creates a Hugging Face Space, copies the deployment
files, and pushes them automatically.

Usage:
    python scripts/deploy_hf.py --username YOUR_HF_USERNAME
    python scripts/deploy_hf.py --username YOUR_HF_USERNAME --space-name nail-anemia-detection
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def parse_args():
    parser = argparse.ArgumentParser(description="Deploy to Hugging Face Spaces")
    parser.add_argument(
        "--username", "-u", type=str, required=True,
        help="Your Hugging Face username",
    )
    parser.add_argument(
        "--space-name", "-n", type=str, default="nail-anemia-detection",
        help="Name for the Space (default: nail-anemia-detection)",
    )
    parser.add_argument(
        "--private", action="store_true",
        help="Make the Space private",
    )
    parser.add_argument(
        "--token", type=str, default=None,
        help="HF token (or set HF_TOKEN env var)",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    project_root = Path(__file__).resolve().parent.parent
    deploy_dir = project_root / "deployment" / "app"
    hf_dir = project_root / "hf_deploy"

    token = args.token or os.environ.get("HF_TOKEN")
    repo_id = f"{args.username}/{args.space_name}"

    print(f"🚀 Deploying to Hugging Face Spaces: {repo_id}")
    print(f"   Source: {deploy_dir}")

    # ── Verify model files exist ──────────────────
    model_path = deploy_dir / "mlp_model.joblib"
    scaler_path = deploy_dir / "feature_scaler.joblib"

    if not model_path.exists() or not scaler_path.exists():
        print("❌ Model files not found in deployment/app/")
        print("   Run: python scripts/create_demo_model.py")
        sys.exit(1)

    print(f"   ✅ Model file found ({model_path.stat().st_size / 1024:.1f} KB)")
    print(f"   ✅ Scaler file found ({scaler_path.stat().st_size / 1024:.1f} KB)")

    # ── Create/clone Space ────────────────────────
    from huggingface_hub import HfApi, create_repo

    api = HfApi(token=token)

    print(f"\n📦 Creating Space: {repo_id}")
    try:
        create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            private=args.private,
            token=token,
            exist_ok=True,
        )
        print(f"   ✅ Space created/verified")
    except Exception as e:
        print(f"   ⚠️  Error creating space: {e}")
        print("   Trying to continue anyway...")

    # ── Prepare files ─────────────────────────────
    print(f"\n📂 Preparing deployment files...")

    # Clean and create staging directory
    if hf_dir.exists():
        shutil.rmtree(hf_dir)
    hf_dir.mkdir(parents=True)

    # Files to upload
    files_to_copy = [
        ("app.py", deploy_dir / "app.py"),
        ("requirements.txt", deploy_dir / "requirements.txt"),
        ("Dockerfile", deploy_dir / "Dockerfile"),
        ("model_metadata.json", deploy_dir / "model_metadata.json"),
        ("mlp_model.joblib", deploy_dir / "mlp_model.joblib"),
        ("feature_scaler.joblib", deploy_dir / "feature_scaler.joblib"),
    ]

    # Copy template
    templates_dir = deploy_dir / "templates"
    if templates_dir.exists():
        shutil.copytree(templates_dir, hf_dir / "templates")
        print(f"   ✅ templates/ directory copied")

    for name, src in files_to_copy:
        if src.exists():
            shutil.copy2(src, hf_dir / name)
            size = src.stat().st_size
            print(f"   ✅ {name} ({size / 1024:.1f} KB)")
        else:
            print(f"   ⚠️  {name} not found, skipping")

    # Create README for HF Space
    readme_content = f"""---
title: Nail Anemia Detection
emoji: 🩺
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# Nail Anemia Detection

AI-powered anemia screening from fingernail images.

- **100% Recall** — catches all anemic patients
- **Patient-level AUC: 0.77**
- **68+ handcrafted colour features**

Upload a fingernail photo for instant screening results.

⚠️ **Research use only.** Always confirm with a blood test.
"""
    (hf_dir / "README.md").write_text(readme_content, encoding="utf-8")
    print(f"   ✅ README.md (HF Space metadata)")

    # ── Upload to Hugging Face ────────────────────
    print(f"\n☁️  Uploading to Hugging Face Spaces...")

    try:
        api.upload_folder(
            repo_id=repo_id,
            repo_type="space",
            folder_path=str(hf_dir),
            token=token,
        )
        print(f"\n🎉 Deployment successful!")
        print(f"   URL: https://huggingface.co/spaces/{repo_id}")
        print(f"   API: https://{args.username}-{args.space_name}.hf.space/predict")
        print(f"\n   ⏳ Building... (takes 2-5 minutes)")
        print(f"   Check build status: https://huggingface.co/spaces/{repo_id}/logs/build")
    except Exception as e:
        print(f"\n❌ Upload failed: {e}")
        print(f"\n   Alternative: manually upload the files from: {hf_dir}")
        print(f"   Go to: https://huggingface.co/spaces/{repo_id}/tree/main")
        sys.exit(1)

    # ── Cleanup ───────────────────────────────────
    print(f"\n🧹 Staging directory kept at: {hf_dir}")
    print(f"   (Delete with: rmdir /s /q hf_deploy)")


if __name__ == "__main__":
    main()
