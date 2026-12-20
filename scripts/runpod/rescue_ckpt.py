#!/usr/bin/env python3
"""Strip optimizer state from a nanobrain checkpoint-last.pth -> compact fp16 model-only file (~650 MB)
and optionally upload to a private Hugging Face dataset repo."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import torch


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Path to checkpoint-last.pth")
    ap.add_argument("--dst", required=True, help="Output stripped fp16 checkpoint path")
    ap.add_argument("--hf-repo", default="", help="Optional HF dataset repo id (e.g. piyank22/nanobrain-curation-cache)")
    ap.add_argument("--hf-path", default="checkpoints/r22_hier25_model_fp16.pt")
    args = ap.parse_args()

    src = Path(args.src)
    dst = Path(args.dst)
    dst.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {src} ({src.stat().st_size / 1e6:.1f} MB)...")
    ckpt = torch.load(src, map_location="cpu", weights_only=True)
    sd = {
        k: (v.half() if torch.is_floating_point(v) else v)
        for k, v in ckpt["model"].items()
    }
    stripped = {"args": ckpt["args"], "model": sd, "step": ckpt.get("step")}
    torch.save(stripped, dst)
    print(f"Saved stripped fp16 checkpoint: {dst} ({dst.stat().st_size / 1e6:.1f} MB, {len(sd)} tensors)")

    if args.hf_repo:
        tok = os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN")
        if not tok:
            raise SystemExit("ERROR: HF_WRITE_TOKEN / HF_TOKEN required for --hf-repo upload")
        from huggingface_hub import HfApi
        api = HfApi(token=tok)
        api.upload_file(
            path_or_fileobj=str(dst),
            path_in_repo=args.hf_path,
            repo_id=args.hf_repo,
            repo_type="dataset",
            commit_message=f"Upload stripped model-only fp16 checkpoint ({args.hf_path})",
        )
        print(f"Uploaded to hf://datasets/{args.hf_repo}/{args.hf_path}")


if __name__ == "__main__":
    main()
