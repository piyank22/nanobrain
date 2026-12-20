#!/usr/bin/env python3
"""Fast encoder-only ViT-MAE-L/8 embedding extraction for FOMO300K QC (253,418 scans) & Open Eval (4,083 scans).

Uses the exact same transform_cuda + patchify3d + forward_encoder + class_tokens-drop + mean-pool
path as `ViTMAE3D.forward_embeddings` in `nanobrain.model`, without decoder forward or per-image empty_cache.
"""
from __future__ import annotations

import argparse
import io
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, Dataset

from nanobrain.data import brle_to_dense, crop_to_mask
from nanobrain.model import patchify3d, vit_mae_3d


class FomoEmbedDataset(Dataset):
    def __init__(self, fomo_root: Path, filelist: Path, limit: int | None = None):
        self.root = fomo_root
        paths = filelist.read_text().split()
        if limit is not None:
            paths = paths[:limit]
        self.paths = paths
        members = pd.read_parquet(
            fomo_root / "tables" / "shards.parquet", columns=["path", "shard", "offset", "size"]
        ).set_index("path").loc[self.paths]
        self.shards = members["shard"].tolist()
        self.offsets = members["offset"].to_numpy()
        self.sizes = members["size"].to_numpy()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        with open(self.root / self.shards[idx], "rb") as f:
            f.seek(int(self.offsets[idx]))
            raw = f.read(int(self.sizes[idx]))
        with np.load(io.BytesIO(raw)) as npz:
            vals = npz["values"].astype(np.float32) * float(npz["scale"])
            shape = tuple(int(x) for x in npz["shape"].tolist())
            mask_rle = np.array(npz["mask_rle"], copy=True)
            affine = npz["affine"].astype(np.float64)
        tvar = float(vals.var(ddof=1)) if vals.size > 1 else 0.0
        return {
            "path": self.paths[idx],
            "values": vals,
            "mask_rle": mask_rle,
            "shape": shape,
            "affine": affine,
            "target_var": tvar,
        }


class OpenEvalEmbedDataset(Dataset):
    def __init__(self, limit_per_task: int | None = None):
        from brainmarks_smri.tasks import TASK_GROUPS, create_task

        self.items: list[tuple[str, Any, int]] = []
        self._tasks: dict[str, Any] = {}
        for tname in TASK_GROUPS["open"]:
            task = create_task(tname)
            self._tasks[tname] = task
            ids = [int(i) for i in task.ids]
            if limit_per_task is not None:
                ids = ids[:limit_per_task]
            for raw_idx in ids:
                self.items.append((tname, raw_idx))

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        tname, raw_idx = self.items[idx]
        task = self._tasks[tname]
        img_input, meta = task.dataset[raw_idx]
        image = torch.from_numpy(img_input["image"].get_fdata(dtype=np.float32))
        mask = torch.from_numpy(np.asarray(img_input["brain_mask"].dataobj) > 0)
        affine = img_input["image"].affine
        image, mask, affine = crop_to_mask(image, mask, affine)
        vals = image[mask].numpy()
        tvar = float(vals.var(ddof=1)) if vals.size > 1 else 0.0
        return {
            "task": tname,
            "sample_id": str(raw_idx),
            "path": str(meta.get("image_path", f"{tname}/{raw_idx}")),
            "values": vals,
            "mask": mask.numpy(),
            "affine": affine,
            "target_var": tvar,
        }


def _collate_list(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


@torch.inference_mode()
def extract_split(
    model: torch.nn.Module,
    dataset: Dataset,
    device: torch.device,
    num_workers: int,
    batch_size: int,
    label: str,
) -> tuple[np.ndarray, pd.DataFrame]:
    n = len(dataset)
    dim = int(model.embed_dim)
    embs = np.zeros((n, dim), dtype=np.float16)
    rows: list[dict[str, Any]] = []

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        collate_fn=_collate_list,
    )

    t0 = time.time()
    done = 0
    for batch in loader:
        for sample in batch:
            tvar = sample["target_var"]
            vals_t = torch.from_numpy(sample["values"])
            is_blank = (tvar <= 1e-8) or (vals_t.numel() == 0)
            num_patches = 0
            emb_norm = 0.0
            if not is_blank:
                if "mask_rle" in sample:
                    mask_t = brle_to_dense(torch.from_numpy(sample["mask_rle"]), shape=sample["shape"])
                else:
                    mask_t = torch.from_numpy(sample["mask"])
                s_gpu = {
                    "values": vals_t.to(device, non_blocking=True),
                    "mask": mask_t.to(device, non_blocking=True),
                    "affine": sample["affine"],
                }
                s_gpu = model.transform_cuda(s_gpu)
                patches = patchify3d(s_gpu["image"][None], model.patch_size[0])
                in_mask = (patchify3d(s_gpu["mask"][None], model.patch_size[0]) > 0).any(dim=2)[0]
                del s_gpu["image"], s_gpu["mask"]
                num_patches = int(in_mask.sum().item())
                if num_patches > 0:
                    with (
                        sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
                        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
                    ):
                        tokens = model.forward_encoder(patches[:, in_mask], model.coord_grid[:, in_mask])
                    vec = tokens[0, model.class_tokens :].float().mean(dim=0)
                    emb_norm = float(vec.norm().item())
                    embs[done] = vec.half().cpu().numpy()
                else:
                    is_blank = True
            row = {
                "path": sample["path"],
                "emb_norm": emb_norm,
                "num_patches": num_patches,
                "target_var": tvar,
                "is_blank": bool(is_blank),
            }
            if "task" in sample:
                row["task"] = sample["task"]
                row["sample_id"] = sample["sample_id"]
            rows.append(row)
            done += 1
        if done % 10000 < batch_size or done == n:
            dt = max(time.time() - t0, 1e-3)
            rate = done / dt
            eta_m = (n - done) / max(rate, 1e-3) / 60.0
            print(f"[{label}] {done:,}/{n:,} ({done/n*100:.1f}%) | {rate:.1f} vol/s | elapsed {dt/60:.1f}m | ETA {eta_m:.1f}m", flush=True)

    return embs, pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to r22 checkpoint-last.pth or stripped fp16 .pt")
    ap.add_argument("--data-root", default=os.environ.get("BRAINMARKS_SMRI_DATA", "/root/data"))
    ap.add_argument("--filelist", default="src/nanobrain/config/fomo300k_images_qc.txt")
    ap.add_argument("--out-dir", default="/workspace/v2_curate")
    ap.add_argument("--num-workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit-fomo", type=int, default=None)
    ap.add_argument("--limit-eval", type=int, default=None)
    ap.add_argument("--skip-fomo", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {args.ckpt} onto {device}...", flush=True)
    model = vit_mae_3d(args.ckpt)
    model.eval().to(device)
    print(f"Loaded ViTMAE3D: embed_dim={model.embed_dim}, class_tokens={model.class_tokens}, patch_size={model.patch_size}", flush=True)

    if not args.skip_eval:
        eval_ds = OpenEvalEmbedDataset(limit_per_task=args.limit_eval)
        embs_e, meta_e = extract_split(model, eval_ds, device, min(args.num_workers, 8), args.batch_size, "eval_open")
        np.save(out_dir / "eval_vitl_embeddings.npy", embs_e)
        meta_e.to_parquet(out_dir / "eval_vitl_meta.parquet", index=False)
        print(f"Saved eval embeddings {embs_e.shape} -> {out_dir / 'eval_vitl_embeddings.npy'}", flush=True)

    if not args.skip_fomo:
        fomo_ds = FomoEmbedDataset(Path(args.data_root) / "fomo300k", Path(args.filelist), limit=args.limit_fomo)
        embs_f, meta_f = extract_split(model, fomo_ds, device, args.num_workers, args.batch_size, "fomo300k_qc")
        np.save(out_dir / "fomo_vitl_embeddings.npy", embs_f)
        meta_f.to_parquet(out_dir / "fomo_vitl_meta.parquet", index=False)
        print(f"Saved fomo embeddings {embs_f.shape} -> {out_dir / 'fomo_vitl_embeddings.npy'}", flush=True)


if __name__ == "__main__":
    main()
