"""Single-pass extraction of per-sample MAE reconstruction losses and global embeddings.

Supports three input modes:
  - fomo300k: reads uncompressed npz members from FOMO300K zip shards via a filelist
  - npz_dir:  reads standalone FOMO300K-format .npz files under a directory (for local dry-runs)
  - eval:     reads brainmarks-smri open task dev splits (e.g. cnp_diagnosis locally, or 'open')

Outputs two compact files per run in --out-dir:
  - <tag>_metrics.parquet    (per-sample reconstruction diagnostics + metadata)
  - <tag>_embeddings.npy     ([N, embed_dim] float16 unmasked global embeddings)

Example (local dry-run on Mac):
  PYTHONPATH=nanobrain/src BRAINMARKS_SMRI_DATA=$PWD/nanobrain/data .venv/bin/python \\
      -m nanobrain.curate.extract_diagnostics \\
      --ckpt nanobrain/data/checkpoints/p8-s0/patch_size/output/p8-s0/checkpoint-last.pth \\
      --mode npz_dir --input nanobrain/data/_examples/fomo300k \\
      --out-dir nanobrain/data/curation_cache --tag fomo300k_examples_p8s0 --device cpu

Example (full GPU pass over FOMO300K):
  uv run python -m nanobrain.curate.extract_diagnostics \\
      --ckpt /path/to/checkpoint-last.pth \\
      --mode fomo300k --input src/nanobrain/config/fomo300k_images_qc.txt \\
      --out-dir /workspace/curation_cache --tag fomo300k_qc_p8s0 --batch-size 16 --num-workers 8
"""

from __future__ import annotations

import argparse
import hashlib
import os
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.linalg import polar
from scipy.spatial.transform import Rotation
import torch
import torch.nn.functional as F
from torch import Tensor
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from nanobrain.data import (
    Fomo300kDataset,
    brle_to_dense,
    crop_to_mask,
    fit_to_shape,
    normalize_values,
    reorient_to_ras,
    resample_to_spacing,
)
from nanobrain.model import ViTMAE3D, patchify3d, vit_mae_3d


def sample_transform(
    sample: dict[str, Any],
    *,
    target_spacing: float = 1.0,
    grid_size: tuple[int, int, int] = (192, 240, 192),
    clip_quantiles: tuple[float, float] = (0.005, 0.995),
) -> dict[str, Any]:
    """FOMO300K pretraining preprocessing (matches nanobrain.train.sample_transform)."""
    values = sample["values"].float() * sample["scale"]
    values = normalize_values(values, clip_quantiles)
    mask = brle_to_dense(sample["mask_rle"], shape=sample["shape"])
    image = values.new_zeros(mask.shape).masked_scatter_(mask, values)
    image, mask, affine = reorient_to_ras(image, mask, sample["affine"])
    image, mask, affine = resample_to_spacing(image, mask, affine, target_spacing)
    image, mask, affine = fit_to_shape(image, mask, affine, grid_size)
    return {"image": image, "mask": mask, "affine": affine}


def extract_head_angles(mni_affine: np.ndarray | None, voxel_affine: np.ndarray | None = None) -> dict[str, float]:
    """Deterministic 3D head-pose Euler angles (deg) via polar decomposition of mni_affine.

    Returns both world-space MNI angles (head_*) and grid-space angles after reorient_to_ras
    (grid_*) when voxel_affine is available (matters for oblique clinical acquisitions).
    """
    nan_out = {
        "head_pitch_deg": float("nan"),
        "head_roll_deg": float("nan"),
        "head_yaw_deg": float("nan"),
        "head_total_deg": float("nan"),
        "grid_total_deg": float("nan"),
    }
    if mni_affine is None:
        return nan_out
    try:
        A = np.asarray(mni_affine, dtype=np.float64)[:3, :3].copy()
        if A.shape != (3, 3) or not np.isfinite(A).all():
            return nan_out
        if np.linalg.det(A) < 0:
            A = A @ np.diag([-1.0, 1.0, 1.0])
        R, _ = polar(A)
        cos_t = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
        pitch, roll, yaw = Rotation.from_matrix(R).as_euler("xyz", degrees=True)
        out = {
            "head_pitch_deg": float(pitch),
            "head_roll_deg": float(roll),
            "head_yaw_deg": float(yaw),
            "head_total_deg": float(np.degrees(np.arccos(cos_t))),
            "grid_total_deg": float("nan"),
        }
        if voxel_affine is not None:
            import nibabel as nib

            vaff = np.asarray(voxel_affine, dtype=np.float64)
            ornt = nib.orientations.io_orientation(vaff)
            ras_aff = vaff @ nib.orientations.inv_ornt_aff(ornt, (1, 1, 1))
            V = ras_aff[:3, :3]
            col_norms = np.linalg.norm(V, axis=0)
            if np.all(col_norms > 1e-8):
                R_vox, _ = polar(V / col_norms)
                R_grid = R @ R_vox
                if np.linalg.det(R_grid) < 0:
                    R_grid = R_grid @ np.diag([-1.0, 1.0, 1.0])
                cos_g = float(np.clip((np.trace(R_grid) - 1.0) / 2.0, -1.0, 1.0))
                out["grid_total_deg"] = float(np.degrees(np.arccos(cos_g)))
        return out
    except Exception:
        return nan_out


class StandaloneNpzDataset(Dataset):
    """Loads standalone FOMO300K-format .npz files recursively from a directory."""

    def __init__(self, root: str | Path, limit: int | None = None):
        self.root = Path(root)
        self.files = sorted(self.root.rglob("*.npz"))
        if limit is not None:
            self.files = self.files[:limit]
        self.paths = [str(f.relative_to(self.root)) for f in self.files]

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> dict[str, Any]:
        with np.load(self.files[index]) as npz:
            return {
                "path": self.paths[index],
                "values": torch.from_numpy(npz["values"]),
                "scale": float(npz["scale"]),
                "mask_rle": torch.from_numpy(npz["mask_rle"]),
                "shape": tuple(npz["shape"].tolist()),
                "affine": npz["affine"],
                "mni_affine": npz["mni_affine"] if "mni_affine" in npz else None,
            }


class LimitedFomo300kDataset(Dataset):
    """Thin wrapper around Fomo300kDataset supporting --limit, --offset, and mni_affine loading."""

    def __init__(self, root: str | Path, filelist: str | Path, offset: int = 0, limit: int | None = None):
        self.base = Fomo300kDataset(root, filelist)
        end = len(self.base) if limit is None else min(len(self.base), offset + limit)
        self.indices = list(range(offset, end))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        import io

        real_idx = self.indices[idx]
        with open(self.base.root / self.base.shards[real_idx], "rb") as shard:
            shard.seek(self.base.offsets[real_idx])
            data = shard.read(self.base.sizes[real_idx])
        with np.load(io.BytesIO(data)) as npz:
            return {
                "path": self.base.paths[real_idx],
                "values": torch.from_numpy(npz["values"]),
                "scale": float(npz["scale"]),
                "mask_rle": torch.from_numpy(npz["mask_rle"]),
                "shape": tuple(npz["shape"].tolist()),
                "affine": npz["affine"],
                "mni_affine": npz["mni_affine"] if "mni_affine" in npz else None,
            }


def _eval_cpu_transform(img_input: dict[str, Any]) -> dict[str, Any]:
    """Pure-CPU eval transform matching ViTMAE3D.transform without holding a CUDA model ref in workers."""
    image = torch.from_numpy(img_input["image"].get_fdata(dtype=np.float32))
    mask = torch.from_numpy(np.asarray(img_input["brain_mask"].dataobj) > 0)
    affine = img_input["image"].affine
    image, mask, affine = crop_to_mask(image, mask, affine)
    return {"values": image[mask], "mask": mask, "affine": affine}


class BrainmarksEvalDataset(Dataset):
    """Loads official task-cohort samples for a brainmarks-smri task and runs pure-CPU transform."""

    def __init__(self, task_name: str, split: str = "dev", limit: int | None = None):
        from brainmarks_smri.tasks import create_task

        self.task_name = task_name
        self.task = create_task(task_name)
        # task.ids are the exact indices into task.dataset for this task's cohort (default dev)
        if split == "dev":
            keep = [int(i) for i in self.task.ids]
        else:
            keep = list(range(len(self.task.dataset)))
        if limit is not None:
            keep = keep[:limit]
        self.indices = keep

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        raw_idx = self.indices[idx]
        img_input, meta = self.task.dataset[raw_idx]
        transformed = _eval_cpu_transform(img_input)
        sample_id = str(raw_idx)
        path = str(meta.get("image_path", f"{self.task_name}/{sample_id}"))
        out: dict[str, Any] = {
            "path": path,
            "task": self.task_name,
            "sample_id": sample_id,
            "values": transformed["values"],
            "mask": transformed["mask"],
            "affine": transformed["affine"],
            "mni_affine": img_input.get("mni_affine"),
        }
        # Preserve scalar metadata columns with uniform parquet-safe types across all 11 open tasks
        # (e.g., site is int in adhd200 and str in cnp/abide1, which would fail pyarrow mixed object write)
        for key in ("participant_id", "session_id", "sex", "site", "diagnosis", "diagnosis_3way", "scanner_serial", "split"):
            if key in meta:
                val = meta[key]
                val = val.item() if hasattr(val, "item") else val
                out[f"meta_{key}"] = None if pd.isna(val) else str(val)
        if "age" in meta:
            val = meta["age"]
            val = val.item() if hasattr(val, "item") else val
            out["meta_age"] = float(val) if not pd.isna(val) else float("nan")
        if "ghost_artifact" in meta:
            val = meta["ghost_artifact"]
            val = val.item() if hasattr(val, "item") else val
            out["meta_ghost_artifact"] = None if pd.isna(val) else bool(val)
        return out


def _deterministic_sample_order(
    mask_patches: Tensor,
    path: str,
    num_masks: int,
    seq_length: int,
    min_mask_frac: float = 0.25,
    base_seed: int = 0,
) -> Tensor:
    """Deterministic per-sample patch shuffles keyed on path so masks never depend on batch order."""
    # mask_patches: [num_patches, P]
    num_patches = mask_patches.shape[0]
    mask_frac = mask_patches.mean(dim=1)
    digest = hashlib.sha256(f"{base_seed}:{path}".encode("utf-8")).digest()
    sample_seed = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu").manual_seed(sample_seed)
    scores = torch.rand(num_masks, num_patches, generator=gen, dtype=torch.float32).to(mask_patches.device)
    scores = torch.where(mask_frac[None, :] >= min_mask_frac, scores, 2.0)
    return scores.argsort(dim=1)[:, :seq_length]


def _attention_and_amp_context(device: torch.device, use_amp: bool):
    if device.type == "cuda":
        return (
            sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
            torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp),
        )
    return nullcontext(), nullcontext()


@torch.inference_mode()
def process_batch(
    model: ViTMAE3D,
    batch: list[dict[str, Any]],
    *,
    mode: str,
    device: torch.device,
    use_amp: bool,
    num_visible: int,
    num_predict: int,
    num_masks: int,
    min_mask_frac: float,
    seed: int,
    embed_mode: str = "full",
) -> tuple[list[dict[str, Any]], np.ndarray]:
    """Compute per-sample reconstruction metrics and global embeddings for one batch."""
    B = len(batch)
    patch_size = model.patch_size[0]
    grid_size = tuple(model.grid_size)
    clip_quantiles = tuple(model.clip_quantiles)
    target_spacing = model.target_spacing

    images_list: list[Tensor] = []
    masks_list: list[Tensor] = []
    for sample in batch:
        if mode in ("fomo300k", "npz_dir"):
            dev_sample = {
                "values": sample["values"].to(device, non_blocking=True),
                "scale": sample["scale"],
                "mask_rle": sample["mask_rle"].to(device, non_blocking=True),
                "shape": sample["shape"],
                "affine": sample["affine"],
            }
            prepped = sample_transform(
                dev_sample,
                target_spacing=target_spacing,
                grid_size=grid_size,
                clip_quantiles=clip_quantiles,
            )
        else:
            dev_sample = {
                "values": sample["values"].to(device, non_blocking=True),
                "mask": sample["mask"].to(device, non_blocking=True),
                "affine": sample["affine"],
            }
            prepped = model.transform_cuda(dev_sample)
        images_list.append(prepped["image"])
        masks_list.append(prepped["mask"])

    images = torch.stack(images_list, dim=0)  # [B, X, Y, Z]
    masks = torch.stack(masks_list, dim=0)    # [B, X, Y, Z]

    patches = patchify3d(images, patch_size)       # [B, N_all, P]
    mask_patches = patchify3d(masks, patch_size)   # [B, N_all, P]
    coord = model.coord_grid.expand(B, -1, -1)     # [B, N_all, 3]

    # 1. Batched masked reconstruction over num_masks deterministic shuffles per scan
    seq_length = num_visible + num_predict
    orders = torch.stack(
        [
            _deterministic_sample_order(
                mask_patches[i],
                batch[i]["path"],
                num_masks=num_masks,
                seq_length=seq_length,
                min_mask_frac=min_mask_frac,
                base_seed=seed,
            )
            for i in range(B)
        ],
        dim=0,
    )  # [B, num_masks, seq_length]

    batch_ids = torch.arange(B, device=device)[:, None, None]
    sel_patches = patches[batch_ids, orders].flatten(0, 1)       # [B*K, seq_length, P]
    sel_masks = mask_patches[batch_ids, orders].flatten(0, 1)    # [B*K, seq_length, P]
    sel_coords = coord[batch_ids, orders].flatten(0, 1)          # [B*K, seq_length, 3]

    vis_patches, target_patches = torch.split(sel_patches, [num_visible, num_predict], dim=1)
    _, target_mask_patches = torch.split(sel_masks, [num_visible, num_predict], dim=1)
    vis_coord, target_coord = torch.split(sel_coords, [num_visible, num_predict], dim=1)

    sdpa_ctx, amp_ctx = _attention_and_amp_context(device, use_amp)
    with sdpa_ctx, amp_ctx:
        enc_vis = model.forward_encoder(vis_patches, vis_coord)
        pred_patches = model.forward_decoder(enc_vis, target_coord)

    # Compute per-sample, per-mask, and per-patch reconstruction metrics in float32
    pred_f = pred_patches.float()
    tgt_f = target_patches.float()
    tmask_f = target_mask_patches.float()
    sq_err = (pred_f - tgt_f).pow(2)
    abs_err = (pred_f - tgt_f).abs()

    # Reshape to [B, K, M, P]
    sq_err = sq_err.reshape(B, num_masks, num_predict, -1)
    abs_err = abs_err.reshape(B, num_masks, num_predict, -1)
    tgt_f = tgt_f.reshape(B, num_masks, num_predict, -1)
    tmask_f = tmask_f.reshape(B, num_masks, num_predict, -1)

    mask_voxel_sum = tmask_f.sum(dim=(2, 3)).clamp_min(1.0)  # [B, K]
    mse_per_mask = (sq_err * tmask_f).sum(dim=(2, 3)) / mask_voxel_sum  # [B, K]
    mae_per_mask = (abs_err * tmask_f).sum(dim=(2, 3)) / mask_voxel_sum  # [B, K]

    tgt_mean = (tgt_f * tmask_f).sum(dim=(2, 3)) / mask_voxel_sum
    tgt_var = (((tgt_f - tgt_mean[:, :, None, None]).pow(2)) * tmask_f).sum(dim=(2, 3)) / mask_voxel_sum
    r2_per_mask = 1.0 - mse_per_mask / tgt_var.clamp_min(1e-6)

    # Per-patch masked MSE [B, K, M] -> keep only patches that actually contain brain mask voxels
    patch_vox = tmask_f.sum(dim=3)  # [B, K, M]
    patch_mse = (sq_err * tmask_f).sum(dim=3) / patch_vox.clamp_min(1.0)

    # 2. Global embedding:
    #    - 'full': unmasked full-brain pass (exact match to ViTMAE3D.forward_embeddings; fast for patch_size>=8)
    #    - 'visible': mean of already-computed visible encoder tokens across num_masks (40x faster for patch_size=4)
    embeddings = np.empty((B, model.embed_dim), dtype=np.float16)
    rows: list[dict[str, Any]] = []

    enc_vis_tokens = enc_vis[:, model.class_tokens :].float().reshape(B, num_masks * num_visible, model.embed_dim)
    patch_mask_frac = mask_patches.mean(dim=2)  # [B, N_all]
    for i in range(B):
        in_mask = (mask_patches[i] > 0).any(dim=1)
        if embed_mode == "full":
            sdpa_ctx_i, amp_ctx_i = _attention_and_amp_context(device, use_amp)
            with sdpa_ctx_i, amp_ctx_i:
                tokens = model.forward_encoder(patches[i : i + 1, in_mask], model.coord_grid[:, in_mask])
            tokens = tokens[0, model.class_tokens :].float()
        else:
            tokens = enc_vis_tokens[i]
        global_emb = tokens.mean(dim=0)
        embeddings[i] = global_emb.cpu().numpy().astype(np.float16)

        valid_patch_mse = patch_mse[i][patch_vox[i] > 0]
        if valid_patch_mse.numel() > 0:
            q_vals = torch.quantile(
                valid_patch_mse,
                torch.tensor([0.50, 0.90, 0.95], device=valid_patch_mse.device),
            )
            p50, p90, p95 = q_vals.tolist()
            pmax = float(valid_patch_mse.max().item())
        else:
            p50 = p90 = p95 = pmax = float("nan")

        row: dict[str, Any] = {
            "path": batch[i]["path"],
            "recon_mse": float(mse_per_mask[i].mean().item()),
            "recon_mse_std": float(mse_per_mask[i].std(unbiased=False).item()) if num_masks > 1 else 0.0,
            "recon_mae": float(mae_per_mask[i].mean().item()),
            "recon_r2": float(r2_per_mask[i].mean().item()),
            "target_var": float(tgt_var[i].mean().item()),
            "patch_mse_p50": p50,
            "patch_mse_p90": p90,
            "patch_mse_p95": p95,
            "patch_mse_max": pmax,
            "num_brain_patches": int((patch_mask_frac[i] >= min_mask_frac).sum().item()),
            "num_any_mask_patches": int(in_mask.sum().item()),
            "mask_voxel_frac": float((masks[i] > 0).float().mean().item()),
            "emb_norm": float(global_emb.norm().item()),
            "token_std": float(tokens.std(dim=0).mean().item()),
            **extract_head_angles(batch[i].get("mni_affine"), batch[i].get("affine")),
        }
        for key, val in batch[i].items():
            if key in ("task", "sample_id") or key.startswith("meta_"):
                row[key] = val
        rows.append(row)

    return rows, embeddings


def resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_dataset(args: argparse.Namespace, model: ViTMAE3D) -> Dataset:
    if args.mode == "fomo300k":
        data_root = Path(args.data_root or os.environ["BRAINMARKS_SMRI_DATA"])
        return LimitedFomo300kDataset(data_root / "fomo300k", args.input, offset=args.offset, limit=args.limit)
    if args.mode == "npz_dir":
        return StandaloneNpzDataset(args.input, limit=args.limit)
    if args.mode == "eval":
        if args.data_root:
            os.environ["BRAINMARKS_SMRI_DATA"] = str(args.data_root)
        from brainmarks_smri.tasks import TASK_GROUPS

        task_names = TASK_GROUPS["open"] if args.input == "open" else args.input.split(",")
        datasets = [BrainmarksEvalDataset(t, split=args.eval_split, limit=args.limit) for t in task_names]
        if len(datasets) == 1:
            return datasets[0]
        from torch.utils.data import ConcatDataset

        return ConcatDataset(datasets)
    raise ValueError(f"Unsupported mode: {args.mode}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract per-sample MAE reconstruction losses and embeddings.")
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to nanobrain checkpoint (.pth)")
    parser.add_argument("--mode", choices=["fomo300k", "npz_dir", "eval"], required=True)
    parser.add_argument("--input", type=str, required=True, help="Filelist (fomo300k), dir (npz_dir), or task(s)/'open' (eval)")
    parser.add_argument("--data-root", type=Path, default=None, help="Override BRAINMARKS_SMRI_DATA")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for parquet + npy")
    parser.add_argument("--tag", type=str, required=True, help="Output filename prefix")
    parser.add_argument("--device", type=str, default="auto", help="auto | cuda | mps | cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--num-masks", type=int, default=2, help="Deterministic random masks averaged per scan")
    parser.add_argument("--num-visible", type=int, default=None, help="Override checkpoint num_visible")
    parser.add_argument("--num-predict", type=int, default=None, help="Override checkpoint num_predict")
    parser.add_argument("--min-mask-frac", type=float, default=0.25)
    parser.add_argument("--eval-split", type=str, default="dev", help="dev | all (eval mode)")
    parser.add_argument("--offset", type=int, default=0, help="Start offset (fomo300k mode)")
    parser.add_argument("--limit", type=int, default=None, help="Max samples to process (smoke/local tests)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-amp", action="store_true", help="Disable CUDA bfloat16 autocast")
    parser.add_argument(
        "--embed-mode",
        choices=["auto", "full", "visible"],
        default="auto",
        help="auto: full unmasked for patch_size>=8, mean visible tokens for patch_size<8 (avoids 25k-token O(N^2) blowup)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=0,
        help="If >0, save resumable chunks every N scans under <out_dir>/.chunks_<tag>/ and merge at end",
    )
    args = parser.parse_args()

    device = resolve_device(args.device)
    use_amp = (device.type == "cuda") and not args.no_amp

    print(f"Loading checkpoint {args.ckpt} onto {device} (amp={use_amp})...")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    ckpt_args = ckpt["args"]
    num_visible = args.num_visible if args.num_visible is not None else int(ckpt_args.get("num_visible", 512))
    num_predict = args.num_predict if args.num_predict is not None else int(ckpt_args.get("num_predict", 1024))

    model = vit_mae_3d(str(args.ckpt))
    model.to(device).eval()

    embed_mode = args.embed_mode
    if embed_mode == "auto":
        embed_mode = "full" if model.patch_size[0] >= 8 else "visible"

    dataset = build_dataset(args, model)
    total_n = len(dataset)
    print(
        f"Dataset ({args.mode}): {total_n:,} scans | patch={model.patch_size[0]}, "
        f"num_visible={num_visible}, num_predict={num_predict}, num_masks={args.num_masks}, "
        f"embed_mode={embed_mode}, chunk_size={args.chunk_size}"
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.out_dir / f"{args.tag}_metrics.parquet"
    emb_path = args.out_dir / f"{args.tag}_embeddings.npy"

    t0 = time.monotonic()
    chunk_size = args.chunk_size if args.chunk_size and args.chunk_size > 0 else max(total_n, 1)
    chunk_dir = args.out_dir / f".chunks_{args.tag}" if args.chunk_size > 0 else None
    if chunk_dir is not None:
        chunk_dir.mkdir(parents=True, exist_ok=True)

    chunk_dfs: list[pd.DataFrame] = []
    chunk_embs: list[np.ndarray] = []
    processed_now = 0

    for chunk_idx, start in enumerate(range(0, total_n, chunk_size)):
        end = min(total_n, start + chunk_size)
        c_parquet = chunk_dir / f"chunk_{chunk_idx:05d}.parquet" if chunk_dir else None
        c_npy = chunk_dir / f"chunk_{chunk_idx:05d}.npy" if chunk_dir else None
        if c_parquet is not None and c_parquet.exists() and c_npy.exists():
            c_df = pd.read_parquet(c_parquet)
            c_emb = np.load(c_npy)
            if len(c_df) == (end - start) and c_emb.shape == (end - start, model.embed_dim):
                print(f"Resuming: skipping completed chunk {chunk_idx} [{start}:{end}]")
                chunk_dfs.append(c_df)
                chunk_embs.append(c_emb)
                continue

        sub_ds = torch.utils.data.Subset(dataset, range(start, end)) if chunk_size < total_n else dataset
        loader = DataLoader(
            sub_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=list,
            pin_memory=(device.type == "cuda"),
        )

        rows_buf: list[dict[str, Any]] = []
        embs_buf: list[np.ndarray] = []
        desc = f"{args.tag}[{start}:{end}]" if chunk_size < total_n else args.tag
        for batch in tqdm(loader, desc=desc, unit="batch"):
            rows, embs = process_batch(
                model,
                batch,
                mode=args.mode,
                device=device,
                use_amp=use_amp,
                num_visible=num_visible,
                num_predict=num_predict,
                num_masks=args.num_masks,
                min_mask_frac=args.min_mask_frac,
                seed=args.seed,
                embed_mode=embed_mode,
            )
            rows_buf.extend(rows)
            embs_buf.append(embs)

        c_df = pd.DataFrame(rows_buf)
        c_emb = np.concatenate(embs_buf, axis=0) if embs_buf else np.empty((0, model.embed_dim), dtype=np.float16)
        if c_parquet is not None and c_npy is not None:
            c_df.to_parquet(c_parquet, index=False)
            np.save(c_npy, c_emb)
            print(f"Saved chunk {chunk_idx} [{start}:{end}] ({len(c_df):,} scans)", flush=True)
        chunk_dfs.append(c_df)
        chunk_embs.append(c_emb)
        processed_now += len(c_df)

    elapsed = time.monotonic() - t0
    df = pd.concat(chunk_dfs, ignore_index=True) if chunk_dfs else pd.DataFrame()
    emb_array = np.concatenate(chunk_embs, axis=0) if chunk_embs else np.empty((0, model.embed_dim), dtype=np.float16)
    df.to_parquet(metrics_path, index=False)
    np.save(emb_path, emb_array)

    rate = processed_now / max(elapsed, 1e-6)
    print(f"Done: {len(df):,} total scans ({processed_now:,} extracted in {elapsed:.1f}s, {rate:.2f} vol/s)")
    print(f"  metrics:    {metrics_path} ({metrics_path.stat().st_size / 1e6:.2f} MB)")
    print(f"  embeddings: {emb_path} shape={emb_array.shape} dtype={emb_array.dtype} ({emb_path.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
