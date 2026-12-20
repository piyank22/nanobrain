#!/usr/bin/env python3
"""Fast batched varlen-FA3 ViT-MAE-L/8 embedding extraction for FOMO300K QC (253,418) & Open Eval (4,083).

Preprocesses scans in parallel CPU workers (returning compact numpy patches + patch indices, zero PyTorch
IPC file descriptors) and packs B=16 variable-length scans per GPU forward via FlashAttention-3 varlen
in pure bfloat16 (verified cos >= 0.999995 vs fp32-residual B=1 forward_embeddings).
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

from nanobrain.data import (
    brle_to_dense,
    crop_to_mask,
    fit_to_shape,
    normalize_values,
    reorient_to_ras,
    resample_to_spacing,
)
from nanobrain.model import patchify3d, vit_mae_3d


def _worker_init(_worker_id: int) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)


def _prep_patches_cpu(
    vals: torch.Tensor,
    mask: torch.Tensor,
    affine: np.ndarray,
    clip_quantiles: tuple[float, float],
    target_spacing: float,
    grid_size: tuple[int, int, int],
    patch_size: int,
) -> tuple[np.ndarray | None, np.ndarray | None, int, float, bool]:
    tvar = float(vals.var().item()) if vals.numel() > 1 else 0.0
    if tvar <= 1e-8 or vals.numel() == 0:
        return None, None, 0, tvar, True
    values = normalize_values(vals, clip_quantiles)
    image = values.new_zeros(mask.shape).masked_scatter_(mask, values)
    image, mask, affine = reorient_to_ras(image, mask, affine)
    image, mask, affine = resample_to_spacing(image, mask, affine, target_spacing)
    image, mask, affine = fit_to_shape(image, mask, affine, grid_size)
    patches = patchify3d(image[None], patch_size)[0]  # (G, P)
    in_mask = (patchify3d(mask[None], patch_size) > 0).any(dim=2)[0]  # (G,)
    idx = torch.nonzero(in_mask, as_tuple=False).squeeze(1)
    num_patches = int(idx.numel())
    if num_patches == 0:
        return None, None, 0, tvar, True
    return (
        patches[idx].to(torch.float16).numpy(),
        idx.to(torch.int32).numpy(),
        num_patches,
        tvar,
        False,
    )


class FomoEmbedDataset(Dataset):
    def __init__(
        self,
        fomo_root: Path,
        filelist: Path,
        clip_quantiles: tuple[float, float],
        target_spacing: float,
        grid_size: tuple[int, int, int],
        patch_size: int,
        limit: int | None = None,
    ):
        self.root = fomo_root
        self.clip_quantiles = clip_quantiles
        self.target_spacing = target_spacing
        self.grid_size = grid_size
        self.patch_size = patch_size
        paths = filelist.read_text().split()
        if limit is not None:
            paths = paths[:limit]
        self.paths = paths
        members = (
            pd.read_parquet(fomo_root / "tables" / "shards.parquet", columns=["path", "shard", "offset", "size"])
            .set_index("path")
            .loc[self.paths]
        )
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
            vals = torch.from_numpy(npz["values"].astype(np.float32) * float(npz["scale"]))
            shape = tuple(int(x) for x in npz["shape"].tolist())
            mask = brle_to_dense(torch.from_numpy(npz["mask_rle"]), shape=shape)
            affine = npz["affine"].astype(np.float64)
        p_np, idx_np, n_p, tvar, is_blank = _prep_patches_cpu(
            vals, mask, affine, self.clip_quantiles, self.target_spacing, self.grid_size, self.patch_size
        )
        return {
            "path": self.paths[idx],
            "patches": p_np,
            "patch_idx": idx_np,
            "num_patches": n_p,
            "target_var": tvar,
            "is_blank": is_blank,
        }


class OpenEvalEmbedDataset(Dataset):
    def __init__(
        self,
        clip_quantiles: tuple[float, float],
        target_spacing: float,
        grid_size: tuple[int, int, int],
        patch_size: int,
        limit_per_task: int | None = None,
    ):
        from brainmarks_smri.tasks import TASK_GROUPS, create_task

        self.clip_quantiles = clip_quantiles
        self.target_spacing = target_spacing
        self.grid_size = grid_size
        self.patch_size = patch_size
        self.items: list[tuple[str, int]] = []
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
        vals = image[mask]
        p_np, idx_np, n_p, tvar, is_blank = _prep_patches_cpu(
            vals, mask, affine, self.clip_quantiles, self.target_spacing, self.grid_size, self.patch_size
        )
        return {
            "task": tname,
            "sample_id": str(raw_idx),
            "path": str(meta.get("image_path", f"{tname}/{raw_idx}")),
            "patches": p_np,
            "patch_idx": idx_np,
            "num_patches": n_p,
            "target_var": tvar,
            "is_blank": is_blank,
        }


def _collate_list(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return batch


def _get_fa3_varlen():
    try:
        from flash_attn_3.flash_attn_interface import flash_attn_varlen_func

        return flash_attn_varlen_func
    except Exception:
        return None


def _can_use_varlen(model: torch.nn.Module, device: torch.device, fa3_varlen) -> bool:
    if fa3_varlen is None or device.type != "cuda":
        return False
    if getattr(model, "rope_3d", None) is not None or getattr(model, "use_val_resid", False):
        return False
    if getattr(model, "_uvit_src", None) or getattr(model, "_uvit_dst", None):
        return False
    return True


def _forward_varlen_batch(
    model: torch.nn.Module,
    valid_samples: list[dict[str, Any]],
    device: torch.device,
    fa3_varlen,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack variable-length scans into one fused FA3 varlen forward (pure bf16)."""
    R = int(model.class_tokens)
    cls_tok = model.cls_token[0] if R else None
    coord_grid = model.coord_grid[0]  # (G, 3)

    # Concatenate patches & coords on CPU first, transfer once
    p_cat = torch.from_numpy(np.concatenate([s["patches"] for s in valid_samples], axis=0)).to(
        device, dtype=torch.bfloat16, non_blocking=True
    )
    i_cat = torch.from_numpy(np.concatenate([s["patch_idx"] for s in valid_samples], axis=0)).to(
        device, dtype=torch.long, non_blocking=True
    )
    coords_cat = coord_grid[i_cat]  # (TotalP, 3)
    x_patches = model.pos_embed(model.patch_embed(p_cat[None]), coords_cat[None])[0]  # (TotalP, D)

    patch_lens = [int(s["num_patches"]) for s in valid_samples]
    if R:
        parts = []
        off = 0
        for L in patch_lens:
            parts.append(cls_tok)
            parts.append(x_patches[off : off + L])
            off += L
        x = torch.cat(parts, dim=0)
        seq_lens = [L + R for L in patch_lens]
    else:
        x = x_patches
        seq_lens = patch_lens

    if getattr(model, "norm_pre", None) is not None:
        x = model.norm_pre(x)

    cu = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=device)
    cu[1:] = torch.tensor(seq_lens, dtype=torch.int32, device=device).cumsum(0)
    max_s = max(seq_lens)
    nh = model.blocks[0].attn.num_heads
    hd = model.blocks[0].attn.head_dim
    D = x.shape[-1]

    for blk in model.blocks:
        h = blk.norm1(x)
        a = blk.attn
        q = a.q(h).view(-1, nh, hd)
        k = a.k(h).view(-1, nh, hd)
        v = a.v(h).view(-1, nh, hd)
        if getattr(a, "qk_norm", False):
            q = a.q_norm(q) * a.qk_scale.view(1, nh, 1).to(q.dtype)
            k = a.k_norm(k)
        out = fa3_varlen(q, k, v, cu, cu, max_s, max_s)
        if isinstance(out, tuple):
            out = out[0]
        h_attn = a.proj(out.reshape(-1, D))
        if getattr(blk, "gamma_1", None) is not None:
            h_attn = h_attn * blk.gamma_1.to(h_attn.dtype)
        x = x + h_attn
        h_mlp = blk.mlp(blk.norm2(x))
        if getattr(blk, "gamma_2", None) is not None:
            h_mlp = h_mlp * blk.gamma_2.to(h_mlp.dtype)
        x = x + h_mlp

    x = model.norm(x)
    vecs = []
    norms = []
    off = 0
    for L in seq_lens:
        v = x[off + R : off + L].float().mean(dim=0)
        vecs.append(v)
        norms.append(v.norm())
        off += L
    vecs_t = torch.stack(vecs, dim=0)
    norms_t = torch.stack(norms, dim=0)
    return vecs_t.half().cpu().numpy(), norms_t.cpu().numpy()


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

    fa3_varlen = _get_fa3_varlen()
    use_varlen = _can_use_varlen(model, device, fa3_varlen)
    if use_varlen:
        model.to(torch.bfloat16)
        print(f"[{label}] Using batched FA3 varlen (pure bf16, B={batch_size}, workers={num_workers})", flush=True)
    else:
        print(f"[{label}] Using per-sample SDPA fallback (B={batch_size}, workers={num_workers})", flush=True)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=num_workers > 0,
        worker_init_fn=_worker_init if num_workers > 0 else None,
        collate_fn=_collate_list,
    )

    t0 = time.time()
    done = 0
    coord_grid = model.coord_grid[0]
    for batch in loader:
        valid_pos = [i for i, s in enumerate(batch) if not s["is_blank"]]
        batch_norms = [0.0] * len(batch)

        if valid_pos:
            if use_varlen:
                valid_samples = [batch[i] for i in valid_pos]
                vecs_np, norms_np = _forward_varlen_batch(model, valid_samples, device, fa3_varlen)
                for k, pos in enumerate(valid_pos):
                    embs[done + pos] = vecs_np[k]
                    batch_norms[pos] = float(norms_np[k])
            else:
                for pos in valid_pos:
                    s = batch[pos]
                    p_t = torch.from_numpy(s["patches"]).to(device, dtype=torch.float32)[None]
                    idx_t = torch.from_numpy(s["patch_idx"]).to(device, dtype=torch.long)
                    with (
                        sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]),
                        torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"),
                    ):
                        tokens = model.forward_encoder(p_t, coord_grid[idx_t][None])
                    vec = tokens[0, model.class_tokens :].float().mean(dim=0)
                    embs[done + pos] = vec.half().cpu().numpy()
                    batch_norms[pos] = float(vec.norm().item())

        for pos, sample in enumerate(batch):
            row = {
                "path": sample["path"],
                "emb_norm": batch_norms[pos],
                "num_patches": sample["num_patches"],
                "target_var": sample["target_var"],
                "is_blank": bool(sample["is_blank"]),
            }
            if "task" in sample:
                row["task"] = sample["task"]
                row["sample_id"] = sample["sample_id"]
            rows.append(row)
        done += len(batch)

        if done % 5000 < len(batch) or done == n:
            dt = max(time.time() - t0, 1e-3)
            rate = done / dt
            eta_m = (n - done) / max(rate, 1e-3) / 60.0
            print(
                f"[{label}] {done:,}/{n:,} ({done/n*100:.1f}%) | {rate:.1f} vol/s | elapsed {dt/60:.1f}m | ETA {eta_m:.1f}m",
                flush=True,
            )

    return embs, pd.DataFrame(rows)


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to r22 checkpoint-last.pth or stripped fp16 .pt")
    ap.add_argument("--data-root", default=os.environ.get("BRAINMARKS_SMRI_DATA", "/root/data"))
    ap.add_argument("--filelist", default="src/nanobrain/config/fomo300k_images_qc.txt")
    ap.add_argument("--out-dir", default="/workspace/v2_curate")
    ap.add_argument("--num-workers", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit-fomo", type=int, default=None)
    ap.add_argument("--limit-eval", type=int, default=None)
    ap.add_argument("--skip-fomo", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    try:
        from torch.nn.attention import activate_flash_attention_impl

        activate_flash_attention_impl("FA3")
    except Exception:
        pass

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Loading model from {args.ckpt} onto {device}...", flush=True)
    model = vit_mae_3d(args.ckpt)
    model.eval().to(device)
    print(
        f"Loaded ViTMAE3D: embed_dim={model.embed_dim}, class_tokens={model.class_tokens}, patch_size={model.patch_size}",
        flush=True,
    )

    clip_q = tuple(model.clip_quantiles)
    t_sp = float(model.target_spacing)
    g_sz = tuple(int(x) for x in model.grid_size)
    p_sz = int(model.patch_size[0])

    if not args.skip_eval:
        eval_ds = OpenEvalEmbedDataset(clip_q, t_sp, g_sz, p_sz, limit_per_task=args.limit_eval)
        embs_e, meta_e = extract_split(model, eval_ds, device, min(args.num_workers, 8), args.batch_size, "eval_open")
        np.save(out_dir / "eval_vitl_embeddings.npy", embs_e)
        meta_e.to_parquet(out_dir / "eval_vitl_meta.parquet", index=False)
        print(f"Saved eval embeddings {embs_e.shape} -> {out_dir / 'eval_vitl_embeddings.npy'}", flush=True)

    if not args.skip_fomo:
        fomo_ds = FomoEmbedDataset(
            Path(args.data_root) / "fomo300k",
            Path(args.filelist),
            clip_q,
            t_sp,
            g_sz,
            p_sz,
            limit=args.limit_fomo,
        )
        embs_f, meta_f = extract_split(model, fomo_ds, device, args.num_workers, args.batch_size, "fomo300k_qc")
        np.save(out_dir / "fomo_vitl_embeddings.npy", embs_f)
        meta_f.to_parquet(out_dir / "fomo_vitl_meta.parquet", index=False)
        print(f"Saved fomo embeddings {embs_f.shape} -> {out_dir / 'fomo_vitl_embeddings.npy'}", flush=True)


if __name__ == "__main__":
    main()
