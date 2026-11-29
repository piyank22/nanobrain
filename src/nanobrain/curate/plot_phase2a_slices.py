"""Stream individual FOMO300K .npz scans from HF zip shards via byte-range reads and plot 3-plane montages.

Reads ONLY the exact uncompressed member bytes (`offset`, `size`) from `medarc/brainmarks-smri`
(~1-3 MB per scan; never downloads full shards) and caches them under `nanobrain/data/_examples/fomo300k_p2/`.

Usage:
  MPLCONFIGDIR=$PWD/nanobrain/data/curation_cache/.mpl \\
  PYTHONPATH=nanobrain/src BRAINMARKS_SMRI_DATA=$PWD/nanobrain/data .venv/bin/python \\
      -m nanobrain.curate.plot_phase2a_slices
"""

from __future__ import annotations

import io
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from huggingface_hub import HfFileSystem

from nanobrain.data import brle_to_dense, normalize_values, reorient_to_ras, resample_to_spacing, fit_to_shape


REPO = "datasets/medarc/brainmarks-smri/fomo300k"


def stream_npz_volume(
    path: str,
    shard: str,
    offset: int,
    size: int,
    cache_root: Path,
    fs: HfFileSystem,
) -> np.ndarray:
    """Fetch one .npz member via exact byte-range read and preprocess into (192, 240, 192) RAS grid."""
    local_npz = cache_root / path
    if local_npz.exists():
        raw = local_npz.read_bytes()
    else:
        with fs.open(f"{REPO}/{shard}", "rb", block_size=min(max(size, 65536), 4 * 1024 * 1024)) as f:
            f.seek(int(offset))
            raw = f.read(int(size))
        local_npz.parent.mkdir(parents=True, exist_ok=True)
        local_npz.write_bytes(raw)

    with np.load(io.BytesIO(raw)) as npz:
        values = torch.from_numpy(npz["values"]).float() * float(npz["scale"])
        values = normalize_values(values, (0.005, 0.995))
        mask = brle_to_dense(torch.from_numpy(npz["mask_rle"]), shape=tuple(npz["shape"].tolist()))
        image = values.new_zeros(mask.shape).masked_scatter_(mask, values)
        image, mask, affine = reorient_to_ras(image, mask, npz["affine"])
        image, mask, affine = resample_to_spacing(image, mask, affine, 1.0)
        image, mask, affine = fit_to_shape(image, mask, affine, (192, 240, 192))
    return image.numpy()


def render_montage(rows: pd.DataFrame, vols: dict[str, np.ndarray], title: str, out_path: Path) -> None:
    """Render 3 orthogonal mid-brain slices (axial, coronal, sagittal) per scan in rows."""
    n = len(rows)
    if n == 0:
        return
    fig, axes = plt.subplots(n, 3, figsize=(11.5, 2.75 * n))
    if n == 1:
        axes = axes[None, :]

    for i, r in enumerate(rows.itertuples()):
        vol = vols.get(r.path)
        if vol is None:
            for j in range(3):
                axes[i, j].text(0.5, 0.5, "FAILED TO LOAD", ha="center", va="center")
                axes[i, j].axis("off")
            continue

        # Find center of non-zero brain mask
        nz = np.argwhere(np.abs(vol) > 1e-6)
        if len(nz) > 0:
            cx, cy, cz = np.median(nz, axis=0).astype(int)
        else:
            cx, cy, cz = vol.shape[0] // 2, vol.shape[1] // 2, vol.shape[2] // 2

        slices = [
            (vol[:, :, cz].T, f"Axial z={cz}"),
            (vol[:, cy, :].T, f"Coronal y={cy}"),
            (vol[cx, :, :].T, f"Sagittal x={cx}"),
        ]
        vals = vol[np.abs(vol) > 1e-6]
        if len(vals) > 10:
            vmin, vmax = np.percentile(vals, [1, 99])
        else:
            vmin, vmax = -2.0, 2.0

        for j, (sl, sl_lbl) in enumerate(slices):
            ax = axes[i, j]
            ax.imshow(sl, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(sl_lbl, fontsize=10, fontweight="bold")
            if j == 0:
                grp = str(r.group_clean) if pd.notna(r.group_clean) else "Unk"
                age_s = f"{r.age:.0f}y" if pd.notna(r.age) else "?y"
                lbl = (
                    f"{r.category}\n"
                    f"{r.collection[:24]} | {r.seq_type}\n"
                    f"{grp}, {age_s}, sp={r.max_spacing}mm\n"
                    f"p8 R²={r.p8_r2:.2f} | p4 R²={r.p4_r2:.2f}\n"
                    f"S_res={r.S_resid:+.1f} | ang={r.head_total_deg:.0f}°/{r.grid_total_deg:.0f}°\n"
                    f"focal={r.focal_ratio:.0f}x | dice={r.template_dice:.2f}"
                )
                ax.set_ylabel(lbl, fontsize=7.8, rotation=0, labelpad=115, va="center", ha="right")

    fig.suptitle(title, fontsize=13, fontweight="bold", y=0.995)
    fig.tight_layout(rect=[0.14, 0.0, 1.0, 0.985])
    fig.savefig(out_path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved montage: {out_path}", flush=True)


def main() -> None:
    data_root = Path(os.environ.get("BRAINMARKS_SMRI_DATA", "nanobrain/data"))
    cache_dir = data_root / "curation_cache"
    plot_dir = cache_dir / "phase2_plots"
    ex_cache = data_root / "_examples" / "fomo300k_p2"

    cands = pd.read_csv(cache_dir / "phase2a_visual_candidates.csv")
    shards = pd.read_parquet(data_root / "fomo300k" / "tables" / "shards.parquet", columns=["path", "shard", "offset", "size"])
    shards_idx = shards.set_index("path")

    fs = HfFileSystem()
    vols: dict[str, np.ndarray] = {}
    total_mb = 0.0
    print(f"Streaming {len(cands)} individual .npz scans via byte-range reads...", flush=True)
    for idx, r in enumerate(cands.itertuples(), 1):
        try:
            row_sh = shards_idx.loc[r.path]
            size = int(row_sh["size"])
            total_mb += size / 1e6
            vols[r.path] = stream_npz_volume(r.path, str(row_sh["shard"]), int(row_sh["offset"]), size, ex_cache, fs)
            print(f"  [{idx:02d}/{len(cands)}] OK ({size/1e6:.2f} MB) {r.category}: {r.collection} {r.seq_type} p8_r2={r.p8_r2}", flush=True)
        except Exception as e:
            print(f"  [{idx:02d}/{len(cands)}] ERR {r.path}: {e}", flush=True)
    print(f"Total streamed across {len(vols)} scans: {total_mb:.1f} MB", flush=True)

    # Render 4 clean focused montages (8 scans each max so every slice is big & crisp!)
    groups = [
        ("montage_1_worst_recon_r2.png", ["worst_r2_T1w", "worst_r2_T2_FLAIR"], "Montage 1: Lowest Reconstruction R² (T1w & T2w/FLAIR)"),
        ("montage_2_high_S_resid_ctrl.png", ["high_S_resid_ctrl_T1w"], "Montage 2: Highest Pose-Residualized Anomaly S_resid (Control/Unknown T1w, <=2mm)"),
        ("montage_3_focal_and_easy.png", ["focal_spike", "easiest_T1w"], "Montage 3: Sharp Focal Patch Spikes vs. Easiest T1w Scans"),
        ("montage_4_p8_vs_p4_disagree.png", ["bad_p8_good_p4", "good_p8_bad_p4"], "Montage 4: Largest p8-s0 vs. p4-nv512-s0 Disagreements"),
    ]
    for fname, cats, title in groups:
        sub = cands[cands["category"].isin(cats)]
        render_montage(sub, vols, title, plot_dir / fname)


if __name__ == "__main__":
    main()
