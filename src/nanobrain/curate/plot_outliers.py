"""Render mid-slice (axial, coronal, sagittal) MRI montages for top vs. bottom anomaly scores.

Shows the RAW (unmasked) T1w image in RAS orientation so motion ringing / ghosting outside and
inside the brain is immediately visible, alongside a subtle red brain-mask contour.

Usage:
  BRAINMARKS_SMRI_DATA=$PWD/nanobrain/data .venv/bin/python \\
      nanobrain/src/nanobrain/curate/plot_outliers.py \\
      --out nanobrain/data/curation_cache/cnp_outliers_montage.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from brainmarks_smri.tasks import create_task


def render_subject_slices(img_nii: nib.Nifti1Image, mask_nii: nib.Nifti1Image) -> tuple[list[np.ndarray], list[np.ndarray]]:
    img_ras = nib.as_closest_canonical(img_nii)
    mask_ras = nib.as_closest_canonical(mask_nii)
    vol = img_ras.get_fdata(dtype=np.float32)
    msk = np.asarray(mask_ras.dataobj) > 0

    # Robust contrast window using foreground (brain) intensities, keeping background visible for ghosting
    fg = vol[msk]
    lo, hi = np.quantile(fg, [0.005, 0.995]) if fg.size else (vol.min(), vol.max())
    vol_clip = np.clip((vol - lo) / max(hi - lo, 1e-6), 0.0, 1.0)

    # Center slices on brain mask centroid
    coords = np.argwhere(msk)
    cx, cy, cz = coords.mean(axis=0).astype(int) if len(coords) else [s // 2 for s in vol.shape]

    # Axial (XY at cz), Coronal (XZ at cy), Sagittal (YZ at cx), transposed for standard upright display
    slices = [
        np.rot90(vol_clip[:, :, cz]),
        np.rot90(vol_clip[:, cy, :]),
        np.rot90(vol_clip[cx, :, :]),
    ]
    masks = [
        np.rot90(msk[:, :, cz]),
        np.rot90(msk[:, cy, :]),
        np.rot90(msk[cx, :, :]),
    ]
    return slices, masks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("nanobrain/data/curation_cache/cnp_dev_all_p8s0_metrics.parquet"))
    parser.add_argument("--out", type=Path, default=Path("nanobrain/data/curation_cache/cnp_outliers_montage.png"))
    parser.add_argument("--top-k", type=int, default=5, help="Number of highest-score (most suspicious) scans")
    parser.add_argument("--bot-k", type=int, default=2, help="Number of lowest-score (cleanest) reference scans")
    args = parser.parse_args()

    df = pd.read_parquet(args.metrics)
    df["z_mae"] = (df["recon_mae"] - df["recon_mae"].mean()) / df["recon_mae"].std()
    df["z_norm"] = (df["emb_norm"] - df["emb_norm"].mean()) / df["emb_norm"].std()
    df["score"] = df["z_mae"] - df["z_norm"]
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    chosen = pd.concat([df.head(args.top_k), df.tail(args.bot_k)], ignore_index=True)

    task = create_task("cnp_diagnosis")
    nrows = len(chosen)
    fig, axes = plt.subplots(nrows, 3, figsize=(11.5, 3.1 * nrows), facecolor="#111111")
    if nrows == 1:
        axes = axes[None, :]

    view_names = ["Axial (unmasked)", "Coronal (unmasked)", "Sagittal (unmasked)"]
    for r, row in chosen.iterrows():
        raw_idx = int(row["sample_id"])
        img_input, _ = task.dataset[raw_idx]
        slices, masks = render_subject_slices(img_input["image"], img_input["brain_mask"])
        is_top = r < args.top_k
        tag = "SUSPICIOUS" if is_top else "CLEANEST REF"
        color = "#ff6b6b" if is_top else "#69db7c"
        ghost_str = "ghost=TRUE" if bool(row["meta_ghost_artifact"]) else "ghost=False"
        title = (
            f"#{int(row['rank'])} [{tag}] {row['meta_participant_id']} ({row['meta_diagnosis']}, "
            f"age {row['meta_age']:.0f}, {ghost_str}) | S={row['score']:+.2f} "
            f"(z_mae={row['z_mae']:+.2f}, z_norm={row['z_norm']:+.2f}, R2={row['recon_r2']:.3f})"
        )
        for c in range(3):
            ax = axes[r, c]
            ax.imshow(slices[c], cmap="gray", vmin=0.0, vmax=1.0, aspect="equal")
            ax.contour(masks[c].astype(float), levels=[0.5], colors=["#ff4d4d" if is_top else "#4dabf7"], linewidths=0.7, alpha=0.7)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(view_names[c], color="white", fontsize=11, pad=6)
            if c == 1:
                ax.set_xlabel(title, color=color, fontsize=9.5, labelpad=4)

    plt.tight_layout(h_pad=1.6, w_pad=0.3)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved montage to {args.out}")


if __name__ == "__main__":
    main()
