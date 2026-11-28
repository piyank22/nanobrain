"""Zero-compute metadata audit of FOMO300K tables (images.parquet).

Compares the full 266K table, the 253K QC-only list (fomo300k_images_qc.txt), and the 87K
baseline list (fomo300k_images.txt) across collection concentration, modality mix, voxel spacing,
QC warnings, subject repeat tails, and partial supervision label coverage (age, sex, group).

Usage:
  PYTHONPATH=nanobrain/src BRAINMARKS_SMRI_DATA=$PWD/nanobrain/data .venv/bin/python \\
      -m nanobrain.curate.audit_metadata
"""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd


def load_fomo_table(data_root: Path) -> pd.DataFrame:
    df = pd.read_parquet(data_root / "fomo300k" / "tables" / "images.parquet")
    df["npz_path"] = (
        "derivatives/"
        + df["path"].str.removeprefix("source/").str.removesuffix(".nii.gz")
        + ".npz"
    )
    df["max_spacing"] = df["spacing"].apply(lambda s: float(np.max(s)))
    df["min_spacing"] = df["spacing"].apply(lambda s: float(np.min(s)))
    df["min_extent"] = df["mask_extent"].apply(lambda s: float(np.min(s)))
    df["iqr"] = df["q0.995"] - df["q0.005"]
    return df


def summarize_subset(name: str, sub: pd.DataFrame) -> dict:
    subj_cnt = sub.groupby(["collection", "subject"]).size()
    coll_cnt = sub["collection"].value_counts()
    n = len(sub)
    p_coll = coll_cnt.to_numpy(dtype=np.float64) / max(n, 1)
    p_subj = subj_cnt.to_numpy(dtype=np.float64) / max(n, 1)
    return {
        "subset": name,
        "scans": n,
        "subjects": int(len(subj_cnt)),
        "eff_subjects": round(float(1.0 / np.sum(p_subj**2)), 1),
        "collections": int(len(coll_cnt)),
        "eff_collections": round(float(1.0 / np.sum(p_coll**2)), 1),
        "top5_coll_pct": round(float(coll_cnt.head(5).sum() / max(n, 1) * 100), 1),
        "spacing_gt3mm_pct": round(float((sub["max_spacing"] > 3.0).mean() * 100), 1),
        "spacing_gt5mm_pct": round(float((sub["max_spacing"] > 5.0).mean() * 100), 1),
        "scans_per_subj_p99": int(subj_cnt.quantile(0.99)),
        "scans_per_subj_max": int(subj_cnt.max()),
        "age_present_pct": round(float(sub["age"].notna().mean() * 100), 1),
        "group_present_pct": round(float(sub["group"].notna().mean() * 100), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit FOMO300K metadata distributions.")
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument(
        "--base-list",
        type=Path,
        default=Path("nanobrain/src/nanobrain/config/fomo300k_images.txt"),
    )
    parser.add_argument(
        "--qc-list",
        type=Path,
        default=Path("nanobrain-t5/src/nanobrain/config/fomo300k_images_qc.txt"),
    )
    parser.add_argument("--out-csv", type=Path, default=None, help="Optional path to save summary CSV")
    args = parser.parse_args()

    data_root = args.data_root or Path(os.environ["BRAINMARKS_SMRI_DATA"])
    df = load_fomo_table(data_root)

    rows = [summarize_subset("ALL (266K)", df)]
    if args.qc_list.exists():
        qc_set = set(args.qc_list.read_text().split())
        rows.append(summarize_subset("QC-only (253K)", df[df["npz_path"].isin(qc_set)]))
    if args.base_list.exists():
        base_set = set(args.base_list.read_text().split())
        rows.append(summarize_subset("Baseline (87K)", df[df["npz_path"].isin(base_set)]))

    summary = pd.DataFrame(rows)
    print(summary.to_string(index=False))

    warn_counts = Counter(w for ws in df["warnings"] for w in ws)
    print("\nQC warning flags across ALL:", dict(warn_counts))

    if args.out_csv is not None:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        summary.to_csv(args.out_csv, index=False)
        print(f"Saved summary to {args.out_csv}")


if __name__ == "__main__":
    main()
