"""Phase 2A: Reconstruction Quality Lens across all 253,418 FOMO300K QC scans + 4,083 Open Eval scans.

Analyzes both `p8-s0` (8 mm patches, full-brain unmasked embeddings) and `p4-nv512-s0`
(4 mm patches, 512 visible-token embeddings) to answer:
  1. What reconstructs well vs. poorly across sequences, collections, spacing, age, and pathology?
  2. How much of `recon_mae` and `emb_norm` variance is explained by head/grid pose across 253K scans?
  3. Can we separate true artifacts (e.g., CNP ghosting, ringing, bad crops) from valuable clinical
     pathology (Brain Tumor / Stroke / Open Eval BraTS, UCSF-IDH, UPENN, SOOP)?
  4. Where do `p8-s0` and `p4-nv512-s0` agree vs. disagree?
  5. Selects a curated set of extreme/disagreement scans for visual MRI slice inspection.

Usage:
  MPLCONFIGDIR=$PWD/nanobrain/data/curation_cache/.mpl \\
  PYTHONPATH=nanobrain/src BRAINMARKS_SMRI_DATA=$PWD/nanobrain/data .venv/bin/python \\
      -m nanobrain.curate.analyze_phase2a_recon
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

from nanobrain.curate.audit_metadata import load_fomo_table


def make_seq_type(df: pd.DataFrame) -> pd.Series:
    suf = df["suffix"].fillna("unknown").astype(str)
    dwi = df["dwi_type"].fillna("").astype(str)
    out = suf.copy()
    is_dwi = suf.str.lower() == "dwi"

    def bucket_dwi(v: str) -> str:
        if not v:
            return "dwi_other"
        if v == "sbref":
            return "dwi_sbref"
        m = re.match(r"bval(\d+)", v)
        if m:
            bv = int(m.group(1))
            if bv < 100:
                return "dwi_b0"
            if bv < 1500:
                return "dwi_b1000"
            if bv < 2500:
                return "dwi_b2000"
            return "dwi_b3000+"
        return f"dwi_{v}"

    out.loc[is_dwi] = dwi.loc[is_dwi].map(bucket_dwi)
    counts = out.value_counts()
    rare = counts[counts < 500].index
    return out.where(~out.isin(rare), "other")


def harmonize_group(g: object) -> str:
    if g is None or (isinstance(g, float) and np.isnan(g)):
        return "Unknown"
    s = str(g).strip().lower()
    if not s or s in {"nan", "none", "unknown", "n/a", "na", "missing"}:
        return "Unknown"
    if any(k in s for k in ["tumor", "glioma", "metasta", "meningioma", "gbm", "cancer", "neoplasm", "lesion", "ependymoma", "astrocytoma", "oligodendroglioma", "schwannoma", "pituitary"]):
        return "Tumor/Lesion"
    if any(k in s for k in ["stroke", "ischemi", "infarct", "hemorrhag", "cerebrovascular", "aneurysm", "avm", "vascular"]):
        return "Stroke/Vascular"
    if any(k in s for k in ["alzheimer", "dementia", "mci", "ftd", "frontotemporal", "parkinson", "huntington", "ms", "multiple sclerosis", "epilep", "seizure", "tbi", "trauma"]) or s in {"ad", "cn/mci", "pd", "hd", "bvftd"}:
        return "Neuro/Degenerative"
    if any(k in s for k in ["control", "healthy", "normal", "typical", "hc", "hv", "tdc", "non-patient"]) or s in {"cn", "td", "con", "ctrl", "ctl"}:
        return "Control"
    if any(k in s for k in ["adhd", "autism", "asd", "schiz", "bipolar", "depress", "mdd", "ocd", "anxiety", "psych", "ptsd", "substance", "alcohol", "cannabis", "cocaine", "patient", "clinical", "case"]):
        return "Psych/Neurodev"
    return "Other_Labeled"


def fit_pose_residuals(df: pd.DataFrame, col: str, group_col: str = "seq_type") -> tuple[np.ndarray, dict[str, float]]:
    """Compute within-sequence z-score and pose+spacing+volume residualized z-score."""
    y = df[col].to_numpy(dtype=np.float64)
    z_raw = np.full(len(df), np.nan, dtype=np.float64)
    z_resid = np.full(len(df), np.nan, dtype=np.float64)

    feat_cols = [
        "head_pitch_deg", "head_roll_deg", "head_yaw_deg",
        "head_total_deg", "grid_total_deg", "max_spacing", "brain_volume",
    ]
    X_base = df[feat_cols].to_numpy(dtype=np.float64)
    # Add absolute angles and quadratic terms for pitch/roll/yaw/total/grid
    X = np.column_stack([
        X_base,
        np.abs(X_base[:, :3]),
        X_base[:, 3:5] ** 2,
        np.log1p(np.clip(X_base[:, 5], 0, None)),
    ])
    finite_x = np.isfinite(X).all(axis=1)

    r2_stats: dict[str, float] = {}
    # Global R2 of pose alone (without spacing/volume)
    pose_only = np.column_stack([X_base[:, :5], np.abs(X_base[:, :3]), X_base[:, 3:5] ** 2])
    valid_pose = np.isfinite(pose_only).all(axis=1) & np.isfinite(y)
    if valid_pose.sum() > 100:
        reg_p = Ridge(alpha=1.0).fit(pose_only[valid_pose], y[valid_pose])
        r2_stats["global_pose_only_r2"] = float(reg_p.score(pose_only[valid_pose], y[valid_pose]))

    valid_all = finite_x & np.isfinite(y)
    if valid_all.sum() > 100:
        reg_a = Ridge(alpha=1.0).fit(X[valid_all], y[valid_all])
        r2_stats["global_pose_spacing_vol_r2"] = float(reg_a.score(X[valid_all], y[valid_all]))

    for grp, idx in df.groupby(group_col).groups.items():
        idx = np.asarray(idx)
        yg = y[idx]
        ok_y = np.isfinite(yg)
        if ok_y.sum() < 10:
            continue
        med = np.median(yg[ok_y])
        mad = np.median(np.abs(yg[ok_y] - med)) * 1.4826
        scale = mad if mad > 1e-8 else (np.std(yg[ok_y]) + 1e-8)
        z_raw[idx[ok_y]] = (yg[ok_y] - med) / scale

        ok = ok_y & finite_x[idx]
        if ok.sum() >= 50:
            Xg = X[idx[ok]]
            mu_x = Xg.mean(axis=0)
            sd_x = Xg.std(axis=0) + 1e-8
            Xgs = (Xg - mu_x) / sd_x
            reg = Ridge(alpha=10.0).fit(Xgs, yg[ok])
            pred = reg.predict(Xgs)
            resid = yg[ok] - pred
            r_med = np.median(resid)
            r_mad = np.median(np.abs(resid - r_med)) * 1.4826
            r_scale = r_mad if r_mad > 1e-8 else (np.std(resid) + 1e-8)
            z_resid[idx[ok]] = (resid - r_med) / r_scale
            if grp in {"T1w", "T2w", "FLAIR", "dwi_b0", "dwi_b1000"}:
                r2_stats[f"{grp}_pose_spacing_vol_r2"] = float(reg.score(Xgs, yg[ok]))
                # Pose-only within sequence
                Xp = pose_only[idx[ok]]
                Xps = (Xp - Xp.mean(axis=0)) / (Xp.std(axis=0) + 1e-8)
                reg_p2 = Ridge(alpha=10.0).fit(Xps, yg[ok])
                r2_stats[f"{grp}_pose_only_r2"] = float(reg_p2.score(Xps, yg[ok]))
        else:
            z_resid[idx[ok_y]] = z_raw[idx[ok_y]]

    return z_raw, z_resid, r2_stats


def eval_cnp_ghost_auroc(ev: pd.DataFrame, label: str) -> dict[str, float]:
    cnp = ev[ev["task"] == "cnp_diagnosis"].copy()
    if "meta_ghost_artifact" not in cnp.columns:
        return {}
    cnp = cnp[cnp["meta_ghost_artifact"].notna()].copy()
    y = cnp["meta_ghost_artifact"].astype(bool).astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        return {}
    out = {"n": int(len(cnp)), "n_ghost": int(y.sum())}
    for col, sign in [
        ("recon_mae", 1.0),
        ("recon_mse", 1.0),
        ("recon_r2", -1.0),
        ("emb_norm", -1.0),
        ("token_std", 1.0),
        ("patch_mse_p95", 1.0),
        ("patch_mse_max", 1.0),
    ]:
        v = cnp[col].to_numpy(dtype=np.float64)
        ok = np.isfinite(v)
        out[f"auroc_{col}"] = round(float(roc_auc_score(y[ok], sign * v[ok])), 4)
    # Combined S = z(recon_mae) - z(emb_norm)
    z_mae = (cnp["recon_mae"] - cnp["recon_mae"].mean()) / cnp["recon_mae"].std()
    z_norm = (cnp["emb_norm"] - cnp["emb_norm"].mean()) / cnp["emb_norm"].std()
    out["auroc_S_raw"] = round(float(roc_auc_score(y, (z_mae - z_norm).to_numpy())), 4)

    # Pose-residualized S on CNP
    pose_cols = ["head_pitch_deg", "head_roll_deg", "head_yaw_deg", "head_total_deg"]
    okp = cnp[pose_cols].notna().all(axis=1).to_numpy()
    if okp.sum() > 20:
        Xp = cnp.loc[okp, pose_cols].to_numpy(dtype=np.float64)
        Xp = np.column_stack([Xp, np.abs(Xp[:, :3])])
        Xp = (Xp - Xp.mean(0)) / (Xp.std(0) + 1e-8)
        rmae = cnp.loc[okp, "recon_mae"].to_numpy() - Ridge(alpha=5.0).fit(Xp, cnp.loc[okp, "recon_mae"]).predict(Xp)
        rnorm = cnp.loc[okp, "emb_norm"].to_numpy() - Ridge(alpha=5.0).fit(Xp, cnp.loc[okp, "emb_norm"]).predict(Xp)
        sr = (rmae - rmae.mean()) / rmae.std() - (rnorm - rnorm.mean()) / rnorm.std()
        out["auroc_S_pose_resid"] = round(float(roc_auc_score(y[okp], sr)), 4)
        out["cnp_pose_r2_emb_norm"] = round(float(Ridge(alpha=5.0).fit(Xp, cnp.loc[okp, "emb_norm"]).score(Xp, cnp.loc[okp, "emb_norm"])), 4)
        out["cnp_pose_r2_recon_mae"] = round(float(Ridge(alpha=5.0).fit(Xp, cnp.loc[okp, "recon_mae"]).score(Xp, cnp.loc[okp, "recon_mae"])), 4)
    return out


def main() -> None:
    data_root = Path(os.environ.get("BRAINMARKS_SMRI_DATA", "nanobrain/data"))
    cache_dir = data_root / "curation_cache"
    plot_dir = cache_dir / "phase2_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("Loading metadata + Phase 1 parquets...", flush=True)
    meta = load_fomo_table(data_root)
    base_list = set(Path("nanobrain/src/nanobrain/config/fomo300k_images.txt").read_text().split())

    p8 = pd.read_parquet(cache_dir / "fomo300k_qc_p8-s0_metrics.parquet")
    p4 = pd.read_parquet(cache_dir / "fomo300k_qc_p4-nv512-s0_metrics.parquet")
    ev8 = pd.read_parquet(cache_dir / "eval_open_dev_p8-s0_metrics.parquet")
    ev4 = pd.read_parquet(cache_dir / "eval_open_dev_p4-nv512-s0_metrics.parquet")

    assert (p8["path"].values == p4["path"].values).all(), "p8 and p4 FOMO paths misaligned!"
    assert (ev8["sample_id"].values == ev4["sample_id"].values).all(), "p8 and p4 eval misaligned!"

    # Merge FOMO metadata
    keep_meta = [
        "npz_path", "collection", "subject", "session", "modality", "suffix", "dwi_type",
        "age", "sex", "group", "field_strength", "manufacturer", "acquisition_type",
        "slice_thickness", "brain_volume", "mni_scale", "template_dice",
        "max_spacing", "min_spacing", "min_extent", "mean", "std", "iqr",
    ]
    df = p8.merge(meta[keep_meta], left_on="path", right_on="npz_path", how="left")
    matched = df["collection"].notna().mean()
    print(f"FOMO300K rows: {len(df):,} | metadata match rate: {matched*100:.3f}%", flush=True)

    # Add p4 columns with _p4 suffix
    p4_cols = [
        "recon_mse", "recon_mae", "recon_r2", "target_var",
        "patch_mse_p50", "patch_mse_p90", "patch_mse_p95", "patch_mse_max",
        "emb_norm", "token_std",
    ]
    for c in p4_cols:
        df[f"{c}_p4"] = p4[c].to_numpy()

    df["in_base"] = df["path"].isin(base_list)
    df["seq_type"] = make_seq_type(df)
    df["group_clean"] = df["group"].map(harmonize_group)
    df["focal_ratio"] = df["patch_mse_max"] / np.clip(df["patch_mse_p50"], 1e-4, None)
    df["focal_ratio_p4"] = df["patch_mse_max_p4"] / np.clip(df["patch_mse_p50_p4"], 1e-4, None)

    # Fit within-sequence raw & pose-residualized z-scores for p8 and p4
    print("Computing pose-residualized anomaly scores (p8-s0 & p4-nv512-s0)...", flush=True)
    z_mae_raw, z_mae_res, r2_mae_p8 = fit_pose_residuals(df, "recon_mae")
    z_nrm_raw, z_nrm_res, r2_nrm_p8 = fit_pose_residuals(df, "emb_norm")
    _, _, r2_r2_p8 = fit_pose_residuals(df, "recon_r2")
    df["z_mae_raw"] = z_mae_raw
    df["z_mae_resid"] = z_mae_res
    df["z_norm_raw"] = z_nrm_raw
    df["z_norm_resid"] = z_nrm_res
    df["S_raw"] = z_mae_raw - z_nrm_raw
    df["S_resid"] = z_mae_res - z_nrm_res

    z_mae_raw4, z_mae_res4, r2_mae_p4 = fit_pose_residuals(df, "recon_mae_p4")
    z_nrm_raw4, z_nrm_res4, r2_nrm_p4 = fit_pose_residuals(df, "emb_norm_p4")
    df["S_raw_p4"] = z_mae_raw4 - z_nrm_raw4
    df["S_resid_p4"] = z_mae_res4 - z_nrm_res4

    # Rank agreement p8 vs p4
    df["rank_r2_p8"] = df["recon_r2"].rank(pct=True)
    df["rank_r2_p4"] = df["recon_r2_p4"].rank(pct=True)
    df["rank_diff_p8_minus_p4"] = df["rank_r2_p8"] - df["rank_r2_p4"]

    # Save enriched metrics parquet for Phase 2B & Phase 3!
    enriched_path = cache_dir / "fomo300k_qc_enriched_phase2.parquet"
    df.to_parquet(enriched_path, index=False)
    print(f"Saved enriched table to {enriched_path}", flush=True)

    # ----- Summary calculations -----
    summary: dict = {}

    # 1. Global stats & p8 vs p4 correlations
    corrs = {}
    for c in ["recon_r2", "recon_mae", "recon_mse", "patch_mse_p95", "patch_mse_max", "emb_norm", "token_std"]:
        a = df[c].to_numpy(dtype=np.float64)
        b = df[f"{c}_p4"].to_numpy(dtype=np.float64)
        ok = np.isfinite(a) & np.isfinite(b)
        corrs[c] = {
            "pearson": round(float(stats.pearsonr(a[ok], b[ok])[0]), 4),
            "spearman": round(float(stats.spearmanr(a[ok], b[ok])[0]), 4),
        }
    corrs["S_resid"] = {
        "pearson": round(float(stats.pearsonr(df["S_resid"].fillna(0), df["S_resid_p4"].fillna(0))[0]), 4),
        "spearman": round(float(stats.spearmanr(df["S_resid"].fillna(0), df["S_resid_p4"].fillna(0))[0]), 4),
    }
    summary["p8_vs_p4_correlations"] = corrs
    summary["pose_r2_p8_recon_mae"] = {k: round(v, 4) for k, v in r2_mae_p8.items()}
    summary["pose_r2_p8_emb_norm"] = {k: round(v, 4) for k, v in r2_nrm_p8.items()}
    summary["pose_r2_p8_recon_r2"] = {k: round(v, 4) for k, v in r2_r2_p8.items()}
    summary["pose_r2_p4_recon_mae"] = {k: round(v, 4) for k, v in r2_mae_p4.items()}
    summary["pose_r2_p4_emb_norm"] = {k: round(v, 4) for k, v in r2_nrm_p4.items()}

    # 2. QC vs Baseline comparison
    subset_rows = []
    for name, sub in [("QC-253K", df), ("Base-87K", df[df["in_base"]]), ("QC-only-extra-167K", df[~df["in_base"]])]:
        subset_rows.append({
            "subset": name,
            "n": int(len(sub)),
            "p8_r2_med": round(float(sub["recon_r2"].median()), 4),
            "p8_r2_p05": round(float(sub["recon_r2"].quantile(0.05)), 4),
            "p8_mae_med": round(float(sub["recon_mae"].median()), 4),
            "p4_r2_med": round(float(sub["recon_r2_p4"].median()), 4),
            "p4_r2_p05": round(float(sub["recon_r2_p4"].quantile(0.05)), 4),
            "p4_mae_med": round(float(sub["recon_mae_p4"].median()), 4),
            "S_resid_gt3_pct": round(float((sub["S_resid"] > 3.0).mean() * 100), 2),
            "r2_lt_0.4_pct": round(float((sub["recon_r2"] < 0.4).mean() * 100), 2),
            "head_deg_med": round(float(sub["head_total_deg"].median()), 2),
            "grid_deg_med": round(float(sub["grid_total_deg"].median()), 2),
        })
    subset_df = pd.DataFrame(subset_rows)
    print("\n=== SUBSET COMPARISON ===")
    print(subset_df.to_string(index=False))

    # 3. Sequence breakdown
    seq_rows = []
    for seq, g in df.groupby("seq_type"):
        seq_rows.append({
            "seq_type": seq,
            "n": int(len(g)),
            "pct": round(len(g) / len(df) * 100, 1),
            "p8_r2_med": round(float(g["recon_r2"].median()), 4),
            "p8_r2_p05": round(float(g["recon_r2"].quantile(0.05)), 4),
            "p8_mae_med": round(float(g["recon_mae"].median()), 4),
            "p8_norm_med": round(float(g["emb_norm"].median()), 2),
            "p4_r2_med": round(float(g["recon_r2_p4"].median()), 4),
            "p4_mae_med": round(float(g["recon_mae_p4"].median()), 4),
            "max_sp_med": round(float(g["max_spacing"].median()), 2),
            "grid_deg_med": round(float(g["grid_total_deg"].median()), 1),
            "S_gt3_pct": round(float((g["S_resid"] > 3.0).mean() * 100), 2),
        })
    seq_df = pd.DataFrame(seq_rows).sort_values("n", ascending=False)
    seq_df.to_csv(cache_dir / "phase2a_by_sequence.csv", index=False)
    print("\n=== BY SEQUENCE TYPE ===")
    print(seq_df.to_string(index=False))

    # 4. Harmonized group breakdown (Control vs Pathology!)
    grp_rows = []
    for grp, g in df.groupby("group_clean"):
        grp_rows.append({
            "group": grp,
            "n": int(len(g)),
            "pct": round(len(g) / len(df) * 100, 1),
            "p8_r2_med": round(float(g["recon_r2"].median()), 4),
            "p8_r2_p05": round(float(g["recon_r2"].quantile(0.05)), 4),
            "p8_mae_med": round(float(g["recon_mae"].median()), 4),
            "p8_norm_med": round(float(g["emb_norm"].median()), 2),
            "p4_r2_med": round(float(g["recon_r2_p4"].median()), 4),
            "S_resid_med": round(float(g["S_resid"].median()), 3),
            "S_resid_gt3_pct": round(float((g["S_resid"] > 3.0).mean() * 100), 2),
            "focal_p95": round(float(g["focal_ratio"].quantile(0.95)), 1),
            "max_sp_med": round(float(g["max_spacing"].median()), 2),
        })
    grp_df = pd.DataFrame(grp_rows).sort_values("n", ascending=False)
    grp_df.to_csv(cache_dir / "phase2a_by_group.csv", index=False)
    print("\n=== BY HARMONIZED CLINICAL GROUP ===")
    print(grp_df.to_string(index=False))

    # 5. Open Eval Tasks breakdown + CNP ghosting validation
    ev8_merged = ev8.copy()
    for c in ["recon_mse", "recon_mae", "recon_r2", "emb_norm", "patch_mse_p50", "patch_mse_max"]:
        ev8_merged[f"{c}_p4"] = ev4[c].to_numpy()
    ev8_merged["focal_ratio"] = ev8_merged["patch_mse_max"] / np.clip(ev8_merged["patch_mse_p50"], 1e-4, None)
    ev_rows = []
    for task, g in ev8_merged.groupby("task"):
        ev_rows.append({
            "task": task,
            "n": int(len(g)),
            "p8_r2_med": round(float(g["recon_r2"].median()), 4),
            "p8_r2_p05": round(float(g["recon_r2"].quantile(0.05)), 4),
            "p8_mae_med": round(float(g["recon_mae"].median()), 4),
            "p8_norm_med": round(float(g["emb_norm"].median()), 2),
            "p4_r2_med": round(float(g["recon_r2_p4"].median()), 4),
            "p4_mae_med": round(float(g["recon_mae_p4"].median()), 4),
            "focal_med": round(float(g["focal_ratio"].median()), 1),
            "head_deg_med": round(float(g["head_total_deg"].median()), 1),
        })
    ev_df = pd.DataFrame(ev_rows).sort_values("p8_r2_med")
    ev_df.to_csv(cache_dir / "phase2a_open_eval_tasks.csv", index=False)
    print("\n=== OPEN EVAL 11 TASKS (4,083 SCANS) ===")
    print(ev_df.to_string(index=False))

    summary["cnp_ghost_p8"] = eval_cnp_ghost_auroc(ev8, "p8-s0")
    summary["cnp_ghost_p4"] = eval_cnp_ghost_auroc(ev4, "p4-nv512-s0")
    print("\n=== CNP GHOST ARTIFACT AUROC (p8 vs p4) ===")
    print("p8-s0:", summary["cnp_ghost_p8"])
    print("p4-nv512-s0:", summary["cnp_ghost_p4"])

    # 6. Spacing, Age, Head-angle, Template-dice bins
    print("\n=== BY MAX_SPACING (mm) ===")
    sp_bins = pd.cut(df["max_spacing"], bins=[0, 1.1, 1.5, 2.5, 3.5, 5.0, 100.0])
    sp_df = df.groupby(sp_bins, observed=False).agg(
        n=("recon_r2", "size"),
        p8_r2_med=("recon_r2", "median"),
        p4_r2_med=("recon_r2_p4", "median"),
        p8_mae_med=("recon_mae", "median"),
        p8_norm_med=("emb_norm", "median"),
        S_gt3_pct=("S_resid", lambda s: (s > 3.0).mean() * 100),
    ).reset_index()
    print(sp_df.to_string(index=False))

    print("\n=== BY AGE BIN (years) ===")
    age_bins = pd.cut(df["age"], bins=[-1, 5, 12, 18, 35, 60, 80, 120])
    age_df = df.groupby(age_bins, observed=False).agg(
        n=("recon_r2", "size"),
        p8_r2_med=("recon_r2", "median"),
        p4_r2_med=("recon_r2_p4", "median"),
        p8_mae_med=("recon_mae", "median"),
        p8_norm_med=("emb_norm", "median"),
        S_gt3_pct=("S_resid", lambda s: (s > 3.0).mean() * 100),
    ).reset_index()
    print(age_df.to_string(index=False))

    print("\n=== BY HEAD_TOTAL_DEG BIN ===")
    ang_bins = pd.cut(df["head_total_deg"], bins=[-1, 5, 10, 15, 20, 30, 180])
    ang_df = df.groupby(ang_bins, observed=False).agg(
        n=("recon_r2", "size"),
        p8_r2_med=("recon_r2", "median"),
        p4_r2_med=("recon_r2_p4", "median"),
        p8_mae_med=("recon_mae", "median"),
        p8_norm_med=("emb_norm", "median"),
        S_raw_gt3_pct=("S_raw", lambda s: (s > 3.0).mean() * 100),
        S_resid_gt3_pct=("S_resid", lambda s: (s > 3.0).mean() * 100),
    ).reset_index()
    print(ang_df.to_string(index=False))

    # 7. Collections breakdown (n >= 100)
    coll_df = df.groupby("collection").agg(
        n=("recon_r2", "size"),
        top_seq=("seq_type", lambda s: s.value_counts().index[0]),
        top_group=("group_clean", lambda s: s.value_counts().index[0]),
        p8_r2_med=("recon_r2", "median"),
        p4_r2_med=("recon_r2_p4", "median"),
        p8_mae_med=("recon_mae", "median"),
        p8_norm_med=("emb_norm", "median"),
        max_sp_med=("max_spacing", "median"),
        grid_deg_med=("grid_total_deg", "median"),
        S_resid_med=("S_resid", "median"),
        S_gt3_pct=("S_resid", lambda s: (s > 3.0).mean() * 100),
    ).reset_index()
    coll_df.to_csv(cache_dir / "phase2a_by_collection.csv", index=False)

    coll100 = coll_df[coll_df["n"] >= 100]
    print("\n=== 15 WORST COLLECTIONS (n >= 100, by p8 median recon_r2) ===")
    print(coll100.sort_values("p8_r2_med").head(15).to_string(index=False))
    print("\n=== 15 HIGHEST S_resid TAIL RATE COLLECTIONS (n >= 100) ===")
    print(coll100.sort_values("S_gt3_pct", ascending=False).head(15).to_string(index=False))
    print("\n=== TOP 15 LARGEST COLLECTIONS ===")
    print(coll_df.sort_values("n", ascending=False).head(15).to_string(index=False))

    # 8. Select diverse visual inspection candidates (~32 scans)
    candidates = []
    seen_paths: set[str] = set()

    def add_cands(sub: pd.DataFrame, category: str, k: int, diversify_coll: bool = True) -> None:
        used_coll: set[str] = set()
        added = 0
        for _, row in sub.iterrows():
            p = row["path"]
            c = row["collection"]
            if p in seen_paths:
                continue
            if diversify_coll and c in used_coll:
                continue
            seen_paths.add(p)
            used_coll.add(c)
            candidates.append({
                "category": category,
                "path": p,
                "collection": c,
                "seq_type": row["seq_type"],
                "group": row["group"],
                "group_clean": row["group_clean"],
                "age": row["age"],
                "max_spacing": round(float(row["max_spacing"]), 2),
                "template_dice": round(float(row["template_dice"]), 3),
                "head_total_deg": round(float(row["head_total_deg"]), 1),
                "grid_total_deg": round(float(row["grid_total_deg"]), 1),
                "p8_r2": round(float(row["recon_r2"]), 3),
                "p4_r2": round(float(row["recon_r2_p4"]), 3),
                "p8_mae": round(float(row["recon_mae"]), 3),
                "p8_norm": round(float(row["emb_norm"]), 2),
                "S_resid": round(float(row["S_resid"]), 2),
                "focal_ratio": round(float(row["focal_ratio"]), 1),
            })
            added += 1
            if added >= k:
                break

    # A. Worst absolute recon_r2 (T1w + FLAIR/T2w + DWI)
    add_cands(df[df["seq_type"] == "T1w"].sort_values("recon_r2"), "worst_r2_T1w", 4)
    add_cands(df[df["seq_type"].isin(["FLAIR", "T2w"])].sort_values("recon_r2"), "worst_r2_T2_FLAIR", 4)
    # B. Highest pose-adjusted anomaly S_resid on Control/Unknown T1w (suspected artifacts!)
    ctrl_t1 = df[(df["seq_type"] == "T1w") & (df["group_clean"].isin(["Control", "Unknown"])) & (df["max_spacing"] <= 2.0)]
    add_cands(ctrl_t1.sort_values("S_resid", ascending=False), "high_S_resid_ctrl_T1w", 6)
    # C. High focal spike (normal median patch MSE, huge max patch MSE) — lesions vs focal artifacts
    focal_sub = df[(df["patch_mse_p50"] < df["patch_mse_p50"].quantile(0.6)) & (df["seq_type"].isin(["T1w", "FLAIR", "T2w"]))]
    add_cands(focal_sub.sort_values("focal_ratio", ascending=False), "focal_spike", 6)
    # D. Easiest scans (highest recon_r2, lowest recon_mae)
    add_cands(df[df["seq_type"] == "T1w"].sort_values("recon_r2", ascending=False), "easiest_T1w", 4)
    # E. p8 vs p4 biggest disagreements
    add_cands(df.sort_values("rank_diff_p8_minus_p4"), "bad_p8_good_p4", 4)
    add_cands(df.sort_values("rank_diff_p8_minus_p4", ascending=False), "good_p8_bad_p4", 4)

    cand_df = pd.DataFrame(candidates)
    cand_path = cache_dir / "phase2a_visual_candidates.csv"
    cand_df.to_csv(cand_path, index=False)
    print(f"\nSaved {len(cand_df)} visual inspection candidates to {cand_path}")

    # Save JSON summary
    summary["subsets"] = subset_rows
    with open(cache_dir / "phase2a_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ===================== PLOTS =====================
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Plot 1: Recon R2 across FOMO300K sequences + Open Eval 11 tasks (p8 vs p4)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8))
    top_seqs = seq_df.head(9)["seq_type"].tolist()
    seq_r2_p8 = [df.loc[df["seq_type"] == s, "recon_r2"].dropna().to_numpy() for s in top_seqs]
    seq_r2_p4 = [df.loc[df["seq_type"] == s, "recon_r2_p4"].dropna().to_numpy() for s in top_seqs]
    pos = np.arange(len(top_seqs))
    bp1 = axes[0].boxplot(seq_r2_p8, positions=pos - 0.18, widths=0.32, showfliers=False, patch_artist=True,
                          boxprops=dict(facecolor="#3b82f6", alpha=0.75), medianprops=dict(color="black", lw=1.5))
    bp2 = axes[0].boxplot(seq_r2_p4, positions=pos + 0.18, widths=0.32, showfliers=False, patch_artist=True,
                          boxprops=dict(facecolor="#f97316", alpha=0.75), medianprops=dict(color="black", lw=1.5))
    axes[0].set_xticks(pos)
    axes[0].set_xticklabels([f"{s}\n({int(seq_df.loc[seq_df['seq_type']==s, 'n'].iloc[0]/1000):.1f}k)" for s in top_seqs], rotation=28, ha="right")
    axes[0].set_ylabel("Masked Reconstruction $R^2$ (higher = easier)")
    axes[0].set_title("FOMO300K (253K scans): Recon $R^2$ by Sequence")
    axes[0].set_ylim(-0.05, 1.02)
    axes[0].legend([bp1["boxes"][0], bp2["boxes"][0]], ["p8-s0 (8mm)", "p4-nv512-s0 (4mm)"], loc="lower left")

    ev_order = ev_df["task"].tolist()
    ev_r2_p8 = [ev8_merged.loc[ev8_merged["task"] == t, "recon_r2"].dropna().to_numpy() for t in ev_order]
    ev_r2_p4 = [ev8_merged.loc[ev8_merged["task"] == t, "recon_r2_p4"].dropna().to_numpy() for t in ev_order]
    pos2 = np.arange(len(ev_order))
    bp3 = axes[1].boxplot(ev_r2_p8, positions=pos2 - 0.18, widths=0.32, showfliers=False, patch_artist=True,
                          boxprops=dict(facecolor="#3b82f6", alpha=0.75), medianprops=dict(color="black", lw=1.5))
    bp4 = axes[1].boxplot(ev_r2_p4, positions=pos2 + 0.18, widths=0.32, showfliers=False, patch_artist=True,
                          boxprops=dict(facecolor="#f97316", alpha=0.75), medianprops=dict(color="black", lw=1.5))
    axes[1].set_xticks(pos2)
    axes[1].set_xticklabels([f"{t}\n(n={int(ev_df.loc[ev_df['task']==t, 'n'].iloc[0])})" for t in ev_order], rotation=35, ha="right", fontsize=8.5)
    axes[1].set_ylabel("Masked Reconstruction $R^2$")
    axes[1].set_title("Open Eval Dev (11 tasks, 4,083 scans): Recon $R^2$")
    axes[1].set_ylim(-0.05, 1.02)
    axes[1].legend([bp3["boxes"][0], bp4["boxes"][0]], ["p8-s0 (8mm)", "p4-nv512-s0 (4mm)"], loc="lower right")
    fig.tight_layout()
    fig.savefig(plot_dir / "phase2a_recon_by_seq_and_eval.png", dpi=160)
    plt.close(fig)

    # Plot 2: Head pose, grid angle, slice thickness, age effects across 253K
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))
    # 2a: Head angle vs emb_norm & recon_mae (T1w only)
    t1 = df[df["seq_type"] == "T1w"].dropna(subset=["head_total_deg", "emb_norm", "recon_r2"])
    ang_edges = np.linspace(0, 35, 18)
    ang_mid = 0.5 * (ang_edges[:-1] + ang_edges[1:])
    t1_b = pd.cut(t1["head_total_deg"], bins=ang_edges)
    g_ang = t1.groupby(t1_b, observed=False)
    ax = axes[0, 0]
    ax2 = ax.twinx()
    l1 = ax.plot(ang_mid, g_ang["emb_norm"].median().values, "o-", color="#2563eb", lw=2, label="emb_norm (p8, left)")
    l2 = ax2.plot(ang_mid, g_ang["recon_r2"].median().values, "s--", color="#dc2626", lw=2, label="recon_r2 (p8, right)")
    ax.set_xlabel("3D Head Rotation `head_total_deg` (deg)")
    ax.set_ylabel("Median `emb_norm`", color="#2563eb")
    ax2.set_ylabel("Median `recon_r2`", color="#dc2626")
    ax.set_title(f"T1w (n={len(t1):,}): Head Pose Confound\n(Pose $R^2$: norm={r2_nrm_p8.get('T1w_pose_only_r2', 0):.3f}, mae={r2_mae_p8.get('T1w_pose_only_r2', 0):.3f})")
    lns = l1 + l2
    ax.legend(lns, [l.get_label() for l in lns], loc="lower left", fontsize=8.5)

    # 2b: Max spacing vs recon_r2 (p8 vs p4)
    sp_edges = [0.5, 1.05, 1.3, 1.8, 2.5, 3.5, 5.0, 7.0, 12.0]
    sp_labels = ["<=1.0", "1.0-1.3", "1.3-1.8", "1.8-2.5", "2.5-3.5", "3.5-5.0", "5.0-7.0", ">7.0"]
    df_sp = pd.cut(df["max_spacing"], bins=sp_edges, labels=sp_labels)
    g_sp = df.groupby(df_sp, observed=False)
    xsp = np.arange(len(sp_labels))
    axes[0, 1].plot(xsp, g_sp["recon_r2"].median().values, "o-", color="#3b82f6", lw=2, label="p8-s0 (8mm)")
    axes[0, 1].plot(xsp, g_sp["recon_r2_p4"].median().values, "s-", color="#f97316", lw=2, label="p4-nv512-s0 (4mm)")
    axes[0, 1].set_xticks(xsp)
    axes[0, 1].set_xticklabels(sp_labels, rotation=25)
    axes[0, 1].set_xlabel("Max Voxel Spacing / Slice Thickness (mm)")
    axes[0, 1].set_ylabel("Median Recon $R^2$")
    axes[0, 1].set_title("Effect of Slice Thickness on Reconstruction $R^2$")
    axes[0, 1].legend()

    # 2c: Age vs recon_r2 & emb_norm (T1w)
    age_edges = [0, 2, 5, 10, 15, 20, 30, 45, 60, 75, 95]
    age_labels = ["0-2", "2-5", "5-10", "10-15", "15-20", "20-30", "30-45", "45-60", "60-75", "75+"]
    t1_age = t1.dropna(subset=["age"])
    g_age = t1_age.groupby(pd.cut(t1_age["age"], bins=age_edges, labels=age_labels), observed=False)
    xag = np.arange(len(age_labels))
    axes[1, 0].plot(xag, g_age["recon_r2"].median().values, "o-", color="#3b82f6", lw=2, label="p8-s0 R²")
    axes[1, 0].plot(xag, g_age["recon_r2_p4"].median().values, "s-", color="#f97316", lw=2, label="p4-nv512-s0 R²")
    axes[1, 0].set_xticks(xag)
    axes[1, 0].set_xticklabels(age_labels, rotation=25)
    axes[1, 0].set_xlabel("Age Bin (years, T1w)")
    axes[1, 0].set_ylabel("Median Recon $R^2$")
    axes[1, 0].set_title("Recon $R^2$ Across Lifespan (Pediatric -> Elderly)")
    axes[1, 0].legend()

    # 2d: Pose-raw vs Pose-residualized anomaly rate across head_total_deg bins
    ang_labels = ["0-5°", "5-10°", "10-15°", "15-20°", "20-30°", ">30°"]
    xab = np.arange(len(ang_labels))
    axes[1, 1].bar(xab - 0.18, ang_df["S_raw_gt3_pct"].values, width=0.35, color="#ef4444", alpha=0.8, label="Raw S > 3 (confounded!)")
    axes[1, 1].bar(xab + 0.18, ang_df["S_resid_gt3_pct"].values, width=0.35, color="#10b981", alpha=0.85, label="Pose-residualized S > 3")
    axes[1, 1].set_xticks(xab)
    axes[1, 1].set_xticklabels(ang_labels)
    axes[1, 1].set_xlabel("3D Head Rotation `head_total_deg`")
    axes[1, 1].set_ylabel("% of Scans Flagged as Outlier (S > 3)")
    axes[1, 1].set_title("Why Pose Residualization Matters: False Positive Rate vs Head Tilt")
    axes[1, 1].legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "phase2a_head_pose_and_spacing.png", dpi=160)
    plt.close(fig)

    # Plot 3: Pathology vs Artifact separation (FOMO groups + Open Eval BraTS/SOOP/CNP-ghost)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    rng = np.random.default_rng(42)
    # 3a: Scatter of recon_mae vs emb_norm (T1w Control vs Tumor vs Stroke + CNP ghost)
    t1_ctrl = df[(df["seq_type"] == "T1w") & (df["group_clean"] == "Control")]
    t1_tum = df[(df["seq_type"] == "T1w") & (df["group_clean"] == "Tumor/Lesion")]
    t1_str = df[(df["seq_type"] == "T1w") & (df["group_clean"] == "Stroke/Vascular")]
    s_ctrl = t1_ctrl.sample(min(4000, len(t1_ctrl)), random_state=42)
    s_tum = t1_tum.sample(min(2500, len(t1_tum)), random_state=42)
    axes[0].scatter(s_ctrl["emb_norm"], s_ctrl["recon_mae"], s=4, alpha=0.22, color="#64748b", label=f"FOMO T1w Control (n={len(t1_ctrl):,})")
    axes[0].scatter(s_tum["emb_norm"], s_tum["recon_mae"], s=6, alpha=0.35, color="#f59e0b", label=f"FOMO T1w Tumor (n={len(t1_tum):,})")
    if len(t1_str) > 0:
        s_str = t1_str.sample(min(1500, len(t1_str)), random_state=42)
        axes[0].scatter(s_str["emb_norm"], s_str["recon_mae"], s=8, alpha=0.45, color="#8b5cf6", label=f"FOMO T1w Stroke (n={len(t1_str):,})")
    cnp_g = ev8[(ev8["task"] == "cnp_diagnosis") & (ev8["meta_ghost_artifact"] == True)]
    axes[0].scatter(cnp_g["emb_norm"], cnp_g["recon_mae"], s=32, marker="X", color="#dc2626", edgecolor="black", lw=0.5, label=f"CNP verified ghost (n={len(cnp_g)})")
    axes[0].set_xlabel("p8-s0 Raw `emb_norm` (lower = off-manifold / artifact)")
    axes[0].set_ylabel("p8-s0 `recon_mae` (higher = harder to reconstruct)")
    axes[0].set_title("Pathology vs. Artifacts in (emb_norm, recon_mae) Space")
    axes[0].set_xlim(np.percentile(t1_ctrl["emb_norm"], 0.2), np.percentile(t1_ctrl["emb_norm"], 99.8))
    axes[0].set_ylim(np.percentile(t1_ctrl["recon_mae"], 0.2), np.percentile(t1_ctrl["recon_mae"], 99.7))
    axes[0].legend(fontsize=8.5, markerscale=1.4)

    # 3b: S_resid distribution by clinical group
    grp_order = ["Control", "Psych/Neurodev", "Neuro/Degenerative", "Tumor/Lesion", "Stroke/Vascular", "Unknown"]
    grp_order = [g for g in grp_order if (df["group_clean"] == g).sum() > 50]
    g_data = [df.loc[df["group_clean"] == g, "S_resid"].dropna().clip(-5, 8).to_numpy() for g in grp_order]
    bp = axes[1].boxplot(g_data, tick_labels=[f"{g}\n({(df['group_clean']==g).sum():,})" for g in grp_order],
                         showfliers=False, patch_artist=True,
                         boxprops=dict(facecolor="#6366f1", alpha=0.7), medianprops=dict(color="black", lw=1.5))
    axes[1].axhline(3.0, color="#dc2626", ls="--", lw=1.2, label="Anomaly threshold S_resid = 3.0")
    axes[1].set_ylabel("Pose+Seq Residualized Anomaly Score `S_resid`")
    axes[1].set_title("Does `S_resid` Penalize Clinical Pathology Groups?")
    axes[1].tick_params(axis="x", rotation=22)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plot_dir / "phase2a_pathology_vs_artifact.png", dpi=160)
    plt.close(fig)

    # Plot 4: p8 vs p4 agreement + worst/best collections
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8))
    samp = df.sample(12000, random_state=42)
    sc = axes[0].scatter(samp["recon_r2"], samp["recon_r2_p4"], c=np.clip(samp["max_spacing"], 0.5, 6.0),
                         s=4, alpha=0.35, cmap="viridis")
    axes[0].plot([0, 1], [0, 1], "r--", lw=1.2, alpha=0.7)
    axes[0].set_xlim(-0.1, 1.0)
    axes[0].set_ylim(-0.1, 1.0)
    axes[0].set_xlabel("p8-s0 Recon $R^2$ (8mm patches)")
    axes[0].set_ylabel("p4-nv512-s0 Recon $R^2$ (4mm patches)")
    axes[0].set_title(f"p8 vs p4 Agreement (n=253K; Spearman r={corrs['recon_r2']['spearman']:.3f})")
    cb = fig.colorbar(sc, ax=axes[0])
    cb.set_label("max_spacing (mm)")

    worst12 = coll100.sort_values("p8_r2_med").head(12)
    y_pos = np.arange(len(worst12))
    axes[1].barh(y_pos, worst12["p8_r2_med"].values, color="#ef4444", alpha=0.8, label="p8-s0 median R²")
    axes[1].barh(y_pos, worst12["p4_r2_med"].values, height=0.4, color="#f97316", alpha=0.9, label="p4-nv512-s0 median R²")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels([f"{r.collection[:28]} ({r.top_seq}, n={r.n})" for r in worst12.itertuples()], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Median Masked Reconstruction $R^2$")
    axes[1].set_title("12 Hardest Collections in FOMO300K QC (n >= 100)")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(plot_dir / "phase2a_collections_and_p8_vs_p4.png", dpi=160)
    plt.close(fig)

    print(f"\nPhase 2A complete! Saved 4 plots in {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
