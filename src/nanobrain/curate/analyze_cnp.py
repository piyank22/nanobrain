"""Analyze per-sample MAE reconstruction losses and embeddings on local CNP dev scans.

Checks:
  1. Do recon_mse / recon_r2 / patch_mse_p95 / patch_mse_max flag ghost_artifact == True scans?
  2. Do worst-reconstructed scans correspond to artifacts, diagnosis, age, or scanner?
  3. How strongly do raw vs. mean-centered embeddings separate scanner_serial vs. diagnosis?
  4. Leave-one-scanner-out vs. pooled probe AUC for diagnosis and ghost_artifact.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict


def cosine_stats(emb: np.ndarray, center: bool = False) -> tuple[np.ndarray, dict]:
    x = emb.astype(np.float32)
    if center:
        x = x - x.mean(axis=0, keepdims=True)
    x = x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)
    sim = x @ x.T
    off = sim[~np.eye(len(sim), dtype=bool)]
    return sim, {
        "min": float(off.min()),
        "p10": float(np.quantile(off, 0.10)),
        "median": float(np.median(off)),
        "p90": float(np.quantile(off, 0.90)),
        "max": float(off.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", type=Path, default=Path("nanobrain/data/curation_cache/cnp_dev_all_p8s0_metrics.parquet"))
    parser.add_argument("--embeddings", type=Path, default=Path("nanobrain/data/curation_cache/cnp_dev_all_p8s0_embeddings.npy"))
    args = parser.parse_args()

    df = pd.read_parquet(args.metrics)
    emb = np.load(args.embeddings).astype(np.float32)
    print(f"Loaded {len(df)} CNP dev scans, embeddings {emb.shape}")

    # 1. Ghost artifact vs reconstruction metrics
    print("\n=== 1. Ghost artifact vs. reconstruction metrics ===")
    ga = df["meta_ghost_artifact"].astype(bool)
    for col in ["recon_mse", "recon_mae", "recon_r2", "patch_mse_p95", "patch_mse_max", "target_var", "emb_norm"]:
        m_true = df.loc[ga, col].mean()
        m_false = df.loc[~ga, col].mean()
        auc = roc_auc_score(ga, df[col])
        auc_dir = max(auc, 1 - auc)
        sign = "+" if auc >= 0.5 else "-"
        print(f"  {col:15s}: ghost=True {m_true:.4f} vs False {m_false:.4f} | AUROC={auc_dir:.3f} ({sign})")

    # 2. Scanner vs reconstruction metrics
    print("\n=== 2. Scanner serial vs. reconstruction metrics ===")
    print(df.groupby("meta_scanner_serial")[["recon_mse", "recon_r2", "patch_mse_p95", "patch_mse_max", "meta_ghost_artifact"]].agg(["count", "mean"]).round(4).to_string())

    # 3. Diagnosis vs reconstruction metrics
    print("\n=== 3. Diagnosis vs. reconstruction metrics ===")
    print(df.groupby("meta_diagnosis")[["recon_mse", "recon_r2", "patch_mse_p95", "patch_mse_max", "meta_age"]].agg(["count", "mean"]).round(4).to_string())

    # 4. Top-10 worst and top-5 best reconstructed scans (by recon_r2)
    cols = ["meta_participant_id", "meta_diagnosis", "meta_scanner_serial", "meta_ghost_artifact", "meta_age", "recon_mse", "recon_r2", "patch_mse_p95", "patch_mse_max"]
    print("\n=== 4a. 10 WORST reconstructed CNP scans (lowest recon_r2) ===")
    print(df.sort_values("recon_r2").head(10)[cols].to_string(index=False))
    print("\n=== 4b. 5 BEST reconstructed CNP scans (highest recon_r2) ===")
    print(df.sort_values("recon_r2", ascending=False).head(5)[cols].to_string(index=False))

    # 5. Embedding geometry: raw vs mean-centered cosine similarity
    print("\n=== 5. Embedding cosine similarity (raw vs. mean-centered) ===")
    sim_raw, st_raw = cosine_stats(emb, center=False)
    sim_ctr, st_ctr = cosine_stats(emb, center=True)
    print("  raw:          ", {k: round(v, 4) for k, v in st_raw.items()})
    print("  mean-centered:", {k: round(v, 4) for k, v in st_ctr.items()})

    # Within-scanner vs cross-scanner cosine similarity (centered)
    sc = df["meta_scanner_serial"].to_numpy()
    same_sc = (sc[:, None] == sc[None, :]) & ~np.eye(len(sc), dtype=bool)
    diff_sc = sc[:, None] != sc[None, :]
    print(f"  centered cos sim: same-scanner={sim_ctr[same_sc].mean():.4f} vs diff-scanner={sim_ctr[diff_sc].mean():.4f}")

    # 6. Linear probes on frozen p8-s0 embeddings (5-fold CV)
    print("\n=== 6. Linear probes on frozen p8-s0 embeddings (5-fold CV) ===")
    x_std = (emb - emb.mean(0)) / np.clip(emb.std(0), 1e-6, None)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)

    for label_name, y_bin in [
        ("scanner_serial (35343)", (df["meta_scanner_serial"] == 35343).astype(int).to_numpy()),
        ("ghost_artifact", ga.astype(int).to_numpy()),
        ("patient vs CONTROL", (df["meta_diagnosis"] != "CONTROL").astype(int).to_numpy()),
        ("SCHZ+BIPOLAR vs rest", df["meta_diagnosis"].isin(["SCHZ", "BIPOLAR"]).astype(int).to_numpy()),
        ("sex (M)", (df["meta_sex"] == "M").astype(int).to_numpy()),
    ]:
        clf = LogisticRegression(C=0.1, max_iter=1000)
        probs = cross_val_predict(clf, x_std, y_bin, cv=cv, method="predict_proba")[:, 1]
        print(f"  {label_name:25s}: 5-fold AUROC = {roc_auc_score(y_bin, probs):.3f}")

    # Age R^2 via Ridge
    age = df["meta_age"].to_numpy(dtype=np.float64)
    preds = np.zeros_like(age)
    for tr, te in cv.split(x_std, (df["meta_diagnosis"] != "CONTROL").astype(int)):
        reg = Ridge(alpha=100.0).fit(x_std[tr], age[tr])
        preds[te] = reg.predict(x_std[te])
    print(f"  {'age (Ridge)':25s}: 5-fold R^2   = {r2_score(age, preds):.3f}")

    # Check patient vs CONTROL within scanner 35343 only vs cross-scanner
    m35 = df["meta_scanner_serial"].to_numpy() == 35343
    y_pat = (df["meta_diagnosis"] != "CONTROL").astype(int).to_numpy()
    clf_cross = LogisticRegression(C=0.1, max_iter=1000).fit(x_std[m35], y_pat[m35])
    cross_auc = roc_auc_score(y_pat[~m35], clf_cross.predict_proba(x_std[~m35])[:, 1])
    clf_rev = LogisticRegression(C=0.1, max_iter=1000).fit(x_std[~m35], y_pat[~m35])
    rev_auc = roc_auc_score(y_pat[m35], clf_rev.predict_proba(x_std[m35])[:, 1])
    print(f"  patient vs CONTROL train-35343->test-other AUROC = {cross_auc:.3f} | reverse = {rev_auc:.3f}")


if __name__ == "__main__":
    main()
