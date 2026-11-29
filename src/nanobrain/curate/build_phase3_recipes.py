"""Phase 3: Generate deterministic FOMO300K curation recipes (filelists + sampling weights)
and run a zero-cost local audit against QC-253K, Base-87K, and t5 (soft subject_cap=4).

STRICT RULE COMPLIANCE:
  Every recipe is constructed EXCLUSIVELY from FOMO300K diagnostics & embeddings.
  Zero Open Eval data is used to filter, cluster, or weight any scan. Open Eval embeddings
  are used ONLY post-hoc to measure how much training mass each recipe places near each
  downstream evaluation domain.

Usage:
  MPLCONFIGDIR=$PWD/nanobrain/data/curation_cache/.mpl \\
  PYTHONPATH=nanobrain/src BRAINMARKS_SMRI_DATA=$PWD/nanobrain/data .venv/bin/python \\
      -m nanobrain.curate.build_phase3_recipes
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def gini_coeff(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def eff_count_weighted(groups: np.ndarray, weights: np.ndarray) -> float:
    s = pd.Series(weights).groupby(groups).sum().to_numpy(dtype=np.float64)
    p = s / s.sum()
    return float(1.0 / np.sum(p**2))


def subject_cap_weights_np(subjects_key: np.ndarray, cap: float = 4.0) -> np.ndarray:
    """Matches nanobrain-t5 data.subject_cap_weights(..., cap=4, soft=True)."""
    counts = pd.Series(subjects_key).value_counts()
    n = pd.Series(subjects_key).map(counts).to_numpy(dtype=np.float64)
    return cap * np.tanh(n / cap) / n


def center_and_normalize(emb: np.ndarray, mu: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    x = emb.astype(np.float32, copy=True)
    if mu is None:
        mu = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    x -= mu
    x /= np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)
    return x, mu


def cluster_balance_weights(cluster_ids: np.ndarray, mask: np.ndarray, alpha: float) -> np.ndarray:
    """Per-sample weight w_i = |C(i)|^(-alpha) computed strictly over kept samples."""
    w = np.zeros(len(cluster_ids), dtype=np.float64)
    kept_c = cluster_ids[mask]
    cnt = np.bincount(kept_c, minlength=int(cluster_ids.max()) + 1).astype(np.float64)
    w[mask] = np.power(np.clip(cnt[kept_c], 1.0, None), -alpha)
    return w


def main() -> None:
    t0 = time.time()
    data_root = Path(os.environ.get("BRAINMARKS_SMRI_DATA", "nanobrain/data"))
    cache_dir = data_root / "curation_cache"
    out_dir = cache_dir / "phase3_recipes"
    plot_dir = cache_dir / "phase2_plots"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("Loading Phase 2 enriched diagnostics + clusters + embeddings...", flush=True)
    df = pd.read_parquet(cache_dir / "fomo300k_qc_enriched_phase2.parquet")
    cl = pd.read_parquet(cache_dir / "fomo300k_qc_phase2b_clusters.parquet")
    assert (df["path"].values == cl["path"].values).all(), "Path mismatch between Phase 2A and 2B!"

    df["cluster_50"] = cl["cluster_50"].to_numpy()
    df["cluster_500"] = cl["cluster_500"].to_numpy()
    df["cluster_5000"] = cl["cluster_5000"].to_numpy()
    df["dist_to_centroid_500"] = cl["dist_to_centroid_500"].to_numpy()
    df["nn_cos_500"] = cl["nn_cos_500"].to_numpy()
    df["nn_type_500"] = cl["nn_type_500"].to_numpy()
    df["semdedup_keep_095"] = cl["semdedup_keep_095"].to_numpy()
    df["semdedup_keep_090"] = cl["semdedup_keep_090"].to_numpy()
    df["p8_minus_p4"] = df["recon_r2"] - df["recon_r2_p4"]
    df["subj_key"] = df["collection"].fillna("") + "/" + df["subject"].fillna("")

    # Coarse sequence group for readable reporting
    def coarse_seq(s: str) -> str:
        if s in {"T1w", "T2w", "FLAIR", "T1c"}:
            return s
        if str(s).startswith("dwi"):
            return "DWI"
        return "other"

    df["seq_coarse"] = df["seq_type"].map(coarse_seq)
    n_all = len(df)

    # ---- Step 1: Audit individual Recipe A surgical pruning rules ----
    r_blank = (df["target_var"] < 1e-4) | (df["recon_r2"] < 0.0)
    r_catastrophic = df["recon_r2"] < 0.35
    r_striping = df["p8_minus_p4"] > 0.12
    r_sresid = (df["S_resid"] > 4.0) & (~df["group_clean"].isin(["Tumor/Lesion", "Stroke/Vascular", "Neuro/Degenerative"]))
    r_easy_t1 = (df["seq_type"] == "T1w") & (df["recon_r2"] > 0.91)

    drop_A = (r_blank | r_catastrophic | r_striping | r_sresid | r_easy_t1).to_numpy()
    keep_A = ~drop_A

    print("\n=== RECIPE A SURGICAL PRUNING BREAKDOWN ===")
    for name, mask in [
        ("Blank / zero-var (target_var<1e-4 or R²<0)", r_blank),
        ("Catastrophic corruption (p8 R² < 0.35)", r_catastrophic),
        ("Multi-scale slice striping (p8 - p4 > 0.12)", r_striping),
        ("Severe pose-resid anomaly (S_resid>4, non-path)", r_sresid),
        ("Ultra-blurry/bias easy T1w (T1w R² > 0.91)", r_easy_t1),
        ("TOTAL UNION DROPPED (Recipe A)", pd.Series(drop_A)),
    ]:
        tum_hit = int((mask & (df["group_clean"] == "Tumor/Lesion")).sum())
        print(f"  {name:48s}: {int(mask.sum()):6,d} ({mask.mean()*100:5.2f}%) | Tumor scans dropped: {tum_hit:,d}")

    # ---- Step 2: Define all 10 recipes (weights over all 253,418 scans; 0 = excluded) ----
    in_base = df["in_base"].to_numpy()
    keep_sem95 = df["semdedup_keep_095"].to_numpy()
    keep_A_sem95 = keep_A & keep_sem95
    subj_key = df["subj_key"].to_numpy()
    c500 = df["cluster_500"].to_numpy()
    c5000 = df["cluster_5000"].to_numpy()

    w_subcap4_all = subject_cap_weights_np(subj_key, cap=4.0)

    def subcap_on_mask(mask: np.ndarray, cap: float = 4.0) -> np.ndarray:
        w = np.zeros(n_all, dtype=np.float64)
        w[mask] = subject_cap_weights_np(subj_key[mask], cap=cap)
        return w

    recipes: dict[str, np.ndarray] = {
        # Baselines / Controls
        "0_control_qc_uniform": np.ones(n_all, dtype=np.float64),
        "0_control_base_87k": in_base.astype(np.float64),
        "0_control_t5_subcap4": w_subcap4_all.copy(),
        # Recipe A: Surgical artifact pruning (uniform & with t5 subject_cap=4)
        "A1_prune_uniform": keep_A.astype(np.float64),
        "A2_prune_subcap4": subcap_on_mask(keep_A, cap=4.0),
        # Recipe B: SemDeDup (eps=0.95) + surgical prune (uniform & with subject_cap=4)
        "B1_semdedup95_uniform": keep_A_sem95.astype(np.float64),
        "B2_semdedup95_subcap4": subcap_on_mask(keep_A_sem95, cap=4.0),
        # Recipe C: Hierarchical / Cluster-Balanced Sampling (2405.15613v2) after Recipe A
        "C1_cluster500_sqrt": cluster_balance_weights(c500, keep_A, alpha=0.5),
        "C2_cluster500_unif": cluster_balance_weights(c500, keep_A, alpha=1.0),
        # Recipe D: D4 Combined (Prune + SemDeDup95 + Cluster Balance + Soft Subject Cap)
        "D1_d4_c500_comb": cluster_balance_weights(c500, keep_A_sem95, alpha=0.75) * subcap_on_mask(keep_A_sem95, cap=4.0),
        "D2_d4_c5000_comb": cluster_balance_weights(c5000, keep_A_sem95, alpha=0.75) * subcap_on_mask(keep_A_sem95, cap=4.0),
    }

    # Normalize each recipe to probability distribution p (sum=1) and export filelists + weight TSVs
    prob_map: dict[str, np.ndarray] = {}
    paths = df["path"].to_numpy()
    for name, w in recipes.items():
        p = w / w.sum()
        prob_map[name] = p
        if not name.startswith("0_"):
            kept = w > 0
            (out_dir / f"{name}_filelist.txt").write_text("\n".join(paths[kept]) + "\n")
            w_norm = w[kept] / w[kept].mean()
            pd.DataFrame({"path": paths[kept], "weight": np.round(w_norm, 6)}).to_csv(
                out_dir / f"{name}_weights.tsv", sep="\t", index=False
            )
    print(f"\nExported deterministic filelists & weight TSVs for {sum(not k.startswith('0_') for k in recipes)} recipes to {out_dir}")

    # ---- Step 3: Structural Diversity & Balance Audit ----
    colls = df["collection"].fillna("").to_numpy()
    seq_c = df["seq_coarse"].to_numpy()
    is_junk = (r_blank | r_catastrophic | r_striping).to_numpy()
    is_xdup = ((df["nn_type_500"] == "cross_collection") & (df["nn_cos_500"] >= 0.95)).to_numpy()

    audit_rows = []
    for name, p in prob_map.items():
        kept = p > 0
        # Weighted cluster counts for Gini & eff_k
        c500_mass = np.bincount(c500, weights=p, minlength=500)
        c5000_mass = np.bincount(c5000, weights=p, minlength=5000)
        coll_mass = pd.Series(p).groupby(colls).sum().sort_values(ascending=False)
        seq_mass = pd.Series(p).groupby(seq_c).sum()

        audit_rows.append({
            "recipe": name,
            "kept_scans": int(kept.sum()),
            "eff_subj": round(eff_count_weighted(subj_key, p), 0),
            "eff_coll": round(eff_count_weighted(colls, p), 1),
            "top5_coll_pct": round(float(coll_mass.head(5).sum() * 100), 1),
            "hcp_pct": round(float(coll_mass.get("PT020_HCP_Wu_Minn", 0.0) * 100), 1),
            "yale_pct": round(float(coll_mass.get("PT035_Yale_Brain_Mets_Longitudinal", 0.0) * 100), 1),
            "T1w_pct": round(float(seq_mass.get("T1w", 0.0) * 100), 1),
            "T2_FL_T1c_pct": round(float((seq_mass.get("T2w", 0.0) + seq_mass.get("FLAIR", 0.0) + seq_mass.get("T1c", 0.0)) * 100), 1),
            "DWI_pct": round(float(seq_mass.get("DWI", 0.0) * 100), 1),
            "eff_k500": round(float(1.0 / np.sum(c500_mass**2)), 1),
            "gini_k500": round(gini_coeff(c500_mass), 3),
            "eff_k5000": round(float(1.0 / np.sum(c5000_mass**2)), 0),
            "gini_k5000": round(gini_coeff(c5000_mass), 3),
            "junk_mass_pct": round(float(p[is_junk].sum() * 100), 2),
            "xdup_mass_pct": round(float(p[is_xdup].sum() * 100), 2),
        })
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(out_dir / "phase3_structural_audit.csv", index=False)
    print("\n=== PHASE 3 STRUCTURAL DIVERSITY & BALANCE AUDIT ===")
    print(audit_df.to_string(index=False))

    # ---- Step 4: Post-Hoc Open Eval Domain Coverage Mass Under Each Recipe ----
    print(f"\n[{time.time()-t0:.1f}s] Computing exact Open Eval neighborhood training mass across all {len(recipes)} recipes...", flush=True)
    E8_raw = np.load(cache_dir / "fomo300k_qc_p8-s0_embeddings.npy")
    E8_ev_raw = np.load(cache_dir / "eval_open_dev_p8-s0_embeddings.npy")
    ev8 = pd.read_parquet(cache_dir / "eval_open_dev_p8-s0_metrics.parquet")
    Z8, mu8 = center_and_normalize(E8_raw)
    Z8_ev, _ = center_and_normalize(E8_ev_raw, mu8)
    del E8_raw, E8_ev_raw

    # Stack recipe probability vectors: P has shape (253418, R)
    r_names = list(prob_map.keys())
    P = np.column_stack([prob_map[k] for k in r_names]).astype(np.float32)  # (N, R)

    # For every eval scan i, compute total training probability mass of FOMO300K scans with cos(i, j) >= 0.70
    # and also soft kernel mass exp((cos - 0.75)/0.05) -> clean smooth measure!
    n_eval = len(Z8_ev)
    mass_070 = np.zeros((n_eval, len(r_names)), dtype=np.float64)
    mass_075 = np.zeros((n_eval, len(r_names)), dtype=np.float64)

    chunk = 16384
    for s in range(0, n_all, chunk):
        e = min(n_all, s + chunk)
        sim = Z8_ev @ Z8[s:e].T  # (4083, chunk)
        P_c = P[s:e]  # (chunk, R)
        mass_070 += (sim >= 0.70).astype(np.float32) @ P_c
        mass_075 += (sim >= 0.75).astype(np.float32) @ P_c

    # Aggregate median training mass (%) per Open Eval task
    tasks = sorted(ev8["task"].unique())
    # Put clinical/starved tasks first
    task_order = [
        "upenn_survival_1y", "brats_whole_tumor", "soop_lesion", "ucsf_idh",
        "brats_enhancing_tumor", "soop_mrs_poor",
        "abide_diagnosis", "adhd_diagnosis", "openbhb_age", "ixi_age", "cnp_diagnosis",
    ]
    task_mass = {}
    for t in task_order:
        m = (ev8["task"] == t).to_numpy()
        task_mass[t] = np.median(mass_070[m], axis=0) * 100.0  # % of all training draws within cos >= 0.70

    cov_df = pd.DataFrame(task_mass, index=r_names)
    # Add summary columns: geometric mean of the 4 most starved tasks, and imbalance ratio (cnp / upenn)
    starved4 = ["upenn_survival_1y", "brats_whole_tumor", "soop_lesion", "ucsf_idh"]
    clinical6 = starved4 + ["brats_enhancing_tumor", "soop_mrs_poor"]
    healthy5 = ["abide_diagnosis", "adhd_diagnosis", "openbhb_age", "ixi_age", "cnp_diagnosis"]
    cov_df["starved4_geomean_pct"] = np.exp(np.mean(np.log(np.clip(cov_df[starved4], 1e-6, None)), axis=1))
    cov_df["clinical6_geomean_pct"] = np.exp(np.mean(np.log(np.clip(cov_df[clinical6], 1e-6, None)), axis=1))
    cov_df["healthy5_geomean_pct"] = np.exp(np.mean(np.log(np.clip(cov_df[healthy5], 1e-6, None)), axis=1))
    cov_df["cnp_to_upenn_ratio"] = cov_df["cnp_diagnosis"] / np.clip(cov_df["upenn_survival_1y"], 1e-6, None)
    # Relative lift on starved4 vs t5 baseline
    t5_s4 = cov_df.loc["0_control_t5_subcap4", "starved4_geomean_pct"]
    cov_df["starved4_lift_vs_t5"] = cov_df["starved4_geomean_pct"] / t5_s4

    cov_df.round(4).to_csv(out_dir / "phase3_eval_coverage_audit.csv")
    print("\n=== POST-HOC OPEN EVAL TRAINING MASS (% of draws within cos >= 0.70) ===")
    disp_cols = [
        "upenn_survival_1y", "brats_whole_tumor", "ucsf_idh", "brats_enhancing_tumor",
        "soop_mrs_poor", "cnp_diagnosis", "starved4_geomean_pct", "starved4_lift_vs_t5", "cnp_to_upenn_ratio",
    ]
    print(cov_df[disp_cols].round(3).to_string())

    # ---- Step 5: Comparison Plot ----
    plt.rcParams.update({"font.size": 9.5, "axes.grid": True, "grid.alpha": 0.25})
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2))

    # Left: Relative lift in training mass vs t5_subcap4 across Clinical (6) vs Healthy (5) tasks
    plot_recipes = [
        "0_control_qc_uniform",
        "0_control_base_87k",
        "0_control_t5_subcap4",
        "A2_prune_subcap4",
        "B2_semdedup95_subcap4",
        "C1_cluster500_sqrt",
        "C2_cluster500_unif",
        "D1_d4_c500_comb",
        "D2_d4_c5000_comb",
    ]
    sub_cov = cov_df.loc[plot_recipes]
    y_pos = np.arange(len(plot_recipes))
    t5_clin = cov_df.loc["0_control_t5_subcap4", "clinical6_geomean_pct"]
    t5_hlth = cov_df.loc["0_control_t5_subcap4", "healthy5_geomean_pct"]

    axes[0].barh(y_pos - 0.18, sub_cov["starved4_geomean_pct"].values / t5_s4, height=0.34,
                 color="#ef4444", alpha=0.85, label="4 Most-Starved Clinical Tasks (UPENN, BraTS-WT, SOOP-les, UCSF)")
    axes[0].barh(y_pos + 0.18, sub_cov["healthy5_geomean_pct"].values / t5_hlth, height=0.34,
                 color="#3b82f6", alpha=0.85, label="5 Saturated Research T1w Tasks (CNP, OpenBHB, IXI, ADHD, ABIDE)")
    axes[0].axvline(1.0, color="black", ls="--", lw=1.2)
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_recipes, fontsize=8.8)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Relative Training Mass vs. `t5_subcap4` Baseline (1.0× = t5)")
    axes[0].set_title("Post-Hoc Open Eval Domain Coverage Lift\n(Zero Eval Data Used in Curation)")
    axes[0].legend(loc="lower right", fontsize=8.2)

    # Right: Trade-off scatter — Effective Fine Clusters (k=5000) vs Starved-4 Clinical Lift
    sub_aud = audit_df.set_index("recipe").loc[plot_recipes]
    xs = sub_aud["eff_k5000"].values
    ys = sub_cov["starved4_geomean_pct"].values / t5_s4
    colors = ["#64748b", "#94a3b8", "#0f172a", "#10b981", "#06b6d4", "#f59e0b", "#ea580c", "#8b5cf6", "#ec4899"]
    for i, r in enumerate(plot_recipes):
        axes[1].scatter([xs[i]], [ys[i]], s=110, color=colors[i], edgecolor="black", lw=1.0, zorder=5)
        axes[1].annotate(r, (xs[i], ys[i]), fontsize=8.3, xytext=(6, 3), textcoords="offset points")
    axes[1].axhline(1.0, color="black", ls="--", lw=1, alpha=0.5)
    axes[1].axvline(sub_aud.loc["0_control_t5_subcap4", "eff_k5000"], color="black", ls="--", lw=1, alpha=0.5)
    axes[1].set_xlabel("Effective Visual Diversity (Effective Clusters out of k=5,000)")
    axes[1].set_ylabel("Starved Clinical-4 Coverage Lift vs. `t5_subcap4` (×)")
    axes[1].set_title("Visual Diversity vs. Clinical Domain Lift Across Recipes")
    fig.tight_layout()
    fig.savefig(plot_dir / "phase3_recipe_audit.png", dpi=160)
    plt.close(fig)

    print(f"\nPhase 3 local dry-run audit complete in {time.time()-t0:.1f}s! Plot saved to {plot_dir / 'phase3_recipe_audit.png'}", flush=True)


if __name__ == "__main__":
    main()
