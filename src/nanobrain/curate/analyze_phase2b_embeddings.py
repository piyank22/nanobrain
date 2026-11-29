"""Phase 2B: Embedding Space Lens across all 253,418 FOMO300K QC scans + 4,083 Open Eval scans.

Analyzes `p8-s0` (full-brain unmasked embeddings) and cross-checks `p4-nv512-s0` (visible-token):
  1. Anisotropy & mean-centering geometry across 253K scans.
  2. PCA spectrum + what drives PC1..PC10 (sequence, collection, pose, spacing, age, recon_r2).
  3. Multi-scale MiniBatchKMeans (k=50, 500, 5000): cluster imbalance, Gini, effective cluster count,
     and Base-87K vs QC-253K coverage; SSL prototype distance (`2206.14486`).
  4. Exact within-cluster SemDeDup (`2303.09540`) nearest-neighbor similarity split into
     same-subject vs same-collection/diff-subject vs cross-collection duplicates.
  5. 11-Task Open Eval Domain Coverage Map: exact kNN cosine similarity, local density,
     nearest FOMO300K collections, and eval-vs-train overlap check.
  6. Leave-collection-out vs random-split linear probes (Recipe F pseudo-labeling check).

Usage:
  MPLCONFIGDIR=$PWD/nanobrain/data/curation_cache/.mpl \\
  PYTHONPATH=nanobrain/src BRAINMARKS_SMRI_DATA=$PWD/nanobrain/data .venv/bin/python \\
      -m nanobrain.curate.analyze_phase2b_embeddings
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
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold


def gini_coeff(x: np.ndarray) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = len(x)
    if n == 0 or x.sum() == 0:
        return 0.0
    idx = np.arange(1, n + 1)
    return float((2.0 * np.sum(idx * x) / (n * np.sum(x))) - (n + 1.0) / n)


def eff_count(counts: np.ndarray) -> float:
    p = counts.astype(np.float64)
    p = p / p.sum()
    return float(1.0 / np.sum(p**2))


def eta_squared(values: np.ndarray, groups: np.ndarray) -> float:
    """Fraction of variance in `values` explained by categorical `groups` (one-way ANOVA R²)."""
    ok = np.isfinite(values) & pd.notna(groups)
    v = values[ok]
    g = groups[ok]
    tot_var = np.var(v)
    if tot_var < 1e-12:
        return 0.0
    s = pd.Series(v).groupby(g)
    means = s.transform("mean").to_numpy()
    return float(np.var(means) / tot_var)


def center_and_normalize(emb: np.ndarray, mu: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    x = emb.astype(np.float32, copy=True)
    if mu is None:
        mu = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    x -= mu
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    x /= np.clip(norms, 1e-8, None)
    return x, mu


def check_anisotropy(emb_raw: np.ndarray, emb_cn: np.ndarray, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(emb_raw), size=3000, replace=False)
    r = emb_raw[idx].astype(np.float32)
    r /= np.clip(np.linalg.norm(r, axis=1, keepdims=True), 1e-8, None)
    c = emb_cn[idx]
    tri = np.triu_indices(len(idx), k=1)
    sr = (r @ r.T)[tri]
    sc = (c @ c.T)[tri]
    return {
        "raw_cos_median": round(float(np.median(sr)), 4),
        "raw_cos_p10": round(float(np.percentile(sr, 10)), 4),
        "raw_cos_p90": round(float(np.percentile(sr, 90)), 4),
        "centered_cos_median": round(float(np.median(sc)), 4),
        "centered_cos_p10": round(float(np.percentile(sc, 10)), 4),
        "centered_cos_p90": round(float(np.percentile(sc, 90)), 4),
    }


def run_semdedup_audit(
    Z: np.ndarray,
    clusters: np.ndarray,
    subjects: np.ndarray,
    collections: np.ndarray,
    in_base: np.ndarray,
    centroids_full: np.ndarray,
) -> tuple[pd.DataFrame, dict]:
    """Exact within-cluster nearest-neighbor cosine similarity + SemDeDup greedy retention counts."""
    n = len(Z)
    nn_cos = np.full(n, -1.0, dtype=np.float32)
    nn_idx = np.full(n, -1, dtype=np.int32)
    nn_same_subj = np.zeros(n, dtype=bool)
    nn_same_coll = np.zeros(n, dtype=bool)
    dist_to_cent = np.zeros(n, dtype=np.float32)

    # Also track SemDeDup greedy keep flags at eps = 0.85, 0.90, 0.95 (using D4/SemDeDup keep-farthest-from-centroid order)
    eps_list = [0.80, 0.85, 0.90, 0.92, 0.95, 0.98]
    keep_flags = {eps: np.ones(n, dtype=bool) for eps in eps_list}

    # Pre-group indices by cluster
    order = np.argsort(clusters, kind="mergesort")
    sorted_c = clusters[order]
    splits = np.flatnonzero(np.diff(sorted_c)) + 1
    groups = np.split(order, splits)

    for grp in groups:
        m = len(grp)
        c_id = clusters[grp[0]]
        Zg = Z[grp]  # (m, 768)
        # Cosine distance to full-768d cluster centroid (normalized)
        cent = centroids_full[c_id]
        d_cent = 1.0 - (Zg @ cent)
        dist_to_cent[grp] = d_cent
        if m == 1:
            continue

        # Sort by distance to centroid descending (SemDeDup keeps farthest from centroid = rarest!)
        ord_d = np.argsort(-d_cent)
        grp_s = grp[ord_d]
        Zgs = Zg[ord_d]

        # If cluster is very large (>4000), chunk rows to keep peak RAM < 100 MB
        if m <= 4000:
            sim = Zgs @ Zgs.T  # (m, m) float32
            np.fill_diagonal(sim, -2.0)
            best_j = np.argmax(sim, axis=1)
            best_v = sim[np.arange(m), best_j]
            nn_cos[grp_s] = best_v
            nn_idx[grp_s] = grp_s[best_j]

            # SemDeDup upper-triangular max similarity to any ALREADY-kept earlier item (approx: max over j < i)
            # Standard SemDeDup: compute max similarity in upper triangle (j < i)
            # Vectorized: mask lower triangle including diag to -2, take max over rows j < i
            upper_max = np.full(m, -2.0, dtype=np.float32)
            # Row i compares against rows 0..i-1
            tril_sim = np.tril(sim, k=-1)
            tril_sim[np.triu_indices(m, k=0)] = -2.0
            upper_max[1:] = tril_sim[1:].max(axis=1)
            for eps in eps_list:
                keep_flags[eps][grp_s[upper_max >= eps]] = False
        else:
            # Chunked for huge clusters
            chunk = 1024
            best_v = np.full(m, -2.0, dtype=np.float32)
            best_j = np.zeros(m, dtype=np.int32)
            upper_max = np.full(m, -2.0, dtype=np.float32)
            for s in range(0, m, chunk):
                e = min(m, s + chunk)
                block = Zgs[s:e] @ Zgs.T  # (e-s, m)
                for ii in range(s, e):
                    block[ii - s, ii] = -2.0
                bj = np.argmax(block, axis=1)
                bv = block[np.arange(e - s), bj]
                best_v[s:e] = bv
                best_j[s:e] = bj
                for ii in range(s, e):
                    if ii > 0:
                        upper_max[ii] = float(block[ii - s, :ii].max())
            nn_cos[grp_s] = best_v
            nn_idx[grp_s] = grp_s[best_j]
            for eps in eps_list:
                keep_flags[eps][grp_s[upper_max >= eps]] = False

    valid = nn_idx >= 0
    nn_same_coll[valid] = collections[valid] == collections[nn_idx[valid]]
    nn_same_subj[valid] = nn_same_coll[valid] & (subjects[valid] == subjects[nn_idx[valid]])

    nn_type = np.full(n, "singleton", dtype=object)
    nn_type[valid & nn_same_subj] = "same_subject"
    nn_type[valid & (~nn_same_subj) & nn_same_coll] = "same_coll_diff_subj"
    nn_type[valid & (~nn_same_coll)] = "cross_collection"

    res_df = pd.DataFrame({
        "dist_to_centroid_500": dist_to_cent,
        "nn_cos_500": nn_cos,
        "nn_idx_500": nn_idx,
        "nn_type_500": nn_type,
        "semdedup_keep_090": keep_flags[0.90],
        "semdedup_keep_095": keep_flags[0.95],
    })

    # Summary table across thresholds
    thresh_rows = []
    for eps in eps_list:
        dup_mask = nn_cos >= eps
        k_qc = keep_flags[eps]
        thresh_rows.append({
            "eps": eps,
            "qc_nn_ge_eps_pct": round(float(dup_mask.mean() * 100), 2),
            "qc_semdedup_drop_pct": round(float((~k_qc).mean() * 100), 2),
            "qc_semdedup_kept": int(k_qc.sum()),
            "base_nn_ge_eps_pct": round(float(dup_mask[in_base].mean() * 100), 2),
            "same_subj_share_of_dups_pct": round(float((nn_type[dup_mask] == "same_subject").mean() * 100), 1) if dup_mask.any() else 0.0,
            "same_coll_diff_subj_share_pct": round(float((nn_type[dup_mask] == "same_coll_diff_subj").mean() * 100), 1) if dup_mask.any() else 0.0,
            "cross_coll_share_pct": round(float((nn_type[dup_mask] == "cross_collection").mean() * 100), 1) if dup_mask.any() else 0.0,
        })

    return res_df, {"semdedup_thresholds": thresh_rows}


def run_eval_coverage(
    Z_fomo: np.ndarray,
    Z_eval: np.ndarray,
    df_fomo: pd.DataFrame,
    df_eval: pd.DataFrame,
    in_base: np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exact cosine kNN from all 4,083 Open Eval scans to all 253,418 FOMO300K scans."""
    n_eval = len(Z_eval)
    n_fomo = len(Z_fomo)
    top1_cos = np.full(n_eval, -2.0, dtype=np.float32)
    top1_idx = np.zeros(n_eval, dtype=np.int32)
    top10_vals = np.full((n_eval, 10), -2.0, dtype=np.float32)
    top10_base = np.full((n_eval, 10), -2.0, dtype=np.float32)
    cnt_qc_070 = np.zeros(n_eval, dtype=np.int32)
    cnt_qc_080 = np.zeros(n_eval, dtype=np.int32)
    cnt_base_070 = np.zeros(n_eval, dtype=np.int32)
    cnt_base_080 = np.zeros(n_eval, dtype=np.int32)

    chunk = 16384
    for s in range(0, n_fomo, chunk):
        e = min(n_fomo, s + chunk)
        sim = Z_eval @ Z_fomo[s:e].T  # (4083, chunk) float32
        # Density counts
        cnt_qc_070 += (sim >= 0.70).sum(axis=1)
        cnt_qc_080 += (sim >= 0.80).sum(axis=1)
        base_loc = in_base[s:e]
        if base_loc.any():
            sim_b = sim[:, base_loc]
            cnt_base_070 += (sim_b >= 0.70).sum(axis=1)
            cnt_base_080 += (sim_b >= 0.80).sum(axis=1)
            # Top 10 in base
            k_b = min(10, sim_b.shape[1])
            part_b = np.partition(sim_b, -k_b, axis=1)[:, -k_b:]
            merged_b = np.concatenate([top10_base, part_b], axis=1)
            top10_base = np.partition(merged_b, -10, axis=1)[:, -10:]

        # Top 1 & Top 10 in QC
        loc_best = np.argmax(sim, axis=1)
        loc_val = sim[np.arange(n_eval), loc_best]
        better = loc_val > top1_cos
        top1_cos[better] = loc_val[better]
        top1_idx[better] = s + loc_best[better]

        part = np.partition(sim, -10, axis=1)[:, -10:]
        merged = np.concatenate([top10_vals, part], axis=1)
        top10_vals = np.partition(merged, -10, axis=1)[:, -10:]

    eval_out = df_eval[["task", "sample_id", "meta_participant_id", "recon_r2", "recon_mae", "emb_norm"]].copy()
    eval_out["top1_cos_qc"] = top1_cos
    eval_out["top10_cos_qc"] = top10_vals.mean(axis=1)
    eval_out["top10_cos_base"] = top10_base.mean(axis=1)
    eval_out["n_qc_ge070"] = cnt_qc_070
    eval_out["n_qc_ge080"] = cnt_qc_080
    eval_out["n_base_ge070"] = cnt_base_070
    eval_out["n_base_ge080"] = cnt_base_080
    eval_out["nn_fomo_collection"] = df_fomo["collection"].iloc[top1_idx].to_numpy()
    eval_out["nn_fomo_seq"] = df_fomo["seq_type"].iloc[top1_idx].to_numpy()
    eval_out["nn_fomo_path"] = df_fomo["path"].iloc[top1_idx].to_numpy()

    task_rows = []
    for task, g in eval_out.groupby("task"):
        top_colls = g["nn_fomo_collection"].value_counts().head(2)
        coll_str = ", ".join(f"{k}({v})" for k, v in top_colls.items())
        task_rows.append({
            "task": task,
            "n": int(len(g)),
            "top1_cos_med": round(float(g["top1_cos_qc"].median()), 4),
            "top10_cos_qc": round(float(g["top10_cos_qc"].median()), 4),
            "top10_cos_base": round(float(g["top10_cos_base"].median()), 4),
            "qc_ge070_med": int(g["n_qc_ge070"].median()),
            "base_ge070_med": int(g["n_base_ge070"].median()),
            "qc_ge080_med": int(g["n_qc_ge080"].median()),
            "pct_near_dup_095": round(float((g["top1_cos_qc"] >= 0.95).mean() * 100), 2),
            "top_nn_collections": coll_str,
        })
    task_df = pd.DataFrame(task_rows).sort_values("top10_cos_qc")
    return eval_out, task_df


def run_probes(X_pca: np.ndarray, df: pd.DataFrame) -> dict:
    """Fast 5-fold Random vs Leave-Collection-Out linear probes on FOMO300K embeddings (Recipe F check)."""
    rng = np.random.default_rng(42)
    results: dict = {}

    # Subsample up to 40,000 scans (stratified/random) so Logistic/Ridge CV runs in ~15 s total
    n_sub = min(40000, len(df))
    sub_idx = rng.choice(len(df), size=n_sub, replace=False)
    Xs = X_pca[sub_idx]
    dfs = df.iloc[sub_idx].reset_index(drop=True)
    colls = dfs["collection"].fillna("unk").to_numpy()

    # 1. Age regression (Ridge)
    ok_age = dfs["age"].notna().to_numpy() & (dfs["age"] >= 0) & (dfs["age"] <= 105)
    Xa, ya, ga = Xs[ok_age], dfs.loc[ok_age, "age"].to_numpy(dtype=np.float64), colls[ok_age]
    for mode, splitter in [("random", KFold(5, shuffle=True, random_state=42)), ("leave_coll_out", GroupKFold(5))]:
        preds = np.zeros_like(ya)
        for tr, va in splitter.split(Xa, ya, groups=ga if mode == "leave_coll_out" else None):
            m = Ridge(alpha=100.0).fit(Xa[tr], ya[tr])
            preds[va] = m.predict(Xa[va])
        results[f"age_{mode}"] = {
            "n": int(len(ya)),
            "r2": round(float(r2_score(ya, preds)), 4),
            "mae_years": round(float(mean_absolute_error(ya, preds)), 2),
        }

    # 2. Sex classification (M vs F)
    ok_sex = dfs["sex"].isin(["M", "F"]).to_numpy()
    Xx, yx, gx = Xs[ok_sex], (dfs.loc[ok_sex, "sex"] == "M").astype(int).to_numpy(), colls[ok_sex]
    for mode, splitter in [("random", KFold(5, shuffle=True, random_state=42)), ("leave_coll_out", GroupKFold(5))]:
        probs = np.zeros(len(yx), dtype=np.float64)
        for tr, va in splitter.split(Xx, yx, groups=gx if mode == "leave_coll_out" else None):
            m = LogisticRegression(C=0.5, max_iter=300).fit(Xx[tr], yx[tr])
            probs[va] = m.predict_proba(Xx[va])[:, 1]
        results[f"sex_{mode}"] = {"n": int(len(yx)), "auroc": round(float(roc_auc_score(yx, probs)), 4)}

    # 3. Sequence classification (top 7 sequences)
    top7 = ["T1w", "dwi_b0", "T2w", "dwi_b1000", "FLAIR", "T1c", "dwi_sbref"]
    ok_seq = dfs["seq_type"].isin(top7).to_numpy()
    Xq, yq, gq = Xs[ok_seq], dfs.loc[ok_seq, "seq_type"].to_numpy(), colls[ok_seq]
    for mode, splitter in [("random", KFold(5, shuffle=True, random_state=42)), ("leave_coll_out", GroupKFold(5))]:
        preds = np.empty(len(yq), dtype=object)
        for tr, va in splitter.split(Xq, yq, groups=gq if mode == "leave_coll_out" else None):
            m = LogisticRegression(C=0.5, max_iter=300).fit(Xq[tr], yq[tr])
            preds[va] = m.predict(Xq[va])
        results[f"seq7_{mode}"] = {
            "n": int(len(yq)),
            "acc": round(float(accuracy_score(yq, preds)), 4),
            "macro_f1": round(float(f1_score(yq, preds, average="macro")), 4),
        }

    # 4. Binary Clinical Pathology vs Control (Tumor/Stroke/Neuro vs Control)
    ok_path = dfs["group_clean"].isin(["Control", "Tumor/Lesion", "Stroke/Vascular", "Neuro/Degenerative"]).to_numpy()
    Xp = Xs[ok_path]
    yp = (dfs.loc[ok_path, "group_clean"] != "Control").astype(int).to_numpy()
    gp = colls[ok_path]
    for mode, splitter in [("random", KFold(5, shuffle=True, random_state=42)), ("leave_coll_out", GroupKFold(5))]:
        probs = np.zeros(len(yp), dtype=np.float64)
        for tr, va in splitter.split(Xp, yp, groups=gp if mode == "leave_coll_out" else None):
            m = LogisticRegression(C=0.2, max_iter=300).fit(Xp[tr], yp[tr])
            probs[va] = m.predict_proba(Xp[va])[:, 1]
        results[f"pathology_vs_ctrl_{mode}"] = {"n": int(len(yp)), "auroc": round(float(roc_auc_score(yp, probs)), 4)}

    # 5. Tumor vs Control specifically
    ok_tum = dfs["group_clean"].isin(["Control", "Tumor/Lesion"]).to_numpy()
    Xt = Xs[ok_tum]
    yt = (dfs.loc[ok_tum, "group_clean"] == "Tumor/Lesion").astype(int).to_numpy()
    gt = colls[ok_tum]
    for mode, splitter in [("random", KFold(5, shuffle=True, random_state=42)), ("leave_coll_out", GroupKFold(5))]:
        probs = np.zeros(len(yt), dtype=np.float64)
        for tr, va in splitter.split(Xt, yt, groups=gt if mode == "leave_coll_out" else None):
            m = LogisticRegression(C=0.2, max_iter=300).fit(Xt[tr], yt[tr])
            probs[va] = m.predict_proba(Xt[va])[:, 1]
        results[f"tumor_vs_ctrl_{mode}"] = {"n": int(len(yt)), "auroc": round(float(roc_auc_score(yt, probs)), 4)}

    return results


def main() -> None:
    t0 = time.time()
    data_root = Path(os.environ.get("BRAINMARKS_SMRI_DATA", "nanobrain/data"))
    cache_dir = data_root / "curation_cache"
    plot_dir = cache_dir / "phase2_plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    print("Loading enriched metadata + embeddings (p8-s0 & p4-nv512-s0)...", flush=True)
    df = pd.read_parquet(cache_dir / "fomo300k_qc_enriched_phase2.parquet")
    ev8 = pd.read_parquet(cache_dir / "eval_open_dev_p8-s0_metrics.parquet")

    E8_raw = np.load(cache_dir / "fomo300k_qc_p8-s0_embeddings.npy")
    E8_ev_raw = np.load(cache_dir / "eval_open_dev_p8-s0_embeddings.npy")
    Z8, mu8 = center_and_normalize(E8_raw)
    Z8_ev, _ = center_and_normalize(E8_ev_raw, mu8)

    summary: dict = {}
    summary["anisotropy_p8"] = check_anisotropy(E8_raw, Z8)
    print("p8-s0 anisotropy:", summary["anisotropy_p8"], flush=True)
    del E8_raw, E8_ev_raw

    # Quick anisotropy + cross-checkpoint geometry check on p4-nv512-s0
    E4_raw = np.load(cache_dir / "fomo300k_qc_p4-nv512-s0_embeddings.npy")
    Z4, mu4 = center_and_normalize(E4_raw)
    summary["anisotropy_p4"] = check_anisotropy(E4_raw, Z4)
    print("p4-nv512-s0 anisotropy:", summary["anisotropy_p4"], flush=True)
    # Pairwise cosine correlation between p8 and p4 on 2000 random scans
    rng = np.random.default_rng(42)
    r_idx = rng.choice(len(Z8), size=2000, replace=False)
    tri = np.triu_indices(2000, k=1)
    s8_pair = (Z8[r_idx] @ Z8[r_idx].T)[tri]
    s4_pair = (Z4[r_idx] @ Z4[r_idx].T)[tri]
    summary["p8_vs_p4_pairwise_cos_pearson"] = round(float(np.corrcoef(s8_pair, s4_pair)[0, 1]), 4)
    print("p8 vs p4 pairwise cosine similarity correlation:", summary["p8_vs_p4_pairwise_cos_pearson"], flush=True)
    del E4_raw, Z4

    # 1. PCA on Z8 (64 components)
    print(f"[{time.time()-t0:.1f}s] Running randomized PCA(64) on (253418, 768)...", flush=True)
    pca = PCA(n_components=64, svd_solver="randomized", random_state=42)
    X_pca = pca.fit_transform(Z8).astype(np.float32)
    X_pca_ev = pca.transform(Z8_ev).astype(np.float32)
    evr = pca.explained_variance_ratio_
    cum_evr = np.cumsum(evr)
    # Effective rank (participation ratio of top 64 eigenvalues vs total variance)
    summary["pca_cum_var"] = {
        "pc1": round(float(cum_evr[0]), 4),
        "pc2": round(float(cum_evr[1]), 4),
        "pc5": round(float(cum_evr[4]), 4),
        "pc10": round(float(cum_evr[9]), 4),
        "pc20": round(float(cum_evr[19]), 4),
        "pc32": round(float(cum_evr[31]), 4),
        "pc64": round(float(cum_evr[63]), 4),
    }
    print("PCA cumulative explained variance:", summary["pca_cum_var"], flush=True)

    # What drives PC1..PC10?
    cat_drivers = ["seq_type", "collection", "group_clean", "sex"]
    num_drivers = ["age", "brain_volume", "max_spacing", "head_total_deg", "grid_total_deg", "recon_r2", "emb_norm"]
    driver_mat = np.zeros((len(cat_drivers) + len(num_drivers), 10), dtype=np.float64)
    driver_names = cat_drivers + num_drivers
    for j in range(10):
        pc = X_pca[:, j].astype(np.float64)
        for i, c in enumerate(cat_drivers):
            driver_mat[i, j] = eta_squared(pc, df[c].to_numpy())
        for i, c in enumerate(num_drivers):
            v = df[c].to_numpy(dtype=np.float64)
            ok = np.isfinite(v)
            driver_mat[len(cat_drivers) + i, j] = float(np.corrcoef(pc[ok], v[ok])[0, 1] ** 2)
    driver_df = pd.DataFrame(driver_mat, index=driver_names, columns=[f"PC{j+1}" for j in range(10)])
    driver_df.to_csv(cache_dir / "phase2b_pc_drivers.csv")
    print("\n=== WHAT DRIVES PC1..PC10 (R² / eta²) ===")
    print(driver_df.round(3).to_string())

    # 2. Multi-scale MiniBatchKMeans on L2-normalized PCA-64
    X_cl = X_pca / np.clip(np.linalg.norm(X_pca, axis=1, keepdims=True), 1e-8, None)
    in_base = df["in_base"].to_numpy()
    cl_summary = []
    cl_labels: dict[int, np.ndarray] = {}
    for k in [50, 500, 5000]:
        print(f"[{time.time()-t0:.1f}s] Fitting MiniBatchKMeans k={k}...", flush=True)
        km = MiniBatchKMeans(n_clusters=k, batch_size=8192, n_init=3, max_iter=150, random_state=42)
        lab = km.fit_predict(X_cl)
        cl_labels[k] = lab.astype(np.int32)
        cnt_qc = np.bincount(lab, minlength=k)
        cnt_base = np.bincount(lab[in_base], minlength=k)
        top10pct_n = max(1, k // 10)
        cl_summary.append({
            "k": k,
            "qc_nonempty": int((cnt_qc > 0).sum()),
            "qc_eff_k": round(eff_count(cnt_qc), 1),
            "qc_gini": round(gini_coeff(cnt_qc), 3),
            "qc_top10pct_share": round(float(np.sort(cnt_qc)[-top10pct_n:].sum() / cnt_qc.sum() * 100), 1),
            "qc_max_cluster": int(cnt_qc.max()),
            "qc_med_cluster": int(np.median(cnt_qc)),
            "base_nonempty": int((cnt_base > 0).sum()),
            "base_empty_pct": round(float((cnt_base == 0).mean() * 100), 1),
            "base_eff_k": round(eff_count(cnt_base), 1),
            "base_gini": round(gini_coeff(cnt_base), 3),
        })
    cl_df = pd.DataFrame(cl_summary)
    cl_df.to_csv(cache_dir / "phase2b_clustering_summary.csv", index=False)
    print("\n=== MULTI-SCALE K-MEANS CLUSTERING (QC-253K vs Base-87K) ===")
    print(cl_df.to_string(index=False))
    summary["clustering"] = cl_summary

    # Compute exact 768-d normalized centroids for k=500
    lab500 = cl_labels[500]
    centroids_500 = np.zeros((500, 768), dtype=np.float32)
    for c_id in range(500):
        m = lab500 == c_id
        if m.any():
            cent = Z8[m].mean(axis=0)
            centroids_500[c_id] = cent / max(float(np.linalg.norm(cent)), 1e-8)

    # 3. Exact within-cluster SemDeDup redundancy audit (k=500, full 768-d cosine)
    print(f"[{time.time()-t0:.1f}s] Running exact within-cluster SemDeDup audit (k=500, full 768-d)...", flush=True)
    sem_df, sem_meta = run_semdedup_audit(
        Z8, lab500,
        df["subject"].fillna("").to_numpy(),
        df["collection"].fillna("").to_numpy(),
        in_base,
        centroids_500,
    )
    summary.update(sem_meta)
    sem_tdf = pd.DataFrame(sem_meta["semdedup_thresholds"])
    sem_tdf.to_csv(cache_dir / "phase2b_semdedup_thresholds.csv", index=False)
    print("\n=== SEMDEDUP REDUNDANCY AUDIT (k=500, exact 768-d cosine) ===")
    print(sem_tdf.to_string(index=False))

    # Inspect cross-collection near-exact duplicates (nn_cos >= 0.95 across different collections!)
    cc_mask = (sem_df["nn_type_500"] == "cross_collection") & (sem_df["nn_cos_500"] >= 0.95)
    print(f"\nCross-collection near-duplicates (cos >= 0.95): {int(cc_mask.sum()):,} scans", flush=True)
    if cc_mask.any():
        cc_idx = np.flatnonzero(cc_mask.to_numpy())
        pairs = pd.DataFrame({
            "coll_a": df["collection"].iloc[cc_idx].to_numpy(),
            "coll_b": df["collection"].iloc[sem_df["nn_idx_500"].iloc[cc_idx]].to_numpy(),
            "cos": sem_df["nn_cos_500"].iloc[cc_idx].to_numpy(),
            "seq": df["seq_type"].iloc[cc_idx].to_numpy(),
        })
        pairs["pair"] = np.where(pairs["coll_a"] < pairs["coll_b"], pairs["coll_a"] + " <-> " + pairs["coll_b"], pairs["coll_b"] + " <-> " + pairs["coll_a"])
        top_pairs = pairs.groupby("pair").agg(n=("cos", "size"), cos_med=("cos", "median"), top_seq=("seq", lambda s: s.value_counts().index[0])).sort_values("n", ascending=False).head(15)
        print("Top 15 cross-collection near-duplicate pairs (cos >= 0.95):")
        print(top_pairs.to_string())
        top_pairs.to_csv(cache_dir / "phase2b_cross_collection_dups.csv")

    # Save cluster + SemDeDup + PC1..4 per-scan artifact for Phase 3 recipe generation!
    p2b_table = pd.DataFrame({
        "path": df["path"].to_numpy(),
        "cluster_50": cl_labels[50],
        "cluster_500": cl_labels[500],
        "cluster_5000": cl_labels[5000],
        "pc1": X_pca[:, 0],
        "pc2": X_pca[:, 1],
        "pc3": X_pca[:, 2],
        "pc4": X_pca[:, 3],
    })
    p2b_table = pd.concat([p2b_table, sem_df], axis=1)
    p2b_table.to_parquet(cache_dir / "fomo300k_qc_phase2b_clusters.parquet", index=False)
    print(f"Saved per-scan cluster/SemDeDup table to {cache_dir / 'fomo300k_qc_phase2b_clusters.parquet'}", flush=True)

    # 4. 11-Task Open Eval Domain Coverage Map
    print(f"[{time.time()-t0:.1f}s] Computing exact 4,083 x 253,418 Open Eval domain coverage map...", flush=True)
    eval_cov, task_cov = run_eval_coverage(Z8, Z8_ev, df, ev8, in_base)
    eval_cov.to_parquet(cache_dir / "phase2b_open_eval_coverage.parquet", index=False)
    task_cov.to_csv(cache_dir / "phase2b_open_eval_coverage_summary.csv", index=False)
    print("\n=== 11-TASK OPEN EVAL DOMAIN COVERAGE IN FOMO300K ===")
    print(task_cov.to_string(index=False))

    # 5. Recipe F Feasibility Check: Random vs Leave-Collection-Out Linear Probes
    print(f"[{time.time()-t0:.1f}s] Running 5-fold Random vs Leave-Collection-Out probes (Recipe F check)...", flush=True)
    probe_res = run_probes(X_pca, df)
    summary["probes_recipe_f"] = probe_res
    print("\n=== RECIPE F FEASIBILITY: RANDOM vs LEAVE-COLLECTION-OUT PROBES ===")
    for k, v in probe_res.items():
        print(f"  {k:32s}: {v}")

    with open(cache_dir / "phase2b_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    # ===================== PLOTS =====================
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})

    # Plot 1: PCA Scree + Driver Heatmap
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6), gridspec_kw={"width_ratios": [1.0, 1.35]})
    xs = np.arange(1, 65)
    axes[0].plot(xs, cum_evr * 100, "o-", ms=3, color="#2563eb", lw=2, label="Cumulative % variance")
    axes[0].axhline(50, color="gray", ls="--", lw=1)
    axes[0].axhline(80, color="gray", ls="--", lw=1)
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Cumulative Explained Variance (%)")
    axes[0].set_title(f"p8-s0 Centered Embeddings PCA Spectrum\n(PC1-10: {cum_evr[9]*100:.1f}%, PC1-64: {cum_evr[63]*100:.1f}%)")
    axes[0].set_ylim(0, 100)

    im = axes[1].imshow(driver_mat, aspect="auto", cmap="YlOrRd", vmin=0, vmax=0.75)
    axes[1].set_xticks(np.arange(10))
    axes[1].set_xticklabels([f"PC{j+1}\n({evr[j]*100:.1f}%)" for j in range(10)], fontsize=8.5)
    axes[1].set_yticks(np.arange(len(driver_names)))
    axes[1].set_yticklabels(driver_names)
    for i in range(driver_mat.shape[0]):
        for j in range(driver_mat.shape[1]):
            val = driver_mat[i, j]
            if val >= 0.03:
                axes[1].text(j, i, f"{val:.2f}", ha="center", va="center",
                             color="white" if val > 0.42 else "black", fontsize=7.8)
    axes[1].set_title("What Drives Top 10 PCs? (Variance Explained $R^2$ / $\\eta^2$)")
    fig.colorbar(im, ax=axes[1], label="Fraction of PC variance explained")
    fig.tight_layout()
    fig.savefig(plot_dir / "phase2b_pca_and_drivers.png", dpi=160)
    plt.close(fig)

    # Plot 2: Clustering Power-Law + SemDeDup NN Histogram by Duplicate Type
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))
    cnt500_qc = np.sort(np.bincount(lab500, minlength=500))[::-1]
    cnt500_base = np.sort(np.bincount(lab500[in_base], minlength=500))[::-1]
    ranks = np.arange(1, 501)
    axes[0].plot(ranks, np.cumsum(cnt500_qc) / cnt500_qc.sum() * 100, lw=2.2, color="#2563eb",
                 label=f"QC-253K (Gini={gini_coeff(cnt500_qc):.2f}, eff k={eff_count(cnt500_qc):.0f}/500)")
    axes[0].plot(ranks, np.cumsum(cnt500_base) / cnt500_base.sum() * 100, lw=2.2, color="#f97316",
                 label=f"Base-87K (Gini={gini_coeff(cnt500_base):.2f}, eff k={eff_count(cnt500_base):.0f}/500)")
    axes[0].plot([1, 500], [0, 100], "k--", lw=1, alpha=0.6, label="Perfect uniform balance")
    axes[0].set_xlabel("Cluster Rank (largest -> smallest, k=500)")
    axes[0].set_ylabel("Cumulative % of All Scans")
    axes[0].set_title("Embedding Cluster Concentration (k=500)")
    axes[0].legend(loc="lower right", fontsize=9)

    bins = np.linspace(0.4, 1.0, 61)
    nn_c = sem_df["nn_cos_500"].to_numpy()
    nn_t = sem_df["nn_type_500"].to_numpy()
    axes[1].hist(
        [nn_c[nn_t == "same_subject"], nn_c[nn_t == "same_coll_diff_subj"], nn_c[nn_t == "cross_collection"]],
        bins=bins, stacked=True,
        color=["#ef4444", "#3b82f6", "#10b981"], alpha=0.85,
        label=[
            f"Same subject ({(nn_t=='same_subject').mean()*100:.1f}%)",
            f"Same coll, diff subj ({(nn_t=='same_coll_diff_subj').mean()*100:.1f}%)",
            f"Cross collection ({(nn_t=='cross_collection').mean()*100:.1f}%)",
        ],
    )
    for eps in [0.85, 0.90, 0.95]:
        axes[1].axvline(eps, color="black", ls="--", lw=1, alpha=0.7)
        axes[1].text(eps, axes[1].get_ylim()[1] * 0.92, f" {eps}", fontsize=8.5, rotation=90, va="top")
    axes[1].set_xlabel("Within-Cluster Nearest-Neighbor Cosine Similarity (768-d)")
    axes[1].set_ylabel("Number of FOMO300K Scans")
    axes[1].set_title("SemDeDup Redundancy Split by Relationship Type")
    axes[1].legend(loc="upper left", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(plot_dir / "phase2b_clustering_and_semdedup.png", dpi=160)
    plt.close(fig)

    # Plot 3: 11-Task Open Eval Domain Coverage Map + PC1-PC2 Landscape
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.0))
    y_pos = np.arange(len(task_cov))
    axes[0].barh(y_pos - 0.18, task_cov["top10_cos_qc"].values, height=0.34, color="#2563eb", alpha=0.85, label="QC-253K top-10 cos")
    axes[0].barh(y_pos + 0.18, task_cov["top10_cos_base"].values, height=0.34, color="#f97316", alpha=0.85, label="Base-87K top-10 cos")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([f"{r.task} (n={r.n}, ≥0.8: {r.qc_ge080_med})" for r in task_cov.itertuples()], fontsize=8.8)
    axes[0].set_xlabel("Median Top-10 Cosine Similarity to FOMO300K")
    axes[0].set_title("Open Eval Domain Coverage in FOMO300K (QC vs Base)")
    axes[0].set_xlim(0.55, 0.98)
    axes[0].legend(loc="lower right")

    # 2D PC1 vs PC2 landscape with FOMO hexbin + Open Eval task centroids
    hb = axes[1].hexbin(X_pca[:, 0], X_pca[:, 1], gridsize=65, cmap="Blues", bins="log", mincnt=5)
    colors = plt.cm.tab10(np.linspace(0, 1, 11))
    for i, task in enumerate(task_cov["task"].tolist()):
        m = (ev8["task"] == task).to_numpy()
        cx, cy = np.median(X_pca_ev[m, 0]), np.median(X_pca_ev[m, 1])
        axes[1].scatter(X_pca_ev[m, 0], X_pca_ev[m, 1], s=5, alpha=0.22, color=colors[i])
        axes[1].scatter([cx], [cy], s=90, color=colors[i], edgecolor="black", lw=1.2, zorder=5)
        axes[1].annotate(task.split("_")[0], (cx, cy), fontsize=8.5, fontweight="bold",
                         xytext=(4, 4), textcoords="offset points",
                         bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8, lw=0.5))
    axes[1].set_xlabel(f"PC1 ({evr[0]*100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({evr[1]*100:.1f}% var)")
    axes[1].set_title("FOMO300K Landscape (blue log-density) + Open Eval Tasks")
    fig.colorbar(hb, ax=axes[1], label="log10(FOMO300K scan count)")
    fig.tight_layout()
    fig.savefig(plot_dir / "phase2b_eval_coverage_map.png", dpi=160)
    plt.close(fig)

    # Plot 4: Recipe F Probes (Random vs Leave-Collection-Out)
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    probe_names = ["Age (R²)", "Sex (AUROC)", "Seq-7 (Macro-F1)", "Pathology vs Ctrl\n(AUROC)", "Tumor vs Ctrl\n(AUROC)"]
    rand_vals = [
        probe_res["age_random"]["r2"],
        probe_res["sex_random"]["auroc"],
        probe_res["seq7_random"]["macro_f1"],
        probe_res["pathology_vs_ctrl_random"]["auroc"],
        probe_res["tumor_vs_ctrl_random"]["auroc"],
    ]
    lco_vals = [
        probe_res["age_leave_coll_out"]["r2"],
        probe_res["sex_leave_coll_out"]["auroc"],
        probe_res["seq7_leave_coll_out"]["macro_f1"],
        probe_res["pathology_vs_ctrl_leave_coll_out"]["auroc"],
        probe_res["tumor_vs_ctrl_leave_coll_out"]["auroc"],
    ]
    xp = np.arange(len(probe_names))
    b1 = ax.bar(xp - 0.18, rand_vals, width=0.35, color="#3b82f6", alpha=0.85, label="5-fold Random Split")
    b2 = ax.bar(xp + 0.18, lco_vals, width=0.35, color="#10b981", alpha=0.85, label="5-fold Leave-Collection-Out")
    for bars in [b1, b2]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=8.8)
    ax.set_xticks(xp)
    ax.set_xticklabels(probe_names)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Probe Score")
    ax.set_title("Recipe F Feasibility: Do Linear Probes Generalize Across Unseen Collections?")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(plot_dir / "phase2b_probes_recipe_f.png", dpi=160)
    plt.close(fig)

    print(f"\nPhase 2B complete in {time.time()-t0:.1f}s! Saved 4 plots in {plot_dir}", flush=True)


if __name__ == "__main__":
    main()
