#!/usr/bin/env python3
"""Audit ViT-L/8 1024-d embeddings and build v2 same-modality-safe SemDeDup + T1w-locked hier25 weights.

Policy (verified manually on all 32 high-R2 scans):
  - Drops ONLY truly blank scans (is_blank / target_var <= 1e-8 / num_patches == 0; NO R2 > 0.92 filter!).
  - Same-modality-safe SemDeDup: only drops a duplicate pair (i, j) when:
      cos_centered(i, j) >= eps
      AND modality_family_of(i) == modality_family_of(j)   # gdist guard: never merge T1w with T2w/FLAIR!
      AND (same_subject(i, j) OR diff_collection(i, j))     # subject-safe: never drop diff people in same dataset!
  - 3-level Hierarchical k-means (5000 -> 500 -> 50) + T1w-locked alpha=0.25 (`t1lock_h25_v2`), no w_proto.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from nanobrain.data import modality_family_of, subject_counts


def collection_of(path: str) -> str:
    parts = path.split("/")
    cut = next((ii for ii, part in enumerate(parts) if part.startswith("sub")), 2)
    return "/".join(parts[:cut])


def gpu_or_cpu_kmeans(X: np.ndarray, k: int, iters: int = 25, seed: int = 42, batch: int = 32768) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Spherical / L2-normalized k-means returning (labels [N], centroids [k, D], dist_to_centroid [N])."""
    n, d = X.shape
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=min(k, n), replace=False)
    try:
        import sys
        if os.environ.get("NO_TORCH") == "1" or sys.platform == "darwin":
            raise RuntimeError("CPU mode")
        import torch
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            Xt = torch.from_numpy(X).to(dev, dtype=torch.float32)
            C = Xt[torch.from_numpy(init_idx).to(dev)].clone()
            C = torch.nn.functional.normalize(C, dim=1)
            labels = torch.empty(n, dtype=torch.int64, device=dev)
            max_sim = torch.empty(n, dtype=torch.float32, device=dev)
            for _ in range(iters):
                C_sum = torch.zeros_like(C)
                counts = torch.zeros(len(C), dtype=torch.float32, device=dev)
                for s in range(0, n, batch):
                    xb = Xt[s : s + batch]
                    sim = xb @ C.T
                    ms, lb = sim.max(dim=1)
                    labels[s : s + batch] = lb
                    max_sim[s : s + batch] = ms
                    C_sum.index_add_(0, lb, xb)
                    counts.index_add_(0, lb, torch.ones(len(xb), device=dev))
                nonempty = counts > 0
                C[nonempty] = torch.nn.functional.normalize(C_sum[nonempty], dim=1)
            # final assign
            for s in range(0, n, batch):
                sim = Xt[s : s + batch] @ C.T
                ms, lb = sim.max(dim=1)
                labels[s : s + batch] = lb
                max_sim[s : s + batch] = ms
            dist = (1.0 - max_sim).clamp_min(0.0)
            return labels.cpu().numpy().astype(np.int32), C.cpu().numpy().astype(np.float32), dist.cpu().numpy().astype(np.float32)
    except Exception as e:
        print(f"[kmeans] GPU fallback to CPU ({e})", flush=True)

    # Pure-numpy mini-batch spherical k-means fallback (fast, zero sklearn dependency)
    C = X[init_idx].astype(np.float32).copy()
    C /= np.maximum(np.linalg.norm(C, axis=1, keepdims=True), 1e-8)
    for _ in range(iters):
        mb = X[rng.choice(n, size=min(n, max(batch, k * 4)), replace=False)]
        lb = (mb @ C.T).argmax(axis=1)
        for j in np.unique(lb):
            m = lb == j
            v = mb[m].mean(axis=0)
            nv = np.linalg.norm(v)
            if nv > 1e-8:
                C[j] = v / nv
    labels = np.empty(n, dtype=np.int32)
    dist = np.empty(n, dtype=np.float32)
    for s in range(0, n, batch):
        sim = X[s : s + batch] @ C.T
        lb = sim.argmax(axis=1)
        labels[s : s + batch] = lb
        dist[s : s + batch] = np.clip(1.0 - sim[np.arange(len(lb)), lb], 0.0, 2.0)
    return labels, C, dist


def compute_hierarchy(X_norm: np.ndarray, valid_mask: np.ndarray, cache_npz: Path) -> dict[str, np.ndarray]:
    if cache_npz.exists():
        z = np.load(cache_npz)
        if len(z["cluster_500"]) == len(X_norm):
            print(f"Loaded cached ViT-L/8 hierarchy from {cache_npz}", flush=True)
            return {k: z[k] for k in z.files}

    t0 = time.time()
    n = len(X_norm)
    Xv = X_norm[valid_mask]
    print(f"Fitting 3-level spherical k-means (5000 -> 500 -> 50) on {len(Xv):,} scans...", flush=True)
    l5000_v, c5000, _ = gpu_or_cpu_kmeans(Xv, min(5000, max(10, len(Xv) // 20)), iters=20, seed=42)
    l500_of_5000, c500, _ = gpu_or_cpu_kmeans(c5000, min(500, len(c5000)), iters=25, seed=43)
    l50_of_500, _, _ = gpu_or_cpu_kmeans(c500, min(50, len(c500)), iters=30, seed=44)

    # Also assign each valid scan its direct cluster_500 + dist_to_centroid_500
    l500_v = l500_of_5000[l5000_v]
    l50_v = l50_of_500[l500_v]
    dist500_v = np.clip(1.0 - np.einsum("ij,ij->i", Xv, c500[l500_v]), 0.0, 2.0).astype(np.float32)

    out = {
        "cluster_5000": np.full(n, -1, dtype=np.int32),
        "cluster_500": np.full(n, -1, dtype=np.int32),
        "cluster_50": np.full(n, -1, dtype=np.int32),
        "dist_to_centroid_500": np.zeros(n, dtype=np.float32),
    }
    out["cluster_5000"][valid_mask] = l5000_v
    out["cluster_500"][valid_mask] = l500_v
    out["cluster_50"][valid_mask] = l50_v
    out["dist_to_centroid_500"][valid_mask] = dist500_v
    np.savez_compressed(cache_npz, **out)
    print(f"Hierarchy done in {time.time() - t0:.1f}s -> {cache_npz}", flush=True)
    return out


def semdedup_same_mod_subjsafe(
    X_norm: np.ndarray,
    valid_mask: np.ndarray,
    c500: np.ndarray,
    dist500: np.ndarray,
    subjs: np.ndarray,
    colls: np.ndarray,
    mods: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """Leak-free same-modality-safe, subject-safe SemDeDup:
      Pass 1: EXACT pairwise dedup inside every (subject, modality) group (0 cluster-boundary leaks!).
      Pass 2: Cross-collection same-modality dedup within each c500 cluster on Pass-1 survivors.
    Farthest-from-centroid (largest dist500) survives in both passes.
    """
    keep = valid_mask.copy()
    n_same_s = n_cross_c = n_saved_diff_s = 0

    # Pass 1: exact within-(subject, modality) dedup — eliminates all c500 Voronoi boundary leaks
    by_sm: dict[tuple[str, str], list[int]] = {}
    by_s: dict[str, list[int]] = {}
    for idx_i in np.where(valid_mask)[0]:
        s_i, m_i = subjs[idx_i], mods[idx_i]
        by_sm.setdefault((s_i, m_i), []).append(int(idx_i))
        by_s.setdefault(s_i, []).append(int(idx_i))

    for grp in by_sm.values():
        if len(grp) <= 1:
            continue
        idx = np.asarray(grp, dtype=np.int64)
        order = idx[np.argsort(-dist500[idx], kind="mergesort")]
        Xo = X_norm[order]
        S = Xo @ Xo.T
        local_keep = np.ones(len(order), dtype=bool)
        for i in range(len(order)):
            if not local_keep[i]:
                continue
            hits = np.where((S[i, i + 1 :] >= eps) & local_keep[i + 1 :])[0] + (i + 1)
            if len(hits):
                local_keep[hits] = False
                n_same_s += int(len(hits))
        keep[order[~local_keep]] = False

    # Exact count of unique same-subject scans protected from a different-modality partner at cos >= eps
    n_saved_diff_mod_unique = 0
    for grp in by_s.values():
        if len(grp) <= 1:
            continue
        idx = np.asarray(grp, dtype=np.int64)
        m_grp = mods[idx]
        if np.all(m_grp == m_grp[0]):
            continue
        Xg = X_norm[idx]
        S = Xg @ Xg.T
        diff_m = m_grp[:, None] != m_grp[None, :]
        n_saved_diff_mod_unique += int(((S >= eps) & diff_m).any(axis=1).sum())

    # Pass 2: cross-collection dedup on Pass-1 survivors within each c500 cluster
    for cid in np.unique(c500[keep]):
        idx = np.where((c500 == cid) & keep)[0]
        if len(idx) <= 1:
            continue
        order = idx[np.argsort(-dist500[idx], kind="mergesort")]
        Xo = X_norm[order]
        S = Xo @ Xo.T
        c_ord = colls[order]
        m_ord = mods[order]
        local_keep = np.ones(len(order), dtype=bool)
        for i in range(len(order)):
            if not local_keep[i]:
                continue
            hits = np.where((S[i, i + 1 :] >= eps) & local_keep[i + 1 :])[0] + (i + 1)
            for j in hits:
                if m_ord[j] != m_ord[i]:
                    continue
                if c_ord[j] != c_ord[i]:
                    local_keep[j] = False
                    n_cross_c += 1
                else:
                    n_saved_diff_s += 1
        keep[order[~local_keep]] = False

    stats = {
        "kept": int(keep.sum()),
        "dropped_total": int(len(keep) - keep.sum()),
        "dropped_blank": int((~valid_mask).sum()),
        "dropped_same_subj": n_same_s,
        "dropped_cross_coll": n_cross_c,
        "saved_diff_subj": n_saved_diff_s,
        "saved_diff_mod_gdist_guard": n_saved_diff_mod_unique,
    }
    return keep, stats


def compute_t1lock_hier25(
    sub_df: pd.DataFrame,
    c50: np.ndarray,
    c500: np.ndarray,
    c5000: np.ndarray,
    alpha: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (w_hier25, w_t1lock_h25, w_r22_base) all aligned to sub_df."""
    s_series = sub_df["subj_key"]
    counts = s_series.groupby(s_series).transform("count").to_numpy(dtype=np.float64)
    w_r22 = 4.0 * np.tanh(counts / 4.0) / counts
    w_r22 = np.where(sub_df["mod"].to_numpy() == "T1c", w_r22 * 3.0, w_r22)

    tmp = pd.DataFrame({"l1": c50, "l2": c500, "l3": c5000})
    n_l1 = tmp["l1"].nunique()
    l2_per_l1 = tmp.groupby("l1")["l2"].transform("nunique").to_numpy(dtype=np.float64)
    l3_per_l2 = tmp.groupby(["l1", "l2"])["l3"].transform("nunique").to_numpy(dtype=np.float64)
    n_in_l3 = tmp.groupby(["l1", "l2", "l3"])["l3"].transform("count").to_numpy(dtype=np.float64)
    p_hier = 1.0 / (n_l1 * l2_per_l1 * l3_per_l2 * n_in_l3)
    p_hier /= p_hier.mean()

    w_h25 = p_hier ** alpha
    w_h25 /= w_h25.mean()

    # T1w-locked: rescale ONLY T1w scans so total T1w sampling share matches ss_v2 (under r22 base weights),
    # while FLAIR / T1c / clinical clusters keep their full alpha=0.25 hierarchical lift!
    w_t1lock = w_h25.copy()
    is_t1w = sub_df["mod"].to_numpy() == "T1w"
    if is_t1w.any():
        base_t1w = w_r22[is_t1w].sum() / w_r22.sum()
        # solve scale factor s for T1w so (s * sum_t1w) / (s * sum_t1w + sum_other) = base_t1w
        sum_t1w = (w_r22[is_t1w] * w_h25[is_t1w]).sum()
        sum_other = (w_r22[~is_t1w] * w_h25[~is_t1w]).sum()
        if sum_t1w > 0 and sum_other > 0:
            s = (base_t1w / (1.0 - base_t1w)) * (sum_other / sum_t1w)
            w_t1lock[is_t1w] *= s
    w_t1lock /= w_t1lock.mean()
    return w_h25, w_t1lock, w_r22


def sampler_summary(df: pd.DataFrame, mask: np.ndarray, extra_w: np.ndarray | None = None) -> dict[str, float]:
    sub = df[mask]
    counts = sub.groupby("subj_key")["subj_key"].transform("count").to_numpy(dtype=np.float64)
    w = 4.0 * np.tanh(counts / 4.0) / counts
    w = np.where(sub["mod"].to_numpy() == "T1c", w * 3.0, w)
    if extra_w is not None:
        w = w * extra_w
    w /= w.sum()
    ws = pd.Series(w).groupby(sub["subj_key"].values).sum().to_numpy()
    mods = sub["mod"].to_numpy()
    return {
        "kept": len(sub),
        "eff_subj": 1.0 / float(np.sum(ws ** 2)),
        "n_eff": 1.0 / float(np.sum(w ** 2)),
        "T1w_pct": float(w[mods == "T1w"].sum() * 100),
        "FLAIR_pct": float(w[mods == "FLAIR"].sum() * 100),
        "T1c_pct": float(w[mods == "T1c"].sum() * 100),
        "dwi_pct": float(w[mods == "dwi"].sum() * 100),
    }


def eval_neighbor_audit(
    X_fomo: np.ndarray,
    X_eval: np.ndarray,
    eval_tasks: np.ndarray,
    recipes: dict[str, np.ndarray],
) -> list[str]:
    """Compute scale-invariant top-0.5% nearest-neighbor mass ratio vs r22_base across all 11 Open Eval tasks."""
    rng = np.random.default_rng(0)
    task_idx: dict[str, np.ndarray] = {}
    for t in sorted(np.unique(eval_tasks)):
        idx = np.where(eval_tasks == t)[0]
        if len(idx) > 150:
            idx = rng.choice(idx, 150, replace=False)
        task_idx[t] = idx
    all_idx = np.concatenate(list(task_idx.values()))
    Q = X_eval[all_idx].astype(np.float32)

    rnames = list(recipes.keys())
    W_mat = np.stack([recipes[k] for k in rnames], axis=1).astype(np.float64)
    k_top = max(50, int(0.005 * len(X_fomo)))  # top 0.5% closest neighbors per eval scan (scale-invariant!)

    # Compute exact top-k indices per query in chunks
    M = len(Q)
    top_sims = np.full((M, k_top), -2.0, dtype=np.float32)
    top_ids = np.zeros((M, k_top), dtype=np.int32)
    B = 25000
    for s in range(0, len(X_fomo), B):
        e = min(s + B, len(X_fomo))
        sim = Q @ X_fomo[s:e].T  # (M, B)
        # take top k_top from this chunk and merge
        kb = min(k_top, e - s)
        part = np.argpartition(sim, -kb, axis=1)[:, -kb:]
        p_sims = np.take_along_axis(sim, part, axis=1)
        p_ids = (part + s).astype(np.int32)
        cat_s = np.concatenate([top_sims, p_sims], axis=1)
        cat_i = np.concatenate([top_ids, p_ids], axis=1)
        keep = np.argpartition(cat_s, -k_top, axis=1)[:, -k_top:]
        top_sims = np.take_along_axis(cat_s, keep, axis=1)
        top_ids = np.take_along_axis(cat_i, keep, axis=1)

    # Sum recipe weights over each eval scan's top-0.5% neighborhood
    # mass[q, r] = sum_{j in top_ids[q]} W_mat[j, r]
    mass = np.zeros((M, len(rnames)), dtype=np.float64)
    for r_i in range(len(rnames)):
        mass[:, r_i] = W_mat[top_ids, r_i].sum(axis=1)

    lines = [f"=== OPEN EVAL TOP-0.5% ({k_top} NN) NEIGHBOR MASS RATIO vs {rnames[0]} ==="]
    lines.append(f"{'Task':22s} | " + " | ".join(f"{r:11s}" for r in rnames[1:]))
    off = 0
    for t, idx in task_idx.items():
        k = len(idx)
        m = mass[off : off + k].mean(axis=0)
        off += k
        lines.append(f"{t:22s} | " + " | ".join(f"{m[i]/max(m[0], 1e-12):10.2f}x" for i in range(1, len(rnames))))
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["audit", "build"], required=True)
    ap.add_argument("--work-dir", default="/workspace/v2_curate")
    ap.add_argument("--eps", type=float, default=None, help="Chosen threshold for --mode build (or audit ref)")
    ap.add_argument("--alpha", type=float, default=0.25)
    ap.add_argument("--hf-repo", default="")
    ap.add_argument("--hf-prefix", default="v2_vitl_curate")
    args = ap.parse_args()

    wd = Path(args.work_dir)
    E_f = np.load(wd / "fomo_vitl_embeddings.npy").astype(np.float32)
    meta_f = pd.read_parquet(wd / "fomo_vitl_meta.parquet")
    paths = meta_f["path"].tolist()
    subj_keys, _ = subject_counts(paths)
    meta_f["subj_key"] = subj_keys
    meta_f["coll"] = [collection_of(p) for p in paths]
    meta_f["mod"] = [modality_family_of(p) for p in paths]

    valid_mask = (~meta_f["is_blank"].to_numpy(dtype=bool)) & (meta_f["emb_norm"].to_numpy() > 1e-6)
    mu = E_f[valid_mask].mean(axis=0, keepdims=True)
    X_f = E_f - mu
    X_f /= np.maximum(np.linalg.norm(X_f, axis=1, keepdims=True), 1e-8)

    hier = compute_hierarchy(X_f, valid_mask, wd / "vitl_clusters.npz")
    c50, c500, c5000, d500 = hier["cluster_50"], hier["cluster_500"], hier["cluster_5000"], hier["dist_to_centroid_500"]
    subjs = meta_f["subj_key"].to_numpy()
    colls = meta_f["coll"].to_numpy()
    mods = meta_f["mod"].to_numpy()

    if args.mode == "audit":
        lines: list[str] = []
        lines.append(f"ViT-L/8 Embedding Audit — N={len(meta_f):,} | valid={valid_mask.sum():,} | blank_dropped={(~valid_mask).sum()}")
        lines.append("(Policy: NO R2>0.92 filter; keeping all 32 high-R2 T1w scans; same-modality-safe + subject-safe SemDeDup)")

        # Quick gdist cross-modality vs same-modality cosine check (random sample of 20k same-subject pairs)
        rng = np.random.default_rng(42)
        by_s: dict[str, list[int]] = {}
        for i, s in enumerate(subjs):
            if valid_mask[i]:
                by_s.setdefault(s, []).append(i)
        multi = [v for v in by_s.values() if len(v) >= 2]
        same_m_cos, diff_m_cos = [], []
        for _ in range(min(30000, len(multi) * 2)):
            grp = multi[int(rng.integers(len(multi)))]
            a, b = rng.choice(grp, size=2, replace=False)
            c = float(np.dot(X_f[a], X_f[b]))
            if mods[a] == mods[b]:
                same_m_cos.append(c)
            else:
                diff_m_cos.append(c)
        if same_m_cos and diff_m_cos:
            qs = np.quantile(same_m_cos, [0.5, 0.9, 0.95, 0.99])
            qd = np.quantile(diff_m_cos, [0.5, 0.9, 0.95, 0.99])
            lines.append(f"\nSame-subject SAME-mod cosine quantiles (p50/p90/p95/p99): {qs[0]:.3f} / {qs[1]:.3f} / {qs[2]:.3f} / {qs[3]:.3f}")
            lines.append(f"Same-subject DIFF-mod cosine quantiles (p50/p90/p95/p99): {qd[0]:.3f} / {qd[1]:.3f} / {qd[2]:.3f} / {qd[3]:.3f}")

        lines.append("\n=== LEAK-FREE SAME-MODALITY-SAFE SEMDEDUP SWEEP ===")
        lines.append(f"{'eps':6s} | {'kept':7s} | {'drop%':6s} | {'same_s':7s} | {'cross_c':7s} | {'guard_img':9s} | {'eff_subj':8s} | {'n_eff':7s} | {'T1w%':5s} {'FLR%':5s} {'T1c%':5s}")
        sweep_masks: dict[float, np.ndarray] = {}
        for eps in [0.995, 0.992, 0.990, 0.988, 0.985, 0.980, 0.975]:
            k_mask, st = semdedup_same_mod_subjsafe(X_f, valid_mask, c500, d500, subjs, colls, mods, eps)
            sweep_masks[eps] = k_mask
            ss = sampler_summary(meta_f, k_mask)
            drop_pct = st["dropped_total"] / len(meta_f) * 100
            lines.append(
                f"{eps:6.3f} | {st['kept']:7d} | {drop_pct:5.1f}% | {st['dropped_same_subj']:7d} | {st['dropped_cross_coll']:7d} | "
                f"{st['saved_diff_mod_gdist_guard']:9d} | {ss['eff_subj']:8.0f} | {ss['n_eff']:7.0f} | "
                f"{ss['T1w_pct']:5.1f} {ss['FLAIR_pct']:5.1f} {ss['T1c_pct']:5.2f}"
            )

        # Pick reference eps closest to ~22% dropped (unless --eps specified)
        ref_eps = args.eps if args.eps is not None else min(
            sweep_masks.keys(), key=lambda e: abs((1.0 - sweep_masks[e].mean()) - 0.22)
        )
        ref_mask = sweep_masks[ref_eps]
        sub_df = meta_f[ref_mask].reset_index(drop=True)
        w_h25, w_t1lock, w_r22_sub = compute_t1lock_hier25(
            sub_df, c50[ref_mask], c500[ref_mask], c5000[ref_mask], alpha=args.alpha
        )
        ss_h25 = sampler_summary(meta_f, ref_mask, w_h25)
        ss_t1l = sampler_summary(meta_f, ref_mask, w_t1lock)
        lines.append(f"\n=== REFERENCE eps={ref_eps:.3f} (kept={ref_mask.sum():,}, drop={(1-ref_mask.mean())*100:.1f}%) ===")
        lines.append(f"  hier25_v2    : eff_subj={ss_h25['eff_subj']:.0f} n_eff={ss_h25['n_eff']:.0f} T1w={ss_h25['T1w_pct']:.1f}% FLAIR={ss_h25['FLAIR_pct']:.1f}% T1c={ss_h25['T1c_pct']:.2f}%")
        lines.append(f"  t1lock_h25_v2: eff_subj={ss_t1l['eff_subj']:.0f} n_eff={ss_t1l['n_eff']:.0f} T1w={ss_t1l['T1w_pct']:.1f}% FLAIR={ss_t1l['FLAIR_pct']:.1f}% T1c={ss_t1l['T1c_pct']:.2f}%")
        lines.append(f"  t1lock raw w : min={w_t1lock.min():.3f} p10={np.quantile(w_t1lock,0.1):.3f} med={np.median(w_t1lock):.3f} p90={np.quantile(w_t1lock,0.9):.3f} max={w_t1lock.max():.3f}")

        if (wd / "eval_vitl_embeddings.npy").exists():
            E_e = np.load(wd / "eval_vitl_embeddings.npy").astype(np.float32) - mu
            X_e = E_e / np.maximum(np.linalg.norm(E_e, axis=1, keepdims=True), 1e-8)
            meta_e = pd.read_parquet(wd / "eval_vitl_meta.parquet")

            c_all = meta_f.groupby("subj_key")["subj_key"].transform("count").to_numpy(dtype=np.float64)
            w_base = 4.0 * np.tanh(c_all / 4.0) / c_all
            w_base = np.where(mods == "T1c", w_base * 3.0, w_base)
            w_base /= w_base.sum()

            def _vec_for(eps_val: float, use_t1lock: bool = False):
                m_e = sweep_masks[eps_val]
                sd_e = meta_f[m_e].reset_index(drop=True)
                _, w_t1, w_r22_e = compute_t1lock_hier25(sd_e, c50[m_e], c500[m_e], c5000[m_e], alpha=args.alpha)
                w = (w_r22_e * w_t1) if use_t1lock else w_r22_e
                w = w / w.sum()
                out = np.zeros(len(meta_f), dtype=np.float64)
                out[m_e] = w
                return out

            recipes = {
                "r22_base": w_base,
                "ss_0.992": _vec_for(0.992, False),
                "ss_0.990": _vec_for(0.990, False),
                "ss_0.985": _vec_for(0.985, False),
                "t1l_0.990": _vec_for(0.990, True),
                "t1l_0.985": _vec_for(0.985, True),
            }
            lines.append("")
            lines.extend(eval_neighbor_audit(X_f, X_e, meta_e["task"].to_numpy(), recipes))

        report = "\n".join(lines) + "\n"
        (wd / "audit_report.txt").write_text(report)
        print(report, flush=True)
    else:
        if args.eps is None:
            raise SystemExit("ERROR: --eps is required for --mode build")
        k_mask, st = semdedup_same_mod_subjsafe(X_f, valid_mask, c500, d500, subjs, colls, mods, args.eps)
        sub_df = meta_f[k_mask].reset_index(drop=True)
        _, w_t1lock, _ = compute_t1lock_hier25(
            sub_df, c50[k_mask], c500[k_mask], c5000[k_mask], alpha=args.alpha
        )
        assert np.all(np.isfinite(w_t1lock)) and np.all(w_t1lock > 0)

        out_list = wd / "fomo300k_ss_v2.txt"
        out_tsv = wd / "fomo300k_t1lock_h25_v2.tsv"
        out_list.write_text("\n".join(sub_df["path"].tolist()) + "\n")
        pd.DataFrame({"path": sub_df["path"].values, "weight": np.round(w_t1lock, 6)}).to_csv(
            out_tsv, sep="\t", index=False
        )
        ss_plain = sampler_summary(meta_f, k_mask)
        ss_t1l = sampler_summary(meta_f, k_mask, w_t1lock)
        print(f"BUILT v2 curation at eps={args.eps:.4f}: kept={st['kept']:,} ({(1-k_mask.mean())*100:.1f}% dropped; blank={st['dropped_blank']}, same_s={st['dropped_same_subj']:,}, cross_c={st['dropped_cross_coll']:,}, guard_mod={st['saved_diff_mod_gdist_guard']:,})")
        print(f"  {out_list} ({out_list.stat().st_size/1e6:.2f} MB) | eff_subj={ss_plain['eff_subj']:.0f} n_eff={ss_plain['n_eff']:.0f} T1w={ss_plain['T1w_pct']:.1f}% T1c={ss_plain['T1c_pct']:.2f}%")
        print(f"  {out_tsv} ({out_tsv.stat().st_size/1e6:.2f} MB) | eff_subj={ss_t1l['eff_subj']:.0f} n_eff={ss_t1l['n_eff']:.0f} T1w={ss_t1l['T1w_pct']:.1f}% FLAIR={ss_t1l['FLAIR_pct']:.1f}% T1c={ss_t1l['T1c_pct']:.2f}%")

    if args.hf_repo:
        tok = os.environ.get("HF_WRITE_TOKEN") or os.environ.get("HF_TOKEN")
        if tok:
            from huggingface_hub import HfApi
            api = HfApi(token=tok)
            to_up = (
                ["audit_report.txt", "fomo_vitl_embeddings.npy", "fomo_vitl_meta.parquet", "eval_vitl_embeddings.npy", "eval_vitl_meta.parquet"]
                if args.mode == "audit"
                else ["fomo300k_ss_v2.txt", "fomo300k_t1lock_h25_v2.tsv"]
            )
            for fname in to_up:
                fp = wd / fname
                if fp.exists():
                    api.upload_file(
                        path_or_fileobj=str(fp),
                        path_in_repo=f"{args.hf_prefix}/{fname}",
                        repo_id=args.hf_repo,
                        repo_type="dataset",
                        commit_message=f"{args.hf_prefix}: upload {fname}",
                    )
                    print(f"Uploaded {fname} -> hf://datasets/{args.hf_repo}/{args.hf_prefix}/{fname}", flush=True)


if __name__ == "__main__":
    main()
