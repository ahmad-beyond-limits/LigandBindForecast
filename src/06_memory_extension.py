"""Extension Research Pipeline:
  Title: Beyond Static Snapshots: Quantifying the Predictive Value of Molecular Memory
         in Protein-Ligand Binding

Runs strictly as an extension in artifacts/extension/ (never modifies existing outputs).

Experiments:
  A. Representation-completeness ladder (L1..L5, pose-free vs crystal-pose-aware):
     Tests whether movement history compensates for incomplete structural information.
  B. State-dependent predictive memory across pre-specified molecular strata:
     - Distance-to-pocket zones: far (>15 A), approach (8-15 A), vestibule (4-8 A), near (<4 A)
     - Protein pocket conformation tertiles (pocket heavy-atom RMSD to 3PTB: low/mid/high)
     - Pocket contact count bins: 0, 1-3, >=4
  C. Horizon x History temporal-scale sweep:
     horizons = [2, 5, 10, 20] ns  x  histories = [0.5, 1.0, 2.0] ns
     evaluated at L1 (distance only) and L4 (rich pose-free + pocket conformation).

All models use calibrated (unweighted) LightGBM with 5-fold StratifiedGroupKFold
on the 50 I<id> starting-condition groups, proper scoring (log loss, Brier),
and 2,000-resample cluster bootstrap 95% CIs over whole groups.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold


def load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_lgbm_cal(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> lgb.LGBMClassifier:
    m = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )
    m.fit(X_tr, y_tr)
    return m


def pointwise_logloss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    pc = np.clip(p.astype(np.float64), 1e-6, 1.0 - 1e-6)
    yt = y.astype(np.float64)
    return -(yt * np.log(pc) + (1.0 - yt) * np.log(1.0 - pc))


def cluster_boot_mean_diff(ll_snap: np.ndarray, ll_hist: np.ndarray,
                           group_ids: np.ndarray, n_boot: int = 2000,
                           seed: int = 42) -> dict:
    """Bootstrap CI for mean(ll_snap - ll_hist) resampling whole I<id> groups.
    Positive value means history REDUCES log loss (i.e., history improves prediction).
    """
    diff = ll_snap - ll_hist
    uniq_g = np.unique(group_ids)
    n_g = len(uniq_g)
    if n_g == 0 or len(diff) == 0:
        return {"mean_delta_ll": np.nan, "ci_lo": np.nan, "ci_hi": np.nan, "p_two_sided": np.nan, "n_groups": 0, "n_frames": 0}

    # Exact weighted sum/count per group for fast vectorized cluster bootstrap
    g_sum = np.array([diff[group_ids == g].sum() for g in uniq_g], dtype=np.float64)
    g_cnt = np.array([(group_ids == g).sum() for g in uniq_g], dtype=np.float64)
    obs = float(g_sum.sum() / g_cnt.sum())

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_g, size=(n_boot, n_g))
    boot_means = g_sum[idx].sum(axis=1) / g_cnt[idx].sum(axis=1)
    lo = float(np.percentile(boot_means, 2.5))
    hi = float(np.percentile(boot_means, 97.5))
    p = float(2.0 * min(np.mean(boot_means <= 0.0), np.mean(boot_means >= 0.0)))
    p = min(1.0, p)
    return {
        "mean_delta_ll": obs,
        "ci_lo": lo,
        "ci_hi": hi,
        "p_two_sided": p,
        "n_groups": int(n_g),
        "n_frames": int(len(diff)),
    }


def linear_slope_batch(y_win: np.ndarray) -> np.ndarray:
    w = y_win.shape[1]
    x = np.arange(w, dtype=np.float32)
    xc = x - x.mean()
    denom = float(np.sum(xc * xc))
    yc = y_win - y_win.mean(axis=1, keepdims=True)
    return (yc @ xc) / denom


def extract_level_history(
    level: str,
    idx_elig: np.ndarray,
    hist_frames: int,
    rc: dict,
    shuffle_past: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """History features strictly matching the information available at each representation level."""
    h = hist_frames - 1
    n = len(idx_elig)
    w_idx = idx_elig[:, None] - np.arange(h, -1, -1)[None, :]
    if shuffle_past:
        assert rng is not None
        for row in range(n):
            perm = rng.permutation(h)
            w_idx[row, :h] = w_idx[row, perm]

    d_win = rc["dist_p"][w_idx]
    cols = [
        d_win[:, -1] - d_win[:, 0],          # d_net
        d_win[:, -1] - d_win[:, h // 2],     # d_half
        linear_slope_batch(d_win),           # d_slope
        d_win.mean(axis=1),                  # d_mean
        d_win.std(axis=1),                   # d_std
    ]

    if level in ("L2_dist_orient", "L5_full_with_crystal_rmsd"):
        ax_win = rc["axis_cos"][w_idx]
        pl_win = rc["plane_cos"][w_idx]
        cols += [
            ax_win[:, -1] - ax_win[:, 0],
            np.sum(np.abs(np.diff(ax_win, axis=1)), axis=1),
            pl_win[:, -1] - pl_win[:, 0],
        ]

    if level in ("L2_dist_orient", "L3_geom_contacts_posefree", "L4_plus_pocket_conf_posefree", "L5_full_with_crystal_rmsd"):
        com_win = rc["lig_unwrapped"][w_idx]
        net_disp = np.linalg.norm(com_win[:, -1, :] - com_win[:, 0, :], axis=1)
        path_len = np.sum(np.linalg.norm(np.diff(com_win, axis=1), axis=2), axis=1)
        cols += [net_disp, path_len, net_disp / (path_len + 1e-6)]

    if level in ("L3_geom_contacts_posefree", "L4_plus_pocket_conf_posefree", "L5_full_with_crystal_rmsd"):
        cp_win = rc["c_pocket_cnt"][w_idx]
        ct_win = rc["c_total_cnt"][w_idx]
        prev_bin = rc["c_pocket_bin"][w_idx[:, 0]]
        curr_bin = rc["c_pocket_bin"][w_idx[:, -1]]
        cols += [
            cp_win[:, -1] - cp_win[:, 0],
            ct_win[:, -1] - ct_win[:, 0],
            np.sum((curr_bin > 0) & (prev_bin == 0), axis=1).astype(np.float32),
            np.sum((curr_bin == 0) & (prev_bin > 0), axis=1).astype(np.float32),
        ]

    if level in ("L4_plus_pocket_conf_posefree", "L5_full_with_crystal_rmsd"):
        # Pocket conformation history: pocket heavy RMSD change/slope + pocket Rg change
        ph_win = rc["pocket_conf"][w_idx, 1]
        rg_win = rc["pocket_conf"][w_idx, 3]
        cols += [
            ph_win[:, -1] - ph_win[:, 0],
            linear_slope_batch(ph_win),
            rg_win[:, -1] - rg_win[:, 0],
        ]

    if level == "L5_full_with_crystal_rmsd":
        r_win = rc["rmsd"][w_idx]
        cols += [
            r_win[:, -1] - r_win[:, 0],
            linear_slope_batch(r_win),
        ]

    return np.column_stack(cols).astype(np.float32)


def extract_level_snapshot(level: str, idx_elig: np.ndarray, rc: dict) -> np.ndarray:
    cols = [rc["dist_p"][idx_elig]]
    if level == "L1_distance":
        return np.column_stack(cols).astype(np.float32)
    if level == "L2_dist_orient":
        cols += [
            rc["lig_com"][idx_elig, 0], rc["lig_com"][idx_elig, 1], rc["lig_com"][idx_elig, 2],
            rc["axis_cos"][idx_elig], rc["plane_cos"][idx_elig],
        ]
        return np.column_stack(cols).astype(np.float32)
    # L3+: pose-free coordinates + contacts (NO crystal ligand RMSD, NO crystal ligand axis/plane!)
    cols += [
        rc["lig_com"][idx_elig, 0], rc["lig_com"][idx_elig, 1], rc["lig_com"][idx_elig, 2],
        rc["c_pocket_cnt"][idx_elig], rc["c_total_cnt"][idx_elig], rc["min_prot_dist"][idx_elig],
    ]
    base = np.column_stack(cols).astype(np.float32)
    if level == "L3_geom_contacts_posefree":
        return np.hstack([base, rc["c_pocket_bin"][idx_elig]])
    if level == "L4_plus_pocket_conf_posefree":
        return np.hstack([base, rc["c_pocket_bin"][idx_elig], rc["pocket_conf"][idx_elig]])
    if level == "L5_full_with_crystal_rmsd":
        extra = np.column_stack([
            rc["axis_cos"][idx_elig], rc["plane_cos"][idx_elig], rc["rmsd"][idx_elig],
        ]).astype(np.float32)
        return np.hstack([base, rc["c_pocket_bin"][idx_elig], rc["pocket_conf"][idx_elig], extra])
    raise ValueError(level)


def run_cv_oof(X: np.ndarray, y: np.ndarray, tid_all: np.ndarray,
               meta_df: pd.DataFrame, n_folds: int, seed: int) -> np.ndarray:
    oof = np.zeros(len(y), dtype=np.float32)
    for fi in range(n_folds):
        tr_t = meta_df[meta_df["fold"] != fi]["traj_idx"].values
        te_t = meta_df[meta_df["fold"] == fi]["traj_idx"].values
        tr_m = np.isin(tid_all, tr_t)
        te_m = np.isin(tid_all, te_t)
        mdl = fit_lgbm_cal(X[tr_m], y[tr_m], seed=seed + fi)
        oof[te_m] = mdl.predict_proba(X[te_m])[:, 1]
    return oof


def main():
    m02 = load_mod("src/02_features_and_models.py", "m02")
    cfg = m02.load_config()
    p_cfg = cfg["protocol_from_experiment_md"]
    art = Path(cfg["paths"]["artifacts_dir"])
    ext_dir = art / "extension"
    fig_dir = ext_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = art / "cache"
    pocket_cache = ext_dir / "pocket_conf"

    with open(art / "atom_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
    with open(ext_dir / "pocket_conf_meta.json", "r", encoding="utf-8") as f:
        pc_meta = json.load(f)
    q33 = float(pc_meta["pocket_heavy_rmsd_quantiles_A"]["q33"])
    q67 = float(pc_meta["pocket_heavy_rmsd_quantiles_A"]["q67"])

    role_to_slot = {r: i for i, r in enumerate(mapping["benzamidine"]["canonical_roles"])}
    ref_ben_a = np.load(art / "reference_geom.npz")["ref_ben_a"]
    pocket_pos = m02.derive_pocket_residue_positions(Path(cfg["paths"]["reference_pdb"]), mapping, cutoff_a=6.0)

    manifest = pd.read_csv(art / "manifest.csv")
    manifest = manifest[manifest["duplicate_of"].isna() | (manifest["duplicate_of"] == "")].copy().reset_index(drop=True)
    dt_ns = float(manifest["dt_ns"].median())
    contact_cutoff = float(p_cfg["contact_cutoff_angstrom"])
    criterion = "rmsd_9heavy_sym"
    thr_rmsd = float(p_cfg["binding_rmsd_threshold_angstrom"])
    n_folds = int(p_cfg["n_cv_folds"])
    n_boot = int(p_cfg["n_bootstrap"])
    seed = int(p_cfg["random_seed"])

    print("Loading cached trajectories + pocket conformations...", flush=True)
    raw_cache = []
    for _, row in manifest.iterrows():
        tid = row["traj_id"]
        npz = np.load(cache_dir / f"{tid}.npz")
        pconf = np.load(pocket_cache / f"{tid}.npy")
        is_bound = int(row[f"bound_{criterion}"])
        tbind_idx = int(np.where(npz[criterion] < thr_rmsd)[0][0]) if is_bound == 1 else -1
        axis_cos, plane_cos = m02.compute_orientation(npz["aligned_lig_a"], ref_ben_a, role_to_slot)
        min_res_d = npz["min_res_dist_a"]
        c_pocket_bin = (min_res_d[:, pocket_pos] <= contact_cutoff).astype(np.float32)
        raw_cache.append({
            "traj_id": tid,
            "group_prefix": row["group_prefix"],
            "is_bound": is_bound,
            "tbind_idx": tbind_idx,
            "times": npz["times_ns"],
            "dist_p": npz["dist_pocket_a"],
            "lig_com": npz["lig_com_a"],
            "lig_unwrapped": npz["lig_unwrapped_a"],
            "rmsd": npz[criterion],
            "axis_cos": axis_cos,
            "plane_cos": plane_cos,
            "c_pocket_bin": c_pocket_bin,
            "c_pocket_cnt": c_pocket_bin.sum(axis=1),
            "c_total_cnt": (min_res_d <= contact_cutoff).sum(axis=1).astype(np.float32),
            "min_prot_dist": min_res_d.min(axis=1),
            "pocket_conf": pconf,
        })

    def build_dataset_index(h_ns: float, horizon_ns: float):
        h_frames = int(round(h_ns / dt_ns)) + 1
        hor_frames = int(round(horizon_ns / dt_ns))
        m_rows, elig_list, y_l, tid_l, g_l = [], [], [], [], []
        for rc in raw_cache:
            n_f = len(rc["times"])
            max_e = n_f - 1 - hor_frames
            end_e = min(max_e, rc["tbind_idx"] - 1) if rc["is_bound"] == 1 else max_e
            start_e = h_frames - 1
            if end_e < start_e:
                continue
            idx = np.arange(start_e, end_e + 1, dtype=int)
            y = ((idx < rc["tbind_idx"]) & (rc["tbind_idx"] <= idx + hor_frames)).astype(np.int8) if rc["is_bound"] == 1 else np.zeros(len(idx), dtype=np.int8)
            ti = len(m_rows)
            m_rows.append({"traj_idx": ti, "traj_id": rc["traj_id"], "group_prefix": rc["group_prefix"], "is_bound": rc["is_bound"]})
            elig_list.append((rc, idx))
            y_l.append(y)
            tid_l.append(np.full(len(idx), ti, dtype=np.int32))
            g_l.append(np.full(len(idx), rc["group_prefix"], dtype=object))
        mdf = pd.DataFrame(m_rows)
        sgkf = StratifiedGroupKFold(n_splits=n_folds)
        folds = np.zeros(len(mdf), dtype=int)
        for fi, (_, va) in enumerate(sgkf.split(mdf, mdf["is_bound"], mdf["group_prefix"])):
            folds[va] = fi
        mdf["fold"] = folds
        return h_frames, mdf, elig_list, np.concatenate(y_l), np.concatenate(tid_l), np.concatenate(g_l)

    # ============================================================
    # EXPERIMENT A: REPRESENTATION-COMPLETENESS LADDER (H=2, T=10)
    # ============================================================
    print("\n=== EXPERIMENT A: REPRESENTATION-COMPLETENESS LADDER (H=2.0 ns, T=10.0 ns) ===", flush=True)
    h_frames, mdf, elig_list, y_all, tid_all, grp_all = build_dataset_index(2.0, 10.0)
    dist_all = np.concatenate([rc["dist_p"][idx] for rc, idx in elig_list])
    ph_all = np.concatenate([rc["pocket_conf"][idx, 1] for rc, idx in elig_list])
    cp_all = np.concatenate([rc["c_pocket_cnt"][idx] for rc, idx in elig_list])

    levels = [
        "L1_distance",
        "L2_dist_orient",
        "L3_geom_contacts_posefree",
        "L4_plus_pocket_conf_posefree",
        "L5_full_with_crystal_rmsd",
    ]
    rng = np.random.default_rng(seed)
    ladder_rows = []
    oof_store = {}

    for lv in levels:
        X_s = np.vstack([extract_level_snapshot(lv, idx, rc) for rc, idx in elig_list])
        X_h_only = np.vstack([extract_level_history(lv, idx, h_frames, rc, shuffle_past=False) for rc, idx in elig_list])
        X_d_only = np.vstack([extract_level_history(lv, idx, h_frames, rc, shuffle_past=True, rng=rng) for rc, idx in elig_list])
        X_sh = np.hstack([X_s, X_h_only])
        X_sd = np.hstack([X_s, X_d_only])

        p_s = run_cv_oof(X_s, y_all, tid_all, mdf, n_folds, seed)
        p_sh = run_cv_oof(X_sh, y_all, tid_all, mdf, n_folds, seed)
        p_sd = run_cv_oof(X_sd, y_all, tid_all, mdf, n_folds, seed)
        oof_store[lv] = {"snap": p_s, "hist": p_sh, "shuf": p_sd}

        ll_s = pointwise_logloss(y_all, p_s)
        ll_sh = pointwise_logloss(y_all, p_sh)
        ll_sd = pointwise_logloss(y_all, p_sd)

        boot_sh = cluster_boot_mean_diff(ll_s, ll_sh, grp_all, n_boot=n_boot, seed=seed)
        boot_sd = cluster_boot_mean_diff(ll_s, ll_sd, grp_all, n_boot=n_boot, seed=seed)
        boot_ord = cluster_boot_mean_diff(ll_sd, ll_sh, grp_all, n_boot=n_boot, seed=seed)

        row = {
            "level": lv,
            "n_feat_snap": int(X_s.shape[1]),
            "n_feat_hist_added": int(X_h_only.shape[1]),
            "ll_snap": float(ll_s.mean()),
            "ll_hist": float(ll_sh.mean()),
            "ll_shuf": float(ll_sd.mean()),
            "brier_snap": float(brier_score_loss(y_all, p_s)),
            "brier_hist": float(brier_score_loss(y_all, p_sh)),
            "pr_auc_snap": float(average_precision_score(y_all, p_s)),
            "pr_auc_hist": float(average_precision_score(y_all, p_sh)),
            "roc_auc_snap": float(roc_auc_score(y_all, p_s)),
            "roc_auc_hist": float(roc_auc_score(y_all, p_sh)),
            "delta_ll_hist_vs_snap": boot_sh["mean_delta_ll"],
            "delta_ll_hist_ci_lo": boot_sh["ci_lo"],
            "delta_ll_hist_ci_hi": boot_sh["ci_hi"],
            "delta_ll_hist_p": boot_sh["p_two_sided"],
            "delta_ll_shuf_vs_snap": boot_sd["mean_delta_ll"],
            "delta_ll_shuf_ci_lo": boot_sd["ci_lo"],
            "delta_ll_shuf_ci_hi": boot_sd["ci_hi"],
            "delta_ll_ordered_vs_shuf": boot_ord["mean_delta_ll"],
            "delta_ll_ordered_vs_shuf_ci_lo": boot_ord["ci_lo"],
            "delta_ll_ordered_vs_shuf_ci_hi": boot_ord["ci_hi"],
        }
        ladder_rows.append(row)
        print(
            f"  {lv:30s} | LL snap={row['ll_snap']:.5f} hist={row['ll_hist']:.5f} | "
            f"dLL(S-H)={row['delta_ll_hist_vs_snap']:+.5f} [{row['delta_ll_hist_ci_lo']:+.5f}, {row['delta_ll_hist_ci_hi']:+.5f}] p={row['delta_ll_hist_p']:.3f} | "
            f"PR snap={row['pr_auc_snap']:.4f} hist={row['pr_auc_hist']:.4f}",
            flush=True,
        )

    ladder_df = pd.DataFrame(ladder_rows)
    ladder_df.to_csv(ext_dir / "representation_ladder.csv", index=False)

    # ============================================================
    # EXPERIMENT B: STATE-DEPENDENT PREDICTIVE MEMORY (Pre-Specified Strata)
    # ============================================================
    print("\n=== EXPERIMENT B: STATE-DEPENDENT MEMORY (Pre-Specified Strata) ===", flush=True)
    strata_defs = {
        "distance": [
            ("far_gt15A", dist_all > 15.0),
            ("approach_8_15A", (dist_all >= 8.0) & (dist_all <= 15.0)),
            ("vestibule_4_8A", (dist_all >= 4.0) & (dist_all < 8.0)),
            ("near_lt4A", dist_all < 4.0),
        ],
        "pocket_conformation": [
            (f"rigid_low_le{q33:.2f}A", ph_all <= q33),
            (f"mid_{q33:.2f}_{q67:.2f}A", (ph_all > q33) & (ph_all <= q67)),
            (f"flexible_high_gt{q67:.2f}A", ph_all > q67),
        ],
        "pocket_contacts": [
            ("contacts_0", cp_all == 0),
            ("contacts_1_3", (cp_all >= 1) & (cp_all <= 3)),
            ("contacts_ge4", cp_all >= 4),
        ],
    }

    state_rows = []
    for lv in ["L1_distance", "L3_geom_contacts_posefree", "L5_full_with_crystal_rmsd"]:
        ll_s = pointwise_logloss(y_all, oof_store[lv]["snap"])
        ll_h = pointwise_logloss(y_all, oof_store[lv]["hist"])
        for fam, s_list in strata_defs.items():
            for sname, mask in s_list:
                b = cluster_boot_mean_diff(ll_s[mask], ll_h[mask], grp_all[mask], n_boot=n_boot, seed=seed)
                pos_rate = float(y_all[mask].mean()) if mask.any() else np.nan
                state_rows.append({
                    "level": lv,
                    "stratum_family": fam,
                    "stratum": sname,
                    "n_frames": int(mask.sum()),
                    "n_pos": int(y_all[mask].sum()),
                    "pos_rate": pos_rate,
                    "ll_snap": float(ll_s[mask].mean()),
                    "ll_hist": float(ll_h[mask].mean()),
                    "delta_ll_snap_minus_hist": b["mean_delta_ll"],
                    "ci_lo": b["ci_lo"],
                    "ci_hi": b["ci_hi"],
                    "p_two_sided": b["p_two_sided"],
                })
                if lv in ("L1_distance", "L3_geom_contacts_posefree"):
                    print(f"  {lv:26s} | {fam:19s} | {sname:24s} | n={int(mask.sum()):6d} pos={int(y_all[mask].sum()):4d} | dLL={b['mean_delta_ll']:+.5f} [{b['ci_lo']:+.5f}, {b['ci_hi']:+.5f}]", flush=True)

    state_df = pd.DataFrame(state_rows)
    state_df.to_csv(ext_dir / "state_dependent_memory.csv", index=False)

    # ============================================================
    # EXPERIMENT C: HORIZON x HISTORY TEMPORAL-SCALE SWEEP
    # ============================================================
    print("\n=== EXPERIMENT C: HORIZON x HISTORY SWEEP (L1 vs L4 pose-free) ===", flush=True)
    horizons = [2.0, 5.0, 10.0, 20.0]
    histories = [0.5, 1.0, 2.0]
    hh_rows = []

    for hor_ns in horizons:
        for h_ns in histories:
            hf, m_h, el_h, y_h, tid_h, grp_h = build_dataset_index(h_ns, hor_ns)
            for lv in ["L1_distance", "L4_plus_pocket_conf_posefree"]:
                Xs = np.vstack([extract_level_snapshot(lv, idx, rc) for rc, idx in el_h])
                Xh = np.hstack([Xs, np.vstack([extract_level_history(lv, idx, hf, rc, shuffle_past=False) for rc, idx in el_h])])
                ps = run_cv_oof(Xs, y_h, tid_h, m_h, n_folds, seed)
                ph = run_cv_oof(Xh, y_h, tid_h, m_h, n_folds, seed)
                lls = pointwise_logloss(y_h, ps)
                llh = pointwise_logloss(y_h, ph)
                b = cluster_boot_mean_diff(lls, llh, grp_h, n_boot=n_boot, seed=seed)
                hh_rows.append({
                    "horizon_ns": hor_ns,
                    "history_ns": h_ns,
                    "level": lv,
                    "pos_rate": float(y_h.mean()),
                    "ll_snap": float(lls.mean()),
                    "ll_hist": float(llh.mean()),
                    "delta_ll_snap_minus_hist": b["mean_delta_ll"],
                    "ci_lo": b["ci_lo"],
                    "ci_hi": b["ci_hi"],
                    "p_two_sided": b["p_two_sided"],
                    "pr_auc_snap": float(average_precision_score(y_h, ps)),
                    "pr_auc_hist": float(average_precision_score(y_h, ph)),
                })
                print(f"  T={hor_ns:4.1f}ns H={h_ns:3.1f}ns | {lv:29s} | dLL={b['mean_delta_ll']:+.5f} [{b['ci_lo']:+.5f}, {b['ci_hi']:+.5f}] p={b['p_two_sided']:.3f} | PR {average_precision_score(y_h, ps):.3f}->{average_precision_score(y_h, ph):.3f}", flush=True)

    hh_df = pd.DataFrame(hh_rows)
    hh_df.to_csv(ext_dir / "horizon_history_sweep.csv", index=False)

    # ============================================================
    # PLOTS
    # ============================================================
    short_lv = {
        "L1_distance": "L1: Distance",
        "L2_dist_orient": "L2: Dist+Pos+Orient",
        "L3_geom_contacts_posefree": "L3: Pose-free Contacts",
        "L4_plus_pocket_conf_posefree": "L4: +Pocket Conf",
        "L5_full_with_crystal_rmsd": "L5: +Crystal RMSD",
    }

    # Ext Fig 1: Representation-completeness ladder
    x = np.arange(len(ladder_df))
    fig, ax = plt.subplots(figsize=(8.8, 4.6))
    y_h = ladder_df["delta_ll_hist_vs_snap"].values
    err_h = np.vstack([y_h - ladder_df["delta_ll_hist_ci_lo"].values, ladder_df["delta_ll_hist_ci_hi"].values - y_h])
    y_d = ladder_df["delta_ll_shuf_vs_snap"].values
    err_d = np.vstack([y_d - ladder_df["delta_ll_shuf_ci_lo"].values, ladder_df["delta_ll_shuf_ci_hi"].values - y_d])

    ax.axhline(0.0, color="black", lw=1.0, ls="--")
    ax.errorbar(x - 0.1, y_h, yerr=err_h, fmt="o", capsize=4, color="#c0392b", label="Ordered history vs Snapshot")
    ax.errorbar(x + 0.1, y_d, yerr=err_d, fmt="s", capsize=4, color="#8e44ad", label="Shuffled history vs Snapshot")
    ax.set_xticks(x)
    ax.set_xticklabels([short_lv[l] for l in ladder_df["level"]], rotation=15, ha="right")
    ax.set_ylabel("Log-loss reduction (Snap - Hist, >0 = history helps)")
    ax.set_title("Does movement history compensate for incomplete structural information?")
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "ext_fig1_representation_ladder.png", dpi=180)
    plt.close()

    # Ext Fig 2: State-dependent memory across pre-specified strata (L1 vs L3 vs L5)
    fams = ["distance", "pocket_conformation", "pocket_contacts"]
    fam_titles = {"distance": "Distance to pocket", "pocket_conformation": "Pocket flexibility (RMSD tertiles)", "pocket_contacts": "Pocket contact count"}
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.6), sharey=False)
    lv_colors = {"L1_distance": "#7f8c8d", "L3_geom_contacts_posefree": "#2980b9", "L5_full_with_crystal_rmsd": "#c0392b"}
    for ax, fam in zip(axes, fams):
        sub = state_df[state_df["stratum_family"] == fam]
        snames = sub[sub["level"] == "L1_distance"]["stratum"].values
        xs = np.arange(len(snames))
        ax.axhline(0.0, color="black", lw=1.0, ls="--")
        for off, lv in [(-0.2, "L1_distance"), (0.0, "L3_geom_contacts_posefree"), (0.2, "L5_full_with_crystal_rmsd")]:
            sl = sub[sub["level"] == lv]
            yv = sl["delta_ll_snap_minus_hist"].values
            ye = np.vstack([yv - sl["ci_lo"].values, sl["ci_hi"].values - yv])
            ax.errorbar(xs + off, yv, yerr=ye, fmt="o", capsize=3, color=lv_colors[lv], label=short_lv[lv])
        ax.set_xticks(xs)
        ax.set_xticklabels(snames, rotation=20, ha="right", fontsize=8)
        ax.set_title(fam_titles[fam])
        ax.set_ylabel("Snap - Hist log loss (>0 = history helps)")
    axes[0].legend(fontsize=7.5, frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "ext_fig2_state_dependent_memory.png", dpi=180)
    plt.close()

    # Ext Fig 3: Horizon x History heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for ax, lv in zip(axes, ["L1_distance", "L4_plus_pocket_conf_posefree"]):
        piv = hh_df[hh_df["level"] == lv].pivot(index="horizon_ns", columns="history_ns", values="delta_ll_snap_minus_hist")
        vmax = max(abs(float(np.nanmax(piv.values))), abs(float(np.nanmin(piv.values))), 0.001)
        im = ax.imshow(piv.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(piv.columns)))
        ax.set_xticklabels([f"{c:g} ns" for c in piv.columns])
        ax.set_yticks(range(len(piv.index)))
        ax.set_yticklabels([f"{r:g} ns" for r in piv.index])
        ax.set_xlabel("History window (H)")
        ax.set_ylabel("Prediction horizon (T)")
        ax.set_title(short_lv[lv])
        for ri in range(len(piv.index)):
            for ci in range(len(piv.columns)):
                val = piv.values[ri, ci]
                ax.text(ci, ri, f"{val:+.4f}", ha="center", va="center", fontsize=8.5, color="black")
        fig.colorbar(im, ax=ax, shrink=0.85, label="Snap - Hist log loss")
    plt.tight_layout()
    plt.savefig(fig_dir / "ext_fig3_horizon_history_heatmap.png", dpi=180)
    plt.close()

    print(f"\nExtension complete! Outputs saved under {ext_dir}", flush=True)


if __name__ == "__main__":
    main()
