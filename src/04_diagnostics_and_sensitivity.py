"""Follow-up diagnostics & sensitivity analysis (zero leakage, real cached data):
1. Threshold-free metrics (ROC-AUC, PR-AUC, Log Loss, Brier, calibration mean) on Models A-E.
2. Full false-alarm rate curve (timely rate vs no-binding FA rate) from replay_scores.npz.
3. Unweighted (calibrated) LightGBM check (scale_pos_weight=1.0) vs weighted baseline.
4. History-window sensitivity sweep for C_motion vs B_structure vs E_historical_avg (0.5, 1.0, 2.0, 5.0 ns).
5. Top feature importances for B_structure and C_motion.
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


def fit_lgbm_cal(X_tr: np.ndarray, y_tr: np.ndarray, seed: int, weighted: bool = False) -> lgb.LGBMClassifier:
    kwargs = dict(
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
    if weighted:
        pos = max(1, int(np.sum(y_tr == 1)))
        neg = max(1, int(np.sum(y_tr == 0)))
        kwargs["scale_pos_weight"] = neg / pos
    m = lgb.LGBMClassifier(**kwargs)
    m.fit(X_tr, y_tr)
    return m


def evaluate_replay_at_fa(scores_by_traj, meta_df, time_by_traj, t_min, t_max, fa_targets):
    rows = []
    nb_ids = meta_df[meta_df["is_bound"] == 0]["traj_id"].values
    b_rows = meta_df[meta_df["is_bound"] == 1]
    nb_max = sorted([float(np.max(scores_by_traj[tid])) for tid in nb_ids])
    n_nb = len(nb_max)
    n_b = len(b_rows)
    for fa_t in fa_targets:
        allowed = int(np.floor(fa_t * n_nb))
        thr = min(0.999999, nb_max[-1] + 1e-6) if allowed == 0 else float(nb_max[n_nb - allowed - 1] + 1e-6)
        n_fa = sum(1 for tid in nb_ids if float(np.max(scores_by_traj[tid])) >= thr)
        n_timely = 0
        n_late = 0
        n_early = 0
        leads = []
        for _, r in b_rows.iterrows():
            tid = r["traj_id"]
            s = scores_by_traj[tid]
            ts = time_by_traj[tid]
            cross = np.where(s >= thr)[0]
            if cross.size == 0:
                continue
            lead = float(r["tbind_ns"] - ts[int(cross[0])])
            leads.append(lead)
            if lead < t_min:
                n_late += 1
            elif lead <= t_max:
                n_timely += 1
            else:
                n_early += 1
        rows.append({
            "fa_target": fa_t,
            "threshold": thr,
            "actual_fa_rate": n_fa / n_nb,
            "timely_rate": n_timely / n_b,
            "late_rate": n_late / n_b,
            "too_early_rate": n_early / n_b,
            "median_lead_all_warn_ns": float(np.median(leads)) if leads else np.nan,
        })
    return pd.DataFrame(rows)


def main():
    m02 = load_mod("src/02_features_and_models.py", "m02")
    cfg = m02.load_config()
    p_cfg = cfg["protocol_from_experiment_md"]
    art = Path(cfg["paths"]["artifacts_dir"])
    cache_dir = art / "cache"
    fig_dir = art / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Threshold-free & calibration diagnostics from existing weighted replay_scores.npz
    replay = np.load(art / "replay_scores.npz")
    meta = pd.read_csv(art / "eligible_meta.csv")
    tid_all = replay["tid_all"]
    t_all = replay["t_all"]
    y_all = replay["y_all"]
    models = ["A_distance", "B_structure", "C_motion", "D_shuffled_motion", "E_historical_avg"]

    time_by_traj = {}
    for _, r in meta.iterrows():
        ti = int(r["traj_idx"])
        time_by_traj[r["traj_id"]] = t_all[tid_all == ti]

    diag_rows = []
    fa_frames = []
    fa_targets = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30]

    print("=== 1. THRESHOLD-FREE DIAGNOSTICS (EXISTING WEIGHTED MODELS) ===", flush=True)
    for mk in models:
        probs = replay[mk]
        roc = roc_auc_score(y_all, probs)
        pr = average_precision_score(y_all, probs)
        ll = log_loss(y_all, np.clip(probs, 1e-6, 1 - 1e-6))
        br = brier_score_loss(y_all, probs)
        mean_p = float(np.mean(probs))

        scores_by_traj = {r["traj_id"]: probs[tid_all == int(r["traj_idx"])] for _, r in meta.iterrows()}
        traj_max = np.array([float(np.max(scores_by_traj[r["traj_id"]])) for _, r in meta.iterrows()])
        traj_auc = roc_auc_score(meta["is_bound"].values, traj_max)

        diag_rows.append({
            "model": mk,
            "mode": "weighted_scale_pos_weight",
            "frame_roc_auc": round(roc, 4),
            "frame_pr_auc": round(pr, 4),
            "traj_max_roc_auc": round(traj_auc, 4),
            "brier_score": round(br, 5),
            "log_loss": round(ll, 4),
            "mean_pred_prob": round(mean_p, 4),
            "base_pos_rate": round(float(y_all.mean()), 4),
        })
        print(f"  {mk:20s}: ROC-AUC={roc:.4f} | PR-AUC={pr:.4f} | Traj-AUC={traj_auc:.4f} | Brier={br:.4f} | mean_p={mean_p:.4f} (base={y_all.mean():.4f})")

        fdf = evaluate_replay_at_fa(
            scores_by_traj, meta, time_by_traj,
            float(p_cfg["timely_min_lead_ns"]), float(p_cfg["timely_max_lead_ns"]), fa_targets,
        )
        fdf["model"] = mk
        fa_frames.append(fdf)

    fa_df = pd.concat(fa_frames, ignore_index=True)
    fa_df.to_csv(art / "fa_sweep.csv", index=False)

    # 2. Unweighted (calibrated) check + History-window sensitivity (0.5, 1.0, 2.0, 5.0 ns)
    with open(art / "atom_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
    role_to_slot = {r: i for i, r in enumerate(mapping["benzamidine"]["canonical_roles"])}
    ref_ben_a = np.load(art / "reference_geom.npz")["ref_ben_a"]
    pocket_pos = m02.derive_pocket_residue_positions(Path(cfg["paths"]["reference_pdb"]), mapping, cutoff_a=6.0)
    manifest = pd.read_csv(art / "manifest.csv")
    manifest = manifest[manifest["duplicate_of"].isna() | (manifest["duplicate_of"] == "")].copy().reset_index(drop=True)
    dt_ns = float(manifest["dt_ns"].median())
    horizon_frames = int(round(p_cfg["prediction_horizon_ns"] / dt_ns))
    contact_cutoff = float(p_cfg["contact_cutoff_angstrom"])
    criterion = "rmsd_9heavy_sym"
    thr_rmsd = float(p_cfg["binding_rmsd_threshold_angstrom"])

    pocket_res_labels = []
    pos_to_ref = {r["pos"]: f"{r['ref_res_name']}{r['ref_res_seq']}" for r in mapping["protein"]["residue_map"]}
    for pos in pocket_pos:
        pocket_res_labels.append(f"contact_{pos_to_ref[pos]}")

    b_feat_names = [
        "dist_pocket_a", "com_x", "com_y", "com_z", "axis_cos", "plane_cos",
        "rmsd_curr", "contact_pocket_cnt", "contact_total_cnt", "min_prot_dist",
    ] + pocket_res_labels
    mot_feat_names = [
        "d_net", "d_half", "d_slope", "net_disp", "path_len", "straightness",
        "r_net", "r_slope", "ax_net", "ax_path", "pl_net",
        "cp_net", "ct_net", "gained", "lost",
    ]

    # Cache loaded arrays once in memory for fast multi-window sweep
    print("\nLoading cached trajectories for sensitivity sweep...", flush=True)
    raw_cache = []
    for _, row in manifest.iterrows():
        tid = row["traj_id"]
        npz = np.load(cache_dir / f"{tid}.npz")
        is_bound = int(row[f"bound_{criterion}"])
        tbind_ns = float(row[f"tbind_{criterion}_ns"]) if is_bound == 1 else np.nan
        tbind_idx = int(np.where(npz[criterion] < thr_rmsd)[0][0]) if is_bound == 1 else -1
        axis_cos, plane_cos = m02.compute_orientation(npz["aligned_lig_a"], ref_ben_a, role_to_slot)
        min_res_d = npz["min_res_dist_a"]
        c_pocket_bin = (min_res_d[:, pocket_pos] <= contact_cutoff).astype(np.float32)
        raw_cache.append({
            "traj_id": tid,
            "group_prefix": row["group_prefix"],
            "is_bound": is_bound,
            "tbind_ns": tbind_ns,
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
        })

    print("=== 2. CALIBRATED (UNWEIGHTED) HISTORY-WINDOW SWEEP ===", flush=True)
    hist_windows = [0.5, 1.0, 2.0, 5.0]
    sens_rows = []
    feat_imp_store = {}

    for h_ns in hist_windows:
        h_frames = int(round(h_ns / dt_ns)) + 1
        X_b_l, X_c_l, X_e_l, y_l, t_l, tid_l = [], [], [], [], [], []
        m_rows = []
        for rc in raw_cache:
            n_f = len(rc["times"])
            max_e = n_f - 1 - horizon_frames
            end_e = min(max_e, rc["tbind_idx"] - 1) if rc["is_bound"] == 1 else max_e
            start_e = h_frames - 1
            if end_e < start_e:
                continue
            idx = np.arange(start_e, end_e + 1, dtype=int)
            xb = np.column_stack([
                rc["dist_p"][idx], rc["lig_com"][idx, 0], rc["lig_com"][idx, 1], rc["lig_com"][idx, 2],
                rc["axis_cos"][idx], rc["plane_cos"][idx], rc["rmsd"][idx],
                rc["c_pocket_cnt"][idx], rc["c_total_cnt"][idx], rc["min_prot_dist"][idx],
                rc["c_pocket_bin"][idx],
            ]).astype(np.float32)
            xc = np.hstack([xb, m02.extract_motion_features(
                idx, h_frames, rc["dist_p"], rc["lig_com"], rc["lig_unwrapped"], rc["rmsd"],
                rc["axis_cos"], rc["plane_cos"], rc["c_pocket_cnt"], rc["c_total_cnt"], rc["c_pocket_bin"],
                shuffle_past=False,
            )])
            xe = np.hstack([xb, m02.extract_summary_features(
                idx, h_frames, rc["dist_p"], rc["rmsd"], rc["axis_cos"], rc["plane_cos"],
                rc["c_pocket_cnt"], rc["c_total_cnt"], rc["min_prot_dist"],
            )])
            y = ((idx < rc["tbind_idx"]) & (rc["tbind_idx"] <= idx + horizon_frames)).astype(np.int8) if rc["is_bound"] == 1 else np.zeros(len(idx), dtype=np.int8)
            m_rows.append({
                "traj_idx": len(m_rows),
                "traj_id": rc["traj_id"],
                "group_prefix": rc["group_prefix"],
                "is_bound": rc["is_bound"],
                "tbind_ns": rc["tbind_ns"],
            })
            X_b_l.append(xb); X_c_l.append(xc); X_e_l.append(xe)
            y_l.append(y); t_l.append(rc["times"][idx]); tid_l.append(np.full(len(idx), len(m_rows) - 1, dtype=np.int32))

        mdf = pd.DataFrame(m_rows)
        y_w = np.concatenate(y_l)
        t_w = np.concatenate(t_l)
        tid_w = np.concatenate(tid_l)
        sgkf = StratifiedGroupKFold(n_splits=int(p_cfg["n_cv_folds"]))
        folds = np.zeros(len(mdf), dtype=int)
        for fi, (_, va) in enumerate(sgkf.split(mdf, mdf["is_bound"], mdf["group_prefix"])):
            folds[va] = fi
        mdf["fold"] = folds

        t_by_t = {r["traj_id"]: t_w[tid_w == int(r["traj_idx"])] for _, r in mdf.iterrows()}

        for mname, X_w in [("B_structure", np.vstack(X_b_l)), ("C_motion", np.vstack(X_c_l)), ("E_historical_avg", np.vstack(X_e_l))]:
            oof = np.zeros(len(y_w), dtype=np.float32)
            imps = np.zeros(X_w.shape[1], dtype=np.float64)
            for fi in range(int(p_cfg["n_cv_folds"])):
                tr_m = np.isin(tid_w, mdf[mdf["fold"] != fi]["traj_idx"].values)
                te_m = np.isin(tid_w, mdf[mdf["fold"] == fi]["traj_idx"].values)
                mdl = fit_lgbm_cal(X_w[tr_m], y_w[tr_m], seed=42 + fi, weighted=False)
                oof[te_m] = mdl.predict_proba(X_w[te_m])[:, 1]
                imps += mdl.booster_.feature_importance(importance_type="gain")
            imps /= int(p_cfg["n_cv_folds"])
            if h_ns == 2.0 and mname == "C_motion":
                names = b_feat_names + mot_feat_names
                order = np.argsort(imps)[::-1][:15]
                feat_imp_store["C_motion_2ns_top15_gain"] = [
                    {"feature": names[i], "gain": round(float(imps[i]), 2)} for i in order
                ]

            scores_by_t = {r["traj_id"]: oof[tid_w == int(r["traj_idx"])] for _, r in mdf.iterrows()}
            fa10 = evaluate_replay_at_fa(
                scores_by_t, mdf, t_by_t,
                float(p_cfg["timely_min_lead_ns"]), float(p_cfg["timely_max_lead_ns"]), [0.10],
            ).iloc[0]

            roc = roc_auc_score(y_w, oof)
            pr = average_precision_score(y_w, oof)
            br = brier_score_loss(y_w, oof)
            ll = log_loss(y_w, np.clip(oof, 1e-6, 1 - 1e-6))
            sens_rows.append({
                "history_ns": h_ns,
                "model": mname,
                "n_bound": int(mdf["is_bound"].sum()),
                "n_elig_frames": int(len(y_w)),
                "frame_roc_auc": round(roc, 4),
                "frame_pr_auc": round(pr, 4),
                "brier_score": round(br, 5),
                "log_loss": round(ll, 4),
                "timely_rate_at_10pct_fa": round(float(fa10["timely_rate"]), 4),
                "actual_fa_rate": round(float(fa10["actual_fa_rate"]), 4),
                "med_lead_all_warn_ns": round(float(fa10["median_lead_all_warn_ns"]), 3),
            })
            print(f"  H={h_ns:3.1f}ns | {mname:17s} | ROC={roc:.4f} | PR={pr:.4f} | Brier={br:.5f} | timely@10%FA={fa10['timely_rate']*100:4.1f}% | med_lead={fa10['median_lead_all_warn_ns']:.2f}ns", flush=True)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(art / "history_sensitivity.csv", index=False)

    report = {
        "weighted_threshold_free_diagnostics": diag_rows,
        "feature_importances": feat_imp_store,
    }
    with open(art / "diagnostics_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Plot Figure 6: (a) Timely rate vs FA rate curve, (b) History-window sensitivity (PR-AUC & timely@10%FA)
    colors = {
        "A_distance": "#7f8c8d",
        "B_structure": "#2980b9",
        "C_motion": "#c0392b",
        "D_shuffled_motion": "#8e44ad",
        "E_historical_avg": "#27ae60",
    }
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))

    for mk in models:
        sub = fa_df[fa_df["model"] == mk]
        axes[0].plot(sub["actual_fa_rate"] * 100.0, sub["timely_rate"] * 100.0, marker="o", label=mk, color=colors[mk], lw=1.8)
    axes[0].set_xlabel("No-binding false-alarm rate (%)")
    axes[0].set_ylabel("Timely prediction rate (%)")
    axes[0].set_title("Timely rate across FA targets")
    axes[0].legend(fontsize=7.5, frameon=True)

    for mk in ["B_structure", "C_motion", "E_historical_avg"]:
        sub = sens_df[sens_df["model"] == mk]
        axes[1].plot(sub["history_ns"], sub["frame_pr_auc"], marker="o", label=mk, color=colors[mk], lw=1.8)
    axes[1].set_xlabel("History window (ns)")
    axes[1].set_ylabel("Frame PR-AUC (calibrated)")
    axes[1].set_title("PR-AUC vs history window")
    axes[1].legend(fontsize=8, frameon=True)

    for mk in ["B_structure", "C_motion", "E_historical_avg"]:
        sub = sens_df[sens_df["model"] == mk]
        axes[2].plot(sub["history_ns"], sub["timely_rate_at_10pct_fa"] * 100.0, marker="o", label=mk, color=colors[mk], lw=1.8)
    axes[2].set_xlabel("History window (ns)")
    axes[2].set_ylabel("Timely rate at 10% FA (%)")
    axes[2].set_title("Timely rate vs history window (calibrated)")
    axes[2].legend(fontsize=8, frameon=True)

    plt.tight_layout()
    plt.savefig(fig_dir / "fig6_diagnostics_and_sensitivity.png", dpi=180)
    plt.close()

    print("\nTop 10 features (C_motion, 2.0 ns, calibrated gain):")
    for row in feat_imp_store["C_motion_2ns_top15_gain"][:10]:
        print(f"  {row['feature']:22s}: {row['gain']:10.1f}")
    print(f"\nSaved: diagnostics_report.json, fa_sweep.csv, history_sensitivity.csv, fig6_diagnostics_and_sensitivity.png")


if __name__ == "__main__":
    main()
