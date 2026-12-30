"""Resolution script for the 4 scientific review issues (no existing files modified):
1. Pose-dependence ablation (with/without rmsd_curr & crystal orientation) at T=10 ns, H=2 ns.
2. Three distinct ML model families: LightGBM, Logistic Regression, and MLP Neural Network
   tested at BOTH T=10.0 ns (H=2.0 ns) and T=2.0 ns (H=1.0 ns) to check robustness.
3. Regularized LightGBM verification of the T=2.0 ns, H=1.0 ns candidate signal.
4. Repeated grouped-CV split stability check (3 independent group partitions).

Saves all outputs to artifacts/extension/.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def load_mod(path: str, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_model(family: str, seed: int):
    if family == "lgbm":
        return lgb.LGBMClassifier(
            n_estimators=200, learning_rate=0.05, num_leaves=31,
            subsample_for_bin=50000, colsample_bytree=0.8, subsample=0.8,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
    if family == "lgbm_reg":
        return lgb.LGBMClassifier(
            n_estimators=150, learning_rate=0.03, num_leaves=15,
            min_child_samples=200, reg_lambda=10.0, reg_alpha=1.0,
            colsample_bytree=0.7, subsample=0.8,
            random_state=seed, n_jobs=-1, verbose=-1,
        )
    if family == "logreg":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.5, max_iter=500, random_state=seed),
        )
    if family == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=30,
                batch_size=1024, early_stopping=True, n_iter_no_change=5,
                random_state=seed,
            ),
        )
    raise ValueError(family)


def main():
    m02 = load_mod("src/02_features_and_models.py", "m02")
    m06 = load_mod("src/06_memory_extension.py", "m06")
    cfg = m02.load_config()
    p_cfg = cfg["protocol_from_experiment_md"]
    art = Path(cfg["paths"]["artifacts_dir"])
    ext_dir = art / "extension"
    cache_dir = art / "cache"
    pocket_cache = ext_dir / "pocket_conf"

    with open(art / "atom_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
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

    raw_cache = []
    for _, row in manifest.iterrows():
        tid = row["traj_id"]
        npz = np.load(cache_dir / f"{tid}.npz")
        pconf = np.load(pocket_cache / f"{tid}.npy")
        is_bound = int(row[f"bound_{criterion}"])
        tbind_idx = int(np.where(npz[criterion] < thr_rmsd)[0][0]) if is_bound == 1 else -1
        tbind_ns = float(row[f"tbind_{criterion}_ns"]) if is_bound == 1 else np.nan
        axis_cos, plane_cos = m02.compute_orientation(npz["aligned_lig_a"], ref_ben_a, role_to_slot)
        min_res_d = npz["min_res_dist_a"]
        c_pocket_bin = (min_res_d[:, pocket_pos] <= contact_cutoff).astype(np.float32)
        raw_cache.append({
            "traj_id": tid,
            "group_prefix": row["group_prefix"],
            "is_bound": is_bound,
            "tbind_idx": tbind_idx,
            "tbind_ns": tbind_ns,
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

    def build_idx(h_ns: float, hor_ns: float, split_seed: int = 42):
        hf = int(round(h_ns / dt_ns)) + 1
        horf = int(round(hor_ns / dt_ns))
        m_rows, el, yl, tl, tidl, gl = [], [], [], [], [], []
        for rc in raw_cache:
            n_f = len(rc["times"])
            end_e = min(n_f - 1 - horf, rc["tbind_idx"] - 1) if rc["is_bound"] == 1 else (n_f - 1 - horf)
            start_e = hf - 1
            if end_e < start_e:
                continue
            idx = np.arange(start_e, end_e + 1, dtype=int)
            y = ((idx < rc["tbind_idx"]) & (rc["tbind_idx"] <= idx + horf)).astype(np.int8) if rc["is_bound"] == 1 else np.zeros(len(idx), dtype=np.int8)
            ti = len(m_rows)
            m_rows.append({"traj_idx": ti, "traj_id": rc["traj_id"], "group_prefix": rc["group_prefix"], "is_bound": rc["is_bound"], "tbind_ns": rc["tbind_ns"]})
            el.append((rc, idx))
            yl.append(y)
            tl.append(rc["times"][idx])
            tidl.append(np.full(len(idx), ti, dtype=np.int32))
            gl.append(np.full(len(idx), rc["group_prefix"], dtype=object))
        mdf = pd.DataFrame(m_rows)
        # Shuffle group order deterministically by split_seed for alternate partitions
        rng = np.random.default_rng(split_seed)
        uniq_g = sorted(mdf["group_prefix"].unique())
        perm_map = {g: int(k) for k, g in enumerate(rng.permutation(uniq_g))}
        g_code = mdf["group_prefix"].map(perm_map).values
        sgkf = StratifiedGroupKFold(n_splits=n_folds)
        folds = np.zeros(len(mdf), dtype=int)
        for fi, (_, va) in enumerate(sgkf.split(mdf, mdf["is_bound"], g_code)):
            folds[va] = fi
        mdf["fold"] = folds
        return hf, mdf, el, np.concatenate(yl), np.concatenate(tl), np.concatenate(tidl), np.concatenate(gl)

    def eval_oof(X, y, tid, mdf, family, seed):
        oof = np.zeros(len(y), dtype=np.float32)
        for fi in range(n_folds):
            tr_m = np.isin(tid, mdf[mdf["fold"] != fi]["traj_idx"].values)
            te_m = np.isin(tid, mdf[mdf["fold"] == fi]["traj_idx"].values)
            mdl = make_model(family, seed + fi)
            mdl.fit(X[tr_m], y[tr_m])
            oof[te_m] = mdl.predict_proba(X[te_m])[:, 1]
        return oof

    def timely_at_10fa(oof, mdf, tid, times_all):
        nb_ids = mdf[mdf["is_bound"] == 0]["traj_idx"].values
        b_df = mdf[mdf["is_bound"] == 1]
        nb_max = sorted([float(np.max(oof[tid == ti])) for ti in nb_ids])
        allowed = int(np.floor(0.10 * len(nb_max)))
        thr = float(nb_max[len(nb_max) - allowed - 1] + 1e-6)
        n_timely = 0
        for _, r in b_df.iterrows():
            ti = int(r["traj_idx"])
            s = oof[tid == ti]
            ts = times_all[tid == ti]
            c = np.where(s >= thr)[0]
            if c.size > 0:
                lead = float(r["tbind_ns"] - ts[int(c[0])])
                if 2.0 <= lead <= 10.0:
                    n_timely += 1
        return n_timely / len(b_df)

    # 1. Explicit Pose-Dependence Ablation (T=10, H=2, LightGBM calibrated)
    print("=== 1. EXPLICIT POSE-DEPENDENCE ABLATION (T=10.0 ns, H=2.0 ns) ===", flush=True)
    hf, mdf, el, y_all, t_all, tid_all, grp_all = build_idx(2.0, 10.0, split_seed=42)

    X_l5 = np.vstack([m06.extract_level_snapshot("L5_full_with_crystal_rmsd", idx, rc) for rc, idx in el])
    # In L5, last 3 cols are: axis_cos, plane_cos, rmsd_curr
    X_no_rmsd = X_l5[:, :-1]       # keeps crystal axis_cos, plane_cos; removes rmsd_curr
    X_l4 = X_l5[:, :-3]            # pose-free: removes rmsd_curr, axis_cos, plane_cos
    X_l3 = np.vstack([m06.extract_level_snapshot("L3_geom_contacts_posefree", idx, rc) for rc, idx in el])
    X_l4_hist = np.hstack([X_l4, np.vstack([m06.extract_level_history("L4_plus_pocket_conf_posefree", idx, hf, rc) for rc, idx in el])])

    ablation_rows = []
    for name, Xm in [
        ("L5_full_with_rmsd_and_orient", X_l5),
        ("ablation_no_rmsd_with_orient", X_no_rmsd),
        ("L4_posefree_with_pocket_conf", X_l4),
        ("L4_posefree_plus_2ns_history", X_l4_hist),
        ("L3_posefree_contacts_only", X_l3),
    ]:
        p = eval_oof(Xm, y_all, tid_all, mdf, "lgbm", 42)
        ll = float(log_loss(y_all, np.clip(p, 1e-6, 1 - 1e-6)))
        br = float(brier_score_loss(y_all, p))
        pr = float(average_precision_score(y_all, p))
        roc = float(roc_auc_score(y_all, p))
        tr = timely_at_10fa(p, mdf, tid_all, t_all)
        ablation_rows.append({"variant": name, "n_features": int(Xm.shape[1]), "log_loss": round(ll, 5), "brier": round(br, 5), "pr_auc": round(pr, 4), "roc_auc": round(roc, 4), "timely_at_10fa": round(tr, 4)})
        print(f"  {name:30s} ({Xm.shape[1]:2d}f) | LL={ll:.5f} | Brier={br:.5f} | PR={pr:.4f} | ROC={roc:.4f} | timely@10%FA={tr*100:.1f}%", flush=True)
    pd.DataFrame(ablation_rows).to_csv(ext_dir / "pose_ablation.csv", index=False)

    # 2. Multiple ML Model Families at T=10.0 ns (H=2.0 ns) AND T=2.0 ns (H=1.0 ns)
    print("\n=== 2. MULTI-FAMILY MODEL CHECK (L4 pose-free: Snap vs Hist) ===", flush=True)
    mf_rows = []
    for hor_ns, h_ns in [(10.0, 2.0), (2.0, 1.0)]:
        hf_c, mdf_c, el_c, y_c, t_c, tid_c, grp_c = build_idx(h_ns, hor_ns, split_seed=42)
        Xs = np.vstack([m06.extract_level_snapshot("L4_plus_pocket_conf_posefree", idx, rc) for rc, idx in el_c])
        Xh = np.hstack([Xs, np.vstack([m06.extract_level_history("L4_plus_pocket_conf_posefree", idx, hf_c, rc) for rc, idx in el_c])])
        fams = ["lgbm", "lgbm_reg", "logreg", "mlp"]
        for fam in fams:
            ps = eval_oof(Xs, y_c, tid_c, mdf_c, fam, 42)
            ph = eval_oof(Xh, y_c, tid_c, mdf_c, fam, 42)
            lls = m06.pointwise_logloss(y_c, ps)
            llh = m06.pointwise_logloss(y_c, ph)
            b = m06.cluster_boot_mean_diff(lls, llh, grp_c, n_boot=n_boot, seed=42)
            prs = float(average_precision_score(y_c, ps))
            prh = float(average_precision_score(y_c, ph))
            mf_rows.append({
                "horizon_ns": hor_ns, "history_ns": h_ns, "model_family": fam,
                "ll_snap": round(float(lls.mean()), 5), "ll_hist": round(float(llh.mean()), 5),
                "delta_ll_snap_minus_hist": round(b["mean_delta_ll"], 5),
                "ci_lo": round(b["ci_lo"], 5), "ci_hi": round(b["ci_hi"], 5), "p_two_sided": round(b["p_two_sided"], 4),
                "pr_auc_snap": round(prs, 4), "pr_auc_hist": round(prh, 4),
            })
            print(f"  T={hor_ns:4.1f} H={h_ns:3.1f} | {fam:8s} | LL {lls.mean():.5f}->{llh.mean():.5f} | dLL(S-H)={b['mean_delta_ll']:+.5f} [{b['ci_lo']:+.5f}, {b['ci_hi']:+.5f}] p={b['p_two_sided']:.3f} | PR {prs:.3f}->{prh:.3f}", flush=True)
    pd.DataFrame(mf_rows).to_csv(ext_dir / "multi_family_comparison.csv", index=False)

    # 3. Alternate Group-CV Split Stability Check (3 independent group partitions, T=10, H=2, L4)
    print("\n=== 3. REPEATED GROUP-CV SPLIT STABILITY (L4 pose-free, T=10, H=2) ===", flush=True)
    sp_rows = []
    for sp_seed in [42, 100, 2026]:
        hf_s, mdf_s, el_s, y_s, t_s, tid_s, grp_s = build_idx(2.0, 10.0, split_seed=sp_seed)
        Xs = np.vstack([m06.extract_level_snapshot("L4_plus_pocket_conf_posefree", idx, rc) for rc, idx in el_s])
        Xh = np.hstack([Xs, np.vstack([m06.extract_level_history("L4_plus_pocket_conf_posefree", idx, hf_s, rc) for rc, idx in el_s])])
        ps = eval_oof(Xs, y_s, tid_s, mdf_s, "lgbm", sp_seed)
        ph = eval_oof(Xh, y_s, tid_s, mdf_s, "lgbm", sp_seed)
        lls = m06.pointwise_logloss(y_s, ps)
        llh = m06.pointwise_logloss(y_s, ph)
        b = m06.cluster_boot_mean_diff(lls, llh, grp_s, n_boot=n_boot, seed=sp_seed)
        sp_rows.append({
            "split_seed": sp_seed,
            "ll_snap": round(float(lls.mean()), 5), "ll_hist": round(float(llh.mean()), 5),
            "delta_ll_snap_minus_hist": round(b["mean_delta_ll"], 5),
            "ci_lo": round(b["ci_lo"], 5), "ci_hi": round(b["ci_hi"], 5), "p_two_sided": round(b["p_two_sided"], 4),
            "pr_auc_snap": round(float(average_precision_score(y_s, ps)), 4),
            "pr_auc_hist": round(float(average_precision_score(y_s, ph)), 4),
        })
        print(f"  split_seed={sp_seed:4d} | LL {lls.mean():.5f}->{llh.mean():.5f} | dLL(S-H)={b['mean_delta_ll']:+.5f} [{b['ci_lo']:+.5f}, {b['ci_hi']:+.5f}] p={b['p_two_sided']:.3f} | PR {average_precision_score(y_s, ps):.3f}->{average_precision_score(y_s, ph):.3f}", flush=True)
    pd.DataFrame(sp_rows).to_csv(ext_dir / "split_stability.csv", index=False)
    print("\nSaved: pose_ablation.csv, multi_family_comparison.csv, split_stability.csv", flush=True)


if __name__ == "__main__":
    main()
