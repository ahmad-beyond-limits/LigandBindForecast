"""Phases 3-6: Causal feature extraction, Models A-E, 5-fold grouped CV,
frozen inner-CV alert thresholds, causal replay, and cluster-bootstrap evaluation.

Usage:
  python src/02_features_and_models.py --criterion <verified_rmsd_key>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import lightgbm as lgb
import mdtraj as md
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import StratifiedGroupKFold


def load_config(path: str = "config.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def derive_pocket_residue_positions(ref_pdb: Path, mapping: dict, cutoff_a: float = 6.0) -> list[int]:
    """Derive binding-pocket canonical residue positions directly from 3PTB.pdb geometry."""
    ref = md.load(str(ref_pdb))
    ben_idx = np.array(mapping["benzamidine"]["ref_ben_atom_indices"], dtype=int)
    ben_xyz = ref.xyz[0, ben_idx, :] * 10.0
    res_pos_by_ref_idx = {r["ref_res_index"]: r["pos"] for r in mapping["protein"]["residue_map"]}

    min_d = {}
    for a in ref.topology.atoms:
        if a.residue.index in res_pos_by_ref_idx and a.element.symbol != "H":
            p = ref.xyz[0, a.index, :] * 10.0
            d = float(np.sqrt(np.min(np.sum((ben_xyz - p[None, :]) ** 2, axis=1))))
            pos = res_pos_by_ref_idx[a.residue.index]
            if pos not in min_d or d < min_d[pos]:
                min_d[pos] = d
    pocket = sorted([pos for pos, d in min_d.items() if d <= cutoff_a])
    return pocket


def compute_orientation(lig_xyz_a: np.ndarray, ref_ben_a: np.ndarray,
                        role_to_slot: dict[str, int]) -> tuple[np.ndarray, np.ndarray]:
    """Compute orientation alignment cosines relative to 3PTB reference pose.

    - axis_cos: cos angle between (c_para -> c_amid) vector and bound axis
    - plane_cos: |cos angle| between ring plane normal and bound ring normal (flip-invariant)
    """
    ca = role_to_slot["c_amid"]
    cp = role_to_slot["c_para"]
    o0 = role_to_slot["o0"]
    o1 = role_to_slot["o1"]

    ref_axis = ref_ben_a[ca] - ref_ben_a[cp]
    ref_axis = ref_axis / (np.linalg.norm(ref_axis) + 1e-12)
    ref_n = np.cross(ref_ben_a[o0] - ref_ben_a[cp], ref_ben_a[o1] - ref_ben_a[cp])
    ref_n = ref_n / (np.linalg.norm(ref_n) + 1e-12)

    axis = lig_xyz_a[:, ca, :] - lig_xyz_a[:, cp, :]
    axis = axis / (np.linalg.norm(axis, axis=1, keepdims=True) + 1e-12)
    axis_cos = np.sum(axis * ref_axis[None, :], axis=1)

    n = np.cross(lig_xyz_a[:, o0, :] - lig_xyz_a[:, cp, :], lig_xyz_a[:, o1, :] - lig_xyz_a[:, cp, :])
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    plane_cos = np.abs(np.sum(n * ref_n[None, :], axis=1))

    return axis_cos.astype(np.float32), plane_cos.astype(np.float32)


def linear_slope_batch(y_win: np.ndarray) -> np.ndarray:
    """Fast OLS slope along axis=1 for shape (N, W) assuming uniform spacing."""
    w = y_win.shape[1]
    x = np.arange(w, dtype=np.float32)
    xc = x - x.mean()
    denom = float(np.sum(xc * xc))
    yc = y_win - y_win.mean(axis=1, keepdims=True)
    return (yc @ xc) / denom


def extract_motion_features(
    idx_elig: np.ndarray,
    hist_frames: int,
    dist_pocket: np.ndarray,
    lig_com: np.ndarray,
    lig_unwrapped: np.ndarray,
    rmsd: np.ndarray,
    axis_cos: np.ndarray,
    plane_cos: np.ndarray,
    c_pocket_cnt: np.ndarray,
    c_total_cnt: np.ndarray,
    c_pocket_bin: np.ndarray,
    shuffle_past: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Compute ordered (or past-shuffled) motion features over [t - H, t]."""
    h = hist_frames - 1  # number of lag steps
    n = len(idx_elig)
    w_idx = idx_elig[:, None] - np.arange(h, -1, -1)[None, :]  # (N, H+1), oldest -> current

    if shuffle_past:
        assert rng is not None
        # Permute ONLY the past H frames (columns 0..h-1); keep current frame (column h) fixed
        for row in range(n):
            perm = rng.permutation(h)
            w_idx[row, :h] = w_idx[row, perm]

    d_win = dist_pocket[w_idx]       # (N, H+1)
    r_win = rmsd[w_idx]              # (N, H+1)
    ax_win = axis_cos[w_idx]         # (N, H+1)
    pl_win = plane_cos[w_idx]        # (N, H+1)
    cp_win = c_pocket_cnt[w_idx]     # (N, H+1)
    ct_win = c_total_cnt[w_idx]      # (N, H+1)
    com_win = lig_unwrapped[w_idx]   # (N, H+1, 3), PBC-unwrapped for displacement & path length

    d_net = d_win[:, -1] - d_win[:, 0]
    d_half = d_win[:, -1] - d_win[:, h // 2]
    d_slope = linear_slope_batch(d_win)

    net_disp = np.linalg.norm(com_win[:, -1, :] - com_win[:, 0, :], axis=1)
    steps = np.linalg.norm(np.diff(com_win, axis=1), axis=2)
    path_len = np.sum(steps, axis=1)
    straight = net_disp / (path_len + 1e-6)

    r_net = r_win[:, -1] - r_win[:, 0]
    r_slope = linear_slope_batch(r_win)

    ax_net = ax_win[:, -1] - ax_win[:, 0]
    ax_path = np.sum(np.abs(np.diff(ax_win, axis=1)), axis=1)
    pl_net = pl_win[:, -1] - pl_win[:, 0]

    cp_net = cp_win[:, -1] - cp_win[:, 0]
    ct_net = ct_win[:, -1] - ct_win[:, 0]

    prev_bin = c_pocket_bin[w_idx[:, 0]]
    curr_bin = c_pocket_bin[w_idx[:, -1]]
    gained = np.sum((curr_bin > 0) & (prev_bin == 0), axis=1).astype(np.float32)
    lost = np.sum((curr_bin == 0) & (prev_bin > 0), axis=1).astype(np.float32)

    return np.column_stack([
        d_net, d_half, d_slope,
        net_disp, path_len, straight,
        r_net, r_slope,
        ax_net, ax_path, pl_net,
        cp_net, ct_net, gained, lost,
    ]).astype(np.float32)


def extract_summary_features(
    idx_elig: np.ndarray,
    hist_frames: int,
    dist_pocket: np.ndarray,
    rmsd: np.ndarray,
    axis_cos: np.ndarray,
    plane_cos: np.ndarray,
    c_pocket_cnt: np.ndarray,
    c_total_cnt: np.ndarray,
    min_prot_dist: np.ndarray,
) -> np.ndarray:
    """Order-independent summary statistics (mean, min, max) over [t - H, t] for Model E."""
    h = hist_frames - 1
    w_idx = idx_elig[:, None] - np.arange(h, -1, -1)[None, :]
    cols = []
    for arr in (dist_pocket, rmsd, axis_cos, plane_cos, c_pocket_cnt, c_total_cnt, min_prot_dist):
        win = arr[w_idx]
        cols.append(win.mean(axis=1))
        cols.append(win.min(axis=1))
        cols.append(win.max(axis=1))
    return np.column_stack(cols).astype(np.float32)


def fit_lgbm(X_tr: np.ndarray, y_tr: np.ndarray, seed: int) -> lgb.LGBMClassifier:
    pos = max(1, int(np.sum(y_tr == 1)))
    neg = max(1, int(np.sum(y_tr == 0)))
    model = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=50000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        scale_pos_weight=neg / pos,
    )
    model.fit(X_tr, y_tr)
    return model


def calibrate_threshold(scores_by_traj: dict[str, np.ndarray],
                        bound_by_traj: dict[str, int],
                        fa_target: float) -> float:
    """Pick the lowest threshold achieving non-binding trajectory false-alarm rate <= fa_target."""
    nb_max = sorted([float(np.max(scores_by_traj[tid])) for tid, b in bound_by_traj.items() if b == 0])
    if not nb_max:
        return 0.5
    n_nb = len(nb_max)
    max_allowed_fa = int(np.floor(fa_target * n_nb))
    if max_allowed_fa == 0:
        return min(0.9999, nb_max[-1] + 1e-6)
    # Threshold strictly above the (n_nb - max_allowed_fa)-th smallest max-score
    idx = n_nb - max_allowed_fa - 1
    return float(nb_max[idx] + 1e-6)


def score_first_warning(
    times: np.ndarray,
    scores: np.ndarray,
    threshold: float,
    is_bound: int,
    tbind_ns: float,
    timely_min: float,
    timely_max: float,
) -> tuple[str, float, float]:
    """Classify a single trajectory's first alert crossing into the 6 experiment.md outcomes."""
    cross = np.where(scores >= threshold)[0]
    if cross.size == 0:
        return ("missed", np.nan, np.nan) if is_bound == 1 else ("correct_silence", np.nan, np.nan)
    t_warn = float(times[int(cross[0])])
    if is_bound == 0:
        return "false_alarm", t_warn, np.nan
    lead = float(tbind_ns - t_warn)
    if lead < timely_min:
        return "late", t_warn, lead
    elif lead <= timely_max:
        return "timely", t_warn, lead
    else:
        return "too_early", t_warn, lead


def compute_metrics(out_df: pd.DataFrame, y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    bound = out_df[out_df["is_bound"] == 1]
    nonb = out_df[out_df["is_bound"] == 0]
    n_b = len(bound)
    n_nb = len(nonb)
    n_timely = int((bound["outcome"] == "timely").sum())
    n_late = int((bound["outcome"] == "late").sum())
    n_early = int((bound["outcome"] == "too_early").sum())
    n_miss = int((bound["outcome"] == "missed").sum())
    n_fa = int((nonb["outcome"] == "false_alarm").sum())
    n_cs = int((nonb["outcome"] == "correct_silence").sum())

    total_warn = n_timely + n_late + n_early + n_fa
    timely_leads = bound.loc[bound["outcome"] == "timely", "lead_ns"].dropna().values
    all_detected_leads = bound.loc[bound["outcome"].isin(["timely", "late", "too_early"]), "lead_ns"].dropna().values

    return {
        "n_bound_eligible": int(n_b),
        "n_nonbound_eligible": int(n_nb),
        "n_timely": n_timely,
        "n_late": n_late,
        "n_too_early": n_early,
        "n_missed": n_miss,
        "n_false_alarm": n_fa,
        "n_correct_silence": n_cs,
        "timely_rate": float(n_timely / n_b) if n_b > 0 else np.nan,
        "median_lead_timely_ns": float(np.median(timely_leads)) if len(timely_leads) else np.nan,
        "median_lead_all_warn_ns": float(np.median(all_detected_leads)) if len(all_detected_leads) else np.nan,
        "no_binding_fa_rate": float(n_fa / n_nb) if n_nb > 0 else np.nan,
        "false_share_of_warnings": float((n_fa + n_early) / total_warn) if total_warn > 0 else np.nan,
        "brier_score": float(brier_score_loss(y_true, y_prob)),
    }


def cluster_bootstrap_diff(out_a: pd.DataFrame, out_b: pd.DataFrame,
                           metric: str, n_boot: int, seed: int) -> dict:
    """Paired cluster bootstrap resampling whole group_prefix clusters."""
    merged = out_a[["traj_id", "group_prefix", "is_bound", "outcome", "lead_ns"]].merge(
        out_b[["traj_id", "outcome", "lead_ns"]], on="traj_id", suffixes=("_a", "_b")
    )
    groups = merged["group_prefix"].unique()
    g_indices = [np.where(merged["group_prefix"].values == g)[0] for g in groups]

    rng = np.random.default_rng(seed)

    def calc(df_sub, suf):
        oc = df_sub[f"outcome_{suf}"].values
        ib = df_sub["is_bound"].values
        ld = df_sub[f"lead_ns_{suf}"].values
        if metric == "timely_rate":
            m = ib == 1
            return float(np.mean(oc[m] == "timely")) if m.any() else np.nan
        elif metric == "no_binding_fa_rate":
            m = ib == 0
            return float(np.mean(oc[m] == "false_alarm")) if m.any() else np.nan
        elif metric == "false_share_of_warnings":
            w = np.isin(oc, ["timely", "late", "too_early", "false_alarm"])
            bad = np.isin(oc, ["false_alarm", "too_early"])
            return float(bad.sum() / w.sum()) if w.any() else np.nan
        elif metric == "median_lead_all_warn_ns":
            m = (ib == 1) & np.isin(oc, ["timely", "late", "too_early"]) & ~np.isnan(ld)
            return float(np.median(ld[m])) if m.any() else np.nan
        raise ValueError(metric)

    obs = calc(merged, "a") - calc(merged, "b")
    diffs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(g_indices), size=len(g_indices))
        idx = np.concatenate([g_indices[k] for k in pick])
        sub = merged.iloc[idx]
        d = calc(sub, "a") - calc(sub, "b")
        if not np.isnan(d):
            diffs.append(d)
    diffs_arr = np.array(diffs)
    return {
        "metric": metric,
        "observed_diff": float(obs),
        "ci_95_lo": float(np.percentile(diffs_arr, 2.5)) if len(diffs_arr) else np.nan,
        "ci_95_hi": float(np.percentile(diffs_arr, 97.5)) if len(diffs_arr) else np.nan,
        "p_two_sided": float(2 * min(np.mean(diffs_arr <= 0), np.mean(diffs_arr >= 0))) if len(diffs_arr) else np.nan,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--criterion", required=True, help="Verified RMSD column key from binding_reconciliation.json")
    args = parser.parse_args()

    cfg = load_config()
    p_cfg = cfg["protocol_from_experiment_md"]
    out_dir = Path(cfg["paths"]["artifacts_dir"])
    cache_dir = out_dir / "cache"

    with open(out_dir / "atom_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)
    role_to_slot = {r: i for i, r in enumerate(mapping["benzamidine"]["canonical_roles"])}

    ref_geom = np.load(out_dir / "reference_geom.npz")
    ref_ben_a = ref_geom["ref_ben_a"]

    manifest = pd.read_csv(out_dir / "manifest.csv")
    # Exclude exact duplicate trajectories
    manifest = manifest[manifest["duplicate_of"].isna() | (manifest["duplicate_of"] == "")].copy().reset_index(drop=True)

    # Derive actual dt_ns and window frame counts from manifest (never hardcoded!)
    dt_ns = float(manifest["dt_ns"].median())
    hist_frames = int(round(p_cfg["history_window_ns"] / dt_ns)) + 1
    horizon_frames = int(round(p_cfg["prediction_horizon_ns"] / dt_ns))
    contact_cutoff = float(p_cfg["contact_cutoff_angstrom"])
    pocket_pos = derive_pocket_residue_positions(Path(cfg["paths"]["reference_pdb"]), mapping, cutoff_a=6.0)

    print(f"Criterion: {args.criterion}")
    print(f"Median dt_ns={dt_ns:.5f} | history={p_cfg['history_window_ns']} ns ({hist_frames} frames) | horizon={p_cfg['prediction_horizon_ns']} ns ({horizon_frames} frames)")
    print(f"Pocket residues (<=6.0 A in 3PTB.pdb): {len(pocket_pos)} | Contact cutoff: {contact_cutoff} A")

    bound_col = f"bound_{args.criterion}"
    tbind_col = f"tbind_{args.criterion}_ns"
    assert bound_col in manifest.columns, f"Unknown criterion: {args.criterion}"

    # Build per-trajectory feature blocks
    rng = np.random.default_rng(p_cfg["random_seed"])
    traj_ids, traj_groups, traj_bound, traj_tbind = [], [], [], []
    X_a_list, X_b_list, X_c_list, X_d_list, X_e_list = [], [], [], [], []
    y_list, t_list, tid_list = [], [], []

    n_excluded_short_or_early = 0
    for _, row in manifest.iterrows():
        tid = row["traj_id"]
        is_bound = int(row[bound_col])
        tbind_ns = float(row[tbind_col]) if is_bound == 1 else np.nan
        npz = np.load(cache_dir / f"{tid}.npz")

        times = npz["times_ns"]
        n_frames = len(times)
        max_elig = n_frames - 1 - horizon_frames
        if is_bound == 1:
            tbind_idx = int(np.where(npz[args.criterion] < p_cfg["binding_rmsd_threshold_angstrom"])[0][0])
            end_elig = min(max_elig, tbind_idx - 1)
        else:
            tbind_idx = -1
            end_elig = max_elig

        start_elig = hist_frames - 1
        if end_elig < start_elig:
            n_excluded_short_or_early += 1
            continue

        idx_elig = np.arange(start_elig, end_elig + 1, dtype=int)
        dist_p = npz["dist_pocket_a"]
        lig_com = npz["lig_com_a"]
        lig_unwrapped = npz["lig_unwrapped_a"]
        rmsd = npz[args.criterion]
        min_res_d = npz["min_res_dist_a"]
        axis_cos, plane_cos = compute_orientation(npz["aligned_lig_a"], ref_ben_a, role_to_slot)

        c_pocket_bin = (min_res_d[:, pocket_pos] <= contact_cutoff).astype(np.float32)
        c_pocket_cnt = c_pocket_bin.sum(axis=1)
        c_total_cnt = (min_res_d <= contact_cutoff).sum(axis=1).astype(np.float32)
        min_prot_dist = min_res_d.min(axis=1)

        xa = dist_p[idx_elig, None]
        xb = np.column_stack([
            dist_p[idx_elig],
            lig_com[idx_elig, 0], lig_com[idx_elig, 1], lig_com[idx_elig, 2],
            axis_cos[idx_elig], plane_cos[idx_elig],
            rmsd[idx_elig],
            c_pocket_cnt[idx_elig], c_total_cnt[idx_elig],
            min_prot_dist[idx_elig],
            c_pocket_bin[idx_elig],
        ]).astype(np.float32)

        xc_mot = extract_motion_features(
            idx_elig, hist_frames, dist_p, lig_com, lig_unwrapped, rmsd, axis_cos, plane_cos,
            c_pocket_cnt, c_total_cnt, c_pocket_bin, shuffle_past=False,
        )
        xd_mot = extract_motion_features(
            idx_elig, hist_frames, dist_p, lig_com, lig_unwrapped, rmsd, axis_cos, plane_cos,
            c_pocket_cnt, c_total_cnt, c_pocket_bin, shuffle_past=True, rng=rng,
        )
        xe_sum = extract_summary_features(
            idx_elig, hist_frames, dist_p, rmsd, axis_cos, plane_cos,
            c_pocket_cnt, c_total_cnt, min_prot_dist,
        )

        xc = np.hstack([xb, xc_mot])
        xd = np.hstack([xb, xd_mot])
        xe = np.hstack([xb, xe_sum])

        if is_bound == 1:
            y = ((idx_elig < tbind_idx) & (tbind_idx <= idx_elig + horizon_frames)).astype(np.int8)
        else:
            y = np.zeros(len(idx_elig), dtype=np.int8)

        traj_ids.append(tid)
        traj_groups.append(row["group_prefix"])
        traj_bound.append(is_bound)
        traj_tbind.append(tbind_ns)

        X_a_list.append(xa)
        X_b_list.append(xb)
        X_c_list.append(xc)
        X_d_list.append(xd)
        X_e_list.append(xe)
        y_list.append(y)
        t_list.append(times[idx_elig])
        tid_list.append(np.full(len(idx_elig), len(traj_ids) - 1, dtype=np.int32))

    meta_df = pd.DataFrame({
        "traj_idx": np.arange(len(traj_ids)),
        "traj_id": traj_ids,
        "group_prefix": traj_groups,
        "is_bound": traj_bound,
        "tbind_ns": traj_tbind,
    })

    print(f"Eligible trajectories: {len(meta_df)} (bound={meta_df['is_bound'].sum()}, non-bound={(meta_df['is_bound']==0).sum()}, excluded_early_or_short={n_excluded_short_or_early})")
    X_models = {
        "A_distance": np.vstack(X_a_list),
        "B_structure": np.vstack(X_b_list),
        "C_motion": np.vstack(X_c_list),
        "D_shuffled_motion": np.vstack(X_d_list),
        "E_historical_avg": np.vstack(X_e_list),
    }
    y_all = np.concatenate(y_list)
    t_all = np.concatenate(t_list)
    tid_all = np.concatenate(tid_list)
    print(f"Total eligible frames: {len(y_all)} (positive rate: {y_all.mean():.4f})")
    for k, v in X_models.items():
        print(f"  {k:20s}: {v.shape[1]} features")

    # 5-fold StratifiedGroupKFold on whole starting-condition groups
    n_folds = int(p_cfg["n_cv_folds"])
    sgkf = StratifiedGroupKFold(n_splits=n_folds)
    traj_folds = np.zeros(len(meta_df), dtype=int)
    for f_idx, (_, va_idx) in enumerate(sgkf.split(meta_df, meta_df["is_bound"], meta_df["group_prefix"])):
        traj_folds[va_idx] = f_idx
    meta_df["fold"] = traj_folds

    summary_rows = []
    all_outcomes = {}
    replay_store = {}

    for mname, X_all in X_models.items():
        print(f"\n--- Running 5-fold grouped CV: {mname} ---", flush=True)
        oof_probs = np.zeros(len(y_all), dtype=np.float32)
        outcome_rows = []

        for f_idx in range(n_folds):
            tr_trajs = meta_df[meta_df["fold"] != f_idx]["traj_idx"].values
            te_trajs = meta_df[meta_df["fold"] == f_idx]["traj_idx"].values
            tr_mask = np.isin(tid_all, tr_trajs)
            te_mask = np.isin(tid_all, te_trajs)

            # Inner 4-group split to calibrate threshold WITHOUT touching test fold
            tr_meta = meta_df[meta_df["fold"] != f_idx].copy().reset_index(drop=True)
            inner_scores = {}
            inner_bound = {}
            inner_folds = sorted(tr_meta["fold"].unique())
            for inf in inner_folds:
                itr_t = tr_meta[tr_meta["fold"] != inf]["traj_idx"].values
                iva_t = tr_meta[tr_meta["fold"] == inf]["traj_idx"].values
                itr_m = np.isin(tid_all, itr_t)
                iva_m = np.isin(tid_all, iva_t)
                imodel = fit_lgbm(X_all[itr_m], y_all[itr_m], seed=p_cfg["random_seed"] + f_idx * 10 + inf)
                iva_p = imodel.predict_proba(X_all[iva_m])[:, 1]
                iva_tid = tid_all[iva_m]
                for tj in iva_t:
                    tm = iva_tid == tj
                    inner_scores[meta_df.loc[tj, "traj_id"]] = iva_p[tm]
                    inner_bound[meta_df.loc[tj, "traj_id"]] = int(meta_df.loc[tj, "is_bound"])

            frozen_thr = calibrate_threshold(inner_scores, inner_bound, float(p_cfg["false_alarm_target"]))

            # Fit final outer-fold model on all 4 training folds and replay held-out fold
            model = fit_lgbm(X_all[tr_mask], y_all[tr_mask], seed=p_cfg["random_seed"] + f_idx)
            te_p = model.predict_proba(X_all[te_mask])[:, 1]
            oof_probs[te_mask] = te_p

            te_tid = tid_all[te_mask]
            te_time = t_all[te_mask]
            for tj in te_trajs:
                tm = te_tid == tj
                t_seq = te_time[tm]
                p_seq = te_p[tm]
                is_b = int(meta_df.loc[tj, "is_bound"])
                tb = float(meta_df.loc[tj, "tbind_ns"]) if is_b == 1 else np.nan
                oc, t_warn, lead = score_first_warning(
                    t_seq, p_seq, frozen_thr, is_b, tb,
                    float(p_cfg["timely_min_lead_ns"]), float(p_cfg["timely_max_lead_ns"]),
                )
                outcome_rows.append({
                    "model": mname,
                    "fold": f_idx,
                    "traj_id": meta_df.loc[tj, "traj_id"],
                    "group_prefix": meta_df.loc[tj, "group_prefix"],
                    "is_bound": is_b,
                    "tbind_ns": tb,
                    "frozen_threshold": frozen_thr,
                    "outcome": oc,
                    "t_warn_ns": t_warn,
                    "lead_ns": lead,
                })

        out_df = pd.DataFrame(outcome_rows)
        all_outcomes[mname] = out_df
        met = compute_metrics(out_df, y_all, oof_probs)
        met["model"] = mname
        met["n_features"] = X_all.shape[1]
        summary_rows.append(met)
        replay_store[mname] = oof_probs

        print(
            f"  timely={met['timely_rate']*100:.1f}% | med_lead_timely={met['median_lead_timely_ns']:.2f} ns | "
            f"FA(nb)={met['no_binding_fa_rate']*100:.1f}% | false_share={met['false_share_of_warnings']*100:.1f}% | "
            f"brier={met['brier_score']:.4f}"
        )

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "results_summary.csv", index=False)

    outcomes_df = pd.concat(all_outcomes.values(), ignore_index=True)
    outcomes_df.to_csv(out_dir / "trajectory_outcomes.csv", index=False)

    # Save replay scores for Figure 2
    np.savez_compressed(
        out_dir / "replay_scores.npz",
        tid_all=tid_all,
        t_all=t_all,
        y_all=y_all,
        **{k: v for k, v in replay_store.items()},
    )
    meta_df.to_csv(out_dir / "eligible_meta.csv", index=False)

    # Paired cluster bootstrap comparisons
    boot_results = {}
    pairs = [
        ("C_motion", "B_structure"),
        ("C_motion", "A_distance"),
        ("C_motion", "D_shuffled_motion"),
        ("C_motion", "E_historical_avg"),
        ("E_historical_avg", "B_structure"),
        ("D_shuffled_motion", "B_structure"),
    ]
    for ma, mb in pairs:
        key = f"{ma}_minus_{mb}"
        boot_results[key] = [
            cluster_bootstrap_diff(all_outcomes[ma], all_outcomes[mb], met_name,
                                   int(p_cfg["n_bootstrap"]), int(p_cfg["random_seed"]))
            for met_name in ["timely_rate", "no_binding_fa_rate", "false_share_of_warnings", "median_lead_all_warn_ns"]
        ]

    with open(out_dir / "paired_bootstrap.json", "w", encoding="utf-8") as f:
        json.dump(boot_results, f, indent=2)

    print(f"\nSaved: results_summary.csv, trajectory_outcomes.csv, paired_bootstrap.json, replay_scores.npz")


if __name__ == "__main__":
    main()
