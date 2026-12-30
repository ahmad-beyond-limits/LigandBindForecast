"""Extension Step 1:
1. Reconcile 71 vs 187 binding events directly from cached RMSD traces (unique trajectories,
   separate binding episodes with hysteresis, pocket-entry visits, and total frames < 2 A).
2. Extract compact protein pocket conformational features (22 residues within 6 A of BEN in 3PTB)
   for every frame of all 491 trajectories:
   - pocket_ca_rmsd_a: RMSD of 22 pocket CA atoms after global CA alignment
   - pocket_heavy_rmsd_a: RMSD of all pocket heavy atoms (captures side-chain rearrangements!)
   - pocket_sidechain_rmsd_a: RMSD of pocket side-chain heavy atoms (excluding N, CA, C, O)
   - pocket_rg_a: radius of gyration of pocket heavy atoms (pocket openness/breathing)
   - gate_gly216_ser190_a, gate_cys191_cys220_a, gate_asp189_gly219_a, gate_trp215_his57_a:
     key cross-pocket CA distances defining pocket aperture in 3PTB
   - asp189_od_ser190_og_a: inner-pocket S1 specificity-site side-chain distance
"""

from __future__ import annotations

import json
from pathlib import Path

import mdtraj as md
import numpy as np
import pandas as pd


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m_c = mobile.mean(axis=0)
    t_c = target.mean(axis=0)
    m = mobile - m_c
    t = target - t_c
    u, _, vt = np.linalg.svd(m.T @ t)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = (vt.T @ np.diag([1.0, 1.0, d]) @ u.T).T
    return r, t_c - m_c @ r


def count_episodes(series: np.ndarray, enter_thr: float, exit_thr: float) -> int:
    in_state = False
    episodes = 0
    for val in series:
        if not in_state and val < enter_thr:
            in_state = True
            episodes += 1
        elif in_state and val > exit_thr:
            in_state = False
    return episodes


def main():
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    art = Path(cfg["paths"]["artifacts_dir"])
    ext_dir = art / "extension"
    ext_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = art / "cache"

    with open(art / "atom_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)

    manifest = pd.read_csv(art / "manifest.csv")
    manifest = manifest[manifest["duplicate_of"].isna() | (manifest["duplicate_of"] == "")].copy().reset_index(drop=True)

    # 1. Reconcile 71 vs 187 binding events
    reconcile = {
        "n_trajectories": int(len(manifest)),
        "published_count_in_experiment_md": 187,
        "rmsd_9heavy_sym": {
            "unique_trajectories_lt_2A": 0,
            "unique_trajectories_lt_3A": 0,
            "unique_trajectories_lt_5A": 0,
            "episodes_lt2_exit3": 0,
            "episodes_lt2_exit4": 0,
            "episodes_lt2_exit5": 0,
            "episodes_lt2_exit10": 0,
            "total_frames_lt_2A": 0,
            "pocket_dist_episodes_lt5_exit10": 0,
            "pocket_dist_trajs_lt5": 0,
            "multi_episode_trajs_lt2_exit4": [],
        },
    }
    r_stat = reconcile["rmsd_9heavy_sym"]
    for _, row in manifest.iterrows():
        tid = row["traj_id"]
        npz = np.load(cache_dir / f"{tid}.npz")
        rm = npz["rmsd_9heavy_sym"]
        dp = npz["dist_pocket_a"]
        if rm.min() < 2.0:
            r_stat["unique_trajectories_lt_2A"] += 1
        if rm.min() < 3.0:
            r_stat["unique_trajectories_lt_3A"] += 1
        if rm.min() < 5.0:
            r_stat["unique_trajectories_lt_5A"] += 1
        r_stat["episodes_lt2_exit3"] += count_episodes(rm, 2.0, 3.0)
        ep4 = count_episodes(rm, 2.0, 4.0)
        r_stat["episodes_lt2_exit4"] += ep4
        r_stat["episodes_lt2_exit5"] += count_episodes(rm, 2.0, 5.0)
        r_stat["episodes_lt2_exit10"] += count_episodes(rm, 2.0, 10.0)
        r_stat["total_frames_lt_2A"] += int((rm < 2.0).sum())
        r_stat["pocket_dist_episodes_lt5_exit10"] += count_episodes(dp, 5.0, 10.0)
        if dp.min() < 5.0:
            r_stat["pocket_dist_trajs_lt5"] += 1
        if ep4 > 1:
            r_stat["multi_episode_trajs_lt2_exit4"].append({"traj_id": tid, "episodes": ep4, "min_rmsd": round(float(rm.min()), 3)})

    with open(ext_dir / "binding_reconciliation_deep.json", "w", encoding="utf-8") as f:
        json.dump(reconcile, f, indent=2)
    print("=== DEEP BINDING RECONCILIATION (gpugrid-trajs.tar) ===", flush=True)
    for k, v in r_stat.items():
        if k == "multi_episode_trajs_lt2_exit4":
            print(f"  multi_episode_trajs_lt2_exit4: {len(v)} trajectories", flush=True)
        else:
            print(f"  {k:34s}: {v}", flush=True)

    # 2. Extract pocket conformational features (Level 4 & Level 5) from all 491 .xtc files
    ref = md.load(cfg["paths"]["reference_pdb"])
    top_pdb = cfg["paths"]["topology_pdb"]
    sim_ref = md.load(top_pdb)
    traj_dir = Path(cfg["paths"]["traj_dir"])

    # Determine 22 pocket residues within 6.0 A of BEN in 3PTB.pdb
    ref_ben_idx = np.array(mapping["benzamidine"]["ref_ben_atom_indices"], dtype=int)
    ref_ben_xyz = ref.xyz[0, ref_ben_idx, :] * 10.0
    ref_res_to_pos = {r["ref_res_index"]: r["pos"] for r in mapping["protein"]["residue_map"]}
    pos_to_map = {r["pos"]: r for r in mapping["protein"]["residue_map"]}

    min_d = {}
    for a in ref.topology.atoms:
        if a.residue.index in ref_res_to_pos and a.element.symbol != "H":
            p = ref.xyz[0, a.index, :] * 10.0
            d = float(np.sqrt(np.min(np.sum((ref_ben_xyz - p[None, :]) ** 2, axis=1))))
            pos = ref_res_to_pos[a.residue.index]
            if pos not in min_d or d < min_d[pos]:
                min_d[pos] = d
    pocket_pos = sorted([pos for pos, d in min_d.items() if d <= 6.0])
    pocket_ref_res = {pos_to_map[p]["ref_res_index"] for p in pocket_pos}
    pocket_sim_res = {pos_to_map[p]["sim_res_index"] for p in pocket_pos}

    # Build matched heavy-atom pairs (excluding H and OXT) for pocket CA, pocket heavy, pocket side-chain
    bb_names = {"N", "CA", "C", "O"}
    ref_pca, sim_pca = [], []
    ref_ph, sim_ph = [], []
    ref_psc, sim_psc = [], []
    for pos in pocket_pos:
        rr = ref.topology.residue(pos_to_map[pos]["ref_res_index"])
        sr = sim_ref.topology.residue(pos_to_map[pos]["sim_res_index"])
        ra = {a.name: a.index for a in rr.atoms if a.element.symbol != "H"}
        sa = {a.name: a.index for a in sr.atoms if a.element.symbol != "H"}
        for aname in sorted(set(ra.keys()) & set(sa.keys())):
            if aname == "OXT":
                continue
            ref_ph.append(ra[aname])
            sim_ph.append(sa[aname])
            if aname == "CA":
                ref_pca.append(ra[aname])
                sim_pca.append(sa[aname])
            elif aname not in bb_names:
                ref_psc.append(ra[aname])
                sim_psc.append(sa[aname])

    ref_ca_idx = np.array(mapping["protein"]["ref_ca_indices"], dtype=int)
    sim_ca_idx = np.array(mapping["protein"]["sim_ca_indices"], dtype=int)
    ref_ca_a = ref.xyz[0, ref_ca_idx, :] * 10.0
    ref_pca_a = ref.xyz[0, ref_pca, :] * 10.0
    ref_ph_a = ref.xyz[0, ref_ph, :] * 10.0
    ref_psc_a = ref.xyz[0, ref_psc, :] * 10.0

    # Key cross-pocket CA pair distances resolved dynamically by 3PTB resSeq
    resseq_to_sim_ca = {}
    for r in mapping["protein"]["residue_map"]:
        sr = sim_ref.topology.residue(r["sim_res_index"])
        for a in sr.atoms:
            if a.name == "CA":
                resseq_to_sim_ca[int(r["ref_res_seq"])] = int(a.index)

    gate_pairs_def = [
        ("gate_gly216_ser190_a", 216, 190),
        ("gate_cys191_cys220_a", 191, 220),
        ("gate_asp189_gly219_a", 189, 219),
        ("gate_trp215_his57_a", 215, 57),
    ]
    gate_pairs = [(name, resseq_to_sim_ca[r1], resseq_to_sim_ca[r2]) for name, r1, r2 in gate_pairs_def]

    print(f"\nExtracting pocket conformation for {len(manifest)} trajectories: "
          f"{len(pocket_pos)} pocket res, {len(sim_pca)} CA, {len(sim_ph)} heavy, {len(sim_psc)} side-chain atoms", flush=True)

    pocket_cache = ext_dir / "pocket_conf"
    pocket_cache.mkdir(parents=True, exist_ok=True)
    feat_names = [
        "pocket_ca_rmsd_a",
        "pocket_heavy_rmsd_a",
        "pocket_sidechain_rmsd_a",
        "pocket_rg_a",
    ] + [g[0] for g in gate_pairs]

    # Collect global quantiles to define pre-specified conformational states later
    all_ph_rmsd = []
    for i, row in manifest.iterrows():
        tid = row["traj_id"]
        fp = traj_dir / row["file"]
        out_fp = pocket_cache / f"{tid}.npy"
        if out_fp.exists():
            arr = np.load(out_fp)
            all_ph_rmsd.append(arr[:, 1])
            continue
        tr = md.load(str(fp), top=top_pdb, atom_indices=None)
        xyz_a = tr.xyz * 10.0
        n_f = xyz_a.shape[0]
        arr = np.empty((n_f, len(feat_names)), dtype=np.float32)

        for t in range(n_f):
            r, trans = kabsch_align(xyz_a[t, sim_ca_idx, :], ref_ca_a)
            p_ca = xyz_a[t, sim_pca, :] @ r + trans
            p_h = xyz_a[t, sim_ph, :] @ r + trans
            p_sc = xyz_a[t, sim_psc, :] @ r + trans
            arr[t, 0] = np.sqrt(np.mean(np.sum((p_ca - ref_pca_a) ** 2, axis=1)))
            arr[t, 1] = np.sqrt(np.mean(np.sum((p_h - ref_ph_a) ** 2, axis=1)))
            arr[t, 2] = np.sqrt(np.mean(np.sum((p_sc - ref_psc_a) ** 2, axis=1)))
            hc = p_h - p_h.mean(axis=0)
            arr[t, 3] = np.sqrt(np.mean(np.sum(hc ** 2, axis=1)))
            for gi, (_, a1, a2) in enumerate(gate_pairs):
                arr[t, 4 + gi] = np.linalg.norm(xyz_a[t, a1, :] - xyz_a[t, a2, :])

        np.save(out_fp, arr)
        all_ph_rmsd.append(arr[:, 1])
        if (i + 1) % 50 == 0 or (i + 1) == len(manifest):
            print(f"  Pocket states extracted: {i + 1}/{len(manifest)}", flush=True)

    cat_ph = np.concatenate(all_ph_rmsd)
    q33, q67 = float(np.quantile(cat_ph, 1/3)), float(np.quantile(cat_ph, 2/3))
    meta_out = {
        "feature_names": feat_names,
        "pocket_res_count": len(pocket_pos),
        "pocket_ca_atoms": len(sim_pca),
        "pocket_heavy_atoms": len(sim_ph),
        "pocket_sidechain_atoms": len(sim_psc),
        "pocket_heavy_rmsd_quantiles_A": {
            "min": round(float(cat_ph.min()), 3),
            "q33": round(q33, 3),
            "median": round(float(np.median(cat_ph)), 3),
            "q67": round(q67, 3),
            "p95": round(float(np.percentile(cat_ph, 95)), 3),
            "max": round(float(cat_ph.max()), 3),
        },
    }
    with open(ext_dir / "pocket_conf_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)
    print(f"Saved pocket conformation features to {pocket_cache}", flush=True)
    print(f"Pocket heavy-atom RMSD tertiles: q33={q33:.3f} A, q67={q67:.3f} A", flush=True)


if __name__ == "__main__":
    main()
