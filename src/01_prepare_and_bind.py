"""Gates 1 & 2: Standardize trajectories, align to 3PTB, detect duplicates/groups,
cache compact ligand + residue-contact features, and reconcile first binding events.

Everything is driven by config.json and artifacts/atom_mapping.json (zero hardcoding).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import mdtraj as md
import numpy as np
import pandas as pd


def kabsch_align(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute optimal rigid rotation R and translation t such that (mobile @ R + t) ~= target.

    mobile, target: shape (N, 3)
    returns: R (3, 3), t (3,), rmsd (float)
    """
    m_cent = mobile.mean(axis=0)
    t_cent = target.mean(axis=0)
    m = mobile - m_cent
    t = target - t_cent
    h = m.T @ t
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    diag = np.diag([1.0, 1.0, d])
    r = (vt.T @ diag @ u.T).T  # right-multiply convention: m @ r ~= t
    aligned = m @ r + t_cent
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - target) ** 2, axis=1))))
    return r, t_cent - m_cent @ r, rmsd


def minimum_image_shift_ligand(prot_com_a: np.ndarray, lig_xyz_a: np.ndarray, box_a: np.ndarray) -> np.ndarray:
    """Shift ligand into the minimum-image convention relative to protein COM when box is orthorhombic/valid."""
    if np.any(box_a <= 0):
        return lig_xyz_a
    lig_com = lig_xyz_a.mean(axis=0)
    delta = lig_com - prot_com_a
    shift = -np.round(delta / box_a) * box_a
    return lig_xyz_a + shift


def sym_rmsd_series(aligned_lig_a: np.ndarray, ref_lig_a: np.ndarray,
                    perms: list[list[int]], atom_slots: list[int] | None = None) -> np.ndarray:
    """Compute min RMSD (Angstrom) across exact BEN symmetry permutations without re-fitting."""
    if atom_slots is None:
        slots = np.arange(ref_lig_a.shape[0])
    else:
        slots = np.array(atom_slots, dtype=int)
    ref_sub = ref_lig_a[slots]  # (K, 3)
    best = None
    for p in perms:
        p_slots = [p[s] for s in slots]
        diff = aligned_lig_a[:, p_slots, :] - ref_sub[None, :, :]
        rmsd = np.sqrt(np.mean(np.sum(diff ** 2, axis=2), axis=1))
        best = rmsd if best is None else np.minimum(best, rmsd)
    return best


def compute_res_min_distances(prot_heavy_xyz_a: np.ndarray, prot_heavy_res_idx: np.ndarray,
                              n_res: int, lig_xyz_a: np.ndarray, cutoff_a: float = 10.0) -> np.ndarray:
    """Fast minimum heavy-atom distance (Angstrom) from each protein residue to any BEN heavy atom.

    Uses a coarse COM pre-filter (cutoff_a + 12 A) per frame so non-nearby frames stay fast.
    Distances beyond cutoff_a are capped to a sentinel (cutoff_a + 5.0) to keep output clean.
    """
    n_frames = lig_xyz_a.shape[0]
    cap = cutoff_a + 5.0
    out = np.full((n_frames, n_res), cap, dtype=np.float32)

    lig_com = lig_xyz_a.mean(axis=1)  # (T, 3)
    # Pre-split atom indices per residue
    res_slices = [np.where(prot_heavy_res_idx == r)[0] for r in range(n_res)]

    for t in range(n_frames):
        px = prot_heavy_xyz_a[t]
        lx = lig_xyz_a[t]
        lc = lig_com[t]
        # Rough distance from every protein heavy atom to ligand centroid
        d2_c = np.sum((px - lc[None, :]) ** 2, axis=1)
        near_atoms = np.where(d2_c <= (cutoff_a + 8.0) ** 2)[0]
        if near_atoms.size == 0:
            continue
        near_res = np.unique(prot_heavy_res_idx[near_atoms])
        for r in near_res:
            ra = px[res_slices[r]]  # (nr, 3)
            # Pairwise squared distance to 9 BEN heavy atoms
            d2 = np.sum((ra[:, None, :] - lx[None, :, :]) ** 2, axis=2)
            out[t, r] = float(np.sqrt(d2.min()))
    return out


def first_below(series: np.ndarray, times_ns: np.ndarray, threshold: float) -> tuple[int, float]:
    idx = np.where(series < threshold)[0]
    if idx.size == 0:
        return -1, float("nan")
    i = int(idx[0])
    return i, float(times_ns[i])


def main():
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    out_dir = Path(cfg["paths"]["artifacts_dir"])
    with open(out_dir / "atom_mapping.json", "r", encoding="utf-8") as f:
        mapping = json.load(f)

    ref_pdb = Path(cfg["paths"]["reference_pdb"])
    top_pdb = Path(cfg["paths"]["topology_pdb"])
    traj_dir = Path(cfg["paths"]["traj_dir"])
    cache_dir = out_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    ref = md.load(str(ref_pdb))
    ref_ca_idx = np.array(mapping["protein"]["ref_ca_indices"], dtype=int)
    sim_ca_idx = np.array(mapping["protein"]["sim_ca_indices"], dtype=int)
    ref_ben_idx = np.array(mapping["benzamidine"]["ref_ben_atom_indices"], dtype=int)
    sim_ben_idx = np.array(mapping["benzamidine"]["sim_ben_atom_indices"], dtype=int)
    sym_perms = mapping["benzamidine"]["symmetry_permutations"]
    roles = mapping["benzamidine"]["canonical_roles"]
    role_to_slot = {r: i for i, r in enumerate(roles)}

    # Reference coordinates in Angstrom
    ref_ca_a = ref.xyz[0, ref_ca_idx, :] * 10.0
    ref_ben_a = ref.xyz[0, ref_ben_idx, :] * 10.0
    ref_ben_centroid_a = ref_ben_a.mean(axis=0)

    # Identify protein heavy atoms in simulation topology and their canonical residue position (0..222)
    sim_top = md.load(str(top_pdb)).topology
    sim_prot_res_order = {r["sim_res_index"]: r["pos"] for r in mapping["protein"]["residue_map"]}
    prot_heavy_idx = []
    prot_heavy_res_pos = []
    for a in sim_top.atoms:
        if a.residue.index in sim_prot_res_order and a.element.symbol != "H":
            prot_heavy_idx.append(a.index)
            prot_heavy_res_pos.append(sim_prot_res_order[a.residue.index])
    prot_heavy_idx = np.array(prot_heavy_idx, dtype=int)
    prot_heavy_res_pos = np.array(prot_heavy_res_pos, dtype=int)
    n_res = len(mapping["protein"]["residue_map"])

    # Candidate RMSD definitions to reconcile against published 187 events
    rmsd_defs = {
        "rmsd_9heavy_sym": list(range(9)),
        "rmsd_3_n0_n1_cpara": [role_to_slot["n0"], role_to_slot["n1"], role_to_slot["c_para"]],
        "rmsd_3_camid_cipso_cpara": [role_to_slot["c_amid"], role_to_slot["c_ipso"], role_to_slot["c_para"]],
        "rmsd_3_camid_n0_n1": [role_to_slot["c_amid"], role_to_slot["n0"], role_to_slot["n1"]],
        "rmsd_3_n0_n1_cipso": [role_to_slot["n0"], role_to_slot["n1"], role_to_slot["c_ipso"]],
        "rmsd_3_o0_o1_cpara": [role_to_slot["o0"], role_to_slot["o1"], role_to_slot["c_para"]],
    }
    thresh = float(cfg["protocol_from_experiment_md"]["binding_rmsd_threshold_angstrom"])
    contact_cutoff = float(cfg["protocol_from_experiment_md"]["contact_cutoff_angstrom"])

    # Verified uniform frame spacing from Gate 0 (because .xtc header wraps every 50 frames)
    frame_dt_ns = float(cfg["verified_from_gate0"]["frame_dt_ns"])
    xtc_files = sorted(traj_dir.glob("*.xtc"))
    print(f"Processing {len(xtc_files)} trajectories (frame_dt_ns={frame_dt_ns}) -> {cache_dir}", flush=True)

    rows = []
    seen_hashes: dict[str, str] = {}
    init_centroids = []

    for i, fp in enumerate(xtc_files):
        m = re.match(r"^(I\d+)(R\d+)", fp.name)
        group_prefix = m.group(1) if m else "UNKNOWN"
        rep_id = m.group(2) if m else "UNKNOWN"

        tr = md.load(str(fp), top=str(top_pdb))
        n_frames = int(tr.n_frames)
        # Monotonic frame-indexed time (avoids wrapped .xtc header timestamps 0..4.9 x 20)
        times_ns = np.arange(n_frames, dtype=np.float32) * frame_dt_ns
        dt_ns = frame_dt_ns
        dur_ns = float(times_ns[-1]) if n_frames > 0 else 0.0

        xyz_a = tr.xyz * 10.0  # nm -> Angstrom
        has_box = tr.unitcell_lengths is not None
        boxes_a = tr.unitcell_lengths * 10.0 if has_box else np.zeros((n_frames, 3))

        aligned_lig = np.empty((n_frames, 9, 3), dtype=np.float32)
        ca_rmsds = np.empty(n_frames, dtype=np.float32)
        lig_mic_step_a = np.zeros((n_frames, 3), dtype=np.float32)  # PBC-unwrapped step vector in 3PTB frame
        pbc_shifted_frames = 0
        prev_lig_com_raw = None

        # Align every frame to 3PTB CA reference
        for t in range(n_frames):
            prot_ca = xyz_a[t, sim_ca_idx, :]
            lig_raw = xyz_a[t, sim_ben_idx, :]
            lig_com_raw = lig_raw.mean(axis=0)
            lig = lig_raw
            if has_box:
                lig_new = minimum_image_shift_ligand(prot_ca.mean(axis=0), lig_raw, boxes_a[t])
                if not np.allclose(lig_new, lig_raw):
                    pbc_shifted_frames += 1
                    lig = lig_new
            r, trans, ca_rmsd = kabsch_align(prot_ca, ref_ca_a)
            aligned_lig[t] = lig @ r + trans
            ca_rmsds[t] = ca_rmsd

            if prev_lig_com_raw is not None:
                d_raw = lig_com_raw - prev_lig_com_raw
                if has_box and np.all(boxes_a[t] > 0):
                    d_raw = d_raw - np.round(d_raw / boxes_a[t]) * boxes_a[t]
                lig_mic_step_a[t] = (d_raw @ r).astype(np.float32)
            prev_lig_com_raw = lig_com_raw

        # Cumulative unwrapped ligand displacement trajectory (no PBC jumps!)
        lig_unwrapped_a = np.cumsum(lig_mic_step_a, axis=0).astype(np.float32)

        # Duplicate check via hash of first 5 aligned ligand frames (rounded 0.001 A)
        k_hash = min(5, n_frames)
        sig = hashlib.md5(np.round(aligned_lig[:k_hash], 3).tobytes()).hexdigest()
        dup_of = seen_hashes.get(sig, "")
        if not dup_of:
            seen_hashes[sig] = fp.name

        init_centroids.append(aligned_lig[0].mean(axis=0))

        # Ligand centroid distance to reference bound centroid
        lig_com = aligned_lig.mean(axis=1)  # (T, 3)
        dist_pocket = np.linalg.norm(lig_com - ref_ben_centroid_a[None, :], axis=1).astype(np.float32)

        # Compute un-permuted 9-atom RMSD + all symmetry-aware candidate definitions
        diff_raw = aligned_lig - ref_ben_a[None, :, :]
        rmsd_raw = np.sqrt(np.mean(np.sum(diff_raw ** 2, axis=2), axis=1)).astype(np.float32)

        rmsd_dict = {"rmsd_9heavy_raw": rmsd_raw}
        for name, slots in rmsd_defs.items():
            rmsd_dict[name] = sym_rmsd_series(aligned_lig, ref_ben_a, sym_perms, slots).astype(np.float32)

        # Minimum heavy-atom distance from each of 223 protein residues to BEN
        # (shift ligand in raw frame matches prot_heavy frame only if PBC shift applied)
        lig_for_dist = xyz_a[:, sim_ben_idx, :]
        if has_box:
            for t in range(n_frames):
                lig_for_dist[t] = minimum_image_shift_ligand(xyz_a[t, sim_ca_idx, :].mean(axis=0), lig_for_dist[t], boxes_a[t])
        min_res_dist = compute_res_min_distances(
            xyz_a[:, prot_heavy_idx, :], prot_heavy_res_pos, n_res, lig_for_dist, cutoff_a=max(contact_cutoff * 2.0, 8.0)
        )

        # Save compact per-trajectory cache
        stem = fp.name.replace(".xtc", "")
        np.savez_compressed(
            cache_dir / f"{stem}.npz",
            times_ns=times_ns.astype(np.float32),
            aligned_lig_a=aligned_lig,
            lig_com_a=lig_com.astype(np.float32),
            lig_unwrapped_a=lig_unwrapped_a,
            dist_pocket_a=dist_pocket,
            ca_rmsd_a=ca_rmsds,
            min_res_dist_a=min_res_dist,
            **rmsd_dict,
        )

        row = {
            "traj_id": stem,
            "file": fp.name,
            "group_prefix": group_prefix,
            "rep_id": rep_id,
            "n_frames": n_frames,
            "dt_ns": round(dt_ns, 5),
            "duration_ns": round(dur_ns, 3),
            "prot_ca_rmsd_median_A": round(float(np.median(ca_rmsds)), 3),
            "prot_ca_rmsd_max_A": round(float(np.max(ca_rmsds)), 3),
            "pbc_shifted_frames": pbc_shifted_frames,
            "duplicate_of": dup_of,
            "init_dist_to_pocket_A": round(float(dist_pocket[0]), 3),
            "min_dist_to_pocket_A": round(float(dist_pocket.min()), 3),
            "init_com_x": round(float(lig_com[0, 0]), 3),
            "init_com_y": round(float(lig_com[0, 1]), 3),
            "init_com_z": round(float(lig_com[0, 2]), 3),
        }
        for rname, arr in rmsd_dict.items():
            fidx, tbind = first_below(arr, times_ns, thresh)
            row[f"min_{rname}"] = round(float(arr.min()), 3)
            row[f"bound_{rname}"] = int(fidx >= 0)
            row[f"tbind_{rname}_ns"] = round(tbind, 4) if fidx >= 0 else np.nan
        rows.append(row)

        if (i + 1) % 25 == 0 or (i + 1) == len(xtc_files):
            print(f"  Processed {i + 1}/{len(xtc_files)} trajectories...", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "manifest.csv", index=False)

    # Save reference bound geometry for Phase 3 feature extraction
    np.savez(
        out_dir / "reference_geom.npz",
        ref_ca_a=ref_ca_a.astype(np.float32),
        ref_ben_a=ref_ben_a.astype(np.float32),
        ref_ben_centroid_a=ref_ben_centroid_a.astype(np.float32),
    )

    # Summarize binding event reconciliation vs published 187
    pub = cfg["protocol_from_experiment_md"]["published_binding_events"]
    recon = {
        "n_trajectories": int(len(df)),
        "n_duplicates": int((df["duplicate_of"] != "").sum()),
        "n_unique_group_prefixes": int(df["group_prefix"].nunique()),
        "published_binding_events": int(pub),
        "threshold_angstrom": thresh,
        "criterion_counts": {},
    }
    print("\n=== GATE 2: BINDING EVENT RECONCILIATION ===")
    print(f"Total trajectories: {len(df)} | Duplicates: {recon['n_duplicates']} | Groups (I<id>): {recon['n_unique_group_prefixes']}")
    print(f"Published target: {pub} binding events (< {thresh} A)")
    for rname in ["rmsd_9heavy_raw"] + list(rmsd_defs.keys()):
        col_b = f"bound_{rname}"
        col_t = f"tbind_{rname}_ns"
        n_b = int(df[col_b].sum())
        n_hist = int(((df[col_b] == 1) & (df[col_t] >= cfg["protocol_from_experiment_md"]["history_window_ns"])).sum())
        n_never = int((df[col_b] == 0).sum())
        recon["criterion_counts"][rname] = {
            "n_bound": n_b,
            "diff_from_published": n_b - pub,
            "n_bound_with_history": n_hist,
            "n_never_bound": n_never,
        }
        print(f"  {rname:26s}: bound={n_b:3d} (diff={n_b - pub:+4d}) | with >=2ns hist={n_hist:3d} | never={n_never:3d}")

    with open(out_dir / "binding_reconciliation.json", "w", encoding="utf-8") as f:
        json.dump(recon, f, indent=2)
    print(f"\nSaved: {out_dir / 'manifest.csv'} and {out_dir / 'binding_reconciliation.json'}")


if __name__ == "__main__":
    main()
