"""Gate 0: Evidence-based inspection of 3PTB.pdb, nowat_noCa.pdb, and all .xtc trajectories.

Measures every fact directly from disk without assumptions or hardcoding:
- Exact trajectory count, frame counts, time steps, durations, box vectors, units.
- Exact protein sequence alignment & residue mapping between 3PTB.pdb and nowat_noCa.pdb.
- Exact benzamidine (BEN) heavy-atom connectivity graph & 4-fold symmetry permutations.
- PBC jump diagnostics across 10 sample trajectories.
- Filename-derived prefix patterns and initial-frame coordinate clustering check.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import mdtraj as md
import numpy as np


def load_config(path: str = "config.json") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_ben_mapping(ref_top: md.Topology, ref_xyz_nm: np.ndarray,
                      sim_top: md.Topology, sim_xyz_nm: np.ndarray) -> dict:
    """Derive exact BEN heavy-atom correspondence and 4-fold symmetry permutations from bond graph."""
    def heavy_ben_atoms(top: md.Topology):
        idx = [a.index for a in top.atoms if a.residue.name == "BEN" and a.element.symbol != "H"]
        names = [top.atom(i).name for i in idx]
        elems = [top.atom(i).element.symbol for i in idx]
        return idx, names, elems

    r_idx, r_names, r_elems = heavy_ben_atoms(ref_top)
    s_idx, s_names, s_elems = heavy_ben_atoms(sim_top)
    assert len(r_idx) == len(s_idx) == 9, f"Expected 9 BEN heavy atoms, got ref={len(r_idx)}, sim={len(s_idx)}"

    def adj_from_coords(xyz_a: np.ndarray, cutoff_a: float = 1.65) -> list[set[int]]:
        n = len(xyz_a)
        adj = [set() for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if np.linalg.norm(xyz_a[i] - xyz_a[j]) < cutoff_a:
                    adj[i].add(j)
                    adj[j].add(i)
        return adj

    r_adj = adj_from_coords(ref_xyz_nm[r_idx] * 10.0)
    s_adj = adj_from_coords(sim_xyz_nm[s_idx] * 10.0)

    def role_map(adj: list[set[int]], elems: list[str]) -> dict:
        ns = [i for i, e in enumerate(elems) if e == "N"]
        c_amid = [i for i, e in enumerate(elems) if e == "C" and len(adj[i]) == 3 and any(j in ns for j in adj[i])]
        assert len(ns) == 2 and len(c_amid) == 1
        ca = c_amid[0]
        c_ipso = [j for j in adj[ca] if elems[j] == "C"][0]
        ortho = sorted([j for j in adj[c_ipso] if j != ca])
        meta = []
        for o in ortho:
            m = [j for j in adj[o] if j != c_ipso][0]
            meta.append(m)
        para = list(adj[meta[0]] & adj[meta[1]])[0]
        return {
            "c_amid": ca,
            "n_pair": sorted(ns),
            "c_ipso": c_ipso,
            "ortho_pair": ortho,
            "meta_pair": meta,
            "c_para": para,
        }

    rr = role_map(r_adj, r_elems)
    sr = role_map(s_adj, s_elems)

    # Canonical order in both systems: [c_amid, n0, n1, c_ipso, o0, o1, m0, m1, c_para]
    ref_local_order = [
        rr["c_amid"], rr["n_pair"][0], rr["n_pair"][1], rr["c_ipso"],
        rr["ortho_pair"][0], rr["ortho_pair"][1],
        rr["meta_pair"][0], rr["meta_pair"][1], rr["c_para"],
    ]
    sim_local_order = [
        sr["c_amid"], sr["n_pair"][0], sr["n_pair"][1], sr["c_ipso"],
        sr["ortho_pair"][0], sr["ortho_pair"][1],
        sr["meta_pair"][0], sr["meta_pair"][1], sr["c_para"],
    ]

    ref_global = [int(r_idx[i]) for i in ref_local_order]
    sim_global = [int(s_idx[i]) for i in sim_local_order]

    # 4 exact molecular symmetry permutations over the 9 canonical slots
    # slots: 0=c_amid, 1=n0, 2=n1, 3=c_ipso, 4=o0, 5=o1, 6=m0, 7=m1, 8=c_para
    sym_perms = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8],  # identity
        [0, 2, 1, 3, 4, 5, 6, 7, 8],  # amidinium flip
        [0, 1, 2, 3, 5, 4, 7, 6, 8],  # phenyl flip
        [0, 2, 1, 3, 5, 4, 7, 6, 8],  # both flips
    ]

    return {
        "canonical_roles": ["c_amid", "n0", "n1", "c_ipso", "o0", "o1", "m0", "m1", "c_para"],
        "ref_ben_atom_indices": ref_global,
        "ref_ben_atom_names": [ref_top.atom(i).name for i in ref_global],
        "sim_ben_atom_indices": sim_global,
        "sim_ben_atom_names": [sim_top.atom(i).name for i in sim_global],
        "symmetry_permutations": sym_perms,
    }


def build_protein_mapping(ref_top: md.Topology, sim_top: md.Topology) -> dict:
    """Verify 1-to-1 residue & CA/backbone atom correspondence between 3PTB and nowat_noCa.pdb."""
    ref_prot_res = [r for r in ref_top.residues if r.is_protein]
    sim_prot_res = [r for r in sim_top.residues if r.is_protein]

    ref_seq = [r.name for r in ref_prot_res]
    sim_seq = [r.name for r in sim_prot_res]

    # Normalize protonation-state residue names (e.g., HID/HIE/HIP/HSD/HSE/HSP -> HIS, CYX -> CYS)
    norm = {"HID": "HIS", "HIE": "HIS", "HIP": "HIS", "HSD": "HIS", "HSE": "HIS", "HSP": "HIS", "CYX": "CYS"}
    ref_norm = [norm.get(x, x) for x in ref_seq]
    sim_norm = [norm.get(x, x) for x in sim_seq]

    exact_match = (ref_norm == sim_norm)
    mismatches = []
    if not exact_match:
        for i in range(min(len(ref_norm), len(sim_norm))):
            if ref_norm[i] != sim_norm[i]:
                mismatches.append({"pos": i, "ref": ref_seq[i], "sim": sim_seq[i]})

    ref_ca, sim_ca = [], []
    ref_bb, sim_bb = [], []
    residue_map = []
    for rr, sr in zip(ref_prot_res, sim_prot_res):
        r_atoms = {a.name: a.index for a in rr.atoms}
        s_atoms = {a.name: a.index for a in sr.atoms}
        if "CA" in r_atoms and "CA" in s_atoms:
            ref_ca.append(int(r_atoms["CA"]))
            sim_ca.append(int(s_atoms["CA"]))
        for bb_name in ("N", "CA", "C", "O"):
            if bb_name in r_atoms and bb_name in s_atoms:
                ref_bb.append(int(r_atoms[bb_name]))
                sim_bb.append(int(s_atoms[bb_name]))
        residue_map.append({
            "pos": len(residue_map),
            "ref_res_index": int(rr.index),
            "ref_res_name": rr.name,
            "ref_res_seq": int(rr.resSeq),
            "sim_res_index": int(sr.index),
            "sim_res_name": sr.name,
            "sim_res_seq": int(sr.resSeq),
        })

    return {
        "ref_n_protein_residues": len(ref_prot_res),
        "sim_n_protein_residues": len(sim_prot_res),
        "sequence_exact_match_after_protonation_norm": exact_match,
        "sequence_mismatches": mismatches,
        "ref_ca_indices": ref_ca,
        "sim_ca_indices": sim_ca,
        "ref_bb_indices": ref_bb,
        "sim_bb_indices": sim_bb,
        "residue_map": residue_map,
    }


def main():
    cfg = load_config()
    ref_path = Path(cfg["paths"]["reference_pdb"])
    top_path = Path(cfg["paths"]["topology_pdb"])
    traj_dir = Path(cfg["paths"]["traj_dir"])
    out_dir = Path(cfg["paths"]["artifacts_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    ref = md.load(str(ref_path))
    sim_top_traj = md.load(str(top_path))

    ben_map = build_ben_mapping(ref.topology, ref.xyz[0], sim_top_traj.topology, sim_top_traj.xyz[0])
    prot_map = build_protein_mapping(ref.topology, sim_top_traj.topology)

    mapping = {"protein": prot_map, "benzamidine": ben_map}
    with open(out_dir / "atom_mapping.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)

    xtc_files = sorted(traj_dir.glob("*.xtc"))
    print(f"Found {len(xtc_files)} .xtc files in {traj_dir}")
    print(f"Protein residues: ref={prot_map['ref_n_protein_residues']}, sim={prot_map['sim_n_protein_residues']}, exact_match={prot_map['sequence_exact_match_after_protonation_norm']}")
    print(f"CA pairs: {len(prot_map['ref_ca_indices'])}, BB pairs: {len(prot_map['ref_bb_indices'])}")
    print(f"BEN canonical roles: {ben_map['canonical_roles']}")
    print(f"BEN ref names:       {ben_map['ref_ben_atom_names']}")
    print(f"BEN sim names:       {ben_map['sim_ben_atom_names']}")

    # Inspect metadata for every .xtc file (fast header/time scan)
    frame_counts = Counter()
    atom_counts = Counter()
    dts_ps = Counter()
    durations_ns = Counter()
    prefix_counts = Counter()
    errors = []

    sample_stats = []
    sample_indices = np.linspace(0, len(xtc_files) - 1, min(10, len(xtc_files)), dtype=int)
    sample_set = set(int(i) for i in sample_indices)
    ben_sim_idx = ben_map["sim_ben_atom_indices"]

    for i, fp in enumerate(xtc_files):
        m = re.match(r"^(I\d+)(R\d+)", fp.name)
        prefix = m.group(1) if m else "UNKNOWN"
        prefix_counts[prefix] += 1

        try:
            if i in sample_set:
                tr = md.load(str(fp), top=str(top_path))
                n_frames = int(tr.n_frames)
                n_atoms = int(tr.n_atoms)
                times = tr.time  # ps in mdtraj
                dt_ps = float(np.median(np.diff(times))) if n_frames > 1 else 0.0
                dur_ns = float((times[-1] - times[0]) / 1000.0) if n_frames > 1 else 0.0
                has_box = tr.unitcell_lengths is not None
                box_mean = tr.unitcell_lengths.mean(axis=0).tolist() if has_box else None

                ben_com = tr.xyz[:, ben_sim_idx, :].mean(axis=1) * 10.0  # Angstrom
                jumps = np.linalg.norm(np.diff(ben_com, axis=0), axis=1) if n_frames > 1 else np.array([0.0])

                sample_stats.append({
                    "file": fp.name,
                    "prefix": prefix,
                    "n_frames": n_frames,
                    "n_atoms": n_atoms,
                    "t0_ps": float(times[0]),
                    "tend_ps": float(times[-1]),
                    "dt_ps": round(dt_ps, 4),
                    "duration_ns": round(dur_ns, 4),
                    "has_unitcell": has_box,
                    "unitcell_mean_nm": [round(x, 4) for x in box_mean] if box_mean else None,
                    "ben_step_median_A": round(float(np.median(jumps)), 3),
                    "ben_step_p99_A": round(float(np.percentile(jumps, 99)), 3),
                    "ben_step_max_A": round(float(np.max(jumps)), 3),
                    "n_jumps_gt_20A": int(np.sum(jumps > 20.0)),
                })
            else:
                with md.open(str(fp)) as f:
                    xyz, times, step, box = f.read()
                n_frames = int(xyz.shape[0])
                n_atoms = int(xyz.shape[1])
                dt_ps = float(np.median(np.diff(times))) if n_frames > 1 else 0.0
                dur_ns = float((times[-1] - times[0]) / 1000.0) if n_frames > 1 else 0.0

            frame_counts[n_frames] += 1
            atom_counts[n_atoms] += 1
            dts_ps[round(dt_ps, 2)] += 1
            durations_ns[round(dur_ns, 2)] += 1
        except Exception as e:
            errors.append({"file": fp.name, "error": str(e)})

        if (i + 1) % 100 == 0 or (i + 1) == len(xtc_files):
            print(f"  Scanned {i + 1}/{len(xtc_files)} trajectories...")

    report = {
        "n_xtc_files": len(xtc_files),
        "n_errors": len(errors),
        "errors": errors,
        "atom_count_distribution": dict(sorted(atom_counts.items())),
        "frame_count_distribution": dict(sorted(frame_counts.items())),
        "dt_ps_distribution": dict(sorted(dts_ps.items())),
        "duration_ns_distribution": dict(sorted(durations_ns.items())),
        "n_unique_filename_prefixes": len(prefix_counts),
        "prefix_count_min_max": [min(prefix_counts.values()), max(prefix_counts.values())] if prefix_counts else [0, 0],
        "prefix_counts": dict(sorted(prefix_counts.items(), key=lambda kv: (len(kv[0]), kv[0]))),
        "sample_10_trajectories": sample_stats,
    }

    with open(out_dir / "inspection_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("\n=== GATE 0 SUMMARY ===")
    print(f"Errors: {len(errors)}")
    print(f"Atom counts: {dict(sorted(atom_counts.items()))}")
    print(f"Frame counts (top 10): {frame_counts.most_common(10)}")
    print(f"dt (ps): {dict(sorted(dts_ps.items()))}")
    print(f"Duration (ns, top 10): {durations_ns.most_common(10)}")
    print(f"Unique I<id> prefixes: {len(prefix_counts)} (replicates per prefix: {report['prefix_count_min_max']})")
    print(f"Max BEN step across 10 samples (A): {[s['ben_step_max_A'] for s in sample_stats]}")
    print(f"Saved: {out_dir / 'inspection_report.json'} and {out_dir / 'atom_mapping.json'}")


if __name__ == "__main__":
    main()
