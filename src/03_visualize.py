"""Phase 7: Generate research visualizations strictly from real experimental outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    with open("config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)
    art = Path(cfg["paths"]["artifacts_dir"])
    fig_dir = art / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(art / "results_summary.csv")
    outcomes = pd.read_csv(art / "trajectory_outcomes.csv")
    meta = pd.read_csv(art / "eligible_meta.csv")
    replay = np.load(art / "replay_scores.npz")

    labels = {
        "A_distance": "A: Distance",
        "B_structure": "B: Structure",
        "C_motion": "C: Motion (ordered)",
        "D_shuffled_motion": "D: Shuffled motion",
        "E_historical_avg": "E: Historical avg",
    }
    colors = {
        "A_distance": "#7f8c8d",
        "B_structure": "#2980b9",
        "C_motion": "#c0392b",
        "D_shuffled_motion": "#8e44ad",
        "E_historical_avg": "#27ae60",
    }

    # Figure 2: Real held-out binding trajectory prediction trace (pick first timely C_motion binder)
    c_timely = outcomes[(outcomes["model"] == "C_motion") & (outcomes["outcome"] == "timely")].sort_values("lead_ns", ascending=False)
    if len(c_timely) > 0:
        ex_tid = c_timely.iloc[0]["traj_id"]
        ex_row = meta[meta["traj_id"] == ex_tid].iloc[0]
        ex_idx = int(ex_row["traj_idx"])
        mask = replay["tid_all"] == ex_idx
        t_seq = replay["t_all"][mask]
        tbind = float(ex_row["tbind_ns"])

        plt.figure(figsize=(9, 4.8))
        for mk in ["A_distance", "B_structure", "C_motion"]:
            plt.plot(t_seq, replay[mk][mask], label=labels[mk], color=colors[mk], lw=1.8)
        plt.axvline(tbind, color="black", ls="--", lw=1.3, label=f"First binding ({tbind:.1f} ns)")
        plt.axvspan(max(t_seq.min(), tbind - 10.0), max(t_seq.min(), tbind - 2.0), color="#f1c40f", alpha=0.15, label="Timely window (2–10 ns)")
        plt.xlabel("Simulation time (ns)")
        plt.ylabel("Predicted binding probability (next 10 ns)")
        plt.title(f"Held-out trajectory replay: {ex_tid}")
        plt.ylim(-0.02, 1.02)
        plt.legend(loc="upper left", frameon=True)
        plt.tight_layout()
        plt.savefig(fig_dir / "fig2_prediction_over_time.png", dpi=180)
        plt.close()

    # Figure 3: Timely prediction rate comparison
    order = ["A_distance", "B_structure", "C_motion", "D_shuffled_motion", "E_historical_avg"]
    sub = summary.set_index("model").loc[order]
    plt.figure(figsize=(8, 4.5))
    bars = plt.bar([labels[m] for m in order], sub["timely_rate"] * 100.0, color=[colors[m] for m in order])
    for b, val in zip(bars, sub["timely_rate"] * 100.0):
        plt.text(b.get_x() + b.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9)
    plt.ylabel("Timely prediction rate (%)")
    plt.title("Timely binding anticipation (2–10 ns before first binding)")
    plt.xticks(rotation=15, ha="right")
    plt.ylim(0, max(100.0, float(sub["timely_rate"].max() * 100.0) + 12.0))
    plt.tight_layout()
    plt.savefig(fig_dir / "fig3_timely_prediction_comparison.png", dpi=180)
    plt.close()

    # Figure 4: Timely rate vs no-binding false-alarm rate tradeoff
    plt.figure(figsize=(6.8, 5.2))
    for m in order:
        r = sub.loc[m]
        plt.scatter(r["no_binding_fa_rate"] * 100.0, r["timely_rate"] * 100.0, s=130, color=colors[m], label=labels[m])
        plt.annotate(labels[m], (r["no_binding_fa_rate"] * 100.0, r["timely_rate"] * 100.0),
                     xytext=(6, 4), textcoords="offset points", fontsize=8.5)
    plt.axvline(cfg["protocol_from_experiment_md"]["false_alarm_target"] * 100.0, color="gray", ls=":", label="Calibration target (10%)")
    plt.xlabel("No-binding false-alarm rate (%)")
    plt.ylabel("Timely prediction rate (%)")
    plt.title("Detection vs false-alarm rate (frozen thresholds)")
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig4_false_alarm_tradeoff.png", dpi=180)
    plt.close()

    # Figure 5: Movement importance (B vs C vs D vs E)
    ctrl = ["B_structure", "C_motion", "D_shuffled_motion", "E_historical_avg"]
    sub_c = sub.loc[ctrl]
    x = np.arange(len(ctrl))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    ax.bar(x - w / 2, sub_c["timely_rate"] * 100.0, w, label="Timely rate (%)", color="#c0392b")
    ax.bar(x + w / 2, sub_c["false_share_of_warnings"] * 100.0, w, label="False share of warnings (%)", color="#34495e")
    ax.set_xticks(x)
    ax.set_xticklabels([labels[m] for m in ctrl], rotation=12, ha="right")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("Ordered movement vs shuffled movement vs historical averages")
    ax.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(fig_dir / "fig5_movement_controls.png", dpi=180)
    plt.close()

    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
