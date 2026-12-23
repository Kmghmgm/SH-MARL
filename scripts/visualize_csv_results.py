"""Reproduce key SH-MARL benchmark summary dashboard directly from data/*.csv."""
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
OUT_DIR = os.path.join(ROOT, "reproduced_plots")
os.makedirs(OUT_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "savefig.dpi": 240,
})


def plot_summary_dashboard():
    df_amb = pd.read_csv(os.path.join(DATA_DIR, "stress_test_3way_ambush_64scenarios.csv"))
    df_ndo = pd.read_csv(os.path.join(DATA_DIR, "ndo_tracking_3x_timeseries.csv"))
    df_flt = pd.read_csv(os.path.join(DATA_DIR, "fault_self_healing_timeseries.csv"))
    df_sca = pd.read_csv(os.path.join(DATA_DIR, "zero_shot_scalability_N3_to_N8.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(11.2, 7.6))
    fig.subplots_adjust(wspace=0.28, hspace=0.38)

    # (a) 3-Way Coordinated Ambush Stress Test ESR
    ax = axes[0, 0]
    cols = ["#0B5ED7" if "SH-MARL" in m else "#7F8C8D" for m in df_amb["Method"]]
    bars = ax.bar(range(len(df_amb)), df_amb["ESR_pct"], color=cols, edgecolor="#1C2833", lw=0.8)
    bars[0].set_hatch("//")
    for i, v in enumerate(df_amb["ESR_pct"]):
        ax.text(i, v + 2.0, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold" if i == 0 else "normal")
    ax.set_xticks(range(len(df_amb)))
    ax.set_xticklabels(
        [m.replace(" (Ours)", "").replace("MAPPO (w/o HGAT)", "w/o HGAT").replace("w/o Curriculum", "w/o Curr.")
         for m in df_amb["Method"]],
        rotation=22,
        ha="right",
    )
    ax.set_ylim(0, 108)
    ax.set_ylabel("Escort Success Rate (%)")
    ax.set_title("(a) 3-Way Coordinated Ambush Stress Test")
    ax.grid(True, axis="y", ls="--", alpha=0.4)

    # (b) 3x Sea-State Steady-State Surge Tracking Error (NDO-SMC vs Pure SMC)
    ax = axes[0, 1]
    d2 = df_ndo[df_ndo["time_s"] >= 2.0]
    m_ndo = d2["ndo_smc_surge_err_mps"].mean()
    m_pure = d2["pure_smc_surge_err_mps"].mean()
    reduction_pct = (1.0 - m_ndo / m_pure) * 100.0
    ax.plot(d2["time_s"], d2["ndo_smc_surge_err_mps"], color="#0B5ED7", lw=1.6, label=f"NDO-SMC (Mean: {m_ndo:.4f} m/s)")
    ax.plot(d2["time_s"], d2["pure_smc_surge_err_mps"], color="#E67E22", ls="--", lw=1.4, label=f"Pure SMC (Mean: {m_pure:.4f} m/s)")
    ax.fill_between(
        d2["time_s"], d2["ndo_smc_surge_err_mps"], d2["pure_smc_surge_err_mps"],
        where=(d2["pure_smc_surge_err_mps"] >= d2["ndo_smc_surge_err_mps"]),
        color="#E67E22", alpha=0.16,
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Surge Tracking Error (m/s)")
    ax.set_title(f"(b) 3x Sea-State Disturbance Rejection (-{reduction_pct:.1f}% Error)")
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.4)

    # (c) Single-USV Fault Self-Healing Evolution
    ax = axes[1, 0]
    ax.plot(df_flt["time_s"], df_flt["shmarl_max_blind_sector_deg"], color="#0B5ED7", lw=2.0, label="SH-MARL (Ours)")
    ax.plot(df_flt["time_s"], df_flt["lf_apf_max_blind_sector_deg"], color="#2E7D32", ls="--", lw=1.6, label="LF-APF (Fixed Slots)")
    ax.plot(df_flt["time_s"], df_flt["ideal_uniform_gap_deg"], color="#7F8C8D", ls=":", lw=1.4, label="Ideal Uniform (360°/N')")
    ax.axvline(45.0, color="#C0392B", ls="--", lw=1.1)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Max Blind-Sector Angle (deg)")
    ax.set_ylim(75, 205)
    ax.set_title("(c) Single-USV Fault Self-Healing (t = 45 s)")
    ax.legend(fontsize=8)
    ax.grid(True, ls="--", alpha=0.4)

    # (d) Zero-Shot Fleet Scalability
    ax = axes[1, 1]
    x = np.arange(len(df_sca))
    ax.plot(x, df_sca["ESR_pct"], marker="o", lw=2.0, color="#0B5ED7", label="ESR (%)")
    ax.plot(x, df_sca["Interception_Rate_pct"], marker="s", ls="--", lw=1.7, color="#16A085", label="Interception Rate (%)")
    ax.plot(x, df_sca["Collision_Rate_pct"], marker="^", ls=":", lw=1.5, color="#D63031", label="Collision Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"N={n}" for n in df_sca["Fleet_Size_N"]])
    ax.set_ylim(-5, 112)
    ax.set_xlabel("Escort Fleet Size (N)")
    ax.set_ylabel("Rate (%)")
    ax.set_title("(d) Zero-Shot Scalability (Trained on N=4 Only)")
    ax.legend(loc="center right", fontsize=8)
    ax.grid(True, ls="--", alpha=0.4)

    for a in axes.flat:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    out_png = os.path.join(OUT_DIR, "shmarl_benchmark_dashboard.png")
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_png}")


if __name__ == "__main__":
    plot_summary_dashboard()
