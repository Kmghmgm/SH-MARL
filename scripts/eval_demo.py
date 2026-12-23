"""Live closed-loop evaluation demo using the released read-only SH-MARL HGAT actor weights.

Runs three live reproducible demonstrations directly on CPU/GPU:
  1. Narrow reef-bounded strait adaptive ring contraction (N=4);
  2. Single-USV sudden propulsion failure at t=45s and autonomous blind-sector self-healing (N=4);
  3. Zero-shot randomized adversarial evaluation across fleet sizes N=4 and N=8 (batch=32 each).

Outputs:
  - Quantitative metrics printed to stdout (ESR, CR, Breach, Safe-IR, MMAG, Rad. Err, CPU step time)
  - Newly generated live rollout figure: reproduced_plots/live_eval_demo.png
"""
import os
import sys
import math
import time
import yaml
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shmarl.env import CooperativeEscortEnvBase
from shmarl.models import DecentralizedHGATActor


def load_pretrained_actor(ckpt_path: str, device: str = "cpu") -> DecentralizedHGATActor:
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    mc = ck["model_config"]
    actor = DecentralizedHGATActor(
        self_dim=mc["self_dim"],
        entity_dim=mc["entity_dim"],
        d_model=mc["d_model"],
        heads=mc["heads"],
        d_head=mc["d_head"],
    ).to(device)
    actor.load_state_dict(ck["actor_state_dict"], strict=True)
    actor.eval()
    return actor


@torch.no_grad()
def run_rollout(cfg, actor, specs, batch_size: int, n_escort: int, seed: int = 42,
                record: bool = False, device: str = "cpu"):
    env = CooperativeEscortEnvBase(
        cfg, batch_size=batch_size, n_escort=n_escort, device=device, seed=seed, record=record
    )
    obs = env.reset(specs=specs)
    H = int(cfg["sim"].get("horizon", 300))
    t0 = time.perf_counter()
    for _ in range(H):
        mu, _, _ = actor(obs["self_feat"], obs["ent_feat"], obs["ent_types"], obs["mask"])
        u_nom = env.action_to_nominal_cmd(mu)
        obs, _ = env.step(u_nom)
    elapsed = time.perf_counter() - t0
    met = env.episode_metrics()
    met["step_ms"] = (elapsed / (H * batch_size)) * 1000.0
    return met, env


def plot_live_demo(env_narrow, env_fault, res_n4, res_n8, out_png: str):
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "savefig.dpi": 240,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2))
    fig.subplots_adjust(wspace=0.28)

    # Panel (a): Live Narrow Strait Contraction Trajectory (East-North)
    ax = axes[0]
    p0_tr = np.array([fr["p0"][0].numpy() for fr in env_narrow.traj])
    usv_tr = np.array([fr["eta"][0, :, :2].numpy() for fr in env_narrow.traj])
    # NED: x=North, y=East -> plot East on x-axis, North on y-axis
    ax.plot(p0_tr[:, 1], p0_tr[:, 0], color="#1C2833", lw=2.0, label="VIP")
    cols = ["#0B5ED7", "#E67E22", "#16A085", "#8E44AD"]
    for i in range(usv_tr.shape[1]):
        ax.plot(usv_tr[:, i, 1], usv_tr[:, i, 0], color=cols[i % len(cols)], lw=1.2, alpha=0.85, label=f"USV {i+1}")
    po = env_narrow.po[0].cpu().numpy()
    Ro = env_narrow.Ro[0].cpu().numpy()
    mo = env_narrow.mo[0].cpu().numpy()
    for k in range(len(mo)):
        if mo[k]:
            ax.add_patch(Circle((po[k, 1], po[k, 0]), Ro[k], color="#7F8C8D", alpha=0.55, ec="#2C3E50", lw=0.6))
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    r_min = min(float(fr["R_star"][0]) for fr in env_narrow.traj)
    ax.set_title(f"(a) Live Narrow Strait ($R^*_{{min}}={r_min:.1f}$ m)")
    ax.legend(fontsize=7.5, loc="best", ncol=2)
    ax.grid(True, ls="--", alpha=0.35)

    # Panel (b): Live Single-USV Fault Self-Healing (t = 45 s)
    ax = axes[1]
    ts = np.array([fr["t"] for fr in env_fault.traj])
    dmax_deg = np.degrees(np.array([float(fr["dmax"][0]) for fr in env_fault.traj]))
    g0_deg = np.degrees(np.array([float(fr["g0"][0]) for fr in env_fault.traj]))
    ax.plot(ts, dmax_deg, color="#0B5ED7", lw=2.0, label="SH-MARL Max Blind Sector")
    ax.plot(ts, g0_deg, color="#7F8C8D", ls=":", lw=1.5, label="Ideal Uniform ($360^\\circ/N'$)")
    ax.axvline(45.0, color="#C0392B", ls="--", lw=1.2, label="USV-1 Failure ($t=45$ s)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Max Blind-Sector Angle (deg)")
    ax.set_ylim(75, 205)
    ax.set_title("(b) Live Fault Self-Healing Rollout")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(True, ls="--", alpha=0.35)

    # Panel (c): Live Zero-Shot Scalability Summary (N=4 vs N=8)
    ax = axes[2]
    labels = ["ESR (%)", "Safe-IR (%)", "Collision (%)"]
    v4 = [res_n4["ESR"] * 100, res_n4["safe_IR"] * 100, res_n4["CR"] * 100]
    v8 = [res_n8["ESR"] * 100, res_n8["safe_IR"] * 100, res_n8["CR"] * 100]
    x = np.arange(len(labels))
    w = 0.34
    b1 = ax.bar(x - w / 2, v4, width=w, color="#0B5ED7", edgecolor="#1C2833", label="N=4 (Trained)")
    b2 = ax.bar(x + w / 2, v8, width=w, color="#16A085", edgecolor="#1C2833", hatch="//", label="N=8 (Zero-Shot)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(c) Live Randomized Eval (32 Scenarios)")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, axis="y", ls="--", alpha=0.35)

    for a in axes:
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)
    print(f"[Saved] {out_png}")


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "framework_config.yaml"), encoding="utf-8"))
    ckpt_path = os.path.join(ROOT, "checkpoints", "shmarl_actor.pt")
    assert os.path.exists(ckpt_path), f"Missing pretrained weights: {ckpt_path}"
    actor = load_pretrained_actor(ckpt_path, device="cpu")
    print(f"Loaded read-only HGAT actor weights from: {os.path.relpath(ckpt_path, ROOT)}")

    # 1. Narrow reef-bounded strait demo
    spec_narrow = dict(
        channel=1.0, channel_width=(68.0, 72.0), reefs=1.0, traffic=0.0, intruders=[],
        fail=0.0, dist_level=1.0, init_spread=0.2, vip_turn=0.012, vip_speed=(2.0, 2.0),
    )
    met_narrow, env_narrow = run_rollout(cfg, actor, spec_narrow, batch_size=1, n_escort=4, seed=101, record=True)
    print(f"  [Narrow Strait N=4] ESR={met_narrow['ESR']*100:5.1f}% | CR={met_narrow['CR']*100:4.1f}% | "
          f"RadErr={met_narrow['rad_err']:.2f}m | MMAG={met_narrow['MMAG']:.1f}deg")

    # 2. Single-USV propulsion failure self-healing demo (t = 45 s)
    spec_fault = dict(
        channel=0.0, reefs=0.0, traffic=0.0, intruders=[], fail_time=45.0, fail_idx=0,
        dist_level=1.0, init_spread=0.15, vip_turn=0.008, vip_speed=(2.0, 2.0),
    )
    met_fault, env_fault = run_rollout(cfg, actor, spec_fault, batch_size=1, n_escort=4, seed=202, record=True)
    tail_gaps = [math.degrees(float(fr["dmax"][0])) for fr in env_fault.traj if fr["t"] >= 70.0]
    print(f"  [Fault Healing N=4] ESR={met_fault['ESR']*100:5.1f}% | CR={met_fault['CR']*100:4.1f}% | "
          f"Post-Healing Mean Max Gap (t>=70s)={np.mean(tail_gaps):.1f}deg (ideal 120.0deg)")

    # 3. Live randomized adversarial evaluation (N=4 and zero-shot N=8)
    print("\nRunning live randomized Stage-3 adversarial batch evaluation (32 scenarios each)...")
    res_n4, _ = run_rollout(cfg, actor, specs=None, batch_size=32, n_escort=4, seed=1000, record=False)
    print(f"  [Live Batch N=4   ] ESR={res_n4['ESR']*100:5.1f}% | CR={res_n4['CR']*100:4.1f}% | "
          f"Breach={res_n4['breach_rate']*100:4.1f}% | Safe-IR={res_n4['safe_IR']*100:5.1f}% | "
          f"MMAG={res_n4['MMAG']:4.1f}deg | Step={res_n4['step_ms']:.3f}ms")

    res_n8, _ = run_rollout(cfg, actor, specs=None, batch_size=32, n_escort=8, seed=1000, record=False)
    print(f"  [Live Batch N=8   ] ESR={res_n8['ESR']*100:5.1f}% | CR={res_n8['CR']*100:4.1f}% | "
          f"Breach={res_n8['breach_rate']*100:4.1f}% | Safe-IR={res_n8['safe_IR']*100:5.1f}% | "
          f"MMAG={res_n8['MMAG']:4.1f}deg | Step={res_n8['step_ms']:.3f}ms")

    out_png = os.path.join(ROOT, "reproduced_plots", "live_eval_demo.png")
    plot_live_demo(env_narrow, env_fault, res_n4, res_n8, out_png)


if __name__ == "__main__":
    main()
