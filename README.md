# SH-MARL: Heterogeneous Graph-Guided Safe Hierarchical MARL with COLREGs-Aware Control Barrier Functions for Multi-USV Escort

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/Control-COLREGs--CBF--QP%20%2B%20NDO--SMC-0B5ED7?style=flat-square" alt="Safe Control"/>
  <img src="https://img.shields.io/badge/Scalability-Zero--Shot%20N%3D3..8-16A085?style=flat-square" alt="Zero-Shot Scalability"/>
  <img src="https://img.shields.io/badge/License-MIT-2ECC71?style=flat-square" alt="MIT License"/>
</p>

Official open-source **three-layer execution framework**, **read-only pretrained HGAT policy weights**, **live evaluation demo**, and **benchmark evaluation datasets** accompanying the paper:

> **Heterogeneous Graph-Guided Safe Hierarchical MARL with COLREGs-Aware Control Barrier Functions for Multi-USV Escort**

---

## Overview

**SH-MARL** decouples multi-USV cooperative escorting in cluttered and adversarial maritime environments into three cascaded, multi-rate layers:

1. **Upper Layer (2 Hz — HGAT Tactical Planner)**: A type-aware 5-class Heterogeneous Graph Attention Network (`HGATEncoder` + `DecentralizedHGATActor`) operating over variable-length local entity neighborhoods, enabling permutation-invariant coordination, autonomous gap self-healing, and zero-shot generalization across fleet sizes ($N \in \{3, 4, 5, 6, 8\}$).
2. **Middle Layer (10 Hz — Hand-Point COLREGs-CBF-QP)**: Bow-offset hand-point kinematic linearization with exact 2-D convex QP safety projection and singularity-free COLREGs Rules 14 & 15 soft half-plane barriers (`colregs_cbf_qp.py`), guaranteeing hull-level forward safety invariance and maritime COLREGs compliance in sub-millisecond runtime.
3. **Lower Layer (10 Hz — NDO-SMC Tracker)**: A Nonlinear Disturbance Observer combined with a command-filtered Integral Sliding Mode Controller (`ndo_smc.py`) to reject time-varying wind, wave, and ocean-current disturbances for 3-DOF underactuated Fossen marine craft (`fossen_usv.py`).

---

## Supplementary Videos & Live 3D Demonstrations

All five animations below correspond directly to **Supplementary Videos S1–S5** in our paper (5x playback acceleration, rendered from the 3-DOF planar simulator with real-time HGAT attention weights and COLREGs-CBF-QP safety filtering):

### Video S1: Full 4-Phase Integrated Escort (`1.8x` Sea: COLREGs + Strait Contraction + Feint/Flank Interception + Fault Recovery)
<p align="center">
  <img src="assets/demos/Video_S1_Integrated_Escort.gif" width="82%" alt="Video S1: Integrated Escort"/>
</p>

### Videos S2–S5: Specialized Stress, Scaling & Fault-Recovery Evaluations

| Video S2: Coordinated 3-Way Ambush & COLREGs (`2.0x` Sea, `N=4`) | Video S3: Zero-Shot Fleet Scaling (`N=8`, Trained on `N=4`) |
| :---: | :---: |
| ![Video S2](assets/demos/Video_S2_Coordinated_Ambush.gif) | ![Video S3](assets/demos/Video_S3_ZeroShot_N8.gif) |
| **0 collisions, 0 breaches, 3/3 intruders intercepted** | **0 collisions, 0 breaches, 2/2 intercepted (zero-shot `N=8`)** |

| Video S4: Amplified `3.0x` Disturbance Narrow Strait (`N=4`) | Video S5: Single-USV Fault Recovery (`t = 45 s`, Same Trajectory as Fig. 5) |
| :---: | :---: |
| ![Video S4](assets/demos/Video_S4_Disturbance_Strait.gif) | ![Video S5](assets/demos/Video_S5_Fault_Recovery.gif) |
| **Adaptive ring contraction under `3.0x` waves, 0 collisions** | **Exact replay of Fig. 5 (`100° -> 188° -> 125°` autonomous healing)** |

---

## Repository Structure

```text
SH-MARL-Escort-OpenSource/
├── assets/demos/                    # Supplementary Videos S1-S5 (lightweight GIFs)
├── checkpoints/
│   └── shmarl_actor.pt              # Read-only pretrained DecentralizedHGATActor weights (trained on N=4)
├── configs/
│   └── framework_config.yaml        # Physical dimensions, CBF-QP, NDO-SMC & evaluation scenario config
├── shmarl/
│   ├── dynamics/fossen_usv.py       # 3-DOF underactuated Fossen USV kinematics, kinetics & disturbances
│   ├── models/hgat_policy.py        # 5-type HGAT encoder, decentralized actor & critic architecture
│   ├── safety/colregs_cbf_qp.py     # Hand-point linearization, COLREGs soft barriers & exact 2-D CBF-QP
│   ├── control/ndo_smc.py           # NDO-SMC disturbance-rejecting tracking controller
│   └── env/escort_env_base.py       # Full multi-rate closed-loop evaluation environment (Dec-POMDP)
├── data/                            # Validated benchmark & time-series CSV datasets (0 NaN/Inf)
│   ├── benchmark_stage3_256scenarios.csv
│   ├── stress_test_3way_ambush_64scenarios.csv
│   ├── robustness_sea_states_1x_to_3x.csv
│   ├── ndo_tracking_3x_timeseries.csv
│   ├── fault_self_healing_timeseries.csv
│   ├── zero_shot_scalability_N3_to_N8.csv
│   ├── onboard_runtime_breakdown.csv
│   └── tactical_trajectories_showcase.csv
└── scripts/
    ├── verify_framework.py          # Closed-loop framework, checkpoint & CSV integrity verification
    ├── eval_demo.py                 # Live closed-loop rollout demo (narrow strait, fault healing, N=4 & N=8)
    └── visualize_csv_results.py     # Reproduce key benchmark plots directly from data/*.csv
```

> **Release Scope Note**: To enable direct, verifiable closed-loop evaluation of our three-layer architecture and published results while respecting platform-specific deployment IP, this repository releases the complete inference and evaluation environment, COLREGs-CBF-QP and NDO-SMC modules, read-only pretrained HGAT actor weights (`checkpoints/shmarl_actor.pt`), and validated benchmark datasets. Training scripts, reward-shaping weights, and curriculum schedules are decoupled via `CooperativeEscortEnvBase.compute_reward()`.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify pretrained weights, variable-size closed-loop execution (N=4, N=8), and CSV datasets
python scripts/verify_framework.py

# 3. Run live closed-loop evaluation demo (narrow strait, fault self-healing, zero-shot N=4 & N=8)
python scripts/eval_demo.py

# 4. Reproduce summary benchmark dashboard directly from data/*.csv
python scripts/visualize_csv_results.py
```

<p align="center">
  <img src="reproduced_plots/live_eval_demo.png" width="94%" alt="Live Closed-Loop Evaluation Demo Output"/>
  <br/>
  <em>Output generated live by <code>python scripts/eval_demo.py</code> using <code>checkpoints/shmarl_actor.pt</code> (narrow strait contraction, fault self-healing, and zero-shot N=4/8 evaluation).</em>
</p>

---

## Key Benchmark Highlights (from `data/*.csv`)

### 1. Stage-3 Adversarial Escort Benchmark (`256` Randomized Scenarios)
| Method | ESR (↑, %) | Collision Rate (↓, %) | VIP Breach (↓, %) | MMAG (↓, deg) | Radial Err (↓, m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SH-MARL (Ours)** | **95.7** | **0.39** | **4.3** | **22.02** | **1.73** |
| w/o Curriculum | 93.36 | 0.39 | 6.25 | 22.92 | 4.45 |
| MAPPO (w/o HGAT) | 91.02 | 1.17 | 8.59 | 27.69 | 4.18 |
| IPPO | 89.06 | 0.78 | 10.16 | 27.33 | 4.66 |
| w/o CBF | 81.25 | 14.06 | 5.47 | 15.84 | 2.46 |
| End-to-End RL | 70.7 | 28.52 | 6.25 | 12.26 | 2.65 |
| LF-APF | 30.86 | 0.78 | 69.14 | 11.84 | 3.73 |

<p align="center">
  <img src="assets/fig3_comparison_ablation.png" width="95%" alt="256-Scenario Comparison and Ablation Results"/>
</p>

### 2. Extreme 3-Way Coordinated Ambush Stress Test (`64` Scenarios)
| Method | ESR (↑, %) | VIP Breach (↓, %) | Interception Rate (↑, %) | MMAG (↓, deg) | Radial Err (↓, m) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SH-MARL (Ours)** | **89.1** | **9.4** | **92.2** | **23.6** | **4.3** |
| w/o Curriculum | 87.5 | 12.5 | 89.1 | 27.2 | 5.2 |
| IPPO | 82.8 | 17.2 | 88.5 | 31.4 | 5.3 |
| MAPPO (w/o HGAT) | 73.4 | 26.6 | 85.9 | 31.7 | 4.7 |
| w/o CBF | 73.4 | 12.5 | 91.7 | 19.2 | 2.9 |
| LF-APF | 10.9 | 89.1 | 50.5 | 18.3 | 1.2 |

### 3. Robustness, Self-Healing & Onboard Real-Time Efficiency
- **Escalating Sea States (`1x-3x`)**: Sustains **100% / 96.9% / 100% ESR** with **0.0% collisions**, reducing steady-state surge tracking error by **70.1%** (`0.0101 m/s` vs. `0.0338 m/s`) under $3\times$ disturbances.
- **Single-USV Propulsion Failure (`t = 45 s`)**: Autonomously closes the $188^\circ$ defense gap down to **$125^\circ$** within $25~\mathrm{s}$ (approaching the $120^\circ$ theoretical optimum), compared to LF-APF's permanent $180^\circ$ vulnerability.
- **Zero-Shot Fleet Scalability & CPU Runtime**: Generalizes directly from $N=4$ to $N \in \{3, 4, 5, 6, 8\}$ with **91.4%–97.7% ESR**, requiring only **2.12 ms (`N=4`) – 2.29 ms (`N=8`)** worst-tick CPU time (**< 2.3%** of the `100 ms` control cycle).

<p align="center">
  <img src="reproduced_plots/shmarl_benchmark_dashboard.png" width="90%" alt="Benchmark Summary Dashboard"/>
</p>

---

## Citation

If you find this framework, pretrained model, or benchmark dataset useful in your research, please consider citing:

```bibtex
@article{shmarl_usv_escort,
  title   = {Heterogeneous Graph-Guided Safe Hierarchical MARL with COLREGs-Aware Control Barrier Functions for Multi-USV Escort},
  author  = {Chuheng Song and Yingjie Deng and Weidong Zhang and Yifei Xu},
  journal = {IEEE Transactions on Intelligent Transportation Systems},
  year    = {2026}
}
```

## License

This project is released under the [MIT License](LICENSE).
