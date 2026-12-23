"""One-click integrity verification for the SH-MARL open-source framework, weights, and CSV datasets.

Verifies:
  1. Read-only pretrained HGAT actor loading and zero-shot variable fleet inference (N=4, N=8);
  2. Full three-layer closed-loop stepping (HGAT -> COLREGs-CBF-QP -> NDO-SMC -> 3-DOF Fossen USV);
  3. Integrity (no NaN/Inf) of all 8 published benchmark and time-series CSV datasets.
"""
import os
import sys
import yaml
import torch
import pandas as pd
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from shmarl.env import CooperativeEscortEnvBase
from shmarl.models import DecentralizedHGATActor


def verify_closed_loop():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "framework_config.yaml"), encoding="utf-8"))
    ckpt_path = os.path.join(ROOT, "checkpoints", "shmarl_actor.pt")
    assert os.path.exists(ckpt_path), f"Pretrained checkpoint not found: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    mc = ck["model_config"]
    actor = DecentralizedHGATActor(
        self_dim=mc["self_dim"],
        entity_dim=mc["entity_dim"],
        d_model=mc["d_model"],
        heads=mc["heads"],
        d_head=mc["d_head"],
    )
    actor.load_state_dict(ck["actor_state_dict"], strict=True)
    actor.eval()

    for n_usv in (4, 8):
        env = CooperativeEscortEnvBase(cfg, batch_size=2, n_escort=n_usv, device="cpu", seed=0)
        obs = env.reset()
        with torch.no_grad():
            for _ in range(10):
                mu, _, alpha = actor(obs["self_feat"], obs["ent_feat"], obs["ent_types"], obs["mask"])
                u_nom = env.action_to_nominal_cmd(mu)
                obs, info = env.step(u_nom)
        assert torch.isfinite(env.eta).all() and torch.isfinite(env.nu).all()
        assert obs["ent_feat"].abs().sum().item() > 0.0, "Entity graph observations must be non-trivial"
        print(f"  [Framework OK] N={n_usv} | t={info['time_s']:.1f}s | "
              f"action={tuple(mu.shape)} | attention={tuple(alpha.shape)} | finite=True")


def verify_datasets():
    data_dir = os.path.join(ROOT, "data")
    csv_files = sorted(f for f in os.listdir(data_dir) if f.endswith(".csv"))
    assert len(csv_files) > 0, "No CSV files found in data/"
    for fn in csv_files:
        df = pd.read_csv(os.path.join(data_dir, fn))
        num_df = df.select_dtypes(include=[np.number])
        assert df.isna().sum().sum() == 0, f"NaN detected in {fn}"
        assert (not len(num_df.columns)) or np.isfinite(num_df.values).all(), f"Inf detected in {fn}"
        print(f"  [Dataset OK]   {fn:45s} ({len(df):4d} rows x {len(df.columns):2d} cols)")


if __name__ == "__main__":
    print("=== 1. Verifying SH-MARL Closed-Loop Framework & Pretrained Weights ===")
    verify_closed_loop()
    print("\n=== 2. Verifying Published Benchmark CSV Datasets ===")
    verify_datasets()
    print("\nAll open-source framework, checkpoint, and dataset checks PASSED.")
