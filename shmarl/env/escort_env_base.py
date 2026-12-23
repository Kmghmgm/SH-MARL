"""Vectorized Multi-USV Cooperative Escort Evaluation Environment (PyTorch).

Implements the full three-layer closed-loop execution architecture:
  Upper Layer (2 Hz)  : HGAT tactical planner producing nominal [u_d, r_d]
  Middle Layer (10 Hz): Hand-point COLREGs-CBF-QP safety filter (hard + soft barriers)
  Lower Layer (10 Hz) : NDO-SMC disturbance-rejecting tracker + 3-DOF Fossen USV dynamics

Note: Task-specific reward shaping and curriculum scheduling are intentionally decoupled
      via the overridable `compute_reward()` hook for clean inference and evaluation.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

from shmarl.dynamics.fossen_usv import FossenUSVParams, fossen_step, wrap_angle, MarineDisturbance
from shmarl.control.ndo_smc import NDOSMCController
from shmarl.safety.colregs_cbf_qp import (
    hand_point_kinematics,
    build_distance_cbf_constraint,
    build_colregs_soft_constraints,
    solve_2d_cbf_qp,
)

# Heterogeneous graph entity type IDs
T_VIP, T_ALLY, T_OBS, T_INT, T_TRAF = 0, 1, 2, 3, 4
# Intruder finite-state machine
S_NONE, S_ATTACK, S_LOITER, S_REPEL, S_GONE = 0, 1, 2, 3, 4

SELF_DIM = 23
ENTITY_DIM = 11
GLOBAL_DIM = 5


def rot_to_ego(vec: torch.Tensor, psi: torch.Tensor) -> torch.Tensor:
    """Rotate earth-fixed 2-D vectors into body-fixed frame."""
    c, s = torch.cos(psi), torch.sin(psi)
    return torch.stack([c * vec[..., 0] + s * vec[..., 1], -s * vec[..., 0] + c * vec[..., 1]], dim=-1)


def angular_gaps(theta: torch.Tensor, alive: torch.Tensor):
    """Compute cyclic angular gaps (ahead, behind, max gap, alive count) among active USVs."""
    B, N = theta.shape
    dev = theta.device
    th = torch.where(alive, theta, torch.full_like(theta, 100.0))
    ths, order = torch.sort(th, dim=1)
    n = alive.sum(dim=1)
    idx = torch.arange(N, device=dev).expand(B, N)
    last = (n - 1).clamp_min(0)
    gap = ths.roll(-1, dims=1) - ths
    wrapg = 2.0 * math.pi + ths[:, 0] - ths.gather(1, last[:, None]).squeeze(1)
    gap = torch.where(idx == last[:, None], wrapg[:, None], gap)
    gap = torch.where(idx < n[:, None], gap, torch.zeros_like(gap))
    dmax = gap.max(dim=1).values
    prev = torch.where(idx == 0, last[:, None].expand(B, N), idx - 1)
    behind_s = gap.gather(1, prev)
    ahead = torch.zeros_like(gap).scatter(1, order, gap)
    behind = torch.zeros_like(gap).scatter(1, order, behind_s)
    return ahead, behind, dmax, n


def default_eval_spec() -> dict:
    """Default randomized Stage-3 adversarial maritime escort scenario specification."""
    return dict(
        channel=0.35,
        reefs=0.70,
        traffic=0.55,
        intruders=lambda rng: list(rng.choice(["direct", "feint", "flank"], size=int(rng.integers(1, 3)), replace=True)),
        fail=0.15,
        dist_level=(0.7, 1.2),
        init_spread=0.25,
        vip_turn=0.02,
    )


class CooperativeEscortEnvBase:
    """Batched multi-rate cooperative escort evaluation environment."""

    def __init__(
        self,
        cfg: dict,
        batch_size: int = 1,
        n_escort: int = 4,
        device: str = "cpu",
        seed: int = 0,
        use_cbf: bool = True,
        use_ndo: bool = True,
        use_colregs_cbf: bool = True,
        record: bool = False,
    ):
        self.cfg = cfg
        self.B = batch_size
        self.N = n_escort
        self.dev = torch.device(device)
        self.P = FossenUSVParams.from_dict(cfg["usv"])
        self.sc = cfg["scene"]
        self.cb = cfg["cbf"]
        self.dt = float(cfg["sim"]["dt_ctrl"])
        self.n_sub = int(cfg["sim"]["n_sub"])
        self.H = int(cfg["sim"].get("horizon", 300))
        self.use_cbf = use_cbf
        self.use_ndo = use_ndo
        self.use_colregs_cbf = use_colregs_cbf
        self.record = record

        self.Mo = int(self.sc["n_obs_max"])
        self.Me = int(self.sc["n_intr_max"])
        self.Mb = int(self.sc["n_traf_max"])
        self.Ko = int(self.sc["n_obs_obs"])

        self.rng = np.random.default_rng(seed)
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)

        self.ctrl = NDOSMCController(batch_size, n_escort, self.P, cfg["ctrl"], self.dev, use_ndo=use_ndo)
        self.dist = MarineDisturbance(batch_size, n_escort, self.dev, self.gen)

        self.ally_idx = torch.tensor(
            [[j for j in range(n_escort) if j != i] for i in range(n_escort)],
            dtype=torch.long,
            device=self.dev,
        ).view(n_escort, max(n_escort - 1, 0))

        self.n_ent = 1 + (n_escort - 1) + self.Ko + self.Me + self.Mb
        self.ent_types = torch.tensor(
            [T_VIP] + [T_ALLY] * (n_escort - 1) + [T_OBS] * self.Ko + [T_INT] * self.Me + [T_TRAF] * self.Mb,
            dtype=torch.long,
            device=self.dev,
        )
        self.q = torch.tensor([self.cb["q_u"], self.cb["q_r"]], dtype=torch.float32, device=self.dev)
        self.lo = torch.tensor([self.P.u_min, -self.P.r_max], dtype=torch.float32, device=self.dev)
        self.hi = torch.tensor([self.P.u_max, self.P.r_max], dtype=torch.float32, device=self.dev)
        self.unorm = self.hi.clone()
        self.taunorm = torch.tensor([self.P.tau_u_max, self.P.tau_r_max], dtype=torch.float32, device=self.dev)
        self.self_dim = SELF_DIM
        self.ent_dim = ENTITY_DIM

    # ------------------------------------------------------------------
    # Scenario generation
    # ------------------------------------------------------------------
    def _gen_scenarios(self, specs):
        B, N, rng = self.B, self.N, self.rng
        T_sub = self.H * self.n_sub
        dt = self.dt
        tt = np.arange(T_sub + 1) * dt

        vbar = np.array([rng.uniform(*sp.get("vip_speed", self.sc["vip_speed"])) for sp in specs])
        av = np.array([rng.uniform(0.0, 0.4) for _ in specs])
        wv = rng.uniform(0.02, 0.08, B)
        phv = rng.uniform(0.0, 2.0 * np.pi, B)
        ar = np.array([rng.uniform(0.0, sp.get("vip_turn", 0.02)) for sp in specs])
        wr = rng.uniform(0.02, 0.06, B)
        phr = rng.uniform(0.0, 2.0 * np.pi, B)
        psi_init = rng.uniform(-np.pi, np.pi, B)
        spd = vbar[:, None] + av[:, None] * np.sin(wv[:, None] * tt[None] + phv[:, None])
        r0 = ar[:, None] * np.sin(wr[:, None] * tt[None] + phr[:, None])
        psi = psi_init[:, None] + np.concatenate([np.zeros((B, 1)), np.cumsum(r0[:, :-1] * dt, axis=1)], axis=1)
        vx, vy = spd * np.cos(psi), spd * np.sin(psi)
        x = np.concatenate([np.zeros((B, 1)), np.cumsum(vx[:, :-1] * dt, axis=1)], axis=1)
        y = np.concatenate([np.zeros((B, 1)), np.cumsum(vy[:, :-1] * dt, axis=1)], axis=1)
        s_arc = np.concatenate([np.zeros((B, 1)), np.cumsum(spd[:, :-1] * dt, axis=1)], axis=1)
        vip = np.stack([x, y, psi, spd], axis=-1)

        po = np.zeros((B, self.Mo, 2))
        Ro = np.ones((B, self.Mo))
        mo = np.zeros((B, self.Mo), dtype=bool)
        pq0 = np.zeros((B, self.Mb, 2))
        psq = np.zeros((B, self.Mb))
        vq = np.zeros((B, self.Mb))
        mq = np.zeros((B, self.Mb), dtype=bool)
        ie_type = np.zeros((B, self.Me), dtype=int)
        ie_t = np.full((B, self.Me), 1e9)
        ie_beta = np.zeros((B, self.Me))
        ie_D = np.full((B, self.Me), 160.0)
        ie_v = np.zeros((B, self.Me))
        ie_loit = np.zeros((B, self.Me))
        ie_Rl = np.full((B, self.Me), 80.0)
        fail_t = np.full(B, 1e9)
        fail_i = np.zeros(B, dtype=int)
        dlev = np.ones(B)
        esc = np.zeros((B, N, 3))
        esc_u = np.zeros((B, N))

        def at_s(b, s):
            k = min(np.searchsorted(s_arc[b], s), T_sub)
            return vip[b, k]

        for b, sp in enumerate(specs):
            k = 0
            # Narrow reef-bounded strait
            if rng.random() < sp.get("channel", 0.0):
                s0 = rng.uniform(80.0, 140.0)
                Lc = rng.uniform(60.0, 100.0)
                W = rng.uniform(*sp.get("channel_width", self.sc["channel_width"]))
                Rc = 8.0
                for sk in np.arange(s0, s0 + Lc, 12.0):
                    P_ = at_s(b, sk)
                    nrm = np.array([-np.sin(P_[2]), np.cos(P_[2])])
                    for sg in (-1, 1):
                        if k < self.Mo:
                            po[b, k] = P_[:2] + sg * nrm * (W / 2.0 + Rc)
                            Ro[b, k] = Rc
                            mo[b, k] = True
                            k += 1
            # Scattered static reefs
            if rng.random() < sp.get("reefs", 0.0):
                for _ in range(rng.integers(1, 5)):
                    if k >= self.Mo:
                        break
                    R = rng.uniform(5.0, 12.0)
                    sk = rng.uniform(50.0, 280.0)
                    P_ = at_s(b, sk)
                    nrm = np.array([-np.sin(P_[2]), np.cos(P_[2])])
                    lat = rng.choice([-1, 1]) * rng.uniform(R + 30.0, R + 60.0)
                    cand = P_[:2] + nrm * lat
                    if mo[b].any() and (np.linalg.norm(po[b, mo[b]] - cand, axis=1) - Ro[b, mo[b]] - R).min() < 5.0:
                        continue
                    po[b, k] = cand
                    Ro[b, k] = R
                    mo[b, k] = True
                    k += 1
            # COLREGs civilian traffic vessels
            n_tr = rng.integers(1, self.Mb + 1) if rng.random() < sp.get("traffic", 0.0) else 0
            for q in range(n_tr):
                tc = rng.uniform(40.0, 120.0)
                kc = int(tc / dt)
                P_ = vip[b, kc]
                e0 = np.array([np.cos(P_[2]), np.sin(P_[2])])
                nrm = np.array([-e0[1], e0[0]])
                v = rng.uniform(*self.sc["traf_speed"])
                if rng.random() < 0.5:
                    X = P_[:2] + nrm * rng.choice([-1, 1]) * rng.uniform(50.0, 80.0)
                    hq = P_[2] + np.pi
                else:
                    X = P_[:2] + e0 * rng.choice([-1, 1]) * rng.uniform(55.0, 90.0)
                    hq = P_[2] + rng.choice([-1, 1]) * np.deg2rad(rng.uniform(60.0, 120.0))
                eq = np.array([np.cos(hq), np.sin(hq)])
                pq0[b, q] = X - v * tc * eq
                psq[b, q] = hq
                vq[b, q] = v
                mq[b, q] = True
            # Adversarial intruders
            types = sp.get("intruders", [])
            if callable(types):
                types = types(rng)
            m = 0
            feint_t, feint_beta = None, None
            for ty in types[: self.Me]:
                ie_type[b, m] = {"direct": 0, "feint": 1, "flank": 2}[ty]
                ie_v[b, m] = rng.uniform(*self.sc["intr_speed"])
                if ty == "direct":
                    ie_t[b, m] = rng.uniform(10.0, 90.0)
                    ie_beta[b, m] = rng.uniform(-np.pi, np.pi)
                    ie_D[b, m] = rng.uniform(150.0, 180.0)
                elif ty == "feint":
                    feint_t = rng.uniform(10.0, 50.0)
                    feint_beta = rng.uniform(-np.pi, np.pi)
                    ie_t[b, m] = feint_t
                    ie_beta[b, m] = feint_beta
                    ie_D[b, m] = 150.0
                    ie_loit[b, m] = rng.uniform(25.0, 35.0)
                    ie_Rl[b, m] = rng.uniform(75.0, 85.0)
                elif ty == "flank":
                    base_t = feint_t if feint_t is not None else rng.uniform(10.0, 50.0)
                    base_b = feint_beta if feint_beta is not None else rng.uniform(-np.pi, np.pi)
                    ie_t[b, m] = base_t + rng.uniform(15.0, 25.0)
                    ie_beta[b, m] = base_b + np.pi + np.deg2rad(rng.uniform(-30.0, 30.0))
                    ie_D[b, m] = 150.0
                m += 1
            if "intr_override" in sp:
                for m, d in enumerate(sp["intr_override"]):
                    for kk, vv in d.items():
                        {"t": ie_t, "beta": ie_beta, "D": ie_D, "v": ie_v, "loit": ie_loit}[kk][b, m] = vv
            # Single-USV propulsion failure event
            if "fail_time" in sp:
                fail_t[b] = sp["fail_time"]
                fail_i[b] = sp.get("fail_idx", 0)
            elif rng.random() < sp.get("fail", 0.0):
                fail_t[b] = rng.uniform(30.0, 90.0)
                fail_i[b] = rng.integers(0, N)
            # Sea-state disturbance scale
            dl = sp.get("dist_level", (0.5, 1.0))
            dlev[b] = rng.uniform(*dl) if isinstance(dl, (tuple, list)) else dl
            # Safe initial escort formation
            spread = min(sp.get("init_spread", 0.3), 0.35)
            max_ang = min(spread, 0.35 * 2.0 * np.pi / max(N, 2))
            for i in range(N):
                bear = 2.0 * np.pi * i / N + rng.uniform(-max_ang, max_ang) + vip[b, 0, 2]
                rad = 45.0 * (1.0 + rng.uniform(-spread, spread) * 0.45)
                esc[b, i, :2] = vip[b, 0, :2] + rad * np.array([np.cos(bear), np.sin(bear)])
                h0 = vip[b, 0, 2] + rng.uniform(-spread, spread)
                esc[b, i, 2] = (h0 + np.pi) % (2.0 * np.pi) - np.pi
                esc_u[b, i] = vip[b, 0, 3]

        T = lambda a, dt_=torch.float32: torch.as_tensor(a, dtype=dt_, device=self.dev)
        self.vip_traj = T(vip).transpose(0, 1).contiguous()
        self.po, self.Ro, self.mo = T(po), T(Ro), T(mo, torch.bool)
        self.pq0, self.psq, self.vq, self.mq = T(pq0), T(psq), T(vq), T(mq, torch.bool)
        self.ie_type, self.ie_t, self.ie_beta, self.ie_D = T(ie_type, torch.long), T(ie_t), T(ie_beta), T(ie_D)
        self.ie_v, self.ie_loit, self.ie_Rl = T(ie_v), T(ie_loit), T(ie_Rl)
        self.fail_t, self.fail_i = T(fail_t), T(fail_i, torch.long)
        self.dist_level = T(dlev)
        return T(esc), T(esc_u)

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------
    def reset(self, specs=None) -> dict:
        """Reset batched evaluation scenarios and return initial heterogeneous graph observations."""
        B, N = self.B, self.N
        if specs is None:
            specs = [default_eval_spec() for _ in range(B)]
        elif isinstance(specs, dict):
            specs = [specs for _ in range(B)]
        esc, esc_u = self._gen_scenarios(specs)
        self.eta = esc
        self.nu = torch.zeros(B, N, 3, device=self.dev)
        self.nu[..., 0] = esc_u
        self.alive = torch.ones(B, N, dtype=torch.bool, device=self.dev)
        self.k = 0
        self.t = 0.0
        self.dist.resample(self.dist_level)
        self.ctrl.reset(self.nu)

        Me = self.Me
        self.pe = torch.full((B, Me, 2), 1e4, device=self.dev)
        self.psie = torch.zeros(B, Me, device=self.dev)
        self.spde = torch.zeros(B, Me, device=self.dev)
        self.ste = torch.zeros(B, Me, dtype=torch.long, device=self.dev)
        self.blk_t = torch.zeros(B, Me, device=self.dev)
        self.loit_start = torch.zeros(B, Me, device=self.dev)
        self.loit_done = torch.zeros(B, Me, dtype=torch.bool, device=self.dev)
        self.vev = torch.zeros(B, Me, 2, device=self.dev)
        self.enc = torch.zeros(B, N, self.Mb, dtype=torch.long, device=self.dev)
        self.prev_cpa = torch.zeros(B, N, self.Mb, device=self.dev)
        self.prev_lat = torch.zeros(B, N, self.Mb, device=self.dev)
        self.prev_unom = torch.stack([esc_u, torch.zeros_like(esc_u)], dim=-1)
        self.u_safe = self.prev_unom.clone()
        self._update_vip_traffic()
        self._update_obs_nearest()

        z = lambda: torch.zeros(B, device=self.dev)
        self.m = dict(
            collide=z(), breach=z(), intercept=z(), spawned=z(), gapdev=z(), raderr=z(),
            dmin_int=torch.full((B,), 1e3, device=self.dev), cbf=z(), enc=z(), viol=z(),
            trk=z(), tv=z(), steps=z(), cbf_emerg=z(),
        )
        self.prev_tau = None
        self.traj = [] if self.record else None
        return self.build_graph_observation()

    # ------------------------------------------------------------------
    # Internal dynamics & safety updates
    # ------------------------------------------------------------------
    def _update_vip_traffic(self):
        v = self.vip_traj[min(self.k, self.vip_traj.shape[0] - 1)]
        self.p0, self.psi0, self.spd0 = v[:, :2], v[:, 2], v[:, 3]
        self.v0 = torch.stack([self.spd0 * torch.cos(self.psi0), self.spd0 * torch.sin(self.psi0)], dim=-1)
        eq = torch.stack([torch.cos(self.psq), torch.sin(self.psq)], dim=-1)
        self.vqv = self.vq.unsqueeze(-1) * eq
        self.pq = torch.where(self.mq.unsqueeze(-1), self.pq0 + self.vqv * self.t, torch.full_like(self.pq0, 1e4))

    def _update_obs_nearest(self):
        d = (self.eta[..., None, :2] - self.po[:, None]).norm(dim=-1) - self.Ro[:, None]
        d = torch.where(self.mo[:, None], d, torch.full_like(d, 1e4))
        kk = max(self.Ko, self.cb["n_obs_cbf"])
        self.obs_near_d, self.obs_near_i = torch.topk(-d, kk, dim=-1)
        self.obs_near_d = -self.obs_near_d
        d0 = (self.p0[:, None] - self.po).norm(dim=-1) - self.Ro
        d0 = torch.where(self.mo, d0, torch.full_like(d0, 1e4)).min(dim=1).values
        self.R_star = (d0 - self.sc["d_buf"]).clamp(self.sc["R_esc_min"], self.sc["R_esc_nom"])

    def _update_intruders(self, dt: float):
        sc = self.sc
        t = self.t
        spawn = (self.ste == S_NONE) & (t >= self.ie_t)
        if spawn.any():
            ang = self.psi0[:, None] + self.ie_beta
            pos = self.p0[:, None] + self.ie_D[..., None] * torch.stack([torch.cos(ang), torch.sin(ang)], dim=-1)
            self.pe = torch.where(spawn[..., None], pos, self.pe)
            self.psie = torch.where(spawn, wrap_angle(ang + math.pi), self.psie)
            self.ste = torch.where(spawn, torch.full_like(self.ste, S_ATTACK), self.ste)
            self.m["spawned"] += spawn.float().sum(dim=1)
        act = (self.ste == S_ATTACK) | (self.ste == S_LOITER)
        rel0 = self.p0[:, None] - self.pe
        dist0 = rel0.norm(dim=-1).clamp_min(1e-3)
        lead = (dist0 / self.ie_v.clamp_min(0.1)).clamp(0.0, 15.0)
        tgt = self.p0[:, None] + self.v0[:, None] * lead[..., None]
        dvec = tgt - self.pe
        psi_d = torch.atan2(dvec[..., 1], dvec[..., 0])
        spd = self.ie_v.clone()

        is_f = self.ie_type == 1
        to_loit = is_f & (self.ste == S_ATTACK) & (~self.loit_done) & (dist0 < self.ie_Rl)
        self.loit_start = torch.where(to_loit, torch.full_like(self.loit_start, t), self.loit_start)
        self.ste = torch.where(to_loit, torch.full_like(self.ste, S_LOITER), self.ste)
        end_loit = (self.ste == S_LOITER) & (t - self.loit_start > self.ie_loit)
        self.loit_done = self.loit_done | end_loit
        self.ste = torch.where(end_loit, torch.full_like(self.ste, S_ATTACK), self.ste)
        lo = self.ste == S_LOITER
        radial = -rel0 / dist0[..., None]
        tang = torch.stack([-radial[..., 1], radial[..., 0]], dim=-1)
        corr = ((dist0 - self.ie_Rl) / self.ie_Rl)[..., None] * (-radial) * 2.0
        lv = tang + corr + self.v0[:, None] / self.ie_v.clamp_min(0.1)[..., None]
        psi_d = torch.where(lo, torch.atan2(lv[..., 1], lv[..., 0]), psi_d)

        rel = self.eta[:, None, :, :2] - self.pe[:, :, None]
        de = rel.norm(dim=-1).clamp_min(1e-3)
        eh = torch.stack([torch.cos(self.psie), torch.sin(self.psie)], dim=-1)
        cosang = (rel * eh[:, :, None]).sum(dim=-1) / de
        ahead = (cosang > math.cos(math.radians(75.0))) & self.alive[:, None]
        deter_r = sc.get("R_deter", 16.0)
        blk_by = (ahead & (de < sc["R_block"])) | (self.alive[:, None] & (de < deter_r))
        blocked = blk_by.any(dim=-1) & act

        near_d = torch.where(ahead & (de < 14.0), de, torch.full_like(de, 1e4))
        nd, ni = near_d.min(dim=-1)
        nrel = rel.gather(2, ni[..., None, None].expand(-1, -1, 1, 2)).squeeze(2)
        avoid = (nd < 14.0) & act
        gd = torch.stack([torch.cos(psi_d), torch.sin(psi_d)], dim=-1)
        av = gd - 1.2 * nrel / nd.clamp_min(1e-3)[..., None]
        psi_d = torch.where(avoid, torch.atan2(av[..., 1], av[..., 0]), psi_d)

        if self.mo.any():
            ro_rel = self.pe[:, :, None] - self.po[:, None]
            ro_dist = ro_rel.norm(dim=-1).clamp_min(1e-3)
            ro_clr = torch.where(self.mo[:, None], ro_dist - self.Ro[:, None] - sc["R_intr"], torch.full_like(ro_dist, 1e4))
            ro_mag = ((18.0 - ro_clr) / 18.0).clamp(0.0, 1.0) ** 2 * (ro_clr < 18.0)
            ro_push = (ro_mag[..., None] * ro_rel / ro_dist[..., None]).sum(dim=2)
            obs_av = (ro_push.norm(dim=-1) > 1e-3) & (act | (self.ste == S_REPEL))
            gd2 = torch.stack([torch.cos(psi_d), torch.sin(psi_d)], dim=-1) + 3.2 * ro_push
            psi_d = torch.where(obs_av, torch.atan2(gd2[..., 1], gd2[..., 0]), psi_d)

        spd = torch.where(blocked, spd * 0.35, torch.where(lo, spd * 0.8, spd))
        self.blk_t = torch.where(blocked, self.blk_t + dt, (self.blk_t - 0.3 * dt).clamp_min(0.0))
        rep = act & (self.blk_t >= sc["block_time"])
        self.ste = torch.where(rep, torch.full_like(self.ste, S_REPEL), self.ste)
        self.ev_repel += rep.float().sum(dim=1)

        rp = self.ste == S_REPEL
        psi_d = torch.where(rp, torch.atan2(-rel0[..., 1], -rel0[..., 0]), psi_d)
        mov = act | rp
        dpsi = wrap_angle(psi_d - self.psie).clamp(-0.6 * dt, 0.6 * dt)
        self.psie = torch.where(mov, wrap_angle(self.psie + dpsi), self.psie)
        self.spde = torch.where(mov, spd, torch.zeros_like(spd))
        eh = torch.stack([torch.cos(self.psie), torch.sin(self.psie)], dim=-1)
        self.pe = torch.where(mov[..., None], self.pe + dt * self.spde[..., None] * eh, self.pe)

        act = (self.ste == S_ATTACK) | (self.ste == S_LOITER)
        dist0 = (self.p0[:, None] - self.pe).norm(dim=-1)
        self.m["dmin_int"] = torch.minimum(
            self.m["dmin_int"], torch.where(act, dist0, torch.full_like(dist0, 1e3)).min(dim=1).values
        )
        br = act & (dist0 < sc["R_vip"])
        self.ev_breach += br.float().sum(dim=1)
        self.ste = torch.where(br, torch.full_like(self.ste, S_GONE), self.ste)
        self.pe = torch.where(br[..., None], torch.full_like(self.pe, 1e4), self.pe)
        self.vev = self.spde[..., None] * eh

    def apply_safety_filter(self, u_nom: torch.Tensor):
        """Assemble multi-entity hard CBF barriers + soft COLREGs barriers and solve 2-D QP."""
        B, N, P, cb, sc = self.B, self.N, self.P, self.cb, self.sc
        l, Ru = P.l_hand, P.R_usv
        psi = self.eta[..., 2]
        ph, J, g = hand_point_kinematics(self.eta[..., :2], psi, l)
        gv = g * self.nu[..., 1:2]
        vel_h = torch.einsum("bnij,bnj->bni", J, self.nu[..., [0, 2]]) + gv

        ents_p, ents_v, ents_d, ents_a, ents_r, ents_s = [], [], [], [], [], []
        full = lambda x: x.expand(B, N, *x.shape[2:])

        # 1. VIP hull barrier
        ents_p.append(full(self.p0[:, None, None]))
        ents_v.append(full(self.v0[:, None, None]))
        ents_d.append(torch.full((B, N, 1), sc["d_safe_vip"], device=self.dev))
        ents_r.append(torch.zeros(B, N, 1, dtype=torch.bool, device=self.dev))
        ents_s.append(torch.zeros(B, N, 1, dtype=torch.bool, device=self.dev))
        ents_a.append(torch.ones(B, N, 1, dtype=torch.bool, device=self.dev))

        # 2. Reciprocal ally barriers (failed USVs treated as drifting obstacles)
        if N > 1:
            ai = self.ally_idx
            pa = ph[:, ai]
            va = vel_h[:, ai]
            al = self.alive[:, ai]
            v_mid = 0.5 * (vel_h[:, :, None] + va)
            ents_p.append(pa)
            ents_v.append(torch.where(al[..., None], v_mid, va))
            ents_d.append(torch.full((B, N, N - 1), 2.0 * (Ru + l) + 1.5, device=self.dev))
            ents_r.append(al)
            ents_s.append(torch.zeros_like(al))
            ents_a.append(torch.ones_like(al))

        # 3. Nearest static reefs
        k = cb["n_obs_cbf"]
        oi = self.obs_near_i[..., :k]
        bi = torch.arange(B, device=self.dev)[:, None, None]
        po, Ro, mo = self.po[bi, oi], self.Ro[bi, oi], self.mo[bi, oi]
        ents_p.append(po)
        ents_v.append(torch.zeros_like(po))
        ents_d.append(Ru + l + Ro + cb["margin"])
        ents_r.append(torch.zeros_like(mo))
        ents_s.append(torch.zeros_like(mo))
        ents_a.append(mo)

        # 4. Active intruders
        ea = (self.ste >= S_ATTACK) & (self.ste <= S_REPEL)
        ents_p.append(full(self.pe[:, None]))
        ents_v.append(full(self.vev[:, None]))
        ents_d.append(torch.full((B, N, self.Me), Ru + l + sc["R_intr"] + 2.8, device=self.dev))
        ents_r.append(torch.zeros(B, N, self.Me, dtype=torch.bool, device=self.dev))
        ents_s.append(torch.zeros(B, N, self.Me, dtype=torch.bool, device=self.dev))
        ents_a.append(full(ea[:, None]))

        # 5. Civilian traffic vessels (hard hull barrier)
        dq = Ru + l + sc["R_traf"] + 4.5
        ents_p.append(full(self.pq[:, None]))
        ents_v.append(full(self.vqv[:, None]))
        ents_d.append(torch.full((B, N, self.Mb), dq, device=self.dev))
        ents_r.append(torch.zeros(B, N, self.Mb, dtype=torch.bool, device=self.dev))
        ents_s.append(torch.zeros(B, N, self.Mb, dtype=torch.bool, device=self.dev))
        ents_a.append(full(self.mq[:, None]))

        p_k = torch.cat(ents_p, dim=2)
        v_k = torch.cat(ents_v, dim=2)
        d_k = torch.cat(ents_d, dim=2)
        act = torch.cat(ents_a, dim=2)
        rec = torch.cat(ents_r, dim=2)
        soft = torch.cat(ents_s, dim=2)
        h_raw = (ph[:, :, None] - p_k).norm(dim=-1) - d_k
        act = act & (h_raw < cb["act_range"])

        K = p_k.shape[2]
        M = B * N
        A, b, _ = build_distance_cbf_constraint(
            ph.reshape(M, 2), J.reshape(M, 2, 2), gv.reshape(M, 2),
            p_k.reshape(M, K, 2), v_k.reshape(M, K, 2), d_k.reshape(M, K),
            act.reshape(M, K), rec.reshape(M, K), cb["gamma"], cb["eps_tr"],
        )

        # 6. Soft COLREGs half-plane barriers (Rule 14 Head-on & Rule 15 Give-way Crossing)
        if self.use_colregs_cbf:
            A_col, b_col = build_colregs_soft_constraints(
                ph, J, gv, self.pq, self.vqv, self.psq, self.enc, self.mq,
                colregs_rho=cb["colregs_rho"],
                colregs_act_range=cb.get("colregs_act_range", 105.0),
                eps_tr=cb["eps_tr"],
            )
            A = torch.cat([A, A_col], dim=1)
            b = torch.cat([b, b_col], dim=1)
            soft_all = torch.cat([soft.reshape(M, K), torch.ones(M, self.Mb, dtype=torch.bool, device=self.dev)], dim=1)
        else:
            soft_all = soft.reshape(M, K)

        x, status = solve_2d_cbf_qp(u_nom.reshape(M, 2), A, b, soft_all, self.q, self.lo, self.hi)
        return x.view(B, N, 2), status.view(B, N)

    def _collisions(self) -> torch.Tensor:
        sc, Ru = self.sc, self.P.R_usv
        p = self.eta[..., :2]
        c = (p - self.p0[:, None]).norm(dim=-1) < Ru + sc["R_vip_phys"]
        if self.N > 1:
            da = (p[:, :, None] - p[:, None]).norm(dim=-1) + torch.eye(self.N, device=self.dev) * 1e4
            c = c | (da < 2.0 * Ru).any(dim=-1)
        do = (p[:, :, None] - self.po[:, None]).norm(dim=-1) - self.Ro[:, None]
        c = c | ((do < Ru) & self.mo[:, None]).any(dim=-1)
        de = (p[:, :, None] - self.pe[:, None]).norm(dim=-1)
        c = c | (de < Ru + sc["R_intr"]).any(dim=-1)
        dq = (p[:, :, None] - self.pq[:, None]).norm(dim=-1)
        c = c | ((dq < Ru + sc["R_traf"]) & self.mq[:, None]).any(dim=-1)
        return c & self.alive

    def _update_colregs(self):
        """Latch COLREGs encounter geometry (Rule 14/15) and evaluate compliance."""
        D = self.cb["colregs_D"]
        p = self.eta[..., :2]
        psi = self.eta[..., 2]
        vi = torch.stack([torch.cos(psi), torch.sin(psi)], dim=-1) * self.nu[..., :1]
        dq = self.pq[:, None] - p[:, :, None]
        dist = dq.norm(dim=-1)
        dv = self.vqv[:, None] - vi[:, :, None]
        conv = (dq * dv).sum(dim=-1) < 0.0
        beta = wrap_angle(torch.atan2(dq[..., 1], dq[..., 0]) - psi[..., None])
        dpsi = wrap_angle(self.psq[:, None] - psi[..., None])
        deg = math.pi / 180.0
        ho = (beta.abs() < 20.0 * deg) & (dpsi.abs() > 150.0 * deg)
        gw = (beta > 5.0 * deg) & (beta < 112.5 * deg) & (dpsi > -165.0 * deg) & (dpsi < -15.0 * deg)
        valid = self.mq[:, None] & self.alive[..., None]
        new = (self.enc == 0) & (dist < D) & conv & valid
        cls = torch.where(ho, 1, torch.where(gw, 2, 3))
        self.enc = torch.where(new, cls, self.enc)

        eq = torch.stack([torch.cos(self.psq), torch.sin(self.psq)], dim=-1)[:, None]
        es = torch.stack([-eq[..., 1], eq[..., 0]], dim=-1)
        rel = -dq
        cpa = (rel * (-dv)).sum(dim=-1)
        lat = (rel * es).sum(dim=-1)
        lon = (rel * eq).sum(dim=-1)
        passed = (self.prev_cpa < 0.0) & (cpa >= 0.0)
        crossed = self.prev_lat * lat < 0.0
        v_ho = (self.enc == 1) & passed & (lat > 0.0)
        v_gw = (self.enc == 2) & crossed & (lon > 0.0)
        ev_viol = (v_ho | v_gw).float().sum(dim=-1)
        done = ((self.enc == 1) & passed) | ((self.enc == 2) & (crossed | passed))
        self.m["viol"] += ev_viol.sum(dim=1)
        self.m["enc"] += done.float().sum(dim=(1, 2))
        self.enc = torch.where(done, torch.full_like(self.enc, 4), self.enc)
        self.enc = torch.where(dist > D + 20.0, torch.zeros_like(self.enc), self.enc)
        self.prev_cpa, self.prev_lat = cpa, lat

    # ------------------------------------------------------------------
    # Public stepping & observation interface
    # ------------------------------------------------------------------
    def action_to_nominal_cmd(self, action: torch.Tensor) -> torch.Tensor:
        """Map normalized policy output [-1, 1]^2 to physical nominal [u_d, r_d]."""
        a = action.clamp(-1.0, 1.0)
        return torch.stack([(a[..., 0] + 1.0) * 0.5 * self.P.u_max, a[..., 1] * self.P.r_max], dim=-1)

    def compute_reward(self, u_nom: torch.Tensor, col: torch.Tensor, cbf_dev: torch.Tensor) -> torch.Tensor:
        """Extension hook for user-defined training rewards (returns zeros during evaluation)."""
        return torch.zeros(self.B, self.N, device=self.dev)

    def step(self, nominal_cmd: torch.Tensor):
        """Advance one upper-layer 2 Hz decision tick (n_sub 10 Hz control/dynamics sub-steps)."""
        B, N, P, dt = self.B, self.N, self.P, self.dt
        self.ev_repel = torch.zeros(B, device=self.dev)
        self.ev_breach = torch.zeros(B, device=self.dev)
        col = torch.zeros(B, N, dtype=torch.bool, device=self.dev)
        cbf_dev = torch.zeros(B, N, device=self.dev)
        trk = torch.zeros(B, N, device=self.dev)
        sub_rec = []
        cbf_every = max(1, int(self.cb.get("every", 1)))
        u_safe = self.u_safe

        for sub_i in range(self.n_sub):
            self._update_vip_traffic()
            self._update_intruders(dt)
            if self.use_cbf:
                if sub_i % cbf_every == 0:
                    u_safe, status = self.apply_safety_filter(nominal_cmd)
                    self.m["cbf_emerg"] += ((status == 2) & self.alive).float().mean(dim=1) / (self.n_sub / cbf_every)
            else:
                u_safe = torch.maximum(torch.minimum(nominal_cmd, self.hi), self.lo)
            tau_u, tau_r = self.ctrl(self.nu, u_safe, dt)
            dn = ((nominal_cmd - u_safe) / self.unorm) ** 2
            cbf_dev += dn.sum(dim=-1) / self.n_sub
            tau_u = torch.where(self.alive, tau_u, torch.zeros_like(tau_u))
            tau_r = torch.where(self.alive, tau_r, torch.zeros_like(tau_r))
            tau = torch.stack([tau_u, tau_r], dim=-1)
            if self.prev_tau is not None:
                self.m["tv"] += ((tau - self.prev_tau).abs() / self.taunorm).sum(dim=-1).mean(dim=1)
            self.prev_tau = tau

            d = self.dist(self.t, self.eta[..., 2])
            self.eta, self.nu = fossen_step(self.eta, self.nu, tau_u, tau_r, d, dt, P)
            e = self.nu[..., [0, 2]] - u_safe
            trk += (e[..., 0].abs() / P.u_max + e[..., 1].abs() / P.r_max) / self.n_sub
            col |= self._collisions()
            self.t += dt
            self.k += 1

            fail = (self.t >= self.fail_t) & self.alive[torch.arange(B, device=self.dev), self.fail_i]
            if fail.any():
                self.alive[torch.arange(B, device=self.dev)[fail], self.fail_i[fail]] = False
            if self.record:
                sub_rec.append(dict(t=self.t, u=self.nu[..., [0, 2]].clone(), us=u_safe.clone()))

        self.u_safe = u_safe
        self._update_obs_nearest()
        self._update_colregs()

        rho, _, _, _, dmax_all, _, g0_all = self._geometry(self.alive)
        am = self.alive.float()
        self.m["gapdev"] += torch.rad2deg((dmax_all - g0_all).clamp_min(0.0))
        self.m["raderr"] += ((rho - self.R_star[:, None]).abs() * am).sum(dim=1) / am.sum(dim=1).clamp_min(1.0)
        self.m["collide"] = torch.maximum(self.m["collide"], col.any(dim=1).float())
        self.m["breach"] += self.ev_breach
        self.m["intercept"] += self.ev_repel
        self.m["cbf"] += (cbf_dev * am).sum(dim=1) / am.sum(dim=1).clamp_min(1.0)
        self.m["trk"] += (trk * am).sum(dim=1) / am.sum(dim=1).clamp_min(1.0)
        self.m["steps"] += 1
        self.prev_unom = nominal_cmd

        if self.record:
            self._record(nominal_cmd, sub_rec)
        done = self.k >= self.H * self.n_sub
        rew = self.compute_reward(nominal_cmd, col, cbf_dev)
        return self.build_graph_observation(), dict(time_s=self.t, done=done, reward=rew, u_safe=u_safe)

    def _geometry(self, guard_mask=None):
        rel = self.eta[..., :2] - self.p0[:, None]
        rho = rel.norm(dim=-1)
        theta = wrap_angle(torch.atan2(rel[..., 1], rel[..., 0]) - self.psi0[:, None])
        m = self.alive if guard_mask is None else guard_mask
        ahead, behind, dmax, n = angular_gaps(theta, m)
        g0 = 2.0 * math.pi / n.clamp_min(1).float()
        return rho, theta, ahead, behind, dmax, n, g0

    def _intruder_tactics(self):
        sc = self.sc
        act = (self.ste == S_ATTACK) | (self.ste == S_LOITER)
        rel = self.pe - self.p0[:, None]
        rho_e = rel.norm(dim=-1).clamp_min(1e-3)
        thr = act & (rho_e <= sc["R_alert"])
        closing = ((-rel) * self.vev).sum(dim=-1) / (rho_e * self.ie_v.clamp_min(0.1))
        w = torch.exp(-rho_e / sc["R_alert"]) * (1.0 + closing.clamp_min(0.0))
        w = torch.where(thr, w, torch.zeros_like(w))
        Dblk = torch.maximum(torch.minimum(0.70 * rho_e, rho_e - 10.0), torch.full_like(rho_e, 24.0))
        pblk = self.p0[:, None] + rel / rho_e[..., None] * Dblk[..., None]
        db = (self.eta[:, None, :, :2] - pblk[:, :, None]).norm(dim=-1)
        db = torch.where(self.alive[:, None], db, torch.full_like(db, 1e4))
        dmin, istar = db.min(dim=-1)
        is_star = F.one_hot(istar, self.N).float()
        on_int = (thr[..., None] & (is_star > 0.5)).any(dim=1)
        cand_guard = self.alive & (~on_int)
        guard_mask = torch.where(cand_guard.sum(dim=1, keepdim=True) >= 2, cand_guard, self.alive)
        return dict(act=act, thr=thr, w=w, pblk=pblk, db=db, dmin=dmin, istar=istar, is_star=is_star, guard_mask=guard_mask)

    def build_graph_observation(self) -> dict:
        """Construct strictly local (Dec-POMDP) body-frame heterogeneous graph observations."""
        B, N, P, sc, dev = self.B, self.N, self.P, self.sc, self.dev
        it = self._intruder_tactics()
        rho, theta, ahead, behind, dmax, n, g0 = self._geometry(it["guard_mask"])
        psi = self.eta[..., 2]
        p = self.eta[..., :2]
        vi = torch.stack([
            self.nu[..., 0] * torch.cos(psi) - self.nu[..., 1] * torch.sin(psi),
            self.nu[..., 0] * torch.sin(psi) + self.nu[..., 1] * torch.cos(psi),
        ], dim=-1)
        Rs = self.R_star[:, None].expand(B, N)
        rel0 = rot_to_ego(self.p0[:, None] - p, psi)
        v0e = rot_to_ego(self.v0[:, None].expand(B, N, 2), psi)
        dpsi0 = self.psi0[:, None] - psi
        pa = self.prev_unom / self.unorm

        if N > 1:
            d_pair = (p[:, :, None] - p[:, None, :]).norm(dim=-1)
            vis_ally = self.alive[:, None, :] & (d_pair < sc["R_comm"])
            d_th = (theta[:, None, :] - theta[:, :, None]) % (2.0 * math.pi)
            eye_n = torch.eye(N, dtype=torch.bool, device=dev)[None]
            m_other = vis_ally & (~eye_n)
            ahead_loc = torch.where(m_other, d_th, torch.full_like(d_th, 2.0 * math.pi)).min(dim=-1).values
            behind_loc = torch.where(m_other, (2.0 * math.pi - d_th) % (2.0 * math.pi),
                                     torch.full_like(d_th, 2.0 * math.pi)).min(dim=-1).values
            n_loc = vis_ally.float().sum(dim=-1).clamp_min(1.0)
            g0_loc = 2.0 * math.pi / n_loc
            dmax_loc = torch.maximum(ahead_loc, behind_loc)
        else:
            ahead_loc, behind_loc, dmax_loc, n_loc, g0_loc = ahead, behind, dmax[:, None], n[:, None].float(), g0[:, None]

        de_self = (self.pe[:, None] - p[:, :, None]).norm(dim=-1).transpose(1, 2)
        vis_e = de_self < sc["R_sens"]
        if N > 1:
            db_bn = it["db"]
            db_cmp = torch.where(vis_ally[:, None, :, :], db_bn[:, :, None, :], torch.full((B, self.Me, N, N), 1e4, device=dev))
            is_loc_star = (db_bn <= db_cmp.min(dim=-1).values + 1e-4).float()
        else:
            is_loc_star = it["is_star"]

        w_my = it["w"][:, :, None] * is_loc_star * vis_e.float()
        w_max, e_best = w_my.max(dim=1)
        pblk_best = it["pblk"].gather(1, e_best[..., None].expand(B, N, 2))
        pb_ego = rot_to_ego(pblk_best - p, psi) * (w_max > 0.0).float()[..., None]

        selff = torch.stack([
            self.nu[..., 0] / P.u_max, self.nu[..., 1] / 2.0, self.nu[..., 2] / P.r_max,
            rel0[..., 0] / 50.0, rel0[..., 1] / 50.0, v0e[..., 0] / 3.0, v0e[..., 1] / 3.0,
            torch.sin(dpsi0), torch.cos(dpsi0), (rho - Rs) / 20.0, Rs / 45.0,
            torch.sin(theta), torch.cos(theta), ahead_loc / g0_loc, behind_loc / g0_loc,
            (dmax_loc / g0_loc - 1.0), (n_loc / 8.0),
            pa[..., 0] * 2.0 - 1.0, pa[..., 1],
            (w_max > 0.0).float(), pb_ego[..., 0] / 50.0, pb_ego[..., 1] / 50.0, w_max,
        ], dim=-1)

        def ent_base(pk, vk, rk):
            rel = pk - p[:, :, None]
            rp = rot_to_ego(rel, psi[..., None])
            rv = rot_to_ego(vk - vi[:, :, None], psi[..., None])
            dist = rel.norm(dim=-1)
            return torch.cat([rp / 50.0, ((dist - rk) / 50.0)[..., None], rv / 5.0, (rk / 20.0)[..., None]], dim=-1), dist

        feats, masks = [], []
        Z = lambda K, c: torch.zeros(B, N, K, c, device=dev)

        # VIP node
        f, d = ent_base(
            self.p0[:, None, None].expand(B, N, 1, 2),
            self.v0[:, None, None].expand(B, N, 1, 2),
            torch.full((B, N, 1), sc["R_vip_phys"], device=dev),
        )
        ex = torch.stack([torch.sin(dpsi0), torch.cos(dpsi0), Rs / 45.0, torch.zeros_like(Rs), torch.zeros_like(Rs)], dim=-1)[:, :, None]
        feats.append(torch.cat([f, ex], dim=-1))
        masks.append(torch.ones(B, N, 1, dtype=torch.bool, device=dev))

        # Ally nodes
        if N > 1:
            ai = self.ally_idx
            f, d = ent_base(p[:, ai], vi[:, ai], torch.full((B, N, N - 1), P.R_usv, device=dev))
            dth = theta[:, ai] - theta[..., None]
            ex = torch.stack([torch.sin(dth), torch.cos(dth), (rho[:, ai] - Rs[..., None]) / 20.0,
                              self.alive[:, ai].float(), torch.zeros_like(dth)], dim=-1)
            feats.append(torch.cat([f, ex], dim=-1))
            masks.append(d < sc["R_comm"])

        # Static reef nodes
        oi = self.obs_near_i[..., :self.Ko]
        bi = torch.arange(B, device=dev)[:, None, None]
        po, Ro, mo = self.po[bi, oi], self.Ro[bi, oi], self.mo[bi, oi]
        f, d = ent_base(po, torch.zeros_like(po), Ro)
        feats.append(torch.cat([f, Z(self.Ko, 5)], dim=-1))
        masks.append(mo & (d - Ro < sc["R_sens"]))

        # Intruder nodes
        f, d = ent_base(
            self.pe[:, None].expand(B, N, self.Me, 2),
            self.vev[:, None].expand(B, N, self.Me, 2),
            torch.full((B, N, self.Me), sc["R_intr"], device=dev),
        )
        pb = rot_to_ego(it["pblk"][:, None] - p[:, :, None], psi[..., None])
        ex = torch.stack([
            it["w"][:, None].expand(B, N, self.Me), pb[..., 0] / 50.0, pb[..., 1] / 50.0,
            is_loc_star.transpose(1, 2), it["act"][:, None].expand(B, N, self.Me).float(),
        ], dim=-1)
        feats.append(torch.cat([f, ex], dim=-1))
        ev = ((self.ste >= S_ATTACK) & (self.ste <= S_REPEL))[:, None].expand(B, N, self.Me)
        masks.append(ev & (d < sc["R_sens"]))

        # COLREGs traffic nodes
        f, d = ent_base(
            self.pq[:, None].expand(B, N, self.Mb, 2),
            self.vqv[:, None].expand(B, N, self.Mb, 2),
            torch.full((B, N, self.Mb), sc["R_traf"], device=dev),
        )
        ex = torch.stack([
            (self.enc == 1).float(), (self.enc == 2).float(),
            Z(self.Mb, 1)[..., 0], Z(self.Mb, 1)[..., 0], Z(self.Mb, 1)[..., 0],
        ], dim=-1)
        feats.append(torch.cat([f, ex], dim=-1))
        masks.append(self.mq[:, None].expand(B, N, self.Mb) & (d < sc["R_sens"]))

        ent = torch.cat(feats, dim=2).clamp(-10.0, 10.0)
        return dict(
            self_feat=selff,
            ent_feat=ent,
            ent_types=self.ent_types,
            mask=torch.cat(masks, dim=2),
            alive=self.alive.clone(),
        )

    def _record(self, u_nom, sub_rec):
        _, theta, _, _, dmax, _, g0 = self._geometry(self.alive)
        self.traj.append(dict(
            t=self.t,
            eta=self.eta.detach().cpu().clone(),
            alive=self.alive.detach().cpu().clone(),
            p0=self.p0.detach().cpu().clone(),
            psi0=self.psi0.detach().cpu().clone(),
            pe=self.pe.detach().cpu().clone(),
            ste=self.ste.detach().cpu().clone(),
            R_star=self.R_star.detach().cpu().clone(),
            theta=theta.detach().cpu().clone(),
            dmax=dmax.detach().cpu().clone(),
            g0=g0.detach().cpu().clone(),
        ))

    def episode_metrics(self) -> dict:
        """Compute quantitative escort safety and performance metrics across the batch."""
        m = {k: v.clone() for k, v in self.m.items()}
        steps = m["steps"].clamp_min(1.0)
        success = (m["collide"] == 0.0) & (m["breach"] == 0.0)
        return dict(
            ESR=success.float().mean().item(),
            CR=m["collide"].mean().item(),
            breach_rate=(m["breach"] > 0.0).float().mean().item(),
            intercept_rate=(m["intercept"].sum() / m["spawned"].sum().clamp_min(1.0)).item(),
            safe_IR=(((m["collide"] == 0.0).float() * m["intercept"]).sum() / m["spawned"].sum().clamp_min(1.0)).item(),
            MMAG=(m["gapdev"] / steps).mean().item(),
            rad_err=(m["raderr"] / steps).mean().item(),
            CCR=(1.0 - m["viol"].sum() / m["enc"].sum().clamp_min(1.0)).item() if m["enc"].sum() > 0 else float("nan"),
            TV=(m["tv"] / (steps * self.n_sub)).mean().item(),
        )
