"""Vectorized 3-DOF underactuated Fossen USV dynamics and time-varying marine disturbances.

Coordinate frame: NED (x: North, y: East), heading psi positive clockwise.
State vectors: eta = [x, y, psi], body-frame velocity nu = [u, v, r].
"""
from dataclasses import dataclass
import math
import torch


@dataclass
class FossenUSVParams:
    """3-DOF underactuated Fossen marine craft hydrodynamic and actuator parameters."""

    m11: float = 120.0
    m22: float = 180.0
    m33: float = 160.0
    d_u: float = 35.0
    d_uu: float = 12.0
    d_v: float = 120.0
    d_vv: float = 40.0
    d_r: float = 60.0
    d_rr: float = 20.0
    tau_u_min: float = -800.0
    tau_u_max: float = 1500.0
    tau_r_max: float = 1200.0
    u_min: float = 0.0
    u_max: float = 6.0
    r_max: float = 0.5
    l_hand: float = 1.5
    R_usv: float = 2.5

    @classmethod
    def from_dict(cls, d: dict) -> "FossenUSVParams":
        return cls(**{k: float(v) for k, v in d.items()})


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    """Wrap angles to (-pi, pi]."""
    return torch.remainder(angle + math.pi, 2.0 * math.pi) - math.pi


def actuated_f(nu: torch.Tensor, params: FossenUSVParams) -> torch.Tensor:
    """Known nonlinear drift terms f(nu) for actuated surge and yaw channels."""
    u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
    d11 = params.d_u + params.d_uu * u.abs()
    d33 = params.d_r + params.d_rr * r.abs()
    fu = (params.m22 * v * r - d11 * u) / params.m11
    fr = ((params.m11 - params.m22) * u * v - d33 * r) / params.m33
    return torch.stack([fu, fr], dim=-1)


def fossen_step(
    eta: torch.Tensor,
    nu: torch.Tensor,
    tau_u: torch.Tensor,
    tau_r: torch.Tensor,
    disturbance: torch.Tensor,
    dt: float,
    params: FossenUSVParams,
):
    """Semi-implicit Euler integration of 3-DOF Fossen USV dynamics."""
    u, v, r = nu[..., 0], nu[..., 1], nu[..., 2]
    d11 = params.d_u + params.d_uu * u.abs()
    d22 = params.d_v + params.d_vv * v.abs()
    d33 = params.d_r + params.d_rr * r.abs()
    du = (tau_u + params.m22 * v * r - d11 * u + disturbance[..., 0]) / params.m11
    dv = (-params.m11 * u * r - d22 * v + disturbance[..., 1]) / params.m22
    dr = (tau_r + (params.m11 - params.m22) * u * v - d33 * r + disturbance[..., 2]) / params.m33
    nu_next = torch.stack([
        (u + dt * du).clamp(-6.0, 12.0),
        (v + dt * dv).clamp(-8.0, 8.0),
        (r + dt * dr).clamp(-2.5, 2.5),
    ], dim=-1)
    psi = eta[..., 2]
    c, s = torch.cos(psi), torch.sin(psi)
    un, vn, rn = nu_next[..., 0], nu_next[..., 1], nu_next[..., 2]
    x = eta[..., 0] + dt * (c * un - s * vn)
    y = eta[..., 1] + dt * (s * un + c * vn)
    psi_next = wrap_angle(psi + dt * rn)
    return torch.stack([x, y, psi_next], dim=-1), nu_next


class MarineDisturbance:
    """Time-varying wind, ocean-current (earth-fixed rotated to body), and wave disturbances."""

    def __init__(self, batch_size: int, n_escort: int, device: torch.device, gen: torch.Generator):
        self.B = batch_size
        self.N = n_escort
        self.device = device
        self.gen = gen
        self.level = torch.ones(batch_size, device=device)
        self.resample(torch.ones(batch_size, device=device))

    def _u(self, *shape, lo: float = 0.0, hi: float = 1.0) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(*shape, device=self.device, generator=self.gen)

    def resample(self, level: torch.Tensor):
        B, N = self.B, self.N
        self.level = level
        ang = self._u(B, 1, hi=2.0 * math.pi)
        mag = self._u(B, 1, lo=0.0, hi=40.0)
        self.F_earth = torch.cat([mag * torch.cos(ang), mag * torch.sin(ang)], dim=-1)
        self.A = torch.stack([
            self._u(B, N, lo=10.0, hi=30.0),
            self._u(B, N, lo=10.0, hi=30.0),
            self._u(B, N, lo=3.0, hi=10.0),
        ], dim=-1)
        self.w = self._u(B, N, 3, lo=0.3, hi=1.2)
        self.ph = self._u(B, N, 3, hi=2.0 * math.pi)

    def __call__(self, t: float, psi: torch.Tensor) -> torch.Tensor:
        """Evaluate body-frame lumped disturbance vector (B, N, 3) at time t."""
        c, s = torch.cos(psi), torch.sin(psi)
        Fx, Fy = self.F_earth[:, 0:1], self.F_earth[:, 1:2]
        bu = c * Fx + s * Fy
        bv = -s * Fx + c * Fy
        wave = self.A * torch.sin(self.w * t + self.ph)
        d = torch.stack([bu, bv, torch.zeros_like(bu)], dim=-1) + wave
        return d * self.level.view(-1, 1, 1)
