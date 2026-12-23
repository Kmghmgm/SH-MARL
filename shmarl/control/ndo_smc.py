"""Lower-layer Nonlinear Disturbance Observer + Command-Filtered Integral Sliding Mode Controller (NDO-SMC)."""
import torch
from shmarl.dynamics.fossen_usv import FossenUSVParams, actuated_f


class NDOSMCController:
    """Disturbance-rejecting velocity/yaw-rate tracking controller (Paper Section III-F)."""

    def __init__(
        self,
        batch_size: int,
        n_escort: int,
        params: FossenUSVParams,
        ctrl_cfg: dict,
        device: torch.device,
        use_ndo: bool = True,
    ):
        self.P = params
        self.device = device
        self.use_ndo = use_ndo
        t = lambda x: torch.tensor(x, dtype=torch.float32, device=device)
        self.Ko = t(ctrl_cfg["K_o"])
        self.Lam = t(ctrl_cfg["Lam"])
        self.K1 = t(ctrl_cfg["K1"])
        self.K2 = t(ctrl_cfg["K2"])
        self.phi = float(ctrl_cfg["phi_s"])
        self.tau_f = float(ctrl_cfg["tau_f"])
        self.int_max = float(ctrl_cfg["int_max"])
        self.m = t([params.m11, params.m33])
        self.zeta = torch.zeros(batch_size, n_escort, 2, device=device)
        self.integ = torch.zeros(batch_size, n_escort, 2, device=device)
        self.uf = torch.zeros(batch_size, n_escort, 2, device=device)
        self.w_hat = torch.zeros(batch_size, n_escort, 2, device=device)

    def reset(self, nu: torch.Tensor):
        """Initialize observer and filter states so initial disturbance estimate is zero."""
        uvec = nu[..., [0, 2]]
        self.zeta = -self.Ko * uvec
        self.integ.zero_()
        self.uf = uvec.clone()
        self.w_hat.zero_()

    def __call__(self, nu: torch.Tensor, u_safe: torch.Tensor, dt: float):
        """Track safety-certified reference [u_d, r_d] and return saturated (tau_u, tau_r)."""
        P = self.P
        uvec = nu[..., [0, 2]]
        f = actuated_f(nu, P)
        w_hat = self.zeta + self.Ko * uvec if self.use_ndo else torch.zeros_like(uvec)
        uf_dot = (u_safe - self.uf) / self.tau_f
        self.uf = self.uf + dt * uf_dot
        e = uvec - self.uf
        self.integ = (self.integ + dt * e).clamp(-self.int_max, self.int_max)
        s = e + self.Lam * self.integ
        acc = -f - w_hat + uf_dot - self.Lam * e - self.K1 * s - self.K2 * torch.clamp(s / self.phi, -1.0, 1.0)
        tau = acc * self.m
        tau_u = tau[..., 0].clamp(P.tau_u_min, P.tau_u_max)
        tau_r = tau[..., 1].clamp(-P.tau_r_max, P.tau_r_max)
        if self.use_ndo:
            tau_sat = torch.stack([tau_u, tau_r], dim=-1)
            self.zeta = self.zeta + dt * (-self.Ko * (f + tau_sat / self.m + w_hat))
        self.w_hat = w_hat
        return tau_u, tau_r
