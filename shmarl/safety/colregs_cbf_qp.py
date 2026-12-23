"""Hand-Point Linearized Soft-Relaxed COLREGs-CBF-QP Safety Filter (Paper Section III-E).

Provides:
  1. Bow-offset hand-point kinematics eliminating underactuated mixed relative degree;
  2. Distance-based ISSf-CBF linear inequality constraints for VIP, allies, reefs, and vessels;
  3. Singularity-free COLREGs directional half-plane soft constraints (Rules 14 & 15);
  4. Exact vectorized 2-D convex QP solver via KKT active-set enumeration (sub-millisecond CPU).
"""
import torch

_PAIR_CACHE = {}


def _pairs(num_lines: int, device: torch.device):
    key = (num_lines, str(device))
    if key not in _PAIR_CACHE:
        idx = torch.triu_indices(num_lines, num_lines, offset=1, device=device)
        _PAIR_CACHE[key] = (idx[0], idx[1])
    return _PAIR_CACHE[key]


def hand_point_kinematics(pos: torch.Tensor, psi: torch.Tensor, l_hand: float):
    """Compute bow-offset hand-point p_h, full-rank Jacobian J(psi), and starboard unit vector g_perp."""
    c, s = torch.cos(psi), torch.sin(psi)
    p_h = pos + l_hand * torch.stack([c, s], dim=-1)
    J = torch.stack([
        torch.stack([c, -l_hand * s], dim=-1),
        torch.stack([s,  l_hand * c], dim=-1),
    ], dim=-2)
    g_perp = torch.stack([-s, c], dim=-1)
    return p_h, J, g_perp


def build_distance_cbf_constraint(
    p_h: torch.Tensor,
    J: torch.Tensor,
    gv: torch.Tensor,
    p_k: torch.Tensor,
    v_k: torch.Tensor,
    d_k: torch.Tensor,
    active: torch.Tensor,
    recip: torch.Tensor,
    gamma: float,
    eps_tr: float,
):
    """Build robust distance-based ISSf-CBF linear constraints A * u_safe >= b.

    Args:
        p_h: (M, 2) hand-point positions
        J:   (M, 2, 2) hand-point Jacobians
        gv:  (M, 2) sway drift g_perp * v
        p_k, v_k: (M, K, 2) obstacle/entity positions and velocities
        d_k: (M, K) safe clearance radii
        active, recip: (M, K) bool masks for active and reciprocal constraints
    """
    dp = p_h.unsqueeze(1) - p_k
    dist = dp.norm(dim=-1).clamp_min(1e-6)
    n = dp / dist.unsqueeze(-1)
    h = dist - d_k
    A = torch.einsum("mkd,mde->mke", n, J)
    share = torch.where(recip, 0.5, 1.0)
    drift = (n * (gv.unsqueeze(1) - v_k)).sum(dim=-1)
    b = -gamma * share * h - drift + A.norm(dim=-1) * eps_tr
    A = torch.where(active.unsqueeze(-1), A, torch.zeros_like(A))
    b = torch.where(active, b, torch.full_like(b, -1e9))
    return A, b, h


def build_colregs_soft_constraints(
    p_h: torch.Tensor,
    J: torch.Tensor,
    gv: torch.Tensor,
    p_traf: torch.Tensor,
    v_traf: torch.Tensor,
    psi_traf: torch.Tensor,
    enc_type: torch.Tensor,
    traf_mask: torch.Tensor,
    colregs_rho: float,
    colregs_act_range: float,
    eps_tr: float,
):
    """Build singularity-free COLREGs directional half-plane soft CBF constraints.

    - Rule 14 (Head-on, enc_type == 1): pass port-to-port (stay on target's port side, normal -e_s).
    - Rule 15 (Give-way crossing, enc_type == 2): pass astern of target (normal -e_q).
    """
    B, N, _ = p_h.shape
    Mb = p_traf.shape[1]
    M = B * N
    eq = torch.stack([torch.cos(psi_traf), torch.sin(psi_traf)], dim=-1)[:, None].expand(B, N, Mb, 2)
    es = torch.stack([-eq[..., 1], eq[..., 0]], dim=-1)
    n_col = torch.where((enc_type == 1)[..., None], -es, -eq)
    dp_q = p_h[:, :, None] - p_traf[:, None]
    dist_q = dp_q.norm(dim=-1)
    h_col = (dp_q * n_col).sum(dim=-1) - colregs_rho + 0.08 * (dist_q - 30.0).clamp_min(0.0)
    A_col = torch.einsum("bnmd,bnde->bnme", n_col, J)
    drift_col = (n_col * (gv[:, :, None] - v_traf[:, None])).sum(dim=-1)
    b_col = -1.3 * h_col - drift_col + A_col.norm(dim=-1) * eps_tr
    col_act = ((enc_type == 1) | (enc_type == 2)) & traf_mask[:, None] & (dist_q < colregs_act_range)
    A_col = torch.where(col_act[..., None], A_col, torch.zeros_like(A_col)).reshape(M, Mb, 2)
    b_col = torch.where(col_act, b_col, torch.full_like(b_col, -1e9)).reshape(M, Mb)
    return A_col, b_col


def solve_2d_cbf_qp(
    x_nom: torch.Tensor,
    A: torch.Tensor,
    b: torch.Tensor,
    soft: torch.Tensor,
    q: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    tol: float = 1e-4,
):
    """Solve batched 2-D strictly convex CBF-QP with box bounds and soft-relaxed COLREGs barriers.

    Returns:
        x_safe: (M, 2) safety-certified command [u_safe, r_safe]
        status: (M,) long status code (0: all feasible, 1: soft relaxed, 2: emergency projection)
    """
    M, _, _ = A.shape
    dev = A.device
    x_clip = torch.maximum(torch.minimum(x_nom, hi), lo)
    an2_raw = (A * A).sum(dim=-1)
    v_clip = b - torch.einsum("md,mkd->mk", x_clip, A)
    need = ((an2_raw > 1e-10) & (v_clip > tol * an2_raw.clamp_min(1e-10).sqrt())).any(dim=-1)
    status_out = torch.zeros(M, dtype=torch.long, device=dev)
    if not need.any():
        return x_clip, status_out
    idx_need = need.nonzero(as_tuple=False).squeeze(-1)
    x_sub, st_sub = _solve_2d_qp_dense(x_nom[idx_need], A[idx_need], b[idx_need], soft[idx_need], q, lo, hi, tol)
    x_out = x_clip.clone()
    x_out[idx_need] = x_sub
    status_out[idx_need] = st_sub
    return x_out, status_out


def _solve_2d_qp_dense(x_nom, A, b, soft, q, lo, hi, tol=1e-4):
    M, K, _ = A.shape
    dev = A.device
    sq = q.sqrt()
    eye = torch.eye(2, device=dev)
    Abox = torch.cat([eye, -eye], dim=0).expand(M, 4, 2)
    bbox = torch.cat([lo, -hi]).expand(M, 4)
    A = torch.cat([A, Abox], dim=1) / sq
    b = torch.cat([b, bbox], dim=1)
    soft = torch.cat([soft, torch.zeros(M, 4, dtype=torch.bool, device=dev)], dim=1)
    L = K + 4
    yn = x_nom * sq
    an2 = (A * A).sum(dim=-1)
    valid_line = an2 > 1e-10

    c0 = yn.unsqueeze(1)
    step = (b - (A * yn.unsqueeze(1)).sum(dim=-1)) / an2.clamp_min(1e-10)
    c1 = yn.unsqueeze(1) + step.unsqueeze(-1) * A

    i, j = _pairs(L, dev)
    ai, aj, bi, bj = A[:, i], A[:, j], b[:, i], b[:, j]
    det = ai[..., 0] * aj[..., 1] - ai[..., 1] * aj[..., 0]
    ok_det = det.abs() > 1e-7 * (an2[:, i] * an2[:, j]).sqrt().clamp_min(1e-10)
    dets = torch.where(ok_det, det, torch.ones_like(det))
    y0 = (bi * aj[..., 1] - bj * ai[..., 1]) / dets
    y1 = (ai[..., 0] * bj - aj[..., 0] * bi) / dets
    c2 = torch.stack([y0, y1], dim=-1)

    cand = torch.cat([c0, c1, c2], dim=1)
    cvalid = torch.cat([
        torch.ones(M, 1, dtype=torch.bool, device=dev),
        valid_line,
        ok_det & valid_line[:, i] & valid_line[:, j],
    ], dim=1)
    cand = torch.where(cvalid.unsqueeze(-1), cand, yn.unsqueeze(1))
    viol = b.unsqueeze(1) - torch.einsum("mcd,mld->mcl", cand, A)
    viol = torch.where(valid_line.unsqueeze(1), viol, torch.full_like(viol, -1.0))
    viol = viol / an2.clamp_min(1e-10).sqrt().unsqueeze(1)
    hard_v = torch.where(soft.unsqueeze(1), torch.full_like(viol, -1.0), viol).amax(dim=-1)
    soft_v = torch.where(soft.unsqueeze(1), viol, torch.full_like(viol, 0.0)).clamp_min(0.0).amax(dim=-1)
    all_v = viol.amax(dim=-1)
    cost = ((cand - yn.unsqueeze(1)) ** 2).sum(dim=-1)
    INF = 1e12
    c_all = torch.where(cvalid & (all_v <= tol), cost, torch.full_like(cost, INF))
    c_hard = torch.where(cvalid & (hard_v <= 0.0), cost + 200.0 * (soft_v ** 2), torch.full_like(cost, INF))
    best_all, ia = c_all.min(dim=1)
    best_hard, ih = c_hard.min(dim=1)
    ie = torch.where(cvalid, hard_v, torch.full_like(hard_v, INF)).argmin(dim=1)
    status = torch.where(best_all < INF, 0, torch.where(best_hard < INF, 1, 2))
    idx = torch.where(status == 0, ia, torch.where(status == 1, ih, ie))
    y = cand[torch.arange(M, device=dev), idx]
    x = torch.maximum(torch.minimum(y / sq, hi), lo)
    return x, status
