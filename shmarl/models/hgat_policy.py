"""5-Type Heterogeneous Graph Attention Network (HGAT) Encoder and Decentralized Actor / Centralized Critic.

Supports variable-length local entity neighborhoods with permutation invariance and zero-shot fleet scaling.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_ENTITY_TYPES = 5  # 0: VIP, 1: Ally, 2: Reef, 3: Intruder, 4: COLREGs Traffic


class HGATEncoder(nn.Module):
    """Type-aware multi-head heterogeneous graph attention encoder (Paper Eqs. (10)-(14))."""

    def __init__(self, self_dim: int, entity_dim: int, d_model: int = 64, heads: int = 4, d_head: int = 32):
        super().__init__()
        self.heads = heads
        self.d_head = d_head
        self.self_enc = nn.Sequential(
            nn.Linear(self_dim, d_model), nn.ELU(),
            nn.Linear(d_model, d_model), nn.ELU(),
        )
        self.type_encoders = nn.ModuleList([
            nn.Sequential(nn.Linear(entity_dim, d_model), nn.ELU(), nn.Linear(d_model, d_model), nn.ELU())
            for _ in range(NUM_ENTITY_TYPES)
        ])
        self.W_q = nn.Linear(d_model, heads * d_head)
        self.W_k = nn.Linear(d_model, heads * d_head)
        self.W_v = nn.Linear(d_model, heads * d_head)
        self.att_vec = nn.Parameter(torch.randn(NUM_ENTITY_TYPES, heads, 2 * d_head) * 0.1)
        self.out_dim = d_model + heads * d_head

    def forward(
        self,
        self_feat: torch.Tensor,
        ent_feat: torch.Tensor,
        ent_types: torch.Tensor,
        mask: torch.Tensor,
    ):
        """Encode ego state and visible heterogeneous neighbors into context embedding z and attention alpha."""
        h0 = self.self_enc(self_feat)
        he = torch.zeros(*ent_feat.shape[:-1], h0.shape[-1], device=ent_feat.device, dtype=h0.dtype)
        for t in range(NUM_ENTITY_TYPES):
            idx = (ent_types == t).nonzero().squeeze(-1)
            if idx.numel() > 0:
                he[..., idx, :] = self.type_encoders[t](ent_feat[..., idx, :])

        q = self.W_q(h0).view(*h0.shape[:-1], self.heads, self.d_head)
        k = self.W_k(he).view(*he.shape[:-1], self.heads, self.d_head)
        v = self.W_v(he).view(*he.shape[:-1], self.heads, self.d_head)

        a = self.att_vec[ent_types]  # (E, H, 2*d_head)
        e = (q.unsqueeze(-3) * a[..., :self.d_head]).sum(-1) + (k * a[..., self.d_head:]).sum(-1)
        e = F.leaky_relu(e, negative_slope=0.2)
        e = e.masked_fill(~mask.unsqueeze(-1), -1e9)
        alpha = torch.softmax(e, dim=-2) * mask.unsqueeze(-1)

        context = F.elu((alpha.unsqueeze(-1) * v).sum(-3))
        z = torch.cat([h0, context.flatten(-2)], dim=-1)
        return z, alpha.transpose(-1, -2)


class DecentralizedHGATActor(nn.Module):
    """Parameter-shared decentralized actor mapping local heterogeneous graph to nominal [u_d, r_d] commands."""

    def __init__(self, self_dim: int, entity_dim: int, d_model: int = 64, heads: int = 4, d_head: int = 32):
        super().__init__()
        self.encoder = HGATEncoder(self_dim, entity_dim, d_model, heads, d_head)
        self.policy_head = nn.Sequential(
            nn.Linear(self.encoder.out_dim, 128), nn.ELU(),
            nn.Linear(128, 128), nn.ELU(),
            nn.Linear(128, 2),
        )
        self.log_std = nn.Parameter(torch.full((2,), -0.5))

    def forward(self, self_feat, ent_feat, ent_types, mask):
        z, alpha = self.encoder(self_feat, ent_feat, ent_types, mask)
        mu = torch.tanh(self.policy_head(z))
        return mu, self.log_std.clamp(-3.0, 0.5).expand_as(mu), alpha


class CentralizedHGATCritic(nn.Module):
    """CTDE centralized value network skeleton (training-time reference only)."""

    def __init__(
        self,
        self_dim: int,
        entity_dim: int,
        global_dim: int,
        d_model: int = 64,
        heads: int = 4,
        d_head: int = 32,
    ):
        super().__init__()
        self.encoder = HGATEncoder(self_dim, entity_dim, d_model, heads, d_head)
        d_out = self.encoder.out_dim
        self.value_head = nn.Sequential(
            nn.Linear(2 * d_out + global_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 1),
        )

    def forward(self, self_feat, ent_feat, ent_types, mask_full, global_feat, alive_mask):
        z, _ = self.encoder(self_feat, ent_feat, ent_types, mask_full)
        w = alive_mask.float().unsqueeze(-1)
        z_mean = (z * w).sum(dim=-2, keepdim=True) / w.sum(dim=-2, keepdim=True).clamp_min(1.0)
        x = torch.cat([z, z_mean.expand_as(z), global_feat.unsqueeze(-2).expand(*z.shape[:-1], global_feat.shape[-1])], dim=-1)
        return self.value_head(x).squeeze(-1)
