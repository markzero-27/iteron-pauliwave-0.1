from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SmoothRMSNorm(nn.Module):
    """Double-backward safe RMSNorm (no fused kernel restrictions)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class LogRadialBasis(nn.Module):
    """Smooth Gaussian RBF over log(1 + r) for multi-scale atomic/molecular distances."""

    def __init__(self, num_rbf: int = 16, r_max_log: float = 3.2):
        super().__init__()
        centers = torch.linspace(0.0, r_max_log, num_rbf)
        width = (r_max_log / max(1, num_rbf - 1)) * 1.2
        self.register_buffer("centers", centers)
        self.inv_var = 1.0 / (width ** 2 + 1e-8)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        log_r = torch.log1p(r).unsqueeze(-1)  # (..., 1)
        diff = log_r - self.centers
        return torch.exp(-0.5 * self.inv_var * (diff ** 2))


class NuclearMessageBlock(nn.Module):
    """Updates nuclear embeddings h_nuc: (M, D) with pairwise nuclear distances."""

    def __init__(self, hidden_dim: int, n_rbf: int = 16):
        super().__init__()
        self.norm = SmoothRMSNorm(hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + n_rbf + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.out_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, h_nuc: torch.Tensor, r_nn: torch.Tensor, rbf_nn: torch.Tensor) -> torch.Tensor:
        m = h_nuc.shape[0]
        if m <= 1:
            return h_nuc
        h_n = self.norm(h_nuc)
        hi = h_n.unsqueeze(1).expand(m, m, -1)
        hj = h_n.unsqueeze(0).expand(m, m, -1)
        edge_in = torch.cat([hi, hj, rbf_nn, torch.log1p(r_nn).unsqueeze(-1)], dim=-1)
        msg = self.edge_mlp(edge_in)
        eye = torch.eye(m, device=h_nuc.device, dtype=h_nuc.dtype).unsqueeze(-1)
        msg = (msg * (1.0 - eye)).sum(dim=1) / max(1, m - 1)
        return h_nuc + self.out_mlp(torch.cat([h_n, msg], dim=-1))


class ElectronNuclearCrossBlock(nn.Module):
    """
    Double-backward safe Cross-Attention from Electrons (W, N, D) to Nuclei (M, D)
    using explicit electron-nuclear edge features (direction + distance + RBF).
    """

    def __init__(self, hidden_dim: int, n_heads: int, edge_dim: int):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm_e = SmoothRMSNorm(hidden_dim)
        self.norm_n = SmoothRMSNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.edge_bias = nn.Linear(edge_dim, n_heads)
        self.edge_gate = nn.Linear(edge_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

    def forward(
        self,
        h_e: torch.Tensor,       # (W, N, D)
        h_n: torch.Tensor,       # (M, D)
        edge_en: torch.Tensor,   # (W, N, M, edge_dim)
    ) -> torch.Tensor:
        w, n, d = h_e.shape
        m = h_n.shape[0]
        he_norm = self.norm_e(h_e)
        hn_norm = self.norm_n(h_n)

        q = self.q_proj(he_norm).view(w, n, self.n_heads, self.head_dim).transpose(1, 2)  # (W, H, N, Hd)
        k = self.k_proj(hn_norm).view(m, self.n_heads, self.head_dim).transpose(0, 1)     # (H, M, Hd)
        v = self.v_proj(hn_norm).view(m, self.n_heads, self.head_dim).transpose(0, 1)     # (H, M, Hd)

        # (W, H, N, M)
        logits = torch.einsum("whnd,hmd->whnm", q, k) * self.scale
        logits = logits + self.edge_bias(edge_en).permute(0, 3, 1, 2)
        attn = torch.softmax(logits, dim=-1)  # (W, H, N, M)

        # Edge-modulated value aggregation
        v_exp = v.unsqueeze(0).unsqueeze(2).expand(w, self.n_heads, n, m, self.head_dim)
        gate = torch.sigmoid(self.edge_gate(edge_en)).view(w, n, m, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4)
        out = torch.einsum("whnm,whnmd->whnd", attn, v_exp * gate)
        out = out.transpose(1, 2).contiguous().view(w, n, d)
        return h_e + self.out_proj(out)


class SpinElectronSelfBlock(nn.Module):
    """
    Double-backward safe Spin-Aware Electron-Electron Self-Attention + Smooth SiLU FFN.
    """

    def __init__(self, hidden_dim: int, n_heads: int, ee_edge_dim: int):
        super().__init__()
        assert hidden_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = hidden_dim // n_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.norm1 = SmoothRMSNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ee_bias = nn.Linear(ee_edge_dim, n_heads)
        self.ee_gate = nn.Linear(ee_edge_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)

        self.norm2 = SmoothRMSNorm(hidden_dim)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )

    def forward(self, h_e: torch.Tensor, edge_ee: torch.Tensor) -> torch.Tensor:
        w, n, d = h_e.shape
        x = self.norm1(h_e)
        q = self.q_proj(x).view(w, n, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(w, n, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(w, n, self.n_heads, self.head_dim).transpose(1, 2)

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        logits = logits + self.ee_bias(edge_ee).permute(0, 3, 1, 2)
        attn = torch.softmax(logits, dim=-1)  # (W, H, N, N)

        gate = torch.sigmoid(self.ee_gate(edge_ee)).view(w, n, n, self.n_heads, self.head_dim).permute(0, 3, 1, 2, 4)
        v_exp = v.unsqueeze(2).expand(w, self.n_heads, n, n, self.head_dim)
        out = torch.einsum("whij,whijd->whid", attn, v_exp * gate)
        out = out.transpose(1, 2).contiguous().view(w, n, d)

        h_e = h_e + self.out_proj(out)
        h_e = h_e + self.ffn(self.norm2(h_e))
        return h_e
