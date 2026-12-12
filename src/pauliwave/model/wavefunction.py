from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from pauliwave.config import ModelConfig
from pauliwave.model.layers import (
    ElectronNuclearCrossBlock,
    LogRadialBasis,
    NuclearMessageBlock,
    SmoothRMSNorm,
    SpinElectronSelfBlock,
)
from pauliwave.physics.hamiltonian import QuantumSystem
from pauliwave.physics.periodic_table import ELEMENTS, periodic_feature_vector, slater_zeta_estimate


class UniversalPauliWaveNet(nn.Module):
    """
    Iteron PauliWave 0.1 — Universal Antisymmetric Neural Wavefunction.

    Learns a single set of weights theta across arbitrary atomic numbers Z in [1..36],
    arbitrary nuclear geometries R_I, and arbitrary electron spin counts (N_up, N_down).
    """

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.hidden_dim

        # Pre-computed Periodic Table descriptors for Z = 0..max_z
        pt_feats = torch.zeros((cfg.max_z + 1, 7), dtype=torch.float32)
        pt_zetas = torch.ones((cfg.max_z + 1,), dtype=torch.float32)
        for z in range(1, min(cfg.max_z, max(ELEMENTS.keys())) + 1):
            pt_feats[z] = torch.tensor(periodic_feature_vector(z), dtype=torch.float32)
            pt_zetas[z] = float(slater_zeta_estimate(z))
        self.register_buffer("pt_feats", pt_feats)
        self.register_buffer("pt_zetas", pt_zetas)

        # Nuclear Encoder
        self.z_embed = nn.Embedding(cfg.max_z + 1, d // 2)
        self.pt_proj = nn.Linear(7, d - (d // 2))
        self.rbf = LogRadialBasis(num_rbf=cfg.n_rbf, r_max_log=3.2)
        self.nuc_blocks = nn.ModuleList([NuclearMessageBlock(d, cfg.n_rbf) for _ in range(2)])

        # Electron Initialization & Edge Projections
        self.spin_embed = nn.Embedding(2, d)  # 0: up, 1: down
        en_edge_dim = 3 + 1 + cfg.n_rbf       # dir(3) + log1p(r) + rbf
        ee_edge_dim = 3 + 1 + cfg.n_rbf + 1   # dir(3) + log1p(r) + rbf + same_spin

        self.en_init_proj = nn.Sequential(
            nn.Linear(d + en_edge_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )

        # Bipartite Electron <-> Nuclear & Electron <-> Electron Transformer
        self.cross_blocks = nn.ModuleList(
            [ElectronNuclearCrossBlock(d, cfg.n_heads, en_edge_dim) for _ in range(cfg.n_layers)]
        )
        self.self_blocks = nn.ModuleList(
            [SpinElectronSelfBlock(d, cfg.n_heads, ee_edge_dim) for _ in range(cfg.n_layers)]
        )
        self.final_norm = SmoothRMSNorm(d)

        # Dynamic Nuclear-Conditioned Slater Head
        # Supports up to max_orb_per_spin = 24 (enough for up to N=48 electrons)
        self.max_orb_per_spin = 24
        self.orb_proj_up = nn.Linear(d, cfg.n_dets * self.max_orb_per_spin)
        self.orb_proj_down = nn.Linear(d, cfg.n_dets * self.max_orb_per_spin)

        # Per-nucleus Slater Envelope parameters (pi, delta_zeta)
        self.env_up = nn.Linear(d, cfg.n_dets * self.max_orb_per_spin * 2)
        self.env_down = nn.Linear(d, cfg.n_dets * self.max_orb_per_spin * 2)

        # Determinant mixing weights conditioned on mean nuclear embedding
        self.det_weight_head = nn.Linear(d, cfg.n_dets)

        # Analytic Kato Cusp parameters + Residual Neural Jastrow
        self.cusp_alpha_ee = nn.Parameter(torch.tensor(1.0))
        self.cusp_beta_en = nn.Linear(d, 1)
        self.jastrow_mlp = nn.Sequential(
            nn.Linear(d, d // 2),
            nn.SiLU(),
            nn.Linear(d // 2, 1),
        )

    def encode_nuclei(self, system: QuantumSystem) -> tuple[torch.Tensor, torch.Tensor]:
        z = system.nuclei_z.clamp(0, self.cfg.max_z)
        h_nuc = torch.cat([self.z_embed(z), self.pt_proj(self.pt_feats[z])], dim=-1)  # (M, D)
        m = h_nuc.shape[0]
        if m > 1:
            diff_nn = system.nuclei_pos.unsqueeze(1) - system.nuclei_pos.unsqueeze(0)
            r_nn = torch.sqrt((diff_nn ** 2).sum(dim=-1) + 1e-10)
            rbf_nn = self.rbf(r_nn)
            for blk in self.nuc_blocks:
                h_nuc = blk(h_nuc, r_nn, rbf_nn)
        zeta_base = self.pt_zetas[z]  # (M,)
        return h_nuc, zeta_base

    def _compute_slater_logdet(
        self,
        h_e_spin: torch.Tensor,      # (W, N_s, D)
        r_en_spin: torch.Tensor,     # (W, N_s, M)
        h_nuc: torch.Tensor,         # (M, D)
        zeta_base: torch.Tensor,     # (M,)
        orb_proj: nn.Linear,
        env_head: nn.Linear,
        n_spin: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (sign, logabsdet) of shape (W, K)."""
        w = h_e_spin.shape[0]
        k = self.cfg.n_dets
        if n_spin == 0:
            return (
                torch.ones((w, k), device=h_e_spin.device, dtype=h_e_spin.dtype),
                torch.zeros((w, k), device=h_e_spin.device, dtype=h_e_spin.dtype),
            )

        # Orbitals: (W, N_s, K, max_orb) -> slice [:n_spin] -> (W, K, N_s, N_s)
        raw_orb = orb_proj(h_e_spin).view(w, n_spin, k, self.max_orb_per_spin)[..., :n_spin]
        raw_orb = raw_orb.permute(0, 2, 1, 3)  # (W, K, N_s, N_s)

        # Nuclear-conditioned Slater envelopes: (M, K, max_orb, 2) -> slice [:n_spin]
        m = h_nuc.shape[0]
        env_params = env_head(h_nuc).view(m, k, self.max_orb_per_spin, 2)[:, :, :n_spin, :]
        pi = env_params[..., 0]  # (M, K, N_s)
        zeta = F.softplus(env_params[..., 1] + zeta_base.view(m, 1, 1)) + 0.1  # (M, K, N_s)

        # r_en_spin: (W, N_s, M) -> (W, 1, N_s, M, 1)
        exp_arg = (-r_en_spin.unsqueeze(1).unsqueeze(-1) * zeta.permute(1, 0, 2).unsqueeze(0).unsqueeze(2)).clamp(min=-35.0, max=0.0)
        exp_decay = torch.exp(exp_arg)
        # sum over nuclei M: (W, K, N_s_elec, N_s_orb)
        envelope = (exp_decay * pi.permute(1, 0, 2).unsqueeze(0).unsqueeze(2)).sum(dim=3)

        phi = raw_orb * envelope  # (W, K, N_s, N_s)
        # Tiny diagonal jitter only if needed? No, slogdet handles general invertible matrices smoothly.
        sign, logabsdet = torch.linalg.slogdet(phi)
        return sign, logabsdet

    def forward(self, r: torch.Tensor, system: QuantumSystem) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate log|Psi(r | system)| and sign(Psi(r | system)) for r: (W, N, 3).
        """
        w, n, _ = r.shape
        m = system.n_nuclei
        eps_r = 1e-5

        h_nuc, zeta_base = self.encode_nuclei(system)  # (M, D), (M,)

        # Electron-Nuclear pairwise geometry
        diff_en = r.unsqueeze(2) - system.nuclei_pos.unsqueeze(0).unsqueeze(0)  # (W, N, M, 3)
        r_en = torch.sqrt((diff_en ** 2).sum(dim=-1) + eps_r ** 2)              # (W, N, M)
        dir_en = diff_en / (1.0 + r_en.unsqueeze(-1))
        edge_en = torch.cat([dir_en, torch.log1p(r_en).unsqueeze(-1), self.rbf(r_en)], dim=-1)

        # Spin indices: first n_up are spin-up (0), remaining n_down are spin-down (1)
        spin_idx = torch.zeros(n, device=r.device, dtype=torch.long)
        if system.n_down > 0:
            spin_idx[system.n_up:] = 1

        # Electron-Electron pairwise geometry
        diff_ee = r.unsqueeze(2) - r.unsqueeze(1)  # (W, N, N, 3)
        r_ee = torch.sqrt((diff_ee ** 2).sum(dim=-1) + eps_r ** 2)  # (W, N, N)
        dir_ee = diff_ee / (1.0 + r_ee.unsqueeze(-1))
        same_spin = (spin_idx.unsqueeze(1) == spin_idx.unsqueeze(0)).to(r.dtype) * 2.0 - 1.0  # +1 same, -1 opp
        same_spin_feat = same_spin.unsqueeze(0).unsqueeze(-1).expand(w, n, n, 1)
        edge_ee = torch.cat(
            [dir_ee, torch.log1p(r_ee).unsqueeze(-1), self.rbf(r_ee), same_spin_feat],
            dim=-1,
        )

        # Initial electron embedding from nearest/weighted nuclear context + spin
        hn_exp = h_nuc.unsqueeze(0).unsqueeze(0).expand(w, n, m, -1)
        init_in = torch.cat([hn_exp, edge_en], dim=-1)
        attn_init = torch.softmax(-r_en, dim=-1).unsqueeze(-1)
        h_e = (self.en_init_proj(init_in) * attn_init).sum(dim=2)
        h_e = h_e + self.spin_embed(spin_idx).unsqueeze(0)

        # Bipartite Graph-Transformer
        for cross_blk, self_blk in zip(self.cross_blocks, self.self_blocks):
            h_e = cross_blk(h_e, h_nuc, edge_en)
            h_e = self_blk(h_e, edge_ee)
        h_e = self.final_norm(h_e)

        # Multi-Determinant Slater Head (log-domain)
        h_up = h_e[:, :system.n_up, :]
        r_en_up = r_en[:, :system.n_up, :]
        s_up, l_up = self._compute_slater_logdet(
            h_up, r_en_up, h_nuc, zeta_base, self.orb_proj_up, self.env_up, system.n_up
        )

        h_down = h_e[:, system.n_up:, :]
        r_en_down = r_en[:, system.n_up:, :]
        s_down, l_down = self._compute_slater_logdet(
            h_down, r_en_down, h_nuc, zeta_base, self.orb_proj_down, self.env_down, system.n_down
        )

        det_weights = self.det_weight_head(h_nuc.mean(dim=0))  # (K,)
        log_prod = l_up + l_down                               # (W, K)
        log_prod = torch.nan_to_num(log_prod, nan=-40.0, posinf=40.0, neginf=-40.0)
        max_log = log_prod.max(dim=-1, keepdim=True).values.detach().clamp(min=-40.0, max=40.0)
        signed_sum = (det_weights.unsqueeze(0) * s_up * s_down * torch.exp(log_prod - max_log)).sum(dim=-1)
        sign_total = torch.sign(signed_sum)
        log_slater = max_log.squeeze(-1) + 0.5 * torch.log(signed_sum ** 2 + 1e-12)

        # Analytic Kato Cusp + Residual Neural Jastrow
        jastrow = self.jastrow_mlp(h_e).squeeze(-1).mean(dim=-1)  # (W,)
        if self.cfg.use_cusp:
            # e-N cusp: -sum_{i,I} Z_I * r_{iI} / (1 + beta_I * r_{iI})
            beta_en = F.softplus(self.cusp_beta_en(h_nuc).squeeze(-1) + zeta_base) + 0.2  # (M,)
            z_f = system.nuclei_z.float().view(1, 1, m)
            cusp_en = -(z_f * r_en / (1.0 + beta_en.view(1, 1, m) * r_en)).sum(dim=(-1, -2))

            # e-e cusp: +sum_{i<j} c_ij * r_ij / (1 + alpha * r_ij)
            if n > 1:
                alpha_ee = F.softplus(self.cusp_alpha_ee) + 0.1
                triu_i, triu_j = torch.triu_indices(n, n, offset=1, device=r.device)
                r_pairs = r_ee[:, triu_i, triu_j]  # (W, P)
                same_pairs = (spin_idx[triu_i] == spin_idx[triu_j]).to(r.dtype)
                c_ij = torch.where(same_pairs > 0.5, 0.25, 0.50).view(1, -1)
                cusp_ee = (c_ij * r_pairs / (1.0 + alpha_ee * r_pairs)).sum(dim=-1)
            else:
                cusp_ee = 0.0
            jastrow = jastrow + cusp_en + cusp_ee

        log_psi = log_slater + jastrow
        return log_psi, sign_total
