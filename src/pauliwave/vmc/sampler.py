from __future__ import annotations

import torch
from pauliwave.physics.hamiltonian import QuantumSystem
from pauliwave.physics.periodic_table import slater_zeta_estimate


def init_walkers(
    system: QuantumSystem,
    n_walkers: int,
    device: torch.device | str,
    seed_offset: int = 0,
) -> torch.Tensor:
    """
    Initialize (W, N, 3) electron walkers distributed in atomic shells around nuclei
    weighted by nuclear charge Z_I and scaled by 1 / slater_zeta(Z_I).
    """
    m = system.n_nuclei
    n = system.n_elec
    z_f = system.nuclei_z.float().to(device)
    probs = z_f / z_f.sum()

    # Assign each electron to a nucleus roughly proportional to Z_I
    nuc_indices = torch.multinomial(probs, n_walkers * n, replacement=True).view(n_walkers, n)
    centers = system.nuclei_pos.to(device)[nuc_indices]  # (W, N, 3)

    zetas = torch.tensor(
        [slater_zeta_estimate(int(z.item())) for z in system.nuclei_z],
        device=device,
        dtype=torch.float32,
    )
    scales = (1.0 / torch.clamp(zetas[nuc_indices], min=0.5)).unsqueeze(-1)  # (W, N, 1)
    noise = torch.randn((n_walkers, n, 3), device=device, dtype=torch.float32)
    return centers + noise * scales


@torch.no_grad()
def mcmc_sample(
    model: torch.nn.Module,
    walkers: torch.Tensor,
    system: QuantumSystem,
    n_steps: int,
    step_size: float,
    target_acc: float = 0.5,
) -> tuple[torch.Tensor, float, float]:
    """
    Metropolis-Hastings MCMC sampling from |Psi(r | system)|^2 with adaptive step size.
    Returns (updated_walkers, updated_step_size, mean_acceptance_rate).
    """
    r = walkers.detach().clone()
    log_psi, _ = model(r, system)
    log_prob = 2.0 * log_psi

    acc_total = 0.0
    for _ in range(max(1, n_steps)):
        proposal = r + step_size * torch.randn_like(r)
        prop_log_psi, _ = model(proposal, system)
        prop_log_prob = 2.0 * prop_log_psi

        log_alpha = prop_log_prob - log_prob
        u = torch.log(torch.rand_like(log_alpha).clamp_min(1e-12))
        accept = (u < log_alpha) & torch.isfinite(prop_log_prob)

        r = torch.where(accept.view(-1, 1, 1), proposal, r)
        log_prob = torch.where(accept, prop_log_prob, log_prob)

        acc_rate = float(accept.float().mean().item())
        acc_total += acc_rate

        if acc_rate > target_acc + 0.08:
            step_size = min(2.5, step_size * 1.08)
        elif acc_rate < target_acc - 0.08:
            step_size = max(0.02, step_size * 0.92)

    return r.detach(), float(step_size), acc_total / float(max(1, n_steps))
