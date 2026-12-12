from __future__ import annotations

from dataclasses import dataclass
import torch


@dataclass
class QuantumSystem:
    """Arbitrary atomic, ionic, or molecular configuration in atomic units (Bohr, Hartree)."""

    name: str
    nuclei_z: torch.Tensor       # (M,) long
    nuclei_pos: torch.Tensor     # (M, 3) float32
    n_up: int
    n_down: int
    e_ref: float | None = None

    @property
    def n_elec(self) -> int:
        return self.n_up + self.n_down

    @property
    def n_nuclei(self) -> int:
        return int(self.nuclei_z.shape[0])

    @property
    def total_z(self) -> int:
        return int(self.nuclei_z.sum().item())

    @property
    def charge(self) -> int:
        return self.total_z - self.n_elec

    @property
    def e_scale(self) -> float:
        return thomas_fermi_scale(self.nuclei_z)

    def to(self, device: torch.device | str) -> "QuantumSystem":
        return QuantumSystem(
            name=self.name,
            nuclei_z=self.nuclei_z.to(device=device),
            nuclei_pos=self.nuclei_pos.to(device=device),
            n_up=self.n_up,
            n_down=self.n_down,
            e_ref=self.e_ref,
        )


def thomas_fermi_scale(nuclei_z: torch.Tensor) -> float:
    """Characteristic energy scale sum_I Z_I^2.4 (Hartree) for Z-balanced multi-atom VMC gradients."""
    z_f = nuclei_z.float()
    return float(torch.clamp((z_f ** 2.4).sum(), min=1.0).item())


def compute_potential_energy(
    r: torch.Tensor,
    system: QuantumSystem,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Compute total Coulomb potential energy V(r) for each walker in r: (W, N, 3).
    V = V_ee + V_eN + V_NN
    """
    w, n, _ = r.shape
    nuclei_pos = system.nuclei_pos  # (M, 3)
    nuclei_z = system.nuclei_z.float()  # (M,)

    # Electron-Nuclear attraction: -sum_{i,I} Z_I / r_{iI}
    diff_en = r.unsqueeze(2) - nuclei_pos.unsqueeze(0).unsqueeze(0)  # (W, N, M, 3)
    dist_en = torch.sqrt((diff_en ** 2).sum(dim=-1) + eps ** 2)  # (W, N, M)
    v_en = -(nuclei_z.view(1, 1, -1) / dist_en).sum(dim=(-1, -2))  # (W,)

    # Electron-Electron repulsion: +sum_{i<j} 1 / r_{ij}
    if n > 1:
        diff_ee = r.unsqueeze(2) - r.unsqueeze(1)  # (W, N, N, 3)
        dist_ee = torch.sqrt((diff_ee ** 2).sum(dim=-1) + eps ** 2)  # (W, N, N)
        triu_idx = torch.triu_indices(n, n, offset=1, device=r.device)
        v_ee = (1.0 / dist_ee[:, triu_idx[0], triu_idx[1]]).sum(dim=-1)  # (W,)
    else:
        v_ee = torch.zeros(w, device=r.device, dtype=r.dtype)

    # Nuclear-Nuclear repulsion: +sum_{I<J} Z_I Z_J / R_{IJ}
    m = system.n_nuclei
    if m > 1:
        diff_nn = nuclei_pos.unsqueeze(1) - nuclei_pos.unsqueeze(0)  # (M, M, 3)
        dist_nn = torch.sqrt((diff_nn ** 2).sum(dim=-1) + 1e-12)
        z_prod = nuclei_z.unsqueeze(1) * nuclei_z.unsqueeze(0)
        triu_nn = torch.triu_indices(m, m, offset=1, device=r.device)
        v_nn = (z_prod[triu_nn[0], triu_nn[1]] / dist_nn[triu_nn[0], triu_nn[1]]).sum()
    else:
        v_nn = torch.zeros((), device=r.device, dtype=r.dtype)

    return v_ee + v_en + v_nn


def compute_local_energy(
    model: torch.nn.Module,
    r: torch.Tensor,
    system: QuantumSystem,
    laplacian_mode: str = "exact",
    hutchinson_probes: int = 4,
) -> torch.Tensor:
    """
    Compute detached Local Energy E_L = -0.5 * (nabla^2 log|Psi| + |nabla log|Psi||^2) + V(r)
    for walkers r: (W, N, 3).
    """
    r_req = r.detach().clone().requires_grad_(True)
    log_psi, _ = model(r_req, system)  # (W,)
    grad = torch.autograd.grad(log_psi.sum(), r_req, create_graph=True)[0]  # (W, N, 3)
    grad_sq = (grad ** 2).sum(dim=(-1, -2))  # (W,)

    w, n, _ = r_req.shape
    dim = n * 3
    grad_flat = grad.reshape(w, dim)

    use_hutch = (laplacian_mode == "hutchinson" and dim > 6) or (laplacian_mode == "auto" and n > 10)
    if use_hutch:
        lap = torch.zeros(w, device=r.device, dtype=r.dtype)
        for p_idx in range(hutchinson_probes):
            v = torch.randint(0, 2, (w, dim), device=r.device, dtype=r.dtype) * 2.0 - 1.0
            hv = torch.autograd.grad(
                (grad_flat * v).sum(),
                r_req,
                retain_graph=(p_idx < hutchinson_probes - 1),
                create_graph=False,
            )[0].reshape(w, dim)
            lap = lap + (hv * v).sum(dim=-1)
        lap = lap / float(hutchinson_probes)
    else:
        lap = torch.zeros(w, device=r.device, dtype=r.dtype)
        for k in range(dim):
            g_k = torch.autograd.grad(
                grad_flat[:, k].sum(),
                r_req,
                retain_graph=(k < dim - 1),
                create_graph=False,
            )[0].reshape(w, dim)[:, k]
            lap = lap + g_k

    kinetic = -0.5 * (lap + grad_sq)
    potential = compute_potential_energy(r_req.detach(), system)
    return (kinetic + potential).detach()
