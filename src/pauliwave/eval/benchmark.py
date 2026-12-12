from __future__ import annotations

from pathlib import Path
import math
import torch

from pauliwave.data.universe import make_diatomic, make_named_system
from pauliwave.physics.hamiltonian import QuantumSystem, compute_local_energy
from pauliwave.physics.periodic_table import get_element
from pauliwave.vmc.sampler import init_walkers, mcmc_sample


def evaluate_system(
    model: torch.nn.Module,
    system: QuantumSystem,
    device: torch.device | str,
    n_walkers: int = 64,
    burn_in: int = 60,
    n_eval_batches: int = 3,
    mcmc_steps: int = 12,
    laplacian_mode: str = "exact",
    hutchinson_probes: int = 4,
) -> dict[str, float | str | None]:
    """Run equilibrated VMC evaluation on any unseen atom/molecule."""
    model.eval()
    sys_dev = system.to(device)
    walkers = init_walkers(sys_dev, n_walkers=n_walkers, device=device)
    walkers, step_size, acc = mcmc_sample(
        model, walkers, sys_dev, n_steps=burn_in, step_size=0.25
    )

    energies: list[torch.Tensor] = []
    for _ in range(n_eval_batches):
        walkers, step_size, acc = mcmc_sample(
            model, walkers, sys_dev, n_steps=mcmc_steps, step_size=step_size
        )
        e_l = compute_local_energy(
            model,
            walkers,
            sys_dev,
            laplacian_mode=laplacian_mode,
            hutchinson_probes=hutchinson_probes,
        )
        # Robust median-centered outlier rejection for evaluation stability
        e_l = e_l[torch.isfinite(e_l)]
        if e_l.numel() == 0:
            continue
        med = e_l.median()
        mad = (e_l - med).abs().median().clamp_min(1e-4)
        e_clean = e_l.clamp(med - 6.0 * mad, med + 6.0 * mad)
        energies.append(e_clean)

    all_e = torch.cat(energies, dim=0)
    e_mean = float(all_e.mean().item())
    e_std = float(all_e.std(unbiased=False).item())
    e_err = e_std / math.sqrt(max(1, all_e.numel()))

    rel_err_pct = None
    abs_err_mha = None
    if system.e_ref is not None and abs(system.e_ref) > 1e-8:
        abs_err_mha = (e_mean - system.e_ref) * 1000.0
        rel_err_pct = (e_mean - system.e_ref) / abs(system.e_ref) * 100.0

    return {
        "name": system.name,
        "n_elec": system.n_elec,
        "e_mean_ha": e_mean,
        "e_std_ha": e_std,
        "e_se_ha": e_err,
        "e_ref_ha": system.e_ref,
        "err_mha": abs_err_mha,
        "rel_err_pct": rel_err_pct,
        "mcmc_acc": acc,
    }


def evaluate_periodic_table_zeroshot(
    model: torch.nn.Module,
    device: torch.device | str,
    names: list[str] | None = None,
    n_walkers: int = 48,
    burn_in: int = 50,
    laplacian_mode: str = "exact",
) -> list[dict[str, float | str | None]]:
    """Evaluate zero-shot accuracy across benchmark atoms and molecules."""
    targets = names or ["H", "He", "H2", "Li", "Be", "LiH", "B", "C"]
    results: list[dict[str, float | str | None]] = []
    for name in targets:
        sys_obj = make_named_system(name)
        res = evaluate_system(
            model,
            sys_obj,
            device=device,
            n_walkers=n_walkers,
            burn_in=burn_in,
            n_eval_batches=2,
            laplacian_mode=laplacian_mode,
        )
        results.append(res)
    return results


def evaluate_dissociation_curve(
    model: torch.nn.Module,
    z1: int,
    z2: int,
    bond_lengths_bohr: list[float] | None = None,
    charge: int = 0,
    device: torch.device | str = "cpu",
    n_walkers: int = 48,
    burn_in: int = 50,
    out_plot: str | Path | None = None,
) -> list[dict[str, float | str | None]]:
    """Scan bond-length dissociation curve E(R) for any diatomic pair (Z1, Z2)."""
    r_grid = bond_lengths_bohr or [0.9, 1.2, 1.4, 1.8, 2.4, 3.2, 4.5]
    rows: list[dict[str, float | str | None]] = []
    for r_b in r_grid:
        sys_obj = make_diatomic(z1, z2, float(r_b), charge=charge)
        res = evaluate_system(
            model,
            sys_obj,
            device=device,
            n_walkers=n_walkers,
            burn_in=burn_in,
            n_eval_batches=2,
        )
        res["bond_bohr"] = float(r_b)
        rows.append(res)

    if out_plot is not None:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            xs = [float(r["bond_bohr"]) for r in rows]  # type: ignore[arg-type]
            ys = [float(r["e_mean_ha"]) for r in rows]  # type: ignore[arg-type]
            errs = [float(r["e_se_ha"]) for r in rows]  # type: ignore[arg-type]

            fig, ax = plt.subplots(figsize=(7, 4.5), dpi=140)
            ax.errorbar(xs, ys, yerr=errs, marker="o", lw=2.0, capsize=3, color="#2563eb")
            s1, s2 = get_element(z1).symbol, get_element(z2).symbol
            ax.set_title(f"Iteron PauliWave 0.1 — {s1}{s2} Dissociation Curve")
            ax.set_xlabel("Bond Length R (Bohr)")
            ax.set_ylabel("Variational Energy E (Hartree)")
            ax.grid(alpha=0.25)
            Path(out_plot).parent.mkdir(parents=True, exist_ok=True)
            fig.tight_layout()
            fig.savefig(out_plot)
            plt.close(fig)
        except Exception:
            pass
    return rows


def export_system_xyz(
    model: torch.nn.Module,
    system: QuantumSystem,
    out_path: str | Path,
    device: torch.device | str = "cpu",
    n_walkers: int = 8,
    burn_in: int = 40,
) -> Path:
    """Export nuclei + sampled electron cloud snapshot to standard .xyz (in Angstrom)."""
    bohr_to_ang = 0.529177210903
    sys_dev = system.to(device)
    walkers = init_walkers(sys_dev, n_walkers=n_walkers, device=device)
    walkers, _, _ = mcmc_sample(model, walkers, sys_dev, n_steps=burn_in, step_size=0.25)

    nuc_xyz = (system.nuclei_pos.cpu() * bohr_to_ang).tolist()
    elec_xyz = (walkers[0].cpu() * bohr_to_ang).tolist()
    total_atoms = len(nuc_xyz) + len(elec_xyz)

    lines = [
        str(total_atoms),
        f"Iteron PauliWave 0.1 | {system.name} | N_up={system.n_up} N_down={system.n_down}",
    ]
    for z_val, pos in zip(system.nuclei_z.tolist(), nuc_xyz):
        sym = get_element(int(z_val)).symbol
        lines.append(f"{sym:2s} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f}")
    for idx, pos in enumerate(elec_xyz):
        tag = "He" if idx < system.n_up else "Ne"  # visual spin proxy for .xyz viewers
        lines.append(f"{tag:2s} {pos[0]:12.6f} {pos[1]:12.6f} {pos[2]:12.6f}")

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p
