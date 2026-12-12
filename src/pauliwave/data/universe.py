from __future__ import annotations

import math
import random
import torch

from pauliwave.config import UniverseConfig
from pauliwave.physics.hamiltonian import QuantumSystem
from pauliwave.physics.periodic_table import (
    ELEMENTS,
    get_element,
    ground_state_spin_counts,
)


def make_atom(z: int, charge: int = 0) -> QuantumSystem:
    info = get_element(z)
    n_elec = max(1, z - charge)
    n_up, n_down = ground_state_spin_counts(n_elec, [z])
    e_ref = info.exact_energy_ha if charge == 0 else None
    suffix = "" if charge == 0 else (f"+{charge}" if charge > 0 else f"{charge}")
    return QuantumSystem(
        name=f"{info.symbol}{suffix}",
        nuclei_z=torch.tensor([z], dtype=torch.long),
        nuclei_pos=torch.zeros((1, 3), dtype=torch.float32),
        n_up=n_up,
        n_down=n_down,
        e_ref=e_ref,
    )


def make_diatomic(
    z1: int,
    z2: int,
    bond_length_bohr: float,
    charge: int = 0,
    random_orient: bool = False,
    rng: random.Random | None = None,
) -> QuantumSystem:
    e1, e2 = get_element(z1), get_element(z2)
    n_elec = max(1, z1 + z2 - charge)
    n_up, n_down = ground_state_spin_counts(n_elec)

    half = 0.5 * bond_length_bohr
    if random_orient and rng is not None:
        theta = math.acos(2.0 * rng.random() - 1.0)
        phi = 2.0 * math.pi * rng.random()
        axis = torch.tensor(
            [
                math.sin(theta) * math.cos(phi),
                math.sin(theta) * math.sin(phi),
                math.cos(theta),
            ],
            dtype=torch.float32,
        )
    else:
        axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32)

    pos = torch.stack([-half * axis, half * axis], dim=0)
    suffix = "" if charge == 0 else (f"+{charge}" if charge > 0 else f"{charge}")
    return QuantumSystem(
        name=f"{e1.symbol}{e2.symbol}{suffix}(R={bond_length_bohr:.2f})",
        nuclei_z=torch.tensor([z1, z2], dtype=torch.long),
        nuclei_pos=pos,
        n_up=n_up,
        n_down=n_down,
        e_ref=None,
    )


def make_named_system(name: str) -> QuantumSystem:
    """Create standard benchmark atoms or molecules by symbol/formula."""
    key = name.strip()
    for z, info in ELEMENTS.items():
        if info.symbol.lower() == key.lower():
            return make_atom(z, charge=0)

    low = key.lower()
    if low == "h2":
        sys = make_diatomic(1, 1, 1.4011, charge=0)
        sys.name = "H2"
        sys.e_ref = -1.174476
        return sys
    if low == "heh+":
        sys = make_diatomic(2, 1, 1.4632, charge=1)
        sys.name = "HeH+"
        sys.e_ref = -2.978707
        return sys
    if low == "lih":
        sys = make_diatomic(3, 1, 3.015, charge=0)
        sys.name = "LiH"
        sys.e_ref = -8.070548
        return sys
    if low == "n2":
        sys = make_diatomic(7, 7, 2.068, charge=0)
        sys.name = "N2"
        sys.e_ref = -109.5423
        return sys
    if low == "h2o":
        # Equilibrium H2O in Bohr (R_OH=1.809, angle=104.5 deg)
        r_oh = 1.809
        half_ang = math.radians(104.5 / 2.0)
        pos = torch.tensor(
            [
                [0.0, 0.0, 0.0],
                [r_oh * math.sin(half_ang), 0.0, r_oh * math.cos(half_ang)],
                [-r_oh * math.sin(half_ang), 0.0, r_oh * math.cos(half_ang)],
            ],
            dtype=torch.float32,
        )
        return QuantumSystem(
            name="H2O",
            nuclei_z=torch.tensor([8, 1, 1], dtype=torch.long),
            nuclei_pos=pos,
            n_up=5,
            n_down=5,
            e_ref=-76.4389,
        )
    raise ValueError(f"Unknown named quantum system: {name}")


class InfiniteQuantumUniverse:
    """
    Zero-dataset procedural generator of infinite atomic, ionic, and molecular
    quantum systems across the Periodic Table.
    """

    def __init__(self, cfg: UniverseConfig):
        self.cfg = cfg

    def _curriculum_limits(self, step: int) -> tuple[int, int, int]:
        if self.cfg.mode != "curriculum" or self.cfg.curriculum_steps <= 0:
            return self.cfg.max_z, self.cfg.max_atoms, self.cfg.max_electrons

        prog = min(1.0, max(0.0, step / float(self.cfg.curriculum_steps)))
        cur_max_z = max(
            self.cfg.min_z,
            int(round(min(4, self.cfg.max_z) + prog * max(0, self.cfg.max_z - min(4, self.cfg.max_z)))),
        )
        cur_max_elec = max(
            2,
            int(round(min(4, self.cfg.max_electrons) + prog * max(0, self.cfg.max_electrons - min(4, self.cfg.max_electrons)))),
        )
        cur_max_atoms = 2 if prog < 0.35 else self.cfg.max_atoms
        cur_max_atoms = min(cur_max_atoms, self.cfg.max_atoms)
        return cur_max_z, cur_max_atoms, cur_max_elec

    def sample(self, step: int, rng: random.Random) -> QuantumSystem:
        cur_max_z, cur_max_atoms, cur_max_elec = self._curriculum_limits(step)

        if self.cfg.mode == "single_atom":
            kind = "atom"
        elif self.cfg.mode == "diatomics":
            kind = "diatomic"
        else:
            r_val = rng.random()
            p1 = self.cfg.p_atom
            p2 = p1 + self.cfg.p_ion
            p3 = p2 + self.cfg.p_diatomic
            if r_val < p1 or cur_max_atoms < 2:
                kind = "atom"
            elif r_val < p2:
                kind = "ion"
            elif r_val < p3 or cur_max_atoms < 3:
                kind = "diatomic"
            else:
                kind = "polyatomic"

        if kind == "atom":
            z_cap = min(cur_max_z, cur_max_elec)
            z = rng.randint(self.cfg.min_z, max(self.cfg.min_z, z_cap))
            return make_atom(z, charge=0)

        if kind == "ion":
            z_cap = min(cur_max_z, cur_max_elec + 2)
            z = rng.randint(max(2, self.cfg.min_z), max(2, z_cap))
            charge = rng.choice([-1, 1, 2])
            if z - charge < 1 or z - charge > cur_max_elec:
                charge = 1 if z > 1 else 0
            return make_atom(z, charge=charge)

        if kind == "diatomic":
            z_cap = min(cur_max_z, max(1, cur_max_elec - 1))
            z1 = rng.randint(self.cfg.min_z, max(self.cfg.min_z, z_cap))
            rem = max(1, cur_max_elec - z1)
            z2 = rng.randint(self.cfg.min_z, max(self.cfg.min_z, min(cur_max_z, rem)))
            charge = 0
            if z1 + z2 > cur_max_elec:
                charge = (z1 + z2) - cur_max_elec
            r_eq = get_element(z1).cov_radius_bohr + get_element(z2).cov_radius_bohr
            bond_len = rng.uniform(0.65 * r_eq, 2.20 * r_eq)
            bond_len = max(1.0, min(6.5, bond_len))
            return make_diatomic(z1, z2, bond_len, charge=charge, random_orient=True, rng=rng)

        # Polyatomic cluster (3..max_atoms)
        m = rng.randint(3, max(3, cur_max_atoms))
        z_list: list[int] = []
        remaining_e = cur_max_elec
        for idx in range(m):
            slots_left = m - idx - 1
            max_allowed = max(1, min(cur_max_z, remaining_e - slots_left))
            z_i = rng.randint(self.cfg.min_z, max_allowed)
            z_list.append(z_i)
            remaining_e -= z_i
        n_elec = sum(z_list)
        n_up, n_down = ground_state_spin_counts(n_elec)

        # Place atoms sequentially with minimum separation >= 1.3 Bohr
        coords: list[list[float]] = [[0.0, 0.0, 0.0]]
        for idx in range(1, m):
            anchor = coords[rng.randrange(len(coords))]
            placed = False
            for _ in range(30):
                theta = math.acos(2.0 * rng.random() - 1.0)
                phi = 2.0 * math.pi * rng.random()
                r_step = rng.uniform(1.5, 3.2)
                cand = [
                    anchor[0] + r_step * math.sin(theta) * math.cos(phi),
                    anchor[1] + r_step * math.sin(theta) * math.sin(phi),
                    anchor[2] + r_step * math.cos(theta),
                ]
                if all(
                    math.sqrt((cand[0] - c[0]) ** 2 + (cand[1] - c[1]) ** 2 + (cand[2] - c[2]) ** 2) >= 1.3
                    for c in coords
                ):
                    coords.append(cand)
                    placed = True
                    break
            if not placed:
                coords.append([anchor[0] + 2.0, anchor[1], anchor[2]])

        pos = torch.tensor(coords, dtype=torch.float32)
        pos = pos - pos.mean(dim=0, keepdim=True)
        syms = "".join(get_element(z).symbol for z in z_list)
        return QuantumSystem(
            name=f"{syms}(M={m})",
            nuclei_z=torch.tensor(z_list, dtype=torch.long),
            nuclei_pos=pos,
            n_up=n_up,
            n_down=n_down,
            e_ref=None,
        )
