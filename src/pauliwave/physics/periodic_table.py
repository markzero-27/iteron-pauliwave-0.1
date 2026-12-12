from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class ElementInfo:
    z: int
    symbol: str
    name: str
    period: int
    group: int
    unpaired: int
    cov_radius_bohr: float
    exact_energy_ha: float | None = None


# Exact non-relativistic ground-state energies (Hartree) for Z=1..18 (Chakravorty et al. 1993)
# and covalent radii in Bohr (1 Angstrom = 1.889726125 Bohr).
ELEMENTS: dict[int, ElementInfo] = {
    1:  ElementInfo(1,  "H",  "Hydrogen",   1, 1,  1, 0.59, -0.500000),
    2:  ElementInfo(2,  "He", "Helium",     1, 18, 0, 0.53, -2.903724),
    3:  ElementInfo(3,  "Li", "Lithium",    2, 1,  1, 2.42, -7.478060),
    4:  ElementInfo(4,  "Be", "Beryllium",  2, 2,  0, 1.81, -14.66736),
    5:  ElementInfo(5,  "B",  "Boron",      2, 13, 1, 1.59, -24.65391),
    6:  ElementInfo(6,  "C",  "Carbon",     2, 14, 2, 1.44, -37.84500),
    7:  ElementInfo(7,  "N",  "Nitrogen",   2, 15, 3, 1.34, -54.58920),
    8:  ElementInfo(8,  "O",  "Oxygen",     2, 16, 2, 1.25, -75.06730),
    9:  ElementInfo(9,  "F",  "Fluorine",   2, 17, 1, 1.08, -99.73390),
    10: ElementInfo(10, "Ne", "Neon",       2, 18, 0, 1.10, -128.9376),
    11: ElementInfo(11, "Na", "Sodium",     3, 1,  1, 3.14, -162.2546),
    12: ElementInfo(12, "Mg", "Magnesium",  3, 2,  0, 2.66, -200.0530),
    13: ElementInfo(13, "Al", "Aluminum",   3, 13, 1, 2.29, -242.3460),
    14: ElementInfo(14, "Si", "Silicon",    3, 14, 2, 2.10, -289.3590),
    15: ElementInfo(15, "P",  "Phosphorus", 3, 15, 3, 2.02, -341.2590),
    16: ElementInfo(16, "S",  "Sulfur",     3, 16, 2, 1.98, -398.1100),
    17: ElementInfo(17, "Cl", "Chlorine",   3, 17, 1, 1.93, -460.1480),
    18: ElementInfo(18, "Ar", "Argon",      3, 18, 0, 2.00, -527.5400),
    19: ElementInfo(19, "K",  "Potassium",  4, 1,  1, 3.84, -599.1648),
    20: ElementInfo(20, "Ca", "Calcium",    4, 2,  0, 3.33, -676.7582),
    21: ElementInfo(21, "Sc", "Scandium",   4, 3,  1, 3.21, -759.7357),
    22: ElementInfo(22, "Ti", "Titanium",   4, 4,  2, 3.02, -848.4060),
    23: ElementInfo(23, "V",  "Vanadium",   4, 5,  3, 2.89, -942.8843),
    24: ElementInfo(24, "Cr", "Chromium",   4, 6,  6, 2.63, -1043.356),
    25: ElementInfo(25, "Mn", "Manganese",  4, 7,  5, 2.63, -1149.866),
    26: ElementInfo(26, "Fe", "Iron",       4, 8,  4, 2.49, -1262.444),
    27: ElementInfo(27, "Co", "Cobalt",     4, 9,  3, 2.38, -1381.415),
    28: ElementInfo(28, "Ni", "Nickel",     4, 10, 2, 2.34, -1506.871),
    29: ElementInfo(29, "Cu", "Copper",     4, 11, 1, 2.49, -1638.964),
    30: ElementInfo(30, "Zn", "Zinc",       4, 12, 0, 2.31, -1777.848),
    31: ElementInfo(31, "Ga", "Gallium",    4, 13, 1, 2.31, -1923.261),
    32: ElementInfo(32, "Ge", "Germanium",  4, 14, 2, 2.27, -2075.360),
    33: ElementInfo(33, "As", "Arsenic",    4, 15, 3, 2.25, -2234.239),
    34: ElementInfo(34, "Se", "Selenium",   4, 16, 2, 2.27, -2399.868),
    35: ElementInfo(35, "Br", "Bromine",    4, 17, 1, 2.27, -2572.441),
    36: ElementInfo(36, "Kr", "Krypton",    4, 18, 0, 2.19, -2752.055),
}


def get_element(z: int) -> ElementInfo:
    if z not in ELEMENTS:
        raise ValueError(f"Unsupported atomic number Z={z}; supported range is 1..36.")
    return ELEMENTS[z]


def slater_zeta_estimate(z: int) -> float:
    """Rough Slater effective orbital exponent for valence electrons."""
    if z <= 2:
        return max(1.0, z - 0.30 * (z - 1))
    if z <= 10:
        # 2s/2p screening: 2 core (0.85 each) + (z-3)*0.35
        z_eff = z - 1.70 - 0.35 * max(0, z - 3)
        return max(1.0, z_eff / 2.0)
    if z <= 18:
        z_eff = z - 8.80 - 0.35 * max(0, z - 11)
        return max(1.0, z_eff / 3.0)
    z_eff = z - 16.80 - 0.35 * max(0, z - 19)
    return max(1.2, z_eff / 4.0)


def ground_state_spin_counts(n_electrons: int, nuclei_z: list[int] | None = None) -> tuple[int, int]:
    """Return (n_up, n_down) for a given total electron count and optional nuclear Z list."""
    if n_electrons <= 0:
        raise ValueError(f"n_electrons must be >= 1, got {n_electrons}")
    if nuclei_z and len(nuclei_z) == 1 and n_electrons == nuclei_z[0]:
        unpaired = get_element(nuclei_z[0]).unpaired
        n_up = (n_electrons + unpaired) // 2
        n_down = n_electrons - n_up
        return n_up, n_down
    # General low-spin / Hund fallback for ions & molecules
    n_up = (n_electrons + 1) // 2
    n_down = n_electrons - n_up
    return n_up, n_down


def periodic_feature_vector(z: int) -> list[float]:
    """Normalized physical descriptors of element Z for Universal Graph Encoder."""
    info = get_element(z)
    zeta = slater_zeta_estimate(z)
    return [
        z / 36.0,
        math.log1p(z) / math.log1p(36),
        info.period / 4.0,
        info.group / 18.0,
        info.unpaired / 6.0,
        info.cov_radius_bohr / 4.0,
        zeta / 10.0,
    ]
