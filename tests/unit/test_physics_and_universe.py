import random
import torch

from pauliwave.config import UniverseConfig
from pauliwave.data.universe import InfiniteQuantumUniverse, make_atom, make_diatomic, make_named_system
from pauliwave.physics.hamiltonian import compute_potential_energy, thomas_fermi_scale
from pauliwave.physics.periodic_table import ELEMENTS, ground_state_spin_counts


def test_periodic_table_and_named_systems():
    assert len(ELEMENTS) == 36
    assert ground_state_spin_counts(6, [6]) == (4, 2)  # Carbon triplet: 2 unpaired
    assert ground_state_spin_counts(7, [7]) == (5, 2)  # Nitrogen quartet: 3 unpaired (5 up, 2 down)

    he = make_named_system("He")
    assert he.n_up == 1 and he.n_down == 1 and he.n_elec == 2
    assert abs(he.e_ref - (-2.903724)) < 1e-6

    lih = make_named_system("LiH")
    assert lih.n_nuclei == 2 and lih.n_elec == 4
    assert thomas_fermi_scale(lih.nuclei_z) > 10.0


def test_infinite_universe_curriculum_sampling():
    cfg = UniverseConfig(mode="curriculum", max_z=18, max_atoms=3, max_electrons=12, curriculum_steps=100)
    uni = InfiniteQuantumUniverse(cfg)
    rng = random.Random(123)

    early = [uni.sample(0, rng) for _ in range(12)]
    late = [uni.sample(200, rng) for _ in range(12)]

    assert all(1 <= s.n_elec <= 12 for s in early + late)
    assert all(s.n_up >= s.n_down for s in early + late)
    assert max(int(s.nuclei_z.max()) for s in late) >= max(int(s.nuclei_z.max()) for s in early)


def test_potential_energy_h2():
    h2 = make_diatomic(1, 1, bond_length_bohr=2.0)
    # 2 electrons at origin -> finite due to eps, V_NN = 1/2.0 = 0.5
    r = torch.tensor([[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], dtype=torch.float32)
    v = compute_potential_energy(r, h2)
    assert torch.isfinite(v).all()
