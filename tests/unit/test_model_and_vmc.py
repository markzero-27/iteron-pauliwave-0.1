import torch

from pauliwave.config import ModelConfig, PauliWaveConfig, TrainConfig, UniverseConfig, VMCConfig
from pauliwave.data.universe import make_named_system
from pauliwave.model.wavefunction import UniversalPauliWaveNet
from pauliwave.physics.hamiltonian import compute_local_energy
from pauliwave.training.trainer import UniversalVMCTrainer
from pauliwave.vmc.sampler import init_walkers, mcmc_sample


def test_antisymmetry_and_local_energy():
    cfg = ModelConfig(hidden_dim=32, n_layers=2, n_heads=4, n_rbf=8, n_dets=4)
    model = UniversalPauliWaveNet(cfg)
    model.eval()

    # Lithium has 2 spin-up and 1 spin-down electrons -> swapping 0 and 1 must flip sign!
    li = make_named_system("Li")
    r = torch.randn((4, 3, 3), dtype=torch.float32)
    log1, s1 = model(r, li)

    r_swap = r.clone()
    r_swap[:, [0, 1], :] = r_swap[:, [1, 0], :]
    log2, s2 = model(r_swap, li)

    assert torch.allclose(log1, log2, atol=1e-4), "log|Psi| must be invariant under electron swap"
    assert torch.all(s1 * s2 <= 0), "sign(Psi) must flip under same-spin electron swap"

    # Double-backward Local Energy must be finite
    e_l = compute_local_energy(model, r, li, laplacian_mode="exact")
    assert e_l.shape == (4,)
    assert torch.isfinite(e_l).all()


def test_mcmc_and_trainer_two_steps(tmp_path):
    cfg = PauliWaveConfig(
        model=ModelConfig(hidden_dim=32, n_layers=2, n_heads=4, n_rbf=8, n_dets=4),
        universe=UniverseConfig(mode="curriculum", max_z=6, max_atoms=2, max_electrons=6, curriculum_steps=10),
        vmc=VMCConfig(pool_size=2, systems_per_step=2, steps_per_system=2, n_walkers=8, mcmc_steps_per_iter=2, mcmc_burn_in=4),
        train=TrainConfig(device="cpu", total_steps=2, log_every=1, eval_every=2, save_every=2, output_dir=str(tmp_path / "run")),
    )
    trainer = UniversalVMCTrainer(cfg)
    summary = trainer.train(max_steps=2)
    assert summary["step"] == 2
    assert (tmp_path / "run" / "latest.pt").exists()
