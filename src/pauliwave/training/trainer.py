from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
import random
import time
import torch

from pauliwave.config import PauliWaveConfig
from pauliwave.data.universe import InfiniteQuantumUniverse
from pauliwave.eval.benchmark import evaluate_periodic_table_zeroshot
from pauliwave.model.wavefunction import UniversalPauliWaveNet
from pauliwave.physics.hamiltonian import QuantumSystem, compute_local_energy
from pauliwave.vmc.sampler import init_walkers, mcmc_sample


@dataclass
class _PoolSlot:
    system: QuantumSystem
    walkers: torch.Tensor
    step_size: float
    age: int = 0


def _resolve_device(device_cfg: str) -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


class UniversalVMCTrainer:
    """
    Zero-dataset Variational Monte Carlo Trainer over an Infinite Quantum Universe.
    """

    def __init__(self, cfg: PauliWaveConfig):
        self.cfg = cfg
        self.device = _resolve_device(cfg.train.device)
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, os.cpu_count() or 2))

        torch.manual_seed(cfg.train.seed)
        self.rng = random.Random(cfg.train.seed)

        self.model = UniversalPauliWaveNet(cfg.model).to(self.device)
        self.universe = InfiniteQuantumUniverse(cfg.universe)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.train.lr,
            weight_decay=0.0,
        )
        self.step = 0
        self.best_rel_err = float("inf")
        self.pool: list[_PoolSlot] = []

        self.output_dir = Path(cfg.train.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def _lr_for_step(self, step: int) -> float:
        w = max(1, self.cfg.train.warmup_steps)
        if step < w:
            return self.cfg.train.lr * float(step + 1) / float(w)
        total = max(w + 1, self.cfg.train.total_steps)
        prog = min(1.0, max(0.0, (step - w) / float(total - w)))
        cos_decay = 0.5 * (1.0 + math.cos(math.pi * prog))
        return self.cfg.train.min_lr + (self.cfg.train.lr - self.cfg.train.min_lr) * cos_decay

    def _spawn_slot(self, step: int) -> _PoolSlot:
        sys_obj = self.universe.sample(step, self.rng).to(self.device)
        walkers = init_walkers(sys_obj, self.cfg.vmc.n_walkers, device=self.device)
        self.model.eval()
        walkers, step_size, _ = mcmc_sample(
            self.model,
            walkers,
            sys_obj,
            n_steps=self.cfg.vmc.mcmc_burn_in,
            step_size=self.cfg.vmc.step_size_init,
        )
        return _PoolSlot(system=sys_obj, walkers=walkers, step_size=step_size, age=0)

    def _ensure_pool(self, step: int) -> None:
        while len(self.pool) < self.cfg.vmc.pool_size:
            self.pool.append(self._spawn_slot(step))

    def save_checkpoint(self, tag: str = "latest") -> Path:
        ckpt_path = self.output_dir / f"{tag}.pt"
        payload = {
            "step": self.step,
            "best_rel_err": self.best_rel_err,
            "model": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "rng_state": self.rng.getstate(),
        }
        torch.save(payload, ckpt_path)
        return ckpt_path

    def resume(self, ckpt_path: str | Path, restore_rng: bool = True) -> int:
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self.step = int(ckpt.get("step", 0))
        self.best_rel_err = float(ckpt.get("best_rel_err", float("inf")))
        if restore_rng and "rng_state" in ckpt:
            self.rng.setstate(ckpt["rng_state"])
        self.pool.clear()
        return self.step

    def train(self, max_steps: int | None = None) -> dict[str, float | int]:
        target_steps = max_steps if max_steps is not None else self.cfg.train.total_steps
        n_params = sum(p.numel() for p in self.model.parameters())
        print(
            f"[Iteron PauliWave 0.1] device={self.device} params={n_params:,} "
            f"universe={self.cfg.universe.mode} Z=[{self.cfg.universe.min_z}..{self.cfg.universe.max_z}] "
            f"start={self.step} target={target_steps}"
        )

        self._ensure_pool(self.step)
        t0 = time.time()
        last_metrics: dict[str, float | int] = {"step": self.step}

        try:
            while self.step < target_steps:
                lr = self._lr_for_step(self.step)
                for pg in self.optimizer.param_groups:
                    pg["lr"] = lr

                # Pick systems_per_step slots from UniversePool
                slot_indices = self.rng.sample(
                    range(len(self.pool)),
                    k=min(self.cfg.vmc.systems_per_step, len(self.pool)),
                )

                self.optimizer.zero_grad(set_to_none=True)
                step_losses: list[float] = []
                step_rel_energies: list[float] = []
                step_accs: list[float] = []
                sampled_names: list[str] = []

                for idx in slot_indices:
                    slot = self.pool[idx]
                    self.model.eval()
                    walkers, step_size, acc = mcmc_sample(
                        self.model,
                        slot.walkers,
                        slot.system,
                        n_steps=self.cfg.vmc.mcmc_steps_per_iter,
                        step_size=slot.step_size,
                    )
                    slot.walkers = walkers
                    slot.step_size = step_size
                    slot.age += 1
                    step_accs.append(acc)
                    sampled_names.append(slot.system.name)

                    # Compute detached Local Energy E_L
                    e_l = compute_local_energy(
                        self.model,
                        walkers,
                        slot.system,
                        laplacian_mode=self.cfg.vmc.laplacian_mode,
                        hutchinson_probes=self.cfg.vmc.hutchinson_probes,
                    )
                    valid = torch.isfinite(e_l)
                    if int(valid.sum().item()) < 2:
                        self.pool[idx] = self._spawn_slot(self.step + 1)
                        continue
                    e_valid = e_l[valid]
                    w_valid = walkers[valid]
                    med = e_valid.median()
                    mad = (e_valid - med).abs().median().clamp_min(1e-4)
                    clip_w = self.cfg.vmc.clip_el_width * mad
                    e_clipped = e_valid.clamp(med - clip_w, med + clip_w)
                    e_mean = e_clipped.mean()

                    # Z-balanced VMC gradient loss
                    self.model.train()
                    log_psi, _ = self.model(w_valid, slot.system)
                    if not torch.isfinite(log_psi).all():
                        self.pool[idx] = self._spawn_slot(self.step + 1)
                        continue
                    advantage = (e_clipped - e_mean).detach() / slot.system.e_scale
                    loss_s = 2.0 * (advantage * log_psi).mean() / float(len(slot_indices))
                    if torch.isfinite(loss_s):
                        loss_s.backward()

                    step_losses.append(float(loss_s.item() * len(slot_indices)))
                    step_rel_energies.append(float(e_mean.item() / slot.system.e_scale))

                    # Retire aged slot and spawn a fresh unseen system from the infinite universe
                    if slot.age >= self.cfg.vmc.steps_per_system:
                        self.pool[idx] = self._spawn_slot(self.step + 1)

                grads_ok = all(
                    torch.isfinite(p.grad).all()
                    for p in self.model.parameters()
                    if p.grad is not None
                )
                if grads_ok:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.cfg.train.grad_clip
                    )
                    self.optimizer.step()
                else:
                    grad_norm = torch.tensor(0.0, device=self.device)
                    self.optimizer.zero_grad(set_to_none=True)
                self.step += 1

                mean_loss = sum(step_losses) / max(1, len(step_losses))
                mean_scaled_e = sum(step_rel_energies) / max(1, len(step_rel_energies))
                mean_acc = sum(step_accs) / max(1, len(step_accs))

                last_metrics = {
                    "step": self.step,
                    "vmc_loss": mean_loss,
                    "scaled_e": mean_scaled_e,
                    "mcmc_acc": mean_acc,
                    "grad_norm": float(grad_norm),
                    "lr": lr,
                    "elapsed_s": round(time.time() - t0, 2),
                }

                if self.step % self.cfg.train.log_every == 0 or self.step == 1:
                    sys_str = ",".join(sampled_names)
                    print(
                        f"step {self.step:05d}/{target_steps} | "
                        f"E/Z^2.4={mean_scaled_e:+.4f} | acc={mean_acc:.2f} | "
                        f"gnorm={float(grad_norm):.2f} | lr={lr:.2e} | sys=[{sys_str}]"
                    )

                if self.step % self.cfg.train.eval_every == 0 or self.step == target_steps:
                    eval_rows = evaluate_periodic_table_zeroshot(
                        self.model,
                        device=self.device,
                        names=["H", "He", "H2", "Li", "Be", "LiH"],
                        n_walkers=32,
                        burn_in=40,
                        laplacian_mode=self.cfg.vmc.laplacian_mode,
                    )
                    errs = [
                        abs(float(r["rel_err_pct"]))
                        for r in eval_rows
                        if r["rel_err_pct"] is not None
                    ]
                    mean_rel = sum(errs) / max(1, len(errs)) if errs else float("inf")
                    summary_parts = [
                        f"{r['name']}={r['e_mean_ha']:.4f}"
                        + (f"({r['rel_err_pct']:+.2f}%)" if r["rel_err_pct"] is not None else "")
                        for r in eval_rows
                    ]
                    print(f"  [Zero-Shot Eval step {self.step:05d}] mean|err|={mean_rel:.2f}% | " + " | ".join(summary_parts))
                    if mean_rel < self.best_rel_err:
                        self.best_rel_err = mean_rel
                        self.save_checkpoint("best")

                if self.step % self.cfg.train.save_every == 0 or self.step == target_steps:
                    self.save_checkpoint("latest")

        except KeyboardInterrupt:
            ckpt = self.save_checkpoint("latest")
            print(f"\n[Interrupted] Safely saved checkpoint at step {self.step} -> {ckpt}")

        return last_metrics
