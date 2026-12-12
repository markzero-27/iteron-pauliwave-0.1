from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import yaml


@dataclass
class ModelConfig:
    name: str = "iteron-pauliwave-0.1"
    hidden_dim: int = 512
    n_layers: int = 4
    n_heads: int = 8
    n_rbf: int = 16
    n_dets: int = 16
    max_z: int = 36
    use_cusp: bool = True


@dataclass
class UniverseConfig:
    mode: str = "curriculum"
    min_z: int = 1
    max_z: int = 18
    max_atoms: int = 3
    max_electrons: int = 12
    p_atom: float = 0.45
    p_ion: float = 0.20
    p_diatomic: float = 0.25
    p_polyatomic: float = 0.10
    curriculum_steps: int = 1200


@dataclass
class VMCConfig:
    pool_size: int = 8
    systems_per_step: int = 2
    steps_per_system: int = 8
    n_walkers: int = 32
    mcmc_steps_per_iter: int = 10
    mcmc_burn_in: int = 30
    step_size_init: float = 0.25
    clip_el_width: float = 5.0
    laplacian_mode: str = "exact"
    hutchinson_probes: int = 4


@dataclass
class TrainConfig:
    device: str = "auto"
    precision: str = "fp32"
    total_steps: int = 5000
    lr: float = 3.0e-4
    min_lr: float = 1.0e-4
    warmup_steps: int = 100
    grad_clip: float = 1.0
    log_every: int = 25
    eval_every: int = 250
    save_every: int = 250
    seed: int = 42
    output_dir: str = "runs/pauliwave_17m"


@dataclass
class PauliWaveConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    vmc: VMCConfig = field(default_factory=VMCConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _merge_dataclass(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
    filtered = {k: v for k, v in data.items() if k in valid}
    return cls(**filtered)


def load_config(path: str | Path) -> PauliWaveConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    return PauliWaveConfig(
        model=_merge_dataclass(ModelConfig, raw.get("model")),
        universe=_merge_dataclass(UniverseConfig, raw.get("universe")),
        vmc=_merge_dataclass(VMCConfig, raw.get("vmc")),
        train=_merge_dataclass(TrainConfig, raw.get("train")),
    )
