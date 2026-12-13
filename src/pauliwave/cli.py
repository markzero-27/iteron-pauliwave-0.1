from __future__ import annotations

import argparse
from pathlib import Path
import torch

from pauliwave.config import load_config
from pauliwave.data.universe import make_named_system
from pauliwave.eval.benchmark import (
    evaluate_dissociation_curve,
    evaluate_periodic_table_zeroshot,
    export_system_xyz,
)
from pauliwave.model.wavefunction import UniversalPauliWaveNet
from pauliwave.training.trainer import UniversalVMCTrainer


def _load_model_weights(model: UniversalPauliWaveNet, ckpt_path: str, device: torch.device) -> None:
    """Load weights from a local/HF ``model.safetensors`` or a legacy ``.pt`` checkpoint."""
    path = Path(ckpt_path)
    if path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(path), device=str(device))
    else:
        ckpt = torch.load(path, map_location=device, weights_only=False)
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    model.load_state_dict(state_dict)


def main() -> None:
    parser = argparse.ArgumentParser(prog="pauliwave", description="Iteron PauliWave 0.1 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train Universal PauliWave via Zero-Dataset VMC")
    p_train.add_argument("--config", type=str, default="configs/pauliwave_0_1.yaml")
    p_train.add_argument("--steps", type=int, default=None)
    p_train.add_argument("--resume", type=str, default=None)

    p_eval = sub.add_parser("eval", help="Zero-shot Periodic Table & molecule benchmark")
    p_eval.add_argument("--config", type=str, default="configs/pauliwave_0_1.yaml")
    p_eval.add_argument("--ckpt", type=str, required=True)
    p_eval.add_argument("--systems", nargs="+", default=["H", "He", "H2", "Li", "Be", "LiH", "B", "C"])
    p_eval.add_argument("--walkers", type=int, default=64)

    p_diss = sub.add_parser("dissociate", help="Compute diatomic dissociation curve E(R)")
    p_diss.add_argument("--config", type=str, default="configs/pauliwave_0_1.yaml")
    p_diss.add_argument("--ckpt", type=str, required=True)
    p_diss.add_argument("--z1", type=int, default=1)
    p_diss.add_argument("--z2", type=int, default=1)
    p_diss.add_argument("--out", type=str, default="dissociation_curve.png")

    p_xyz = sub.add_parser("xyz", help="Export sampled electron-nuclear snapshot to .xyz")
    p_xyz.add_argument("--config", type=str, default="configs/pauliwave_0_1.yaml")
    p_xyz.add_argument("--ckpt", type=str, required=True)
    p_xyz.add_argument("--system", type=str, default="LiH")
    p_xyz.add_argument("--out", type=str, default="snapshot.xyz")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.cmd == "train":
        trainer = UniversalVMCTrainer(cfg)
        if args.resume:
            trainer.resume(args.resume)
        summary = trainer.train(max_steps=args.steps)
        print("Training finished:", summary)
        return

    device = torch.device("cuda" if torch.cuda.is_available() and cfg.train.device == "auto" else "cpu")
    model = UniversalPauliWaveNet(cfg.model).to(device)
    _load_model_weights(model, args.ckpt, device)
    model.eval()

    if args.cmd == "eval":
        rows = evaluate_periodic_table_zeroshot(
            model, device=device, names=args.systems, n_walkers=args.walkers
        )
        for r in rows:
            print(r)
    elif args.cmd == "dissociate":
        rows = evaluate_dissociation_curve(
            model, z1=args.z1, z2=args.z2, device=device, out_plot=args.out
        )
        for r in rows:
            print(r)
        print("Saved plot ->", args.out)
    elif args.cmd == "xyz":
        sys_obj = make_named_system(args.system)
        out = export_system_xyz(model, sys_obj, out_path=args.out, device=device)
        print("Saved .xyz ->", out)


if __name__ == "__main__":
    main()
