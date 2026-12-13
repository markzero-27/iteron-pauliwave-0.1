# Iteron PauliWave 0.1 — Universal Infinite-Atom Quantum Neural Wavefunction
<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-code-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/markzero-27/iteron-pauliwave-0.1)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-model-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/mark-0207/iteron-pauliwave-0.1)
[![Colab](https://img.shields.io/badge/Colab-continue_training-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white)](https://colab.research.google.com/drive/1RRtHsVREvcLI9mLluvRav9hlCPEyoJY1?usp=sharing)

</div>


**Iteron PauliWave 0.1** learns a single universal antisymmetric neural wavefunction:

$$\Psi_\theta(\mathbf{r}_1, \dots, \mathbf{r}_N \mid \{(Z_I, \mathbf{R}_I)\}_{I=1}^M)$$

across an **infinite, zero-dataset procedural universe** of atoms, ions, diatomic molecules, and polyatomic clusters ($Z = 1 \dots 36$).

## Core Architecture
- **Infinite Quantum Universe Generator (`pauliwave.data.universe`)**: Procedurally samples unseen atoms, ions, stretched/compressed diatomics, and 3D clusters every few steps with zero external datasets.
- **$E(3)$-Aware Bipartite Graph-Transformer (`pauliwave.model.layers`)**: Double-backward safe (`C^2`) cross-attention between electrons and nuclei plus spin-aware electron-electron self-attention.
- **Nuclear-Conditioned Dynamic Slater Head + Analytic Kato Cusp (`pauliwave.model.wavefunction`)**: Log-domain multi-determinant `slogdet` with Slater-rule orbital exponents and exact $e\text{-}e$ ($1/4, 1/2$) & $e\text{-}N$ ($-Z_I$) Kato cusp conditions.
- **$Z$-Balanced Universal VMC (`pauliwave.training.trainer`)**: Thomas-Fermi energy scaling ($\sum_I Z_I^{2.4}$) so light atoms (H, He) and heavy atoms (Ne, Ar) share balanced gradients.

## Download & run locally

```bash
git clone https://github.com/markzero-27/iteron-pauliwave-0.1.git
cd iteron-pauliwave-0.1
pip install -e .
```

Weights are not stored in this repo (GitHub's 100 MB/file limit) — download
the released checkpoint from the
[Hugging Face model repo](https://huggingface.co/mark-0207/iteron-pauliwave-0.1)
into `checkpoints/best.pt` (e.g. `hf download mark-0207/iteron-pauliwave-0.1 checkpoints/best.pt --local-dir .`
or `wget -O checkpoints/best.pt https://huggingface.co/mark-0207/iteron-pauliwave-0.1/resolve/main/checkpoints/best.pt`
after `mkdir -p checkpoints`), then run:

```bash
pauliwave eval --ckpt checkpoints/best.pt --systems H He H2 LiH --walkers 32
```

## Weights & Colab

- **Weights / checkpoint:** `model.safetensors` and the full training checkpoint `checkpoints/best.pt` (step 7400, with optimizer state) are hosted on the [Hugging Face model repo](https://huggingface.co/mark-0207/iteron-pauliwave-0.1) — they exceed GitHub's 100 MB per-file limit, so this repo contains the training source code only.
- **Continue training on Colab (GPU):** [open the continue-training notebook](https://colab.research.google.com/drive/1RRtHsVREvcLI9mLluvRav9hlCPEyoJY1?usp=sharing) and resume from the HF checkpoint.
