# GPCR-LEOP

GPCR-LEOP is a GPCR-focused workspace built on top of
[Diffleop](./Diffleop), a 3D pocket-aware diffusion model for molecular
optimization. The repository is intended for generating and fine-tuning
ligands around GPCR protein pockets, including scaffold decoration and
fragment-linking workflows.

In short, this project provides:

- the upstream Diffleop implementation under `Diffleop/`
- GPCR-oriented fine-tuning entry points in `scripts/`
- fine-tuning configuration examples in `configs/`
- a `pixi` environment definition for setting up the Python/CUDA toolchain

Diffleop handles the core generative model. GPCR-LEOP keeps the project-level
configuration and scripts needed to adapt that model to GPCR ligand design
experiments.
