# Agent Notes

## Project Scope

GPCR-LEOP is a GPCR-focused adaptation workspace built on top of Diffleop.
The primary workflow is fine-tuning pretrained Diffleop checkpoints for GPCR
ligand design, not training the full model from scratch.

## Repository Layout

- `Diffleop/`: upstream Diffleop implementation and assets
- `scripts/`: GPCR-LEOP project-level scripts
- `configs/`: fine-tuning configuration files
- `pixi.toml`: project environment definition

## Development Notes

- Prefer changing project-level files before modifying upstream `Diffleop/`.
- Keep generated outputs, checkpoints, logs, and large datasets out of git.
- Use `pixi` for environment setup when possible.
- Treat full training as experimental unless explicitly requested.
