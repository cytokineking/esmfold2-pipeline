# Documentation

[← Back to project README](../README.md)

Field-level references and operational guides for ESMFold2 Pipeline. Start with
the [project README](../README.md) for an overview and quickstart.

| Guide | What's inside |
| --- | --- |
| [Installation & requirements](installation.md) | Linux/CUDA, Apple Silicon, Cloud TPU, default Mol-1 + `ariax-formers`, optional Protenix V2, verification. |
| [YAML configuration](configuration.md) | Complete schema for `target`, `binder`, `campaign`, `loss`, `validation`, and `analysis`. |
| [CLI reference](cli-reference.md) | All subcommands and flags, multi-GPU/TPU execution, resume recovery, and dev checks. |
| [Structure targets & hotspots](structure-targets.md) | Target input modes, hotspots, Mosaic CDR antibody targeting, indexing, distogram conditioning. |
| [Structural validation](validation.md) | Default Mol-1 (`cf-af3` / `mol1_tpu`), `interface_v1` pose gating, optional Protenix V2 coexistence, consensus ranking. |
| [Runtime & scaling](runtime-and-scaling.md) | Multi-GPU/TPU workers, `ariax-formers`, design-loop optimizations, memory tiers, phase profiling, campaign scale. |
| [Output layout](outputs.md) | Campaign directory tree, `validation/mol_1/` & `protenix_v2/`, CSV/JSON columns, SQLite v6, checkpoints and telemetry. |
| [Apple Silicon](apple-silicon.md) | Native PyTorch/MPS install, memory/precision tuning, Mol-1 Metal status, and optional Protenix V2. |
| [Machine image build](../deploy/image/README.md) | Reproducible Ubuntu GPU bootstrap, manifests/SBOM, and full modality qualification. |

## Framework panels

- [Bundled scFv frameworks](../src/esmfold2_pipeline/frameworks/scfv/README.md)
- [Bundled VHH frameworks](../src/esmfold2_pipeline/frameworks/vhh/README.md)

## Example configs

Ready-to-run YAML configurations live under [`example_configs/`](../example_configs/)
(`miniprotein/`, `scfv/`, and `apple/`).
