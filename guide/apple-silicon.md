# Apple Silicon Guide

[← Back to README](../README.md) · [Documentation index](README.md)

Runs the local ESMFold2 design worker and critic natively on Apple Silicon GPUs
via PyTorch/MPS, paired with the default Metal Mol-1 validator (`cf-af3`).

## Install and run

Requires a native arm64 terminal with `git`, [uv](https://docs.astral.sh/uv/),
and Xcode Command Line Tools (`xcode-select --install`, needed to build
`cf-af3`). Allow ~25 GiB free for the initial Hugging Face checkpoint cache
(set `HF_HOME` before sourcing `env.sh` to reuse an existing cache).

From the repository root:

```bash
./install-macos.sh
source "$HOME/esmfold2-mac/env.sh"
esmfold2-pipeline check-env --esm-repo "$ESM_REPO" --local-runtime
esmfold2-pipeline check-mol1
esmfold2-pipeline check example_configs/apple/pdl1-vhh.yaml
esmfold2-pipeline launch example_configs/apple/pdl1-vhh.yaml --esm-repo "$ESM_REPO"
```

Run a single local worker on Mac (omit `--gpus` and `--gpu-id`). The example
config ([`example_configs/apple/pdl1-vhh.yaml`](../example_configs/apple/pdl1-vhh.yaml))
runs a 150-step PD-L1/VHH design against archived
[PDB 4ZQK](https://www.rcsb.org/structure/4ZQK) into `gpu_runs/apple-pdl1-vhh`.
Pass `--out DIR` for a fresh output directory.

Common installer options:

```bash
./install-macos.sh --prefix /path/to/install
./install-macos.sh --no-ariax-formers
./install-macos.sh --ariax-formers-source /path/to/ariax-formers
./install-macos.sh --no-mol1
./install-macos.sh --mol1-weights-dir /path/to/localfold
./install-macos.sh --skip-mol1-weights
./install-macos.sh --mol1-ref <git-ref>
./install-macos.sh --protenix-data /path/to/protenix-data
```

## Precision, memory, and acceleration

- **Shared ESMC & zero-fallback protein path:** ESMC-6B weights are shared
  between ESMFold2 and the masked language-model loss. Only integer scatter
  bookkeeping routes to CPU; blanket PyTorch MPS CPU fallback is not required.
- **Precision controls:** `ESMFOLD2_MPS_ESMC_DTYPE` defaults to `fp32` (set
  `bf16` or `auto` to opt in); the folding trunk and loss reductions stay FP32.
- **Trunk chunking:** `ESMFOLD2_MPS_CHUNK_SIZE` defaults to `0` (unchunked).
  For larger targets, set a positive chunk size such as
  `export ESMFOLD2_MPS_CHUNK_SIZE=64` to bound peak working memory.
- **Unified-memory policy:** working-set ceilings match `ariax-formers`
  (`60%` for `< 32 GiB` and `70%` for `32–63 GiB` with `8 GiB` OS reserve;
  `85%` for `>= 64 GiB` with `16 GiB` OS reserve; override reserve with
  `ESMFOLD2_METAL_RESERVE_GIB`). Recommended design batch size is `B=1` on
  `<= 48 GiB` Macs and `B=2` for `<= 256 aa` on `>= 64 GiB` Macs.
- **Kernel acceleration:** `./install-macos.sh` installs `ariax-formers`
  best-effort (`ESMFOLD2_KERNEL_BACKEND=ariax|auto|stock`, `--no-ariax-formers`
  or `AFM_DISABLE=1` to opt out). When installed `ariax-formers` does not yet
  expose MPS autograd support, gradient design steps automatically run on stock
  PyTorch/MPS with split-weight trunk projections (`optimize_mps_trunk`,
  adapted from `esmfold2-mlx`).

## Mol-1 validation on Metal

`./install-macos.sh` builds `cf-af3` Metal (via `scripts/install_mol1.sh`,
tracking `sokrypton/colabfold-metal` upstream HEAD by default; pass
`--mol1-ref <git-ref>` to pin a specific revision) and downloads
`mol1.int8.bin.zst` by default, exporting `CF_AF3_BIN` and
`LOCALFOLD_WEIGHTS_DIR` in `env.sh`.

## Optional Protenix V2

Protenix V2 is off by default. To install it alongside Mol-1 on Apple Silicon,
supply a local data root containing `checkpoint/protenix-v2.pt` (verified
against SHA-256
`8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599`) and
`common/` (missing chemical/template metadata in `common/` downloads on first
use unless pre-populated for offline runs):

```bash
./install-macos.sh --protenix-data /path/to/protenix-data
source "$HOME/esmfold2-mac/env.sh"
esmfold2-pipeline check-protenix

esmfold2-pipeline validate gpu_runs/apple-pdl1-vhh \
  --model protenix-v2 --validate-top-k 1 --min-esm-iptm 0 \
  --target-msa-mode none --binder-msa-mode none --use-template true \
  --seeds 101 --n-cycle 10 --n-step 200 --n-sample 1
```

`--min-esm-iptm 0` admits the seed-42 example design regardless of its critic
ipTM; omit it in normal campaigns to keep the `0.60` admission floor. The
installer checks out the template-capable
[Protenix fork](https://github.com/cytokineking/Protenix/tree/d85b7baa597aaf002656fecd427523ba3abca8fa)
into a separate Python environment and sets `PROTENIX_DEVICE=mps` for native
FP32 Metal execution with two-template support.

## Reproducing verification checks

Run the CPU-vs-MPS gradient parity and end-to-end design checks from the
repository root:

```bash
python scripts/validate_mps_gradients.py prepare --out gpu_runs/gradient
python scripts/validate_mps_gradients.py run cpu --out gpu_runs/gradient
python scripts/validate_mps_gradients.py run mps --out gpu_runs/gradient
python scripts/validate_mps_gradients.py compare --out gpu_runs/gradient

python scripts/run_mps_benchmark.py example_configs/apple/pdl1-vhh.yaml \
  --esm-repo "$ESM_REPO" --out gpu_runs/apple-benchmark \
  --measurements gpu_runs/apple-measurements.json
```

Archived reference records live under `guide/benchmarks/apple/`:
[gradient-comparison.json](benchmarks/apple/gradient-comparison.json),
[chunked-gradient-comparison.json](benchmarks/apple/chunked-gradient-comparison.json),
[m5-max-design.json](benchmarks/apple/m5-max-design.json),
[m5-max-protenix-v2.json](benchmarks/apple/m5-max-protenix-v2.json), and
[protenix-cpu-comparison.json](benchmarks/apple/protenix-cpu-comparison.json).
