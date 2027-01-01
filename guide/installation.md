# Installation & Requirements

[← Back to README](../README.md) · [Documentation index](README.md)

## Requirements

### Linux / NVIDIA CUDA

- **GPU:** CUDA-capable NVIDIA GPU; 80 GB VRAM recommended (tested on A100 80 GB,
  H100 80 GB, H200, RTX PRO 6000 Blackwell, B200, and B300). Multi-GPU execution
  runs one worker process per GPU.
- **CUDA & software:** Linux host with `git`, `g++`, CUDA 12.8+ toolkit
  (`nvcc`, `cublas_v2.h`, `libcublas`, `libcublasLt` for building `cf-af3`), and
  Python 3.12 (installed automatically by `uv`). Blackwell GPUs require CUDA
  12.8+. Both CUDA 12.8 (`cu128`, default) and CUDA 13.0 (`cu130`) are supported
  via `ESMFOLD2_TORCH_BACKEND`.
- **Disk:** Plan for at least 50 GB free before campaign outputs (roughly 26 GB
  for preloaded `cutoff2025` + `fast-cutoff2025` Hugging Face checkpoints,
  5.5 GB for the checkout and virtual environment, and ~0.5 GB for Mol-1 int8
  weights).

### Apple Silicon

Native arm64 macOS with `git`, `uv`, Xcode Command Line Tools (for compiling
`cf-af3` Metal), and ~25 GB free for the first-use Hugging Face checkpoint
cache. See [Apple Silicon](#apple-silicon) below and the
[Apple Silicon guide](apple-silicon.md).

### Google Cloud TPU

Cloud TPU VM (`v5e`, `v6e`, or `v5p`) with Python 3.12, `git`, `g++`, and JAX
with TPU support (`mol1_tpu` runs Mol-1 validation natively on TPU). See
[Google Cloud TPU](#google-cloud-tpu).

## Linux / CUDA

Clone the repository and run the installer:

```bash
git clone https://github.com/cytokineking/esmfold2-pipeline.git
cd esmfold2-pipeline
./install.sh
source "$HOME/esmfold2/env.sh"
```

By default, `./install.sh` installs into `$HOME/esmfold2` (without touching
system Python) and sets up:

1. `uv`, Python 3.12, a pinned [Biohub ESM](https://github.com/Biohub/esm)
   checkout, and the qualified ESM Transformers runtime.
2. Default ESMFold2 accelerator packages (`xformers` and `cuequivariance`
   `cu12`/`cu13`) plus **`ariax-formers`** for fused attention and
   triangle kernels.
3. The default **Mol-1 validator** (`cf-af3` compiled via
   `scripts/install_mol1.sh` into `.esmfold2-tools/cf-af3` and quantized weights
   `mol1.int8.bin.zst` in `~/.cache/localfold`).
4. Preloaded ESMFold2 checkpoints (`cutoff2025` and `fast-cutoff2025`).
5. `$HOME/esmfold2/env.sh` exporting `ESM_REPO`, `ESMFOLD2_PIPELINE_DIR`,
   `CF_AF3_BIN`, and `LOCALFOLD_WEIGHTS_DIR`.

Default installs do **not** install Protenix V2, system HMMER, `abnumber`, or
`anarcii`; Mol-1 validates miniprotein, VHH, and scFv campaigns without them.

### Installer options

```bash
./install.sh --prefix /opt/esmfold2
./install.sh --esm-repo /path/to/existing/esm --esm-ref main
./install.sh --preload-models cutoff2025,fast-cutoff2025
./install.sh --skip-model-preload
./install.sh --ariax-formers-source /path/to/ariax-formers
./install.sh --no-ariax-formers
./install.sh --no-accelerators
./install.sh --no-mol1
./install.sh --mol1-weights-dir /shared/localfold
./install.sh --skip-mol1-weights
./install.sh --mol1-ref <git-ref>
./install.sh --mol1-expected-sha256 <sha256>
./install.sh --mol1-archs "80 89 90 120"   # required on GPU-less build nodes
./install.sh --with-protenix               # opt in to Protenix V2 + HMMER/abnumber/anarcii
./install.sh --no-check
```

Key environment overrides:

| Variable | Effect |
| --- | --- |
| `ESMFOLD2_TORCH_BACKEND` | `cu128` (default) or `cu130` (selects matching `cuequivariance-ops-torch-cu12`/`cu13`). |
| `ESMFOLD2_INSTALL_ARIAX_FORMERS=0` | Same as `--no-ariax-formers` (uses cuEquivariance/stock fallback). |
| `ESMFOLD2_INSTALL_MOL1=0` | Same as `--no-mol1`. |
| `ESMFOLD2_INSTALL_PROTENIX=1` | Same as `--with-protenix`. |
| `ESMFOLD2_ACCELERATOR_SPECS` | Override default `xformers` + `cuequivariance` wheel specs. |
| `ESMFOLD2_TOOLS_DIR` | Directory where `cf-af3` is installed (default: `<repo>/.esmfold2-tools`). |
| `LOCALFOLD_WEIGHTS_DIR` | Directory containing `mol1.int8.bin.zst` (default: `~/.cache/localfold`). |

### Model preload and Hugging Face Xet

Preloading `cutoff2025` and `fast-cutoff2025` moves checkpoint downloads into
setup time. Pass `--skip-model-preload` to defer downloads until first run.

Model preflight and run commands set `HF_HUB_DISABLE_XET=1` by default to avoid
stalled transfers on large checkpoints. Pass `--enable-hf-xet` on CLI commands
to re-enable Xet.

### Design backend

The default backend (`ESMFOLD2_PIPELINE_DESIGN_BACKEND=local`) runs the
pipeline's local design loop over ESM-owned runtime APIs. Set
`ESMFOLD2_PIPELINE_DESIGN_BACKEND=tutorial` only if you need to reproduce the
legacy cookbook tutorial loop.

## Apple Silicon

```bash
./install-macos.sh
source "$HOME/esmfold2-mac/env.sh"
esmfold2-pipeline check-env --esm-repo "$ESM_REPO" --local-runtime
esmfold2-pipeline check-mol1
```

`./install-macos.sh` installs Python 3.12 with PyTorch/MPS into
`$HOME/esmfold2-mac`, installs `ariax-formers` best-effort, builds
the Metal `cf-af3` binary and downloads `mol1.int8.bin.zst`, and writes
`$HOME/esmfold2-mac/env.sh`. Common flags:

- `--prefix DIR` — custom install root
- `--no-ariax-formers` / `--ariax-formers-source SPEC`
- `--no-mol1`, `--mol1-weights-dir DIR`, `--skip-mol1-weights`, `--mol1-ref REF`
- `--protenix-data DIR` — opt in to Protenix V2 using a local data root
  containing `checkpoint/protenix-v2.pt`

See the [Apple Silicon guide](apple-silicon.md) for memory tuning and Metal
Mol-1 details.

## Google Cloud TPU

On Cloud TPU VMs (`v5e`, `v6e`, `v5p`), `scripts/install_mol1.sh` builds CPU
`af3-featurise` from `sokrypton/colabfold-cpp`, fetches `mol1.int8.bin.zst`, and
installs a drop-in `cf-af3` wrapper backed by vendored JAX + Pallas Mosaic
(`esmfold2_pipeline.validation.mol1_tpu`):

```bash
bash scripts/install_mol1.sh --tpu --python=/path/to/tpu-venv/bin/python
```

Cloud TPU hosts are auto-detected via `/dev/accel0`, TPU environment variables,
or VFIO vendor `0x1ae0`; `--tpu` forces the TPU backend explicitly. The wrapper
defaults `JAX_COMPILATION_CACHE_DIR` to `$HOME/.cache/esmfold2/mol1_tpu_xla`
so compiled XLA executables persist across runs.

## Optional Protenix V2

Protenix V2 (`protenix-v2`) is an optional additional evaluator (off by
default):

```bash
# Linux / CUDA
./install.sh --with-protenix

# Optional overrides
./install.sh --with-protenix \
  --protenix-checkpoint-dir /shared/protenix-checkpoints \
  --skip-protenix-checkpoint-download
```

`--with-protenix` creates a separate `$PREFIX/protenix-venv`, installs the
template-capable [`cytokineking/Protenix`](https://github.com/cytokineking/Protenix)
fork (with workstation Blackwell `sm_120` extension support), downloads and
SHA-256-verifies `protenix-v2.pt` into `$PREFIX/protenix-checkpoints`, installs
`abnumber`, `anarcii`, and system `hmmer` (for VHH binder MSAs; skip system
HMMER with `--no-hmmer`), and exports `PROTENIX_PYTHON` and
`PROTENIX_CHECKPOINT_DIR` in `env.sh`. `--no-protenix` remains accepted for
script compatibility.

On Apple Silicon, pass `--protenix-data /path/to/protenix-data` to
`./install-macos.sh`.

## Verification

Run the read-only preflight commands after sourcing `env.sh`:

```bash
# ESM, Torch, CUDA/MPS, and local runtime APIs
uv run esmfold2-pipeline check-env --esm-repo "$ESM_REPO"

# Default Mol-1 validator (cf-af3 binary, weights, device visibility)
uv run esmfold2-pipeline check-mol1
uv run esmfold2-pipeline check-mol1 --verify-sha256

# Generic validation env check (defaults to Mol-1; checks Protenix with --model protenix-v2)
uv run esmfold2-pipeline validate-check-env

# Optional Protenix V2 check (when installed via --with-protenix or --protenix-data)
uv run esmfold2-pipeline check-protenix
```
