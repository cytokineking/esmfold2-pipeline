# Machine Image Build and Qualification

[← Back to README](../../README.md) · [Documentation index](../../guide/README.md)

`bootstrap-image.sh` builds a reproducible ESMFold2-pipeline installation on a
fresh Ubuntu 22.04 or 24.04 NVIDIA GPU host (run as `root`). By default, it
installs:

- a pinned `esmfold2-pipeline` revision and Biohub ESM checkout;
- `ariax-formers` and CUDA-matched `xformers` / `cuequivariance`;
- the default **Mol-1 validator** (`cf-af3` compiled across target CUDA SM
  architectures plus verified `mol1.int8.bin.zst` weights);
- the selected ESMFold2 checkpoints and cached Chemical Component Dictionary
  (`ccd.pkl`) for offline Hugging Face execution (`HF_HUB_OFFLINE=1`); and
- operational utilities (`cuobjdump`, `curl`, `flock`, `lsof`, `pigz`,
  `rclone`, `sqlite3`, `tmux`).

**Protenix V2 and HMMER are off by default.** Set
`ESMFOLD2_IMAGE_INSTALL_PROTENIX=1` to opt in to Protenix V2, its verified
checkpoint, and `hmmer`.

## Bootstrap configuration

Set `ESMFOLD2_PIPELINE_REF` to an immutable commit before capturing a reusable
image. Optional environment inputs:

| Variable | Default | Purpose |
| --- | --- | --- |
| `ESMFOLD2_PIPELINE_REF` | `origin/main` | Git commit or ref to check out into `/opt/esmfold2-pipeline`. |
| `ESMFOLD2_IMAGE_CUDA_VERSION` | `12.8` | `12.8` (`cu128` + `cu12`, driver `>= 570`) or `13.0` (`cu130` + `cu13`, driver `>= 580`). |
| `ESMFOLD2_PRELOAD_MODELS` | `fast` | Comma- or space-separated ESMFold2 model aliases to preload. |
| `ESMFOLD2_ARIAX_FORMERS_SOURCE` | installer default (`cytokineking/ariax-formers`) | Override `ariax-formers` package spec or local path. |
| `ESMFOLD2_IMAGE_INSTALL_MOL1` | `1` | `1` installs `cf-af3` + `mol1.int8.bin.zst`; `0` skips Mol-1. |
| `ESMFOLD2_MOL1_WEIGHTS_DIR` | `/opt/esmfold2/localfold` | Destination directory for `mol1.int8.bin.zst`. |
| `ESMFOLD2_MOL1_CUDA_ARCHS` | `70 80 86 89 90 100 120` (CUDA 12.8) / `80 86 89 90 100 120` (CUDA 13.0) | Target CUDA SM architectures compiled into `cf-af3`. |
| `ESMFOLD2_IMAGE_INSTALL_PROTENIX` | `0` | Set `1` to include optional Protenix V2 (`protenix-venv`, `protenix-v2.pt`, `abnumber`, `anarcii`, and `hmmer`). |
| `ESMFOLD2_IMAGE_DISK_GB` | unset | Declared provisioned disk size recorded in the manifest. |
| `ESMFOLD2_IMAGE_MIN_ROOT_GB` | unset | Minimum measured root filesystem floor (GiB). |
| `ESMFOLD2_IMAGE_CLEAN_USER_CACHES` | `0` | Set `1` to purge duplicate caches from non-root home directories. |

Bootstrap removes the opposite CUDA development profile (`12.8` vs `13.0`) so
compiler, PyTorch, and cuEquivariance backends match cleanly.

## Image evidence manifests

Bootstrap writes a sanitized evidence bundle under `/etc/esmfold2-pipeline`:

- `esmfold2-pipeline-image.json` (`schema_version: 2`): source revisions,
  `ariax_formers_version`, `mol1_installed` / `mol1_weights_sha256` /
  `cf_af3_sha256`, `protenix_installed` / `protenix_checkpoint_sha256`, CUDA
  contract, preloaded models, disk metrics, utilities, and manifest hashes.
- `esmfold2-pipeline-sbom.json`: sanitized Python package names and versions
  (no source URLs or editable paths).
- `esmfold2-os-packages.txt`: installed Debian package inventory.
- `esmfold2-models.sha256`: SHA-256 checksums for every preloaded Hugging Face
  model blob.

## Qualification

Run `qualify-image.sh --full` before capturing a reusable image:

```bash
bash deploy/image/qualify-image.sh --full
```

Qualification verifies:

1. Offline mode (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), single coherent
   CUDA toolchain/PyTorch/cuEquivariance contract, and `schema_version == 2`
   manifest integrity.
2. Exact hashes for SBOM, OS packages, `uv.lock`, `bootstrap-image.sh`, all
   preloaded model blobs, `ariax-formers`, Mol-1 (`cf-af3`,
   `mol1.int8.bin.zst`, `check-mol1`, `mol1_tpu` module), and optional Protenix
   V2 when `protenix_installed` is true.
3. Offline Chemical Component Dictionary (`load_ccd()`), SQLite backup
   integrity, hidden-path archive exclusion, and a real ESMFold2 GPU smoke
   (`plan-gpu-smoke` + `run-gpu-smoke`).
4. With `--full`: end-to-end template-enabled validation smokes across all
   three modalities (`miniprotein`, `vhh`, `scfv`) using Mol-1 by default (or
   Protenix V2 when Mol-1 is disabled and Protenix is installed). When Protenix
   is installed, qualification also verifies its compiled CUDA extension
   links against the matching `libcudart` and includes both `sm_100` and
   `sm_120`.

Optional qualification inputs:

- `ESMFOLD2_QUALIFICATION_OUTPUT_ROOT`: local evidence/output directory
  (default: `/root/esmfold2-image-qualification`).
- `ESMFOLD2_QUALIFICATION_MIN_GPU_MEMORY_MIB`: enforce a minimum GPU memory
  size across all visible GPUs.
- `ESMFOLD2_QUALIFICATION_REMOTE`: rclone destination for a temporary,
  auto-cleaned object-storage round-trip test.

Results are written to `${ESMFOLD2_QUALIFICATION_OUTPUT_ROOT}/qualification.json`
and `/etc/esmfold2-pipeline/esmfold2-pipeline-qualification.json`
(`schema_version: 2`). Promote an image only when `passed: true`. Keep storage
credentials out of captured images.
