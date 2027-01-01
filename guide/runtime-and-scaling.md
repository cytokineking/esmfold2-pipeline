# Runtime & Scaling

[← Back to README](../README.md) · [Documentation index](README.md)

## Multi-GPU and Cloud TPU scaling

- **Multi-GPU design and validation:** pass `--gpus all` (or explicit IDs/ranges
  such as `--gpus 0-3`) to `launch`, `run-multi`, `validate`, or
  `validate-run-multi`. The supervisor spawns one isolated worker per GPU
  (`CUDA_VISIBLE_DEVICES=<id>`). Workers claim pending items from SQLite
  concurrently, refresh heartbeats every `30` s, and reclaim abandoned work
  automatically on resume.
- **Multi-GPU validation batching:** Protenix `validation_batch_size` (default
  `10`) automatically shrinks on small multi-GPU pools so every worker stays
  busy; Mol-1 defaults to `--mol1-batch-size 4`.
- **Google Cloud TPU validation (`mol1_tpu`):** on Cloud TPU VMs (`v5e`, `v6e`,
  `v5p`), `validate-run-multi --gpus 0-3` isolates each worker to one TPU chip
  via `TPU_VISIBLE_CHIPS`, `TPU_CHIPS_PER_HOST_BOUNDS=1,1,1`, and
  `TPU_HOST_BOUNDS=1,1,1`. The `cf-af3` TPU wrapper keeps Mol-1 weights
  resident in HBM across `--batch` items and caches compiled XLA executables per
  input shape under `JAX_COMPILATION_CACHE_DIR` (default:
  `$HOME/.cache/esmfold2/mol1_tpu_xla`).

## Kernel backends and `ariax-formers`

`ariax-formers` is installed and **enabled by default** (opt-out) on
Linux/CUDA and best-effort on Apple Silicon. Opt out at install time with
`--no-ariax-formers`, or at runtime with `--no-ariax-formers`, `AFM_DISABLE=1`,
or `--kernel-backend cuequivariance|stock` (YAML `campaign.kernel_backend` or
`ESMFOLD2_KERNEL_BACKEND`):

| Setting | Behavior |
| --- | --- |
| `ariax` (default; alias `ariax_formers` / `auto`) | Active by default for `folding_trunk`, inference heads, and `ESMC-6B` `TransformerStack` patching (clears cuEquivariance on converted trunks and yields Tier-2 `.pth` auto-hooks via `__ariax_formers_explicit_api_targets__` + active-plugin unpatch). Falls back with a warning if unavailable. |
| `cuequivariance` | Opts out of `ariax-formers` and uses ESMFold2's cuEquivariance backend on CUDA. |
| `stock` | Opts out of `ariax-formers` and uses stock PyTorch kernels. |

Pass `--no-ariax-formers` or set `AFM_DISABLE=1` to opt out of `ariax-formers`
globally (falling back silently to `cuequivariance` on CUDA or `stock` on
MPS/CPU). When `ariax-formers` is active by default, any unintentional fallback
or partial module activation logs a warning so degraded runs are visible.

### Measured performance (NVIDIA H200)

Measured end-to-end on a single **NVIDIA H200 (141 GB)** (CUDA 12.8, PyTorch
2.11, `cuequivariance 0.10.0`, `ariax-formers 1.1.1`,
`ESMFold2-Experimental-Cutoff2025`, `150` steps, `B=1`; steady-state mean over
seeds `1–2` after seed-0 compilation warmup):

| Workload & configuration | Steady-state time | Speedup vs baseline | Peak allocated VRAM |
| --- | --- | --- | --- |
| Miniprotein (`PD-L1` 115 aa + 80 aa) — baseline (`v1.1.0`, cuEquivariance) | `230.9 s / design` | `1.00×` | `52.4 GiB` |
| Miniprotein (`PD-L1` 115 aa + 80 aa) — optimized + cuEquivariance (`AFM_DISABLE=1`) | `221.1 s / design` | `1.04×` | `22.6 GiB` (`-56.9%`) |
| Miniprotein (`PD-L1` 115 aa + 80 aa) — optimized + `ariax-formers` (default) | **`91.3 s / design`** | **`2.53×`** | `39.9 GiB` (`-23.9%`) |
| VHH (`PD-L1` 115 aa + caplacizumab 123–131 aa) — baseline (`v1.1.0`, cuEquivariance) | `246.3 s / design` | `1.00×` | `53.9 GiB` |
| VHH (`PD-L1` 115 aa + caplacizumab 123–131 aa) — optimized + `ariax-formers` (default) | **`120.2 s / design`** | **`2.05×`** | `44.0 GiB` (`-18.5%`) |
| Mol-1 validation (`cf-af3 --model=mol1`, 5 samples / 19 recycles / 200 steps, `batch_size=1`) | **`3.0 s` (miniprotein) / `3.7 s` (VHH)** | — | — |

### Precision policy

- **CUDA:** BF16 for ESMC and the folding trunk, with FP32 loss reductions.
  Set `ESMFOLD2_ALLOW_FP8=1` to opt into FP8 where supported by `ariax-formers`.
- **Apple Silicon MPS:** FP32 ESMC by default (`ESMFOLD2_MPS_ESMC_DTYPE=fp32`,
  with `bf16` or `auto` opt-in), FP32 folding trunk and loss reductions.
- **Cloud TPU:** BF16 pair/matmul compute with FP32 residuals (`cf-af3 --f32`
  forces full FP32).

## Design-loop optimizations

The local design loop (`ESMFOLD2_PIPELINE_DESIGN_BACKEND=local`, default)
applies these optimizations automatically:

- **`FoldOutputMode.DISTOGRAM`:** skips diffusion sampling and confidence heads
  during high-temperature design steps (`steps 0..129` of `150`, whenever
  temperature `>= 0.05`), running full structure/confidence passes only during
  the low-temperature tail (`steps 130..149`) and final critic evaluation.
- **Target template-bias & static feature caches:** `TemplateBiasCache` and
  `StaticTargetFeatureCache` cache target distogram pair biases, static token
  tensors, and prepared features across optimization steps and shards.
- **Split target/binder ESMC encoder cache:** `TargetBinderESMCEncoderCache`
  exploits chain-isolated ESMC attention to encode fixed target chains once and
  memoize unchanged binder argmax sequences across steps.
- **Shared ESMC/ESMFold2 residency:** reuses one resident ESMC-6B model across
  ESMFold2 conditioning and masked language-model loss. On CUDA GPUs with
  `>= 32 GiB` VRAM, ESMC stays resident on GPU (`resident`); on `<= 24 GiB`
  GPUs, weights stage at phase boundaries (`staged`). Override with
  `ESMFOLD2_ESMC_RESIDENCY=auto|resident|staged`.
- **Batched PLM and `topk` losses:** `compute_esmc_pseudoperplexity_nll`
  flattens `B > 1` batches and restricts `lm_head` to masked tokens; contact
  and hotspot losses use `topk` rather than full sorts.
- **Design trajectory batching:** configure `--design-batch-size N` /
  `campaign.design_batch_size` / `ESMFOLD2_DESIGN_BATCH_SIZE` to pack
  compatible trajectories into deterministic buckets (`B=1` default).
- **Trajectory harvesting:** set `campaign.harvest_extra_candidates: N` to
  retain up to N additional deduplicated sequences from the late confidence
  window (`steps 130..149`) alongside `trajectory_best` without extra gradient
  steps.
- **Early exit:** configure `--early-exit` / `campaign.early_exit_mode` /
  `ESMFOLD2_EARLY_EXIT_MODE` (`off`, `shadow`, `safe`, `balanced`). Default is
  `shadow`, which evaluates causal `distogram_iptm_proxy` checkpoints at steps
  `40, 75, 100, 125` and logs decisions to `logs/telemetry/<candidate_id>.jsonl`
  without stopping trajectories. `safe` and `balanced` stop trajectories at
  those checkpoints and automatically bypass whenever steps `!= 150`, custom
  loss weights are active, or `min_esm_iptm < 0.60`.
- **Lean checkpoints:** setting `ESMFOLD2_PIPELINE_CHECKPOINT_DIR` writes
  constant-size `lean_v2` `.pt` checkpoints per step alongside an append-only
  `.pt.telemetry.jsonl` log instead of serializing full trajectory histories.

## Memory tiers and inline validation

| Hardware tier | ESMC residency | Recommended design batch size | Notes |
| --- | --- | --- | --- |
| CUDA `>= 80 GiB` (A100 80 GB, H100, H200, RTX PRO 6000 Blackwell, B200, B300) | `resident` | `B=2` (up to `4` for `<= 256 aa`) | Recommended production tier for all modalities. |
| CUDA `48–63 GiB` | `resident` | `B=2` (`<= 256 aa`), `B=1` (`> 256 aa`) | Full resident execution; keep `B=1` for long complexes (`> 384 aa`). |
| CUDA `32–47 GiB` | `resident` | `B=1` | Keeps ESMC resident without per-step host swaps. |
| CUDA `<= 24 GiB` | `staged` | `B=1` | Stages ESMC at phase boundaries. |
| Apple Silicon `128 GiB` | `resident` | `B=2` (`<= 256 aa`), `B=1` (`> 256 aa`) | `85%` working-set cap, `16 GiB` OS reserve. |
| Apple Silicon `64 GiB` | `resident` | `B=2` (`<= 256 aa`), `B=1` (`> 256 aa`) | `85%` working-set cap, `16 GiB` OS reserve. |
| Apple Silicon `<= 48 GiB` | `resident` | `B=1` | `70%` cap (`32–63 GiB`) or `60%` cap (`< 32 GiB`), `8 GiB` OS reserve; set `ESMFOLD2_MPS_CHUNK_SIZE=64` for large targets. |

Inline Mol-1 execution requires a single worker plus live free memory
`>= 9 GiB` (no-MSA) or `>= 18 GiB` (target MSA), and `>= 64 GiB` total unified
memory on Apple Silicon. Multi-worker runs and Cloud TPUs (VFIO-exclusive chips)
always defer Mol-1 to dedicated post-worker validation execution.

## Phase profiling

Profile the eight design phases (`esmc_encode`, `template_bias`,
`trunk_forward`, `diffusion_and_confidence`, `plm_loss`, `structure_losses`,
`backward`, `optimizer_step`) with built-in numerical parity checks before
timing:

```bash
# Offline synthetic phase profiler (CPU, CUDA, or MPS)
uv run python scripts/benchmark_design_phases.py --device cuda --dtype bf16

# Write machine-readable JSON output
uv run python scripts/benchmark_design_phases.py \
  --device cpu --steps 4 --trials 2 --json-out /tmp/phase-bench.json
```

## Campaign scale and progression

Reference scale from the ESMFold2 binder-design preprint:

- **Production search:** `150` optimization steps; minibinders sampled over
  `60–200` residues (default pipeline range `65–150`).
- **Preprint pool sizes:** ~15,000–67,000 minibinder candidates and
  ~28,000–117,000 scFv candidates, selecting `84` designs per target/modality
  for experimental testing.
- **Minibinder pI filter:** `select` does not compute isoelectric point (pI);
  apply `pI > 6.0` externally on `esmfold2/metrics_all.csv` or
  `esmfold2/selected_designs.csv` when reproducing the preprint filter.

Recommended workflow progression:

1. **GPU smoke:** 1 design, `steps: 2`, `model: fast-cutoff2025`.
2. **Short pilot:** 3–10 designs, `steps: 20–60`, using `--max-shards`.
3. **Target pilot:** 20–100 designs, `steps: 150`, with Mol-1 validation to
   verify epitope contact and pose agreement.
4. **Production campaign:** hundreds to thousands of designs across `--gpus all`,
   exporting the top `84`–`100` consensus-ranked designs.
