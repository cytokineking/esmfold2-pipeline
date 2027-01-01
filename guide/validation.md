# Structural Validation (Mol-1 Default, Optional Protenix V2)

[← Back to README](../README.md) · [Documentation index](README.md)

Post-critic validation re-folds selected binder designs with an independent
structure predictor and gates hits on both interface confidence and 3D pose
agreement against the ESMFold2 complex.

## Default validator: Mol-1

**Mol-1** (`mol-1`) is the default validator for **miniprotein, VHH, and scFv**
campaigns:

- **Native backends:** executes `cf-af3 --model=mol1` on NVIDIA CUDA and Apple
  Silicon Metal, and the vendored JAX/Pallas Mosaic engine
  (`esmfold2_pipeline.validation.mol1_tpu`) on Google Cloud TPU (`v5e`, `v6e`,
  `v5p`).
- **Minimal dependencies:** requires only `cf-af3` and quantized weights
  (`mol1.int8.bin.zst`), both installed by default via `./install.sh`,
  `./install-macos.sh`, or `bash scripts/install_mol1.sh`. It does **not**
  require `hmmer`, `abnumber`, or `anarcii`.
- **Binary and weight discovery:** `CF_AF3_BIN` overrides `cf-af3` lookup
  (auto-detected at `<repo>/.esmfold2-tools/cf-af3`, `<venv>/tools/cf-af3`,
  `PATH`, `/opt/colabfold-cuda/cf-af3`, or `/opt/colabfold-metal/cf-af3`);
  `LOCALFOLD_WEIGHTS_DIR` locates `mol1.int8.bin.zst` (default:
  `~/.cache/localfold/af3am-mol1` or `~/.cache/localfold`).
- **Default sampling parameters:** `seeds: [101]`, `samples: 5`, `recycles: 19`,
  `steps: 200`, `batch_size: 4`, `timeout_seconds: 900`.
- **Target-only cached ColabFold MSAs + single-sequence binder A3Ms:** target
  chains reuse SHA-256-cached MSAs under `validation/mol_1/msa_cache/`
  (fetched once per unique target sequence from `https://api.colabfold.com`, or
  supplied locally via `--target-msa-dir` / `--target-msa-map-csv`). Binder
  sequences are never sent to external MSA servers and always receive a
  single-sequence A3M.
- **Slot-0 / Slot-1 structural templates:** when `use_template` is `auto` or
  `true`:
  - **Slot-0** injects the normalized multichain target structure
    (`target/normalized_target.cif`) across all target chains.
  - **Slot-1** injects the antibody framework template for VHH and scFv
    designs — bundled framework CIFs (already CDR-stripped) or custom framework
    CIFs automatically CDR-stripped before featurization.
- **Exact logical scoring:** the TPU backend emits `<stem>_logical_scores.npz`
  alongside standard confidence JSON so `esmfold2_pipeline.validation.mol1`
  computes unrounded binder-target `logical_iptm` and `logical_ipsae` directly
  from the expected-TM and PAE matrices.

Verify the Mol-1 installation and run standalone validation:

```bash
uv run esmfold2-pipeline check-mol1

uv run esmfold2-pipeline validate /path/to/runs/my-campaign-n100 \
  --validate-top-k 100 \
  --min-esm-iptm 0.60 \
  --min-validation-iptm 0.60 \
  --gpus 0-3
```

## Interface pose gating (`interface_v1`)

Mol-1 enables `interface_v1` pose gating by default (`--no-pose-gate` to
disable). Each predicted complex is compared against the ESMFold2 design
complex using symmetry-aware multichain matching and Kabsch alignment on the
interface epitope backbone (`N`, `CA`, `C`, `O`):

| Metric | Default threshold | Definition |
| --- | --- | --- |
| `ib_rmsd` | `<= 2.5` Å (`--max-ib-rmsd`) | Binder interface backbone RMSD after epitope alignment. |
| `epitope_rmsd` | `<= 2.5` Å (`--max-epitope-rmsd`) | Target epitope backbone RMSD over interface residues (`< 10.0` Å). |
| `fnat` | `>= 0.50` (`--min-fnat`) | Fraction of native heavy-atom interface contacts (`< 5.0` Å) preserved. |

Each task and sample receives a `pose_status` (`ok`, `pose_mismatch`, `clash`,
`unverified_pose`, or `failed`) and a `rejection_reason` when rejected. A
design passes Mol-1 validation only when both confidence floors and the pose
gate pass (with `pose_status: ok`).

## Optional additional evaluator: Protenix V2

**Protenix V2** (`protenix-v2`, using the template-capable
[`cytokineking/Protenix`](https://github.com/cytokineking/Protenix) fork) is an
optional additional evaluator — off by default in both installers:

- **Install:** `./install.sh --with-protenix` on Linux/CUDA (adds the separate
  `protenix-venv`, `protenix-v2.pt`, `abnumber`, `anarcii`, and HMMER), or
  `./install-macos.sh --protenix-data DIR` on Apple Silicon.
- **Run alongside Mol-1 (dual evaluator):** pass `--protenix` to `launch` or
  `validate`, or set `validation.protenix.enabled: true` (or
  `validation.additional_models: [protenix-v2]`) in YAML. Mol-1 runs as primary
  evaluator (`validation/mol_1/`) and Protenix V2 runs into
  `validation/protenix_v2/`; `analyze` attaches Protenix metrics as
  `secondary_validator_*` columns alongside the primary Mol-1 consensus rank.
- **Run Protenix-only:** pass `--validate-model protenix-v2` (or
  `--model protenix-v2` on `validate*`), or set `validation.model: protenix-v2`
  in YAML.
- **Protenix scFv restriction:** Protenix V2 supports miniprotein, VHH, and
  built-in scFv campaigns with bundled structural framework templates (set
  `validation.msa.binder: none` when combining target MSAs with scFv). Custom
  scFv frameworks without bundled templates and scFv binder MSAs are restricted
  to Mol-1.

```bash
# Dual evaluator (Mol-1 + Protenix V2)
uv run esmfold2-pipeline validate /path/to/runs/my-campaign-n100 \
  --protenix \
  --validate-top-k 100 \
  --gpus 0-3

# Protenix V2 only
uv run esmfold2-pipeline validate /path/to/runs/my-campaign-n100 \
  --model protenix-v2 \
  --validate-top-k 100 \
  --min-esm-iptm 0.70 \
  --min-validation-iptm 0.75 \
  --gpus 0-3
```

## Admission floors and MSA throttling

- During `launch`, both ESMFold2 ipTM admission and validator ipTM pass floors
  default to `0.60` (`--min-iptm 0` disables both; on standalone `validate`,
  control them independently with `--min-esm-iptm` and
  `--min-validation-iptm`).
- Target MSA server or local path settings infer `use_msa: true` unless
  `use_msa: false` is set explicitly.
- When Protenix V2 is configured in `launch`, one background MSA prefetch worker
  starts automatically (`--validation-msa-workers 0` to disable) behind the
  shared campaign-wide `--msa-max-requests-per-minute` throttle (default `5`).
  Mol-1-only campaigns resolve and cache target-only MSAs directly without
  spawning Protenix MSA prefetch workers.

## Final consensus ranking

ESMFold2 ipTM (`selection_rank` / `esmfold2_rank`) decides which designs enter
validation. After validation, `analyze` computes `final_rank` (`rank`) using
the deterministic order: completed status, eligibility, validator pass,
`final_score`, lower RMSD, `evaluator_score`, and ESMFold2 ipTM.

Confidence scoring is shared across both modes (falling back to
`evaluator_score = validator_iptm` if ipSAE is absent and not required):

```text
evaluator_score  = sqrt(validator_iptm * validator_ipsae)
confidence_score = esmfold2_iptm^0.50 * validator_iptm^0.25 * validator_ipsae^0.25
final_score      = confidence_score^(1 - rmsd_weight) * agreement_score^rmsd_weight
```

Agreement scoring adapts automatically under `analysis.ranking.mode: auto`:

- **`consensus_v2` (default for Mol-1 / `interface_v1`):**
  ```text
  agreement_score = (
      exp(-0.5 * (ib_rmsd / scale)^2)
    * exp(-0.5 * (epitope_rmsd / scale)^2)
    * fnat
  )^(1/3)
  ```
  Eligibility requires `pose_status == ok` (no `pose_mismatch`, `clash`,
  `unverified_pose`, or `failed`), validator pass, valid confidence metrics,
  and `ib_rmsd <= max_binder_rmsd_angstrom` (default `2.5` Å; `scale` matches
  this limit or defaults to `2.5` Å when gated off).
- **`consensus` (Protenix-only campaigns):**
  ```text
  agreement_score = exp(-0.5 * (binder_ca_rmsd / scale)^2)
  ```
  Eligibility requires validator pass, valid confidence metrics, and
  target-aligned binder Cα RMSD `<= max_binder_rmsd_angstrom` (default `2.5` Å).

Rank column semantics:

- `selection_rank` (`esmfold2_rank` in `combined_ranking.csv`): ESMFold2
  pre-validation rank.
- `validator_rank`: evaluator-only confidence rank across completed rows.
- `final_rank` (`rank`): post-validation consensus rank used to prefix paired
  structures in `ranked_results/top_ranked/`.
- `validation_rank`: validator-local order inside
  `validation/{model}/validation_results.csv`.

Rerank completed campaigns with updated thresholds without refolding:

```bash
uv run esmfold2-pipeline analyze /path/to/campaign \
  --top-k 100 \
  --max-binder-rmsd-angstrom 2.5 \
  --rmsd-weight 0.10
```

## Cold starts, retries, and batching

Validation attempts are durable and generation-fenced in SQLite schema v6:
failed or timed-out subprocesses return tasks to `pending` while retry budget
remains (`max_attempts: 3`), and stale workers cannot overwrite reclaimed
leases.

- **Mol-1:** `cf-af3` loads quantized int8 weights directly without JIT CUDA
  compilation and batches `--mol1-batch-size` tasks per invocation (default `4`).
  On Cloud TPU, `--batch` keeps weights HBM-resident and caches XLA executables
  per input shape under `JAX_COMPILATION_CACHE_DIR`
  (`$HOME/.cache/esmfold2/mol1_tpu_xla`).
- **Protenix V2:** batches `--validation-batch-size` tasks per invocation
  (default `10`, auto-shrinking across workers on multi-GPU); the first run on
  a fresh host compiles its fused CUDA layer-norm extension before emitting
  structures.

## Lower-level lifecycle

```bash
uv run esmfold2-pipeline validate-plan /path/to/runs/my-campaign-n100 \
  --validate-top-k 100 \
  --min-esm-iptm 0.60 \
  --min-validation-iptm 0.60

# Required only when running optional Protenix V2 with server/VHH MSAs
uv run esmfold2-pipeline validate-msa-plan /path/to/runs/my-campaign-n100
uv run esmfold2-pipeline validate-msa-run /path/to/runs/my-campaign-n100
uv run esmfold2-pipeline validate-msa-retry /path/to/runs/my-campaign-n100

uv run esmfold2-pipeline validate-run-multi /path/to/runs/my-campaign-n100 --gpus 0-3
uv run esmfold2-pipeline validate-report /path/to/runs/my-campaign-n100
uv run esmfold2-pipeline analyze /path/to/runs/my-campaign-n100
```

Outputs land under `validation/mol_1/` (and `validation/protenix_v2/` when
Protenix is run) plus `ranked_results/`. See [Output layout](outputs.md).
