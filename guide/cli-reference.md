# CLI Reference

[← Back to README](../README.md) · [Documentation index](README.md)

Invoke all commands as `uv run esmfold2-pipeline <command> ...` (or
`esmfold2-pipeline <command> ...` after activating the virtual environment).

## Start here: `launch`

`launch` runs the entire lifecycle in one command — validate config, plan
shards, design binders, fold with the ESMFold2 critic, aggregate metrics,
select and export the shortlist, and run structural validation and consensus
ranking when configured — on one GPU or across all visible GPUs (`--gpus all`).

From a YAML config:

```bash
uv run esmfold2-pipeline launch config.yaml --esm-repo "$ESM_REPO" --gpus all
```

Without YAML (the pipeline writes `config.yaml` and `resolved_config.yaml` into
`--out` before running):

```bash
uv run esmfold2-pipeline launch \
  --target-name demo_target \
  --target-sequence ACDEFGHIKLMNPQRSTVWY --scaffold miniprotein \
  --num-designs 100 --steps 150 --out runs/demo \
  --esm-repo "$ESM_REPO" --gpus all
```

Add `--validate-model mol-1` (or `--protenix` to run Protenix V2 alongside
Mol-1) on a no-YAML launch, or add a `validation:` block in YAML; see
[Structural validation](validation.md).

### Resuming a campaign

Point `launch` at the existing campaign directory or rerun the same matching
YAML config:

```bash
uv run esmfold2-pipeline launch runs/demo --esm-repo "$ESM_REPO" --gpus all
uv run esmfold2-pipeline launch config.yaml --esm-repo "$ESM_REPO" --gpus all
```

If a different config targets an existing campaign directory with
`campaign.sqlite`, `launch` rejects it instead of mixing runs. Resume mode
accepts runtime and post-processing flags (`--gpus`, `--gpu-id`, `--max-shards`,
`--max-designs`, `--skip-validation`, `--analysis-top-k`, `--kernel-backend`,
`--early-exit`, `--design-batch-size`), but not `--out` or YAML-free
target/scaffold flags.

## Core commands

`launch` orchestrates these commands automatically; invoke them individually
when you want to separate planning (e.g. on a login node) from GPU execution.

| Command | Purpose |
| --- | --- |
| `launch [config.yaml\|CAMPAIGN_DIR]` | End-to-end campaign runner and resumer (single- or multi-GPU). |
| `check config.yaml` | Validate a config (and optionally `--env` / `--models`) without creating campaign state. |
| `plan config.yaml` | Initialize `campaign.sqlite` and expand designs into deterministic shards. |
| `run CAMPAIGN_DIR` | Run pending design shards on one local GPU. |
| `run-multi CAMPAIGN_DIR --gpus ...` | Run pending design shards across multiple GPUs (one worker per GPU). |
| `status CAMPAIGN_DIR [--json]` | Reconcile SQLite state against artifacts and print progress (schema v1 JSON with `--json`). |
| `aggregate CAMPAIGN_DIR` | Write `esmfold2/metrics_all.csv` and refresh `esmfold2/campaign_summary.json`. |
| `select CAMPAIGN_DIR` | Deduplicate and rank completed designs into `esmfold2/selected_designs.csv`. |
| `export CAMPAIGN_DIR` | Copy selected PDBs and manifest into `esmfold2/selected_structures/`. |

Manual lifecycle example:

```bash
uv run esmfold2-pipeline check config.yaml --esm-repo "$ESM_REPO" --env --models --gpu-id 0
uv run esmfold2-pipeline plan config.yaml
uv run esmfold2-pipeline run-multi /path/to/runs/my-campaign --esm-repo "$ESM_REPO" --gpus 0-3
uv run esmfold2-pipeline status /path/to/runs/my-campaign
uv run esmfold2-pipeline aggregate /path/to/runs/my-campaign
uv run esmfold2-pipeline select /path/to/runs/my-campaign --max-designs 84
uv run esmfold2-pipeline export /path/to/runs/my-campaign
```

## Preflight and validation commands

| Command | Purpose |
| --- | --- |
| `check-env` | Verify ESM, Torch, CUDA/MPS, and local runtime APIs (`--no-tutorial`, `--local-runtime`, `--json`). |
| `check-models` | Load configured ESMFold2 + ESMC weights on a GPU (`--model`, `--inversion-model-name`, `--critic-name`, `--gpu-id`). |
| `check-mol1` | Verify default Mol-1 validator (`cf-af3` executable, `mol1.int8.bin.zst`, device/TPU visibility; `--verify-sha256`, `--json`). |
| `check-protenix` | Verify optional Protenix V2 runtime, checkpoint directory, and ipSAE script (`--json`). |
| `validate-check-env` | Verify validation dependencies; defaults to Mol-1 (pass `--model protenix-v2` or Protenix flags to check Protenix). |
| `validate-conditioning CONFIG` | Fold-only GPU check for target distogram conditioning. |
| `validate-plan CAMPAIGN_DIR` | Plan validation tasks from completed critic rows (defaults to `mol-1`; add `--protenix` or `--model protenix-v2`). |
| `validate-msa-plan CAMPAIGN_DIR` | Enqueue Protenix MSA prefetch jobs from completed critic rows. |
| `validate-msa-run CAMPAIGN_DIR` | Run rate-limited Protenix MSA prefetch jobs (`--max-jobs`, `--stale-timeout`). |
| `validate-msa-retry CAMPAIGN_DIR` | Reset failed Protenix MSA jobs to `pending` (`--msa-job-id`, `--candidate-id`, `--keep-attempt-count`). |
| `validate-run CAMPAIGN_DIR` | Run pending validation tasks on one GPU or TPU chip (defaults to Mol-1; `--mock` uses mock validator). |
| `validate-run-multi CAMPAIGN_DIR --gpus ...` | Run one validation worker per GPU or Cloud TPU chip. |
| `validate-report CAMPAIGN_DIR` | Write `validation_results.csv`, `structure_samples.csv`, and `validation_summary.json` under `validation/{model}/`. |
| `analyze CAMPAIGN_DIR` | Recompute final consensus ranking (`consensus_v2` / `consensus`) and copy eligible top-k paired structures under `ranked_results/` without refolding. |
| `validate CAMPAIGN_DIR` | End-to-end validation wrapper (optional Protenix MSA prefetch, `validate-plan`, `validate-run`/`validate-run-multi`, `validate-report`, `analyze`). |

See [Structural validation](validation.md) for the full Mol-1 and optional
Protenix V2 workflow.

## Useful flags

### General and runtime flags

| Command(s) | Flag | Default | Meaning |
| --- | --- | --- | --- |
| `launch`, `run`, `run-multi`, `check`, `check-env`, `check-models` | `--esm-repo PATH` | `$ESM_REPO` | Local Biohub ESM checkout. |
| `check`, `plan`, `launch` | `--out PATH` | YAML `output` | Campaign directory override (not valid for `launch CAMPAIGN_DIR`). |
| `launch`, `run-multi`, `validate`, `validate-run-multi` | `--gpus 0,1 \| 0-3 \| all` | single device (`run-multi` / `validate-run-multi` require it) | Comma-separated GPU IDs, inclusive ranges, `all`, or TPU chip indices on Cloud TPU. |
| `launch`, `run`, `check-models`, `check-mol1`, `check-protenix`, `validate`, `validate-run`, `validate-conditioning` | `--gpu-id ID` | default device | Target a single GPU or TPU chip (mutually exclusive with `--gpus`). |
| `check-models`, `launch` | `--model ALIAS_OR_NAME` | `cutoff2025` | ESMFold2 weights (`cutoff2025`, `fast-cutoff2025`, `experimental`, `fast`). |
| `launch`, `run`, `run-multi` | `--kernel-backend MODE` | `ariax` | Kernel backend (`ariax` / `ariax_formers` default, `auto`, `cuequivariance`, `stock`). |
| `launch`, `run`, `run-multi` | `--no-ariax-formers` | off | Opt out of default `ariax-formers` acceleration (falls back to `cuequivariance` on CUDA or `stock` PyTorch). |
| `launch`, `run`, `run-multi` | `--early-exit MODE` | `shadow` | Trajectory early exit: `off`, `shadow`, `safe`, `balanced`. |
| `launch`, `run`, `run-multi` | `--design-batch-size N` | `1` | Positive trajectory batch size. |
| `launch`, `run` | `--max-shards N` | all | Stop after N designs (useful for pilots). |
| `launch`, `run-multi` | `--max-shards-per-worker N` | all | Stop each worker after N designs. |
| `launch`, `run`, `run-multi`, `validate`, `validate-run`, `validate-run-multi` | `--heartbeat-interval SEC` | `30` | Heartbeat write interval for active workers. |
| `launch`, `run`, `run-multi`, `validate`, `validate-run-multi`, `validate-msa-run` | `--stale-timeout SEC` | `max(90, 3×heartbeat)` | Age after which an abandoned `running` task is reclaimed. |
| `launch`, `run`, `run-multi` | `--disable-local-runtime-cache` | off | Reload ESMFold2/ESMC models between shards instead of reusing resident weights. |
| `check`, `check-models`, `launch`, `run`, `run-multi`, `run-gpu-smoke` | `--enable-hf-xet` | off | Do not force `HF_HUB_DISABLE_XET=1` during model downloads. |

### `launch` YAML-free input flags

Used when running `launch` without a YAML file:

| Flag | Required | Default | Meaning |
| --- | --- | --- | --- |
| `--target-name NAME` | yes | — | Target/campaign display name. |
| `--target-sequence SEQ` | one target source | — | Single-chain target sequence. |
| `--target-structure PATH` | one target source | — | PDB/mmCIF target structure. |
| `--num-designs N` | yes | — | Total designs to generate. |
| `--scaffold miniprotein\|scfv\|vhh` | no | `miniprotein` | Binder scaffold. |
| `--frameworks NAME[,NAME] \| all` | no | all bundled (scFv/VHH) | Bundled antibody framework selection. |
| `--length 65-150` | no | `65-150` | Miniprotein length or range. |
| `--chains A,C` | no | all chains | Structure-target chains (`--chains A C` also accepted). |
| `--hotspot A:88,91` | no | none | Hotspot selector (repeatable). |
| `--steps N` | no | `150` | Optimization steps. |
| `--seed-start N` | no | `0` | First deterministic seed. |
| `--binder-target-contact-mode legacy\|mosaic_cdr` | no | `legacy` (miniprotein) / `mosaic_cdr` (scFv, VHH) | Contact loss mode. |
| `--mosaic-cdr-contact-weight X` | no | `0.5` | Mosaic CDR contact loss weight. |
| `--mosaic-cdr-contact-cutoff-angstrom A` | no | `22.0` | Mosaic CDR distogram contact cutoff. |
| `--mosaic-cdr-num-target-contacts N` | no | `3` | Target contacts averaged per CDR residue. |
| `--mosaic-framework-contact-penalty-weight X` | no | `0.0` | Optional framework-to-target penalty weight. |
| `--mosaic-framework-contact-penalty-scope auto\|hotspot\|target_all` | no | `auto` | Target scope for framework penalty. |

### Selection, export, and validation flags

| Command(s) | Flag | Default | Meaning |
| --- | --- | --- | --- |
| `launch`, `select` | `--max-designs N` | `100` | Maximum designs in `esmfold2/selected_designs.csv`. |
| `launch`, `select` | `--min-iptm X` | `0.6` | Minimum ESMFold2 ipTM floor (`0` disables; also seeds validation floor during `launch`). |
| `launch`, `select`, `validate-plan`, `validate` | `--require-hotspot-contact auto\|always\|never` | `auto` | Hotspot-contact gating mode. |
| `launch` | `--skip-export` | off | Skip copying selected ESMFold2 structures. |
| `launch` | `--skip-validation` | off | Skip validation even if `validation:` is in YAML. |
| `export` | `--max-designs N` | all selected | Export only the top N selected designs. |
| `launch`, `validate-plan`, `validate-run`, `validate-run-multi`, `validate`, `validate-check-env` | `--validate-model NAME` (`--model` on `validate*`) | `mol-1` | Primary validation model (`mol-1` or `protenix-v2`). |
| `launch`, `validate-plan`, `validate-run`, `validate-run-multi`, `validate` | `--protenix` | off | Also run optional Protenix V2 alongside Mol-1. |
| `launch`, `validate-plan`, `validate-run`, `validate-run-multi`, `validate` | `--cf-af3-bin PATH`, `--mol1-weights-dir PATH` | env / auto-detect | Override `cf-af3` executable and Mol-1 weights directory (`--weights-dir` on `check-mol1`). |
| `launch`, `validate-plan`, `validate-run`, `validate-run-multi`, `validate` | `--mol1-samples N`, `--mol1-recycles N`, `--mol1-steps N` | `5`, `19`, `200` | Mol-1 diffusion samples, trunk recycles, and denoising steps. |
| `launch`, `validate-plan`, `validate-run`, `validate-run-multi`, `validate` | `--mol1-no-fp8` | off | Pass `--no-fp8` to `cf-af3`. |
| `launch`, `validate-plan`, `validate-run`, `validate-run-multi`, `validate` | `--no-pose-gate`, `--max-ib-rmsd X`, `--max-epitope-rmsd X`, `--min-fnat X` | enabled, `2.5`, `2.5`, `0.50` | Controls for `interface_v1` pose gating. |
| `launch`, `validate-plan`, `validate-run`, `validate-run-multi`, `validate` | `--mol1-batch-size N`, `--mol1-memory-gb N`, `--mol1-timeout-seconds N` | `4`, none, `900` | Mol-1 batching, memory cap, and timeout (`--mol1-timeout-seconds` omitted on `validate-plan`). |
| `validate-plan`, `validate` | `--validate-top-k N \| all`, `--min-esm-iptm X`, `--max-attempts N` | all, `0.6` (`launch`), `3` | Admission count, ESMFold2 ipTM floor, and retry budget. |
| `validate-plan`, `validate-run`, `validate-run-multi`, `validate` | `--min-validation-iptm X`, `--min-validation-ipsae X`, `--use-template auto\|true\|false` | none / `0.6` (`launch`), none, `auto` | Validator pass thresholds and template policy. |
| `validate-plan`, `validate-run`, `validate-run-multi`, `validate` | `--use-msa`, `--target-msa-mode`, `--binder-msa-mode`, `--msa-server`, `--target-msa-dir`, `--target-msa-map-csv`, `--msa-cache-root`, `--msa-pairing-strategy` | auto / `greedy` | MSA configuration (Protenix uses `binder-msa-mode` and `msa-pairing-strategy`; Mol-1 uses target-only cached MSAs). |
| `validate-run`, `validate-run-multi`, `validate` | `--protenix-python`, `--protenix-command`, `--protenix-root`, `--protenix-checkpoint-dir`, `--validation-batch-size`, `--seeds`, `--n-sample`, `--n-step`, `--n-cycle`, `--token-limit`, `--timeout-seconds`, `--keep-validation-debug`, `--no-validation-preflight` | env / `10` / `101` / `1` / `200` / `10` / `2560` | Protenix V2 runtime overrides (`--validation-batch-size` auto-shrinks across workers on multi-GPU). |
| `launch`, `run-multi` | `--validation-msa-workers N`, `--msa-max-requests-per-minute R` | `1` if Protenix MSA prefetch is needed else `0`; `5` | Background Protenix MSA prefetch workers and shared rate limit. |
| `launch`, `validate`, `analyze` | `--analysis-top-k N` (`--top-k` on `analyze`), `--analysis-max-binder-rmsd-angstrom X` (`--max-binder-rmsd-angstrom`), `--analysis-rmsd-weight X` (`--rmsd-weight`), `--skip-analysis` | `100`, `2.5`, `0.10`, off | Consensus ranking and `ranked_results/top_ranked/` controls. |

When `launch` stops early due to `--max-shards` or `--max-shards-per-worker`,
it refreshes aggregate, selection, and export outputs from completed shards;
rerun without the cap to finish the campaign.

## Multi-GPU and TPU execution

```bash
# Multi-GPU design
uv run esmfold2-pipeline run-multi /path/to/campaign --esm-repo "$ESM_REPO" --gpus all
uv run esmfold2-pipeline run-multi /path/to/campaign --esm-repo "$ESM_REPO" --gpus 0-3

# Multi-GPU or multi-chip Cloud TPU validation (Mol-1 default)
uv run esmfold2-pipeline validate-run-multi /path/to/campaign --gpus all
```

On NVIDIA hosts, each worker receives `CUDA_VISIBLE_DEVICES=<gpu_id>`. On Cloud
TPU hosts, `validate-run-multi` automatically isolates each worker to a single
chip via `TPU_VISIBLE_CHIPS=<chip_id>`, `TPU_CHIPS_PER_HOST_BOUNDS=1,1,1`, and
`TPU_HOST_BOUNDS=1,1,1`.

### Shard lifecycle and recovery

Each design shard and validation task is tracked in `campaign.sqlite` with
heartbeats (default every `30` s). Rerunning `run`, `run-multi`,
`validate-run`, or `validate-run-multi` reclaims any `running` item whose
heartbeat exceeds `--stale-timeout` (`max(90, 3 * heartbeat_interval)`) back to
`pending` while retry budget remains. Validation tasks additionally use
generation-fenced leases (`claim_worker_id` + `attempt_count`) so a delayed
worker cannot overwrite a reclaimed task.

```mermaid
stateDiagram-v2
    [*] --> pending
    pending --> running: worker claims item
    running --> completed: execution succeeds
    running --> pending: stale heartbeat or nonzero exit (retries remain)
    running --> failed: retries exhausted
    completed --> [*]
```

## Development checks

```bash
# Unit test suite
uv run python -m unittest discover -s tests

# Non-GPU mock vertical slice (design + validation)
uv run esmfold2-pipeline plan-mock /tmp/mock-campaign
uv run esmfold2-pipeline run-mock /tmp/mock-campaign
uv run esmfold2-pipeline validate-plan /tmp/mock-campaign
uv run esmfold2-pipeline validate-run-mock /tmp/mock-campaign
uv run esmfold2-pipeline status /tmp/mock-campaign

# 1-shard real GPU smoke
uv run esmfold2-pipeline plan-gpu-smoke /tmp/gpu-smoke
uv run esmfold2-pipeline run-gpu-smoke /tmp/gpu-smoke --esm-repo "$ESM_REPO" --gpu-id 0 --steps 2
```
