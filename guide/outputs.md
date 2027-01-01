# Output Layout

[← Back to README](../README.md) · [Documentation index](README.md)

## Campaign directory tree

A completed `launch` campaign writes all inputs, database state, structures,
metrics, and validation outputs into one self-contained directory. Without
validation, `validation/` and `ranked_results/` are absent until validation is
run.

```text
campaign/
  config.yaml
  resolved_config.yaml
  campaign.sqlite                  # SQLite schema v6 ledger
  target/                          # structure-derived targets only
    normalized_target.cif
    residue_map.csv
    chain_summary.json
    conditioning/
      chain_A_rep_coords.npy
      chain_A_distogram.npy
  logs/
    design_workers/
      local-gpu-gpu0-<run-id>.log
    validation_workers/
      validation-gpu-gpu0-<run-id>.log
    telemetry/
      <candidate_id>.jsonl         # per-step telemetry & early-exit shadow records
  esmfold2/
    structures/
      s000_seed000_c000.pdb
      s001_seed001_c000.pdb
    campaign_summary.json
    metrics_all.csv
    selected_designs.csv
    selected_structures/
      selected_manifest.csv
      s000_seed000_c000.pdb
  validation/
    mol_1/                         # default Mol-1 validator outputs
      structures/
        passing/
        rejected/
        .staging/
      msa_cache/                   # target-only cached ColabFold A3Ms
      validation_results.csv
      structure_samples.csv
      validation_summary.json
    protenix_v2/                   # present when optional Protenix V2 is also run
      structures/
        passing/
        rejected/
        .staging/
      msa_cache/
      validation_results.csv
      structure_samples.csv
      validation_summary.json
  ranked_results/
    combined_ranking.csv
    ranking_diagnostics.csv
    ranking_summary.json
    plots/
    top_ranked/
      esmfold2/
        rank0001_<candidate_id>_esmfold2.pdb
      mol_1/                       # or protenix_v2/ for Protenix-only campaigns
        rank0001_<candidate_id>_mol_1.cif
```

## ESMFold2 outputs

- `esmfold2/structures/`: final predicted complex PDBs from the ESMFold2 critic.
  Sequences live in SQLite and exported CSVs (no per-candidate FASTA files).
- `esmfold2/metrics_all.csv`: written by `aggregate`; every completed critic
  row.
- `esmfold2/selected_designs.csv`: written by `select`; deduplicated and ranked
  shortlist.
- `esmfold2/selected_structures/`: written by `export`; copied PDBs plus
  `selected_manifest.csv`.
- `esmfold2/campaign_summary.json`: refreshed by `aggregate`, `select`, and
  `export` with status counts, retries, hotspot pass rate, ipTM scope counts,
  and top candidate paths.
- **Scoped ipTM:** for structure targets, `iptm` is binder-target scoped when
  chain-pair ipTM is available; all-chain `complex_iptm` and `iptm_scope` are
  retained alongside per-target-chain values in `critic_metrics.metrics_json`.
- **CDR columns:** scFv exports `cdrh1`–`cdrh3`, `cdrl1`–`cdrl3`; VHH exports
  `hcdr1`–`hcdr3` only.
- **Optional loss diagnostics:** when `target_geometry_drift.enabled` is true,
  candidate rows include `target_geometry_drift_distance_rmse` and
  `target_geometry_drift_aligned_rmsd`. When `mosaic_cdr` is active, CSVs
  include CDR contact probability summaries, CDR contact loss, and optional
  framework penalty metrics.

## SQLite ledger (schema v6)

`campaign.sqlite` (`PRAGMA user_version = 6`) is the source of truth for all
campaign state:

| Table | Role |
| --- | --- |
| `campaign` | Schema version, config hash, resolved YAML JSON, software versions. |
| `shards` | Per-design work units, worker claim metadata, heartbeats, retry counts. |
| `candidates` | Designed sequences, `binder_chain_id`, design metrics, and lineage (`trajectory_id`, `parent_candidate_id`, `harvest_source`, `harvest_step`). |
| `critic_metrics` | ESMFold2 critic scores, structure paths, `pose_status`, `rejection_reason`. |
| `validation_tasks` | Validator tasks keyed by `(candidate_id, model_name, validation_config_hash)`, with `pose_status`, `rejection_reason`, and generation-fenced worker leases (`claim_worker_id` + `attempt_count`) preventing stale workers from overwriting reclaimed tasks. |
| `validation_structures` | Per-sample promoted validator CIF paths, scores, `pose_status`, `rejection_reason`. |
| `validation_msa_jobs`, `validation_msa_job_candidates`, `msa_rate_limits` | Protenix MSA prefetch queue, candidate linkage, and shared rate limiter. |
| `attempts` | Immutable attempt audit log across design, critic, and validation stages. |

Never copy a live `campaign.sqlite` file or upload WAL/SHM sidecars directly.
Snapshot it via Python's `sqlite3.Connection.backup()` to a temporary local
file, close both connections, and verify `PRAGMA integrity_check = ok` before
archiving or uploading.

## Validation and ranking tables

Model names are slugged into subdirectories under `validation/` (`mol-1` →
`validation/mol_1/`, `protenix-v2` → `validation/protenix_v2/`). `.staging/`
holds in-flight CIF promotions and is empty after clean completion.

### `validation/{model}/validation_results.csv` & `structure_samples.csv`

One row per validation task (`validation_results.csv`) or promoted sample
(`structure_samples.csv`). In addition to ESMFold2 metrics, validator ipTM /
ipSAE / pTM / ranking score, hotspot distances, and target-aligned pose
agreement, Mol-1 / `interface_v1` rows populate:

- `pose_schema` (`interface_v1`), `pose_status` (`ok`, `pose_mismatch`,
  `clash`, `unverified_pose`, `failed`), `rejection_reason`
- `ib_rmsd`, `epitope_rmsd`, `fnat`, `global_binder_rmsd`
- `validation_iptm_source` (e.g. `logical_expected_tm` or `chain_pair_iptm`),
  `validation_best_iptm`, `samples_parsed`, `sample_pose_pass_fraction`

`validation_rank` is validator-local and is not the final campaign rank.

### `ranked_results/combined_ranking.csv`, `ranking_diagnostics.csv`, & `ranking_summary.json`

- `combined_ranking.csv`: compact shortlist of **eligible** designs only.
- `ranking_diagnostics.csv`: every analyzed validator row (including ineligible
  rows with `ranking_exclusion_reason`, `ranking_mode` (`consensus_v2` or
  `consensus`), `ranking_metric_basis`, intermediate scores, `pareto_front`,
  `rmsd_pass`, and copied structure paths).
- `ranking_summary.json`: summary counts, resolved ranking formulas, pose
  agreement stats, and top design summaries.
- `plots/`: scatter plots of ESMFold2 ipTM vs validator ipTM/ipSAE colored by
  binder RMSD (rejected points circled in red).
- `top_ranked/`: paired copies for the top `analysis.top_k` eligible designs
  under `esmfold2/` and `{validator}/` with matching
  `rank0001_<candidate_id>_<model>` filenames.

`combined_ranking.csv` column order (optional/conditional columns are omitted
when absent from the campaign):

| Column | Meaning |
| --- | --- |
| `rank` | Final consensus rank (matches `top_ranked/` filename prefixes). |
| `design_name` | Candidate ID. |
| `sequence` | Designed binder sequence. |
| `framework` | Antibody framework (omitted for miniproteins). |
| `hcdr1`–`hcdr3` or `cdrh1`–`cdrl3` | Designed CDRs (VHH or scFv). |
| `binder_length` | Sequence length. |
| `consensus_score` | `final_score` (`consensus_v2` for Mol-1 / `interface_v1`; `consensus` for Protenix-only). |
| `esmfold2_rank`, `esmfold2_iptm` | Pre-validation ESMFold2 selection rank and scoped ipTM. |
| `validator_rank`, `validator_iptm`, `validator_ipsae` | Primary evaluator rank and scoped confidence metrics. |
| `binder_rmsd_angstrom` | Target-aligned binder Cα RMSD. |
| `esmfold2_hotspot_distance_angstrom`, `validator_hotspot_distance_angstrom` | Hotspot distances (present when hotspots are configured). |
| `pose_status`, `ib_rmsd`, `epitope_rmsd`, `fnat` | `interface_v1` pose metrics (present for Mol-1 campaigns). |
| `secondary_validator_model`, `secondary_validator_iptm`, `secondary_validator_ipsae`, `secondary_validator_passed` | Secondary evaluator metrics when dual evaluators (e.g. Mol-1 + Protenix V2) are run. |
| `esmfold2_structure`, `validator_structure` | Canonical paired structure paths. |

## Checkpoints and telemetry

- **Per-candidate step telemetry:** design workers append strict RFC 8259 JSONL
  step metrics and early-exit decisions (`schema_version: esmfold2_telemetry_v1`)
  to `logs/telemetry/<candidate_id>.jsonl` in O(1) append mode.
- **Lean design checkpoints (`lean_v2`):** when
  `ESMFOLD2_PIPELINE_CHECKPOINT_DIR` is set, each step saves a constant-size
  checkpoint at `<checkpoint_dir>/<candidate_id>.pt` (logits, optimizer, RNG
  state, best sequence, and early-exit state — never embedding growing
  trajectory histories) and appends per-step loss records to
  `<checkpoint_dir>/<candidate_id>.pt.telemetry.jsonl` for resume
  reconstruction.

## Reconciling the database

```bash
uv run esmfold2-pipeline status /path/to/campaign
uv run esmfold2-pipeline status /path/to/campaign --json
```

`status` exits nonzero if any referenced artifact is missing or untracked.
`status --json` emits schema version `1` with campaign state, table and status
counts (including `counts.validation_tasks_by_model` and
`counts.validation_pose_status`), MSA status, expected artifact booleans, and
reconciliation issues. Automated clients should consume `status --json` rather
than scraping human-readable output.
