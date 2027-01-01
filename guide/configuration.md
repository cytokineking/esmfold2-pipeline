# YAML Configuration Reference

[← Back to README](../README.md) · [Documentation index](README.md)

Ready-to-run YAML configs live under [`example_configs/`](../example_configs/).
This page documents every configuration section and field.

## Top-level keys

| Key | Required | Notes |
| --- | --- | --- |
| `target` | yes | Direct sequence target or PDB/mmCIF structure target. |
| `binder` | yes | Binder scaffold and framework/length settings. |
| `campaign` | yes | Design count, models, steps, and execution optimization controls. |
| `output` | yes | Campaign directory (overridable with `--out` on `check`, `plan`, or `launch CONFIG`). |
| `loss` | no | Hotspot, Mosaic CDR contact, and target geometry drift settings. |
| `validation` | no | Post-critic validation (Mol-1 default, optional Protenix V2 dual-evaluator) and MSA settings. |
| `analysis` | no | Consensus ranking, RMSD gate, and top-k paired structure export settings. |

Minimal direct-sequence example:

```yaml
target:
  name: my_target
  sequence: MAGEDVGAPPDHLWVHQEGIYRDEYQRTWVAVVEEET

binder:
  scaffold: miniprotein
  length: 80-140

campaign:
  num_designs: 100
  inversion_model: cutoff2025
  critics:
    - cutoff2025
  steps: 150

output: /path/to/runs/my-campaign-n100
```

## `target`

| Field | Required | Default | Notes |
| --- | --- | --- | --- |
| `name` | no | structure stem or `sequence_target` | Display label for the target/campaign. |
| `sequence` | sequence mode | none | Single-chain target protein sequence. Mutually exclusive with `structure`. |
| `structure` | structure mode | none | Path string or mapping with `path`/`file` and optional `sequences`. Supports `.pdb`, `.cif`, `.mmcif`. |
| `structure.sequences` | no | parsed from structure | Chain-keyed full sequences when coordinate records or sequence metadata are incomplete. |
| `chains` | recommended for structure | all chains | Ordered target chains to include (supports multichain targets). |
| `structure_indexing` | no | `auto` | `auto`, `auth_seq_id`, or `label_seq_id`. |
| `crop` | no | none | Residue selectors to retain (list for one chain, or mapping by chain). |
| `hotspots` | no | none | Chain-qualified residue selectors for design steering and final hotspot gating. |
| `conditioning.mode` | no | `distogram` for `target.structure`, else `none` | `none` or `distogram`. |
| `conditioning.assembly` | no | `auto` | `auto` enables target-target chain-pair distograms for multichain targets and disables them for single-chain targets. Set `false` to opt out. |
| `conditioning.chain_pairs` | no | `auto` | `auto` (all selected target-target pairs) or explicit list such as `[[A, C]]`. |
| `conditioning.representative_atom` | no | `esmfold2_default` | CB except glycine CA. |
| `conditioning.partial` | no | `true` | Masks unresolved structural pairs out of distogram conditioning. |
| `conditioning.require_resolved` | no | `false` | Reject structures with missing representative coordinates. |

Selector syntax examples:

```yaml
crop: ["10-140"]
hotspots: "A:88,91"
hotspots:
  A: ["88", "91", "100-105"]
```

See [Structure targets & hotspots](structure-targets.md) for indexing and
distogram conditioning details.

## `binder`

| Field | Required | Default | Notes |
| --- | --- | --- | --- |
| `scaffold` | yes | none | `miniprotein`, `scfv`, or `vhh`. |
| `length` | miniprotein only | `65-150` | Integer, range string, `[min, max]`, or `{min, max}`. |
| `framework` | scFv/VHH only | none | Single built-in framework alias/name or custom framework mapping. |
| `frameworks` | scFv/VHH only | all bundled | `all`, list of built-in aliases/names, or custom framework mappings. Mutually exclusive with `framework`. |

Omit both `framework` and `frameworks` on scFv/VHH campaigns to sweep all
bundled frameworks round-robin across `num_designs`.

### Bundled frameworks

- scFv panel: [`src/esmfold2_pipeline/frameworks/scfv/README.md`](../src/esmfold2_pipeline/frameworks/scfv/README.md)
- VHH panel: [`src/esmfold2_pipeline/frameworks/vhh/README.md`](../src/esmfold2_pipeline/frameworks/vhh/README.md)

Short aliases (e.g. `trastuzumab`, `caplacizumab`) and canonical
`*_framework_vhvl` / `*_framework_vhh` names are both accepted; resolved configs
store canonical names.

```yaml
binder:
  scaffold: vhh
  frameworks:
    - caplacizumab
    - ozoralizumab_tnf
    - vobarilizumab_il6r
```

### Custom frameworks

Template framework (samples mutable CDR lengths from `cdr_lengths`):

```yaml
binder:
  scaffold: scfv
  framework:
    name: lab_template
    template: EVQL...{hcdr1}...{hcdr2}...{hcdr3}...{lcdr1}...{lcdr2}...{lcdr3}...VEIK
    cdr_lengths:
      hcdr1: 7-9
      hcdr2: 5-6
      hcdr3: 9-15
      lcdr1: 11-16
      lcdr2: 7
      lcdr3: 9
```

Fixed sequence framework (mutates explicit 1-based inclusive `cdrs` ranges):

```yaml
binder:
  scaffold: scfv
  framework:
    name: lab_fixed_scfv
    sequence: QVQLKQSGPGLVQPSQSLSITCTVSGFSLTNYGVHWVRQSPGKGLEWLGVIWSGGNTDYNTPFTSRLSINKDNSKSQVFFKMNSLQSNDTAIYYCARALTYYDYEFAYWGQGTLVTVSGGGGSGGGGSGGGGSGGGGSDILLTQSPVILSVSPGERVSFSCRASQSIGTNIHWYQQRTNGSPRLLIKYASESISGISRFSGSGSGTDFTLSINSVESEDIADYYCQQNNNWPTTFGAGTKLELK
    mutate: cdrs
    cdrs:
      hcdr1: 26-35
      hcdr2: 51-65
      hcdr3: 98-108
      lcdr1: 162-172
      lcdr2: 188-194
      lcdr3: 226-234
```

`check` rejects missing, out-of-bounds, overlapping, or out-of-order `cdrs`
ranges. Bundled VHH frameworks define `cdr1`/`cdr2`/`cdr3` internally and report
designed CDRs as `hcdr1`, `hcdr2`, `hcdr3`.

### Binder chain IDs

Structure-target outputs preserve selected target chain IDs and assign the
binder the first unused single-character ID from `A–Z`, `a–z`, `0–9` (recorded
in SQLite `candidates.binder_chain_id` and CSV exports).

## `campaign`

| Field | Required | Default | Notes |
| --- | --- | --- | --- |
| `num_designs` | yes | none | Total number of design shards to plan. |
| `seed_start` | no | `0` | First deterministic seed. |
| `inversion_model` | no | `cutoff2025` | ESMFold2 model for gradient design (short alias or full name). |
| `critics` | no | `[cutoff2025]` | Single-element list; one ESMFold2 critic per campaign. |
| `steps` | no | `150` | Gradient optimization steps (lower only for smoke tests). |
| `kernel_backend` | no | `ariax` | Kernel backend (default `ariax` / `ariax_formers` opt-out; also accepts `auto`, `cuequivariance`, or `stock`). Overridable via `--no-ariax-formers`, `--kernel-backend`, `AFM_DISABLE=1`, or `ESMFOLD2_KERNEL_BACKEND`. |
| `early_exit_mode` | no | `shadow` (runtime default) | Alias: `early_exit`. One of `off`, `shadow`, `safe`, `balanced`. Overridable via `--early-exit` or `ESMFOLD2_EARLY_EXIT_MODE`. |
| `design_batch_size` | no | `1` | Positive integer trajectory batch size. Overridable via `--design-batch-size` or `ESMFOLD2_DESIGN_BATCH_SIZE`. |
| `harvest_extra_candidates` | no | `0` | Non-negative integer. When `> 0`, harvests up to N additional deduplicated candidates from the late confidence window (`steps 130..149`) alongside `trajectory_best`. |

Model short aliases accepted in YAML and `--model`:

| Alias | Full model name |
| --- | --- |
| `cutoff2025` | `ESMFold2-Experimental-Cutoff2025` |
| `fast-cutoff2025` | `ESMFold2-Experimental-Fast-Cutoff2025` |
| `experimental` | `ESMFold2-Experimental` |
| `fast` | `ESMFold2-Experimental-Fast` |

## `loss`

All loss fields are optional.

| Field | Default | Notes |
| --- | --- | --- |
| `hotspot_loss_mode` | `entropy_hotspot` | `entropy_hotspot` or `probability_hinge`. |
| `hotspot_contact_weight` | `2.0` | Set `0` to disable hotspot loss while keeping hotspot metrics. |
| `hotspot_distogram_contact_cutoff_angstrom` | `20.0` | Design-time distogram contact cutoff. |
| `hotspot_critic_contact_cutoff_angstrom` | `5.0` | Final heavy-atom cutoff for hotspot pass/fail (`hotspot_contact_cutoff_angstrom` accepted as alias). |
| `hotspot_num_contacts` | `1` | Contacts requested per hotspot residue in the loss. |
| `hotspot_contact_probability_target` | `0.6` | Target contact probability for `probability_hinge`. |
| `binder_target_contact_mode` | `legacy` (miniprotein); `mosaic_cdr` (scFv/VHH) | `legacy` attracts the whole binder; `mosaic_cdr` restricts binder attraction to CDRs (scFv/VHH only). |
| `mosaic_cdr_contact_weight` | `0.5` | Weight for Mosaic CDR-to-target entropy contact loss. |
| `mosaic_cdr_contact_cutoff_angstrom` | `22.0` | Distogram cutoff for Mosaic CDR contact loss. |
| `mosaic_cdr_num_target_contacts` | `3` | Target contacts averaged per CDR residue. |
| `mosaic_framework_contact_penalty_weight` | `0.0` | Optional framework-to-target penalty in `mosaic_cdr` mode (off by default; `1.0` is a standard starting weight). |
| `mosaic_framework_contact_penalty_cutoff_angstrom` | `22.0` | Distogram cutoff for the framework contact penalty. |
| `mosaic_framework_contact_probability_threshold` | `0.2` | Probability threshold below which no framework penalty applies. |
| `mosaic_framework_contact_penalty_scope` | `auto` | `auto` (hotspots if set, else full target), `hotspot` (requires hotspots), or `target_all`. |
| `target_geometry_drift.enabled` | `true` for `target.structure`, else `false` | Soft hinge penalty on target-target distance drift from the input structure. |
| `target_geometry_drift.weight` | `2.5` | Multiplier for the drift hinge loss. |
| `target_geometry_drift.tolerance_angstrom` | `0.1` | Distance RMSE tolerance below which no penalty applies. |
| `target_geometry_drift.stiffness_angstrom` | `0.1` | Linear hinge scale: `relu((distance_rmse - tolerance_angstrom) / stiffness_angstrom)`. |
| `target_geometry_drift.regions` | all selected target residues | Optional chain-keyed residue selectors restricting the drift penalty region. |

In `mosaic_cdr` mode, `target.hotspots` sets the target-side mask for CDR
attraction (legacy design-time hotspot loss terms are not stacked on top), while
`hotspot_critic_contact_cutoff_angstrom` still governs final hotspot pass/fail
reporting.

Example Mosaic CDR and target-drift block:

```yaml
loss:
  binder_target_contact_mode: mosaic_cdr
  mosaic_cdr_contact_weight: 0.5
  mosaic_framework_contact_penalty_weight: 1.0
  mosaic_framework_contact_penalty_scope: target_all
  target_geometry_drift:
    enabled: true
    weight: 2.5
    tolerance_angstrom: 0.1
    stiffness_angstrom: 0.1
    regions:
      A: ["45-70", "88"]
```

## `validation`

Optional. Adding a `validation` block runs structural validation automatically
at the end of `launch`. **Mol-1 (`mol-1`) is the default validator.**

### Top-level `validation` fields

| Field | Default | Notes |
| --- | --- | --- |
| `model` | `mol-1` | Aliases: `validate_model`, `model_name`. Use `mol-1` or `protenix-v2`. |
| `additional_models` | `[]` | Extra evaluators run alongside `model` (e.g. `[protenix-v2]`). |
| `top_k` | all selected | Alias: `validate_top_k`. Positive integer or `all`. |
| `min_esm_iptm` | `0.6` (during `launch`) | Minimum ESMFold2 ipTM to enter validation. |
| `min_validation_iptm` | `0.6` (during `launch`) | Alias: `min_iptm`. Validator pass floor on scoped ipTM. |
| `min_validation_ipsae` | none | Alias: `min_ipsae`. Optional validator pass floor on scoped ipSAE. |
| `require_hotspot_contact` | `auto` | `auto`, `always`, or `never`. |
| `max_attempts` | `3` | Retry limit per validation task. |
| `validation_hotspot_cutoff_angstrom` | campaign critic cutoff | Override heavy-atom hotspot cutoff for validation reporting. |
| `use_template` | `auto` | `auto`, `true`, or `false`. Propagates to `mol1.use_template` unless overridden. |

### `validation.mol1` (default validator)

| Field | Default | Notes |
| --- | --- | --- |
| `use_template` | `auto` | `auto`, `true`, or `false` (Slot-0 target + Slot-1 framework templates). |
| `seeds` | `[101]` | List of non-negative integer seeds (or comma-separated string). |
| `samples` | `5` | Diffusion samples per seed. |
| `recycles` | `19` | Trunk recycles (`passes = recycles + 1`). |
| `steps` | `200` | Diffusion denoising steps. |
| `no_fp8` | `false` | Pass `--no-fp8` to `cf-af3`. |
| `pose_gate_enabled` | `true` | Alias: `pose_gate`. Enables `interface_v1` pose gating. |
| `max_ib_rmsd` | `2.5` | Max interface-backbone RMSD (Å) for `interface_v1`. |
| `max_epitope_rmsd` | `2.5` | Max epitope backbone RMSD (Å) for `interface_v1`. |
| `min_fnat` | `0.50` | Minimum fraction of native contacts (`[0, 1]`). |
| `batch_size` | `4` | Tasks per `cf-af3 --batch` invocation. |
| `timeout_seconds` | `900` | Subprocess timeout per invocation. |
| `memory_gb` | none | Optional `cf-af3 --memory` limit in GB. |
| `cf_af3_binary` | auto-detected / `CF_AF3_BIN` | Alias: `cf_af3_bin`. |
| `weights_dir` | `LOCALFOLD_WEIGHTS_DIR` / `~/.cache/localfold` | Directory containing `mol1.int8.bin.zst`. |
| `require_complete_samples` | `true` | Require every requested seed/sample to parse cleanly. |
| `use_msa` | inherits `validation.msa.use_msa` | Enable/disable target-only MSA for Mol-1. |
| `msa_server_url` | `https://api.colabfold.com` | Aliases: `msa_server`, `server_url`. |
| `target_msa_dir`, `target_msa_map_csv`, `msa_cache_root` | none | Local target A3M overrides and cache root. |
| `scratch_root`, `keep_debug` | none / `false` | Scratch root and debug artifact retention (`keep_validation_debug` alias). |

### `validation.protenix` (optional secondary or standalone evaluator)

| Field | Default | Notes |
| --- | --- | --- |
| `enabled` | `false` | Set `true` to run `protenix-v2` alongside default `mol-1`. |
| `command` / `python` / `root` / `checkpoint_dir` | env defaults | Protenix runtime executable and checkpoint directory (`PROTENIX_PYTHON`, `PROTENIX_CHECKPOINT_DIR`). |
| `seeds` | `[101]` | Diffusion seeds. |
| `n_sample` | `1` | Alias: `samples`. Samples per seed. |
| `n_step` | `200` | Alias: `steps`. Diffusion steps. |
| `n_cycle` | `10` | Alias: `cycles`. Trunk cycles. |
| `token_limit` | `2560` | Maximum complex token budget. |
| `use_template` | `auto` | `auto`, `true`, or `false`. |
| `use_msa` | inherits `validation.msa.use_msa` | Enable/disable Protenix MSAs. |
| `batch_size` | `10` | Alias: `validation_batch_size`. Max tasks per Protenix subprocess. |
| `timeout_seconds`, `heartbeat_interval`, `keep_validation_debug`, `scratch_root` | runtime defaults | Execution lifecycle and scratch controls. |
| `ipsae_script`, `ipsae_python`, `ipsae_pae_cutoff` (`15.0`), `ipsae_dist_cutoff` (`15.0`) | bundled / `15.0` | Protenix ipSAE scorer controls. |

Legacy configs containing a `validation.protenix` mapping with no `model`,
`mol1`, `protenix.enabled`, or `additional_models` continue to resolve as
Protenix-only (`model: protenix-v2`) for backward compatibility.

### `validation.msa`

| Field | Default | Notes |
| --- | --- | --- |
| `use_msa` | inferred from server/paths | Set `false` explicitly to disable MSAs even when server/paths are set. |
| `target` | `none` | Alias: `target_msa_mode`. `none`, `provided`, or `server`. |
| `binder` | `auto` | Alias: `binder_msa_mode`. `auto`, `none`, or `single_sequence` (applies to Protenix; Mol-1 always uses single-sequence binder A3Ms). |
| `server_url` | `https://api.colabfold.com` | Aliases: `msa_server`, `msa_server_url`. |
| `target_msa_dir` | none | Directory containing precomputed target A3M files. |
| `target_msa_map_csv` | none | CSV mapping target name/chain/sequence to A3M files. |
| `msa_cache_root` | `validation/{model}/msa_cache/` | Shared cache root across campaigns. |
| `msa_pairing_strategy` | `greedy` | `greedy`, `query_only`, or `copy_non_pairing` (Protenix). |

### Representative validation blocks

Default Mol-1 validation:

```yaml
validation:
  top_k: all
  require_hotspot_contact: auto
  max_attempts: 3
  msa:
    use_msa: true
    target: server
    server_url: https://api.colabfold.com
  mol1:
    use_template: auto
    seeds: [101]
    samples: 5
    recycles: 19
    steps: 200
    batch_size: 4
    pose_gate_enabled: true
    max_ib_rmsd: 2.5
    max_epitope_rmsd: 2.5
    min_fnat: 0.50
```

Dual evaluator (Mol-1 primary + Protenix V2 secondary):

```yaml
validation:
  top_k: 100
  msa:
    use_msa: true
    target: server
    binder: auto
    msa_pairing_strategy: greedy
  mol1:
    samples: 5
    recycles: 19
    steps: 200
  protenix:
    enabled: true
    use_template: true
    n_sample: 1
    n_step: 200
    n_cycle: 10
    batch_size: 10
```

Alternatively, specify `additional_models: [protenix-v2]` under `validation:`.
To run Protenix V2 without Mol-1, set `validation.model: protenix-v2`.

## `analysis`

Optional final-ranking and paired-structure export settings:

```yaml
analysis:
  top_k: 100
  ranking:
    mode: auto
    max_binder_rmsd_angstrom: 2.5
    rmsd_weight: 0.10
```

| Field | Default | Notes |
| --- | --- | --- |
| `top_k` | `100` | Number of eligible paired structures copied into `ranked_results/top_ranked/`. |
| `ranking.mode` | `auto` | `auto` or `consensus`. When Mol-1 / `interface_v1` rows are present, `auto` resolves to `consensus_v2`; for Protenix-only rows, it resolves to `consensus`. |
| `ranking.max_binder_rmsd_angstrom` | `2.5` | Upper RMSD eligibility gate (`ib_rmsd` in `consensus_v2`, target-aligned binder Cα RMSD in `consensus`). Set `null` to disable the hard gate. |
| `ranking.rmsd_weight` | `0.10` | Share of `agreement_score` in `final_score` (`[0, 1)`). Set `0` for gate-only behavior; set both `max_binder_rmsd_angstrom: null` and `rmsd_weight: 0` to make RMSD optional. |

See [Validation — Final consensus ranking](validation.md#final-consensus-ranking)
for the exact `consensus_v2` and `consensus` scoring equations.

## Recommended defaults

General miniprotein production:

```yaml
binder:
  scaffold: miniprotein
  length: 80-140

campaign:
  steps: 150
  inversion_model: cutoff2025
  critics:
    - cutoff2025
```

Structure-target hotspot design:

```yaml
target:
  chains: [A]
  structure_indexing: auth_seq_id
  hotspots: "A:88,91"
  conditioning:
    mode: distogram

loss:
  hotspot_loss_mode: entropy_hotspot
  hotspot_contact_weight: 2.0
  hotspot_distogram_contact_cutoff_angstrom: 20.0
  hotspot_critic_contact_cutoff_angstrom: 5.0
```

Quick smoke test:

```yaml
campaign:
  num_designs: 3
  inversion_model: fast-cutoff2025
  critics:
    - fast-cutoff2025
  steps: 2
```
