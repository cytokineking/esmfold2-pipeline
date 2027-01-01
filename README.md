# ESMFold2 Pipeline

[![License: AriaxBio-SAL-1.2](https://img.shields.io/badge/License-LicenseRef--AriaxBio--SAL--1.2-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Status: source-available](https://img.shields.io/badge/status-source--available-green)

**Design protein binders against your target with ESMFold2 — at campaign scale.**
ESMFold2 Pipeline turns the [ESM cookbook](https://github.com/Biohub/esm)
binder-design method into a hardware-accelerated, resumable pipeline for
miniprotein, scFv, and VHH campaigns. Accelerated by default with
[ariax-formers](https://github.com/cytokineking/ariax-formers) fused kernels,
distogram-only design steps, zero-duplicate model residency, and native Mol-1
validation, it generates, scores, validates, and ranks binder designs across
NVIDIA GPUs, Apple Silicon, and Cloud TPUs.

> **Run with zero setup:** ESMFold2 Pipeline runs as a managed workflow on
> [Ariax Bio](https://www.ariax.bio/resources/esmfold2-pipeline-arrives-at-ariax-bio)
> — pay strictly for elapsed GPU seconds with no subscription
> ([setup guide](https://www.ariax.bio/docs/esmfold2-pipeline-project-setup)).

```mermaid
flowchart LR
    T["Target<br/>sequence · structure · multi-chain<br/>+ optional hotspots"] --> D["ESMFold2<br/>binder design"]
    D --> C["ESMFold2 critic<br/>structure + ipTM"]
    C --> V["Mol-1 validation<br/>(default; optional Protenix V2)"]
    V --> R["Ranking &<br/>shortlist"]
    C -. "validation off" .-> R
```

## Contents

- [Highlights](#highlights)
- [How it works](#how-it-works)
- [Performance & hardware acceleration](#performance--hardware-acceleration)
- [Quickstart](#quickstart)
  - [Linux / NVIDIA CUDA](#linux--nvidia-cuda)
  - [Apple Silicon](#apple-silicon)
- [Design modalities](#design-modalities)
- [Results](#results)
- [Ranking](#ranking)
- [Output at a glance](#output-at-a-glance)
- [Documentation](#documentation)
- [Current limitations](#current-limitations)
- [License](#license)
- [Built on](#built-on)

## Highlights

Built on the [Biohub ESM](https://github.com/Biohub/esm) binder-design method,
[ariax-formers](https://github.com/cytokineking/ariax-formers), and
antibody-targeting ideas from
[escalante-bio/mosaic](https://github.com/escalante-bio/mosaic):

- **Hardware-accelerated design with [`ariax-formers`](https://github.com/cytokineking/ariax-formers).**
  Installed by default for fused ESMFold2/ESMC attention and triangle kernels
  (automatic cuEquivariance/stock fallback), paired with distogram-only design
  steps, target embedding/template caching, shared model residency, batched
  PLM/contact losses, and `early_exit` (`shadow` default).
- **Native Mol-1 validation by default.** Re-folds miniprotein, VHH, and scFv
  designs with compiled `cf-af3 --model=mol1` on CUDA/Metal or vendored
  JAX/Pallas `mol1_tpu` on Cloud TPU, using cached target-only ColabFold MSAs,
  Slot-0/Slot-1 structural templates, and `interface_v1` pose gating — with no
  `hmmer`, `abnumber`, or `anarcii` requirement.
- **Optional Protenix V2 coexistence.** Add Protenix V2 alongside Mol-1
  (`--protenix` or `validation.protenix.enabled: true`) or run Protenix-only
  (`--validate-model protenix-v2`).
- **Structural templates & multi-chain targets.** Design against single- or
  multi-chain PDB/mmCIF targets with distogram conditioning (automatic partial
  masking for unresolved residues) and optional target geometry drift restraint.
- **Clinical antibody panels & Mosaic CDR targeting.** Bundled
  structurally-backed scFv and VHH frameworks sweep in a single campaign using
  CDR-scoped `mosaic_cdr` contact loss and an optional framework contact
  penalty.
- **Resumable multi-GPU execution.** A SQLite schema v6 ledger with
  generation-fenced validation leases and heartbeat recovery lets interrupted
  campaigns resume cleanly without repeating finished work.

## How it works

1. **Design** — ESMFold2 optimizes binder sequences against the target using
   distogram conditioning, optional hotspot steering, and ESMC masked
   language-model regularization.
2. **Critic** — Each designed sequence is re-folded in complex with the target
   and scored by binder-target scoped **ipTM** and distogram contact metrics.
3. **Validate** — Selected candidates are re-predicted with
   [Mol-1](guide/validation.md) (`interface_v1` pose gating on `ib_rmsd`,
   `epitope_rmsd`, and `fnat`) and optionally
   [Protenix V2](guide/validation.md#optional-additional-evaluator-protenix-v2).
4. **Rank & export** — Without a validator, candidates rank by scoped ESMFold2
   ipTM. With validation, `analyze` ranks eligible hits by evaluator consensus
   (`consensus_v2` for Mol-1 / `interface_v1`, `consensus` for Protenix-only)
   and exports paired structures under `ranked_results/top_ranked/`.

## Performance & hardware acceleration

End-to-end steady-state timings measured on an **NVIDIA H200 (141 GB)** (CUDA
12.8, PyTorch 2.11, `ESMFold2-Experimental-Cutoff2025`, `150` steps, `B=1`,
mean over seeds `1–2` after seed-0 compilation warmup; Mol-1 measured
sequentially with `batch_size=1`, `5` samples, `19` recycles, `200` steps, and
`interface_v1` pose gating):

| Workload | Baseline (`v1.1.0`, cuEquivariance) | Current (`ariax-formers` default) | Speedup | Peak allocated VRAM |
| --- | --- | --- | --- | --- |
| Miniprotein design (`PD-L1` + 80 aa, 195 aa) | `230.9 s / design` | **`91.3 s / design`** | **`2.53×`** | `52.4 → 39.9 GiB` (`22.6 GiB` w/ `AFM_DISABLE=1`) |
| VHH design (`PD-L1` + caplacizumab, ~242 aa) | `246.3 s / design` | **`120.2 s / design`** | **`2.05×`** | `53.9 → 44.0 GiB` |
| Mol-1 validation (`cf-af3 --model=mol1`) | — | **`3.0–3.7 s / candidate`** | — | — |

Architectural speedups and memory reductions introduced since `v1.1.0`:

- **[`ariax-formers`](https://github.com/cytokineking/ariax-formers) fused kernels (default):**
  active by default (`ESMFOLD2_KERNEL_BACKEND`, `--kernel-backend`,
  `campaign.kernel_backend`), replacing stock `ESMFold2` `folding_trunk` /
  `confidence_head` triangle blocks and `ESMC-6B` `TransformerStack` blocks
  with fused kernels; logs a warning if fallback occurs and cleanly honors
  explicit opt-out (`--no-ariax-formers` or `AFM_DISABLE=1`).
- **Distogram-only design steps (`FoldOutputMode.DISTOGRAM`):** skips structure
  diffusion and `ConfidenceHead` on non-confidence optimization steps (`0..129`
  of `150`), executing full structure sampling and confidence scoring only on
  the final confidence tail (`130..149`) and critic evaluation.
- **Target caching & zero-duplicate model residency:** computes and caches
  static target template pair bias (`TemplateBiasCache`) and detached target
  `ESMC-6B` embeddings (`TargetBinderESMCEncoderCache`) once per target, and
  shares a single `ESMCForMaskedLM` and a single `ESMFold2ExperimentalModel`
  across inversion, masked PLM loss, and critic scoring — eliminating duplicate
  model weights in GPU and unified memory.
- **Batched design, lean checkpoints & early exit:** flattened `B > 1` masked
  PLM scoring (`--design-batch-size`), `topk`-based contact/hotspot losses,
  constant-size `lean_v2` checkpoints paired with append-only JSONL telemetry,
  late-window trajectory candidate harvesting (`harvest_extra_candidates`), and
  configurable `early_exit` (`shadow` default; `safe` / `balanced` opt-in).
- **Fast native Mol-1 validation across CUDA, Apple Silicon, and Cloud TPU:**
  replaces Protenix as the default validator with compiled C++/CUDA/Metal
  `cf-af3 --model=mol1` and vendored JAX/Pallas `mol1_tpu` (persistent HBM
  weights and cached XLA executables), combining cached target-only MSAs,
  Slot-0/Slot-1 templates, and `interface_v1` pose gating while keeping
  Protenix V2 available as an optional secondary or standalone evaluator.

See [Runtime & scaling](guide/runtime-and-scaling.md) for memory tiers,
precision policies, kernel controls, and phase profiling with
`scripts/benchmark_design_phases.py`.

## Quickstart

### Linux / NVIDIA CUDA

Requires an NVIDIA GPU (80 GB recommended; tested on A100, H100, H200, RTX PRO
6000 Blackwell, B200, and B300 with CUDA 12.8+) and Python 3.12. See
[Installation & requirements](guide/installation.md) for CUDA 13.0, Cloud TPU,
and disk details.

**1. Install** — creates an isolated `uv` environment, installs Biohub ESM,
`ariax-formers`, the default Mol-1 validator (`cf-af3` + `mol1.int8.bin.zst`),
and preloads `cutoff2025` and `fast-cutoff2025` checkpoints. Add
`--with-protenix` to also install optional Protenix V2:

```bash
git clone https://github.com/cytokineking/esmfold2-pipeline.git
cd esmfold2-pipeline
./install.sh
source "$HOME/esmfold2/env.sh"
```

**2. Verify the environment** with preflights and a 2-step GPU check:

```bash
uv run esmfold2-pipeline check-env --esm-repo "$ESM_REPO"
uv run esmfold2-pipeline check-mol1

uv run esmfold2-pipeline launch \
  --target-name toy_target \
  --target-sequence ACDEFGHIKLMNPQRSTVWY \
  --scaffold miniprotein \
  --num-designs 1 --steps 2 --model fast-cutoff2025 \
  --out runs/gpu-check --esm-repo "$ESM_REPO" --gpu-id 0

uv run esmfold2-pipeline status runs/gpu-check
uv run esmfold2-pipeline status runs/gpu-check --json
```

**3. Run a production campaign.** Pass `--gpus all` to use every visible GPU or
`--gpus 0,1` / `--gpus 0-3` for a subset:

```bash
uv run esmfold2-pipeline launch \
  --target-name custom_antigen \
  --target-sequence ACDEFGHIKLMNPQRSTVWY \
  --scaffold miniprotein \
  --num-designs 100 --length 65-150 --steps 150 --model cutoff2025 \
  --out runs/custom-antigen-n100 --esm-repo "$ESM_REPO" --gpus all
```

For structural targets, custom frameworks, loss overrides, or validation
settings, write a YAML config and run `launch config.yaml` — see
[YAML configuration](guide/configuration.md) and
[`example_configs/`](example_configs/). `launch` writes metrics, shortlist,
selected structures, and (when `validation` is configured or `--validate-model`
/ `--protenix` is passed) validation and ranking outputs. Resume any interrupted
campaign by rerunning `launch config.yaml` or `launch runs/custom-antigen-n100`.

### Apple Silicon

In a native arm64 terminal with `git`, `uv`, and Xcode Command Line Tools
installed:

```bash
./install-macos.sh
source "$HOME/esmfold2-mac/env.sh"
esmfold2-pipeline launch example_configs/apple/pdl1-vhh.yaml --esm-repo "$ESM_REPO"
```

`./install-macos.sh` sets up Python 3.12 with PyTorch/MPS, `ariax-formers`
(best-effort), and the default Mol-1 Metal validator (`cf-af3` +
`mol1.int8.bin.zst`; `--no-mol1` to skip, `--mol1-ref` to pin a specific
`sokrypton/colabfold-metal` ref). Add `--protenix-data /path/to/protenix-data`
for optional Protenix V2 validation. See the
[Apple Silicon guide](guide/apple-silicon.md) for memory settings and Metal
status.

## Design modalities

`num_designs` is always the total candidate count; antibody campaigns distribute
candidates round-robin across the selected frameworks.

| Scaffold | Description | Frameworks |
| --- | --- | --- |
| `miniprotein` | De novo miniprotein binders (default length `65-150`) | n/a |
| `scfv` | scFv binders on clinical VH–linker–VL frameworks | [panel ↗](src/esmfold2_pipeline/frameworks/scfv/README.md) |
| `vhh` | Single-domain VHH / nanobody binders | [panel ↗](src/esmfold2_pipeline/frameworks/vhh/README.md) |

<details>
<summary><b>Structure target with hotspots (miniprotein)</b></summary>

```bash
uv run esmfold2-pipeline launch \
  --target-name il2rb \
  --target-structure /path/to/target.cif \
  --chains A --hotspot A:88,91 \
  --scaffold miniprotein \
  --num-designs 100 --length 65-150 --steps 150 --model cutoff2025 \
  --out runs/il2rb-hotspot-n100 --esm-repo "$ESM_REPO" --gpus all
```

Details: [Structure targets & hotspots](guide/structure-targets.md).
</details>

<details>
<summary><b>scFv campaign (clinical framework sweep)</b></summary>

```bash
uv run esmfold2-pipeline launch \
  --target-name custom_antigen_scfv \
  --target-sequence ACDEFGHIKLMNPQRSTVWY \
  --scaffold scfv --frameworks all \
  --num-designs 300 --steps 150 --model cutoff2025 \
  --out runs/custom-antigen-scfv-n300 --esm-repo "$ESM_REPO" --gpus all
```

Pass `--frameworks trastuzumab,atezolizumab` for a subset.
</details>

<details>
<summary><b>VHH campaign (single-domain)</b></summary>

```bash
uv run esmfold2-pipeline launch \
  --target-name custom_antigen_vhh \
  --target-sequence ACDEFGHIKLMNPQRSTVWY \
  --scaffold vhh --frameworks caplacizumab,vobarilizumab_il6r \
  --num-designs 300 --steps 150 --model cutoff2025 \
  --out runs/custom-antigen-vhh-n300 --esm-repo "$ESM_REPO" --gpus all
```

scFv and VHH campaigns default to `mosaic_cdr` contact mode; add
`--mosaic-framework-contact-penalty-weight 1.0` to discourage framework-mediated
target contacts.
</details>

## Results

Independent structure validation filters out high-confidence design poses that
fail to refold into the same binding interface. Below are designs against
**KRAS-G12C peptide VVVGACGVGK presented by HLA-A\*11:01** (peptide set as
hotspot, 100 designs each, `fast-cutoff2025`), plotting ESMFold2 ipTM against
independent validator ipTM, colored by target-aligned binder Cα RMSD (validator
rejections circled in red). High confidence from both models coupled to low RMSD
isolates consistent binding poses.

| Miniprotein | VHH |
| :---: | :---: |
| ![Miniprotein: ESMFold2 ipTM vs validator ipTM, colored by binder RMSD](assets/miniprotein_iptm_correlation.png) | ![VHH: ESMFold2 ipTM vs validator ipTM, colored by binder RMSD](assets/vhh_iptm_correlation.png) |

## Ranking

Selection and final hit ranking are separate stages:

- **Without validation**, designs rank by scoped ESMFold2 binder-target ipTM
  (then distogram contact proxy).
- **With validation**, `selection_rank` (`esmfold2_rank` in
  `combined_ranking.csv`) records the ESMFold2 order used to admit candidates.
  `final_rank` (`rank`) is computed by `analyze` after validation and prefixes
  paired structures in `ranked_results/top_ranked/`.

For **Mol-1** (default, `interface_v1` pose gating with `ib_rmsd <= 2.5 Å`,
`epitope_rmsd <= 2.5 Å`, `fnat >= 0.50`), `analysis.ranking.mode: auto` uses
**`consensus_v2`**:

```text
evaluator_score  = sqrt(validator_iptm * validator_ipsae)
confidence_score = esmfold2_iptm^0.50 * validator_iptm^0.25 * validator_ipsae^0.25
agreement_score  = (
    exp(-0.5 * (ib_rmsd / scale)^2)
  * exp(-0.5 * (epitope_rmsd / scale)^2)
  * fnat
)^(1/3)
final_score      = confidence_score^(1 - rmsd_weight) * agreement_score^rmsd_weight
```

For **Protenix-only** campaigns, `mode: auto` uses `consensus`, where
`agreement_score = exp(-0.5 * (binder_rmsd / scale)^2)` with default
`max_binder_rmsd_angstrom: 2.5` and `rmsd_weight: 0.10`. Eligible designs land
in `ranked_results/combined_ranking.csv`; every analyzed row (including
exclusions and secondary evaluator scores when dual evaluators run) is preserved
in `ranked_results/ranking_diagnostics.csv`. Rerank any completed campaign
without refolding:

```bash
uv run esmfold2-pipeline analyze /path/to/campaign --top-k 100
```

## Output at a glance

<details>
<summary>Campaign directory tree</summary>

```text
campaign/
  config.yaml
  resolved_config.yaml
  campaign.sqlite              # SQLite schema v6 ledger
  target/                      # structure-derived targets only
  logs/
    design_workers/
    validation_workers/
    telemetry/                 # per-candidate step telemetry JSONL
  esmfold2/
    structures/                # predicted complex PDBs
    metrics_all.csv            # aggregate
    selected_designs.csv       # select
    selected_structures/       # export
  validation/
    mol_1/                     # default Mol-1 validation outputs
      validation_results.csv
      structure_samples.csv
      validation_summary.json
    protenix_v2/               # present when optional Protenix V2 is run
  ranked_results/
    combined_ranking.csv
    ranking_diagnostics.csv
    ranking_summary.json
    plots/
    top_ranked/
      esmfold2/                # rank0001_<candidate>_esmfold2.pdb …
      mol_1/                   # rank0001_<candidate>_mol_1.cif …
```

Full tree and column schemas: [Output layout](guide/outputs.md).
</details>

Run `status` to reconcile SQLite against expected artifacts (`status --json`
emits the versioned schema v1 contract for automation). Never copy a live
`campaign.sqlite` directly; snapshot it with Python's
`sqlite3.Connection.backup()` and verify `PRAGMA integrity_check = ok`.

## Documentation

| Guide | What's inside |
| --- | --- |
| [Installation & requirements](guide/installation.md) | Linux/CUDA, Apple Silicon, Cloud TPU, Mol-1 + `ariax-formers`, optional Protenix V2. |
| [YAML configuration](guide/configuration.md) | Full YAML schema: `target`, `binder`, `campaign`, `loss`, `validation`, `analysis`. |
| [CLI reference](guide/cli-reference.md) | Every subcommand, flag, multi-GPU/TPU execution, and resume recovery. |
| [Structure targets & hotspots](guide/structure-targets.md) | Target modes, hotspots, Mosaic CDR targeting, indexing, distogram conditioning. |
| [Structural validation](guide/validation.md) | Default Mol-1 (`cf-af3` / `mol1_tpu`), `interface_v1` pose gating, optional Protenix V2, consensus ranking. |
| [Runtime & scaling](guide/runtime-and-scaling.md) | Multi-GPU/TPU workers, `ariax-formers`, design-loop optimizations, memory tiers, profiling. |
| [Output layout](guide/outputs.md) | Directory tree, CSV/JSON columns, SQLite schema v6, lean checkpoints and telemetry. |
| [Apple Silicon](guide/apple-silicon.md) | Native PyTorch/MPS setup, memory/precision tuning, and Mol-1 Metal status. |
| [Machine image build](deploy/image/README.md) | Reproducible Ubuntu GPU bootstrap, SBOM/manifests, and qualification. |

## Current limitations

- Direct `target.sequence` input supports a single target chain; use
  `target.structure` for multichain targets.
- Exactly one ESMFold2 critic per campaign.
- `select` does not compute or filter on isoelectric point (pI); apply a
  minibinder `pI > 6.0` filter externally when desired.
- Mol-1 validates miniprotein, VHH, and scFv campaigns (bundled or custom
  CDR-stripped templates). Optional Protenix V2 requires bundled structural
  templates for scFv and does not support scFv binder MSAs.
- Design execution runs on NVIDIA CUDA GPUs and Apple Silicon MPS; Cloud TPU
  execution currently covers Mol-1 structural validation (`mol1_tpu`).

## License

`esmfold2-pipeline` is licensed under the **Ariax Bio Source-Available License
1.2 (`LicenseRef-AriaxBio-SAL-1.2`)** — see [LICENSE](LICENSE). Academic,
non-commercial, and qualifying internal commercial research (as well as
qualifying contract research / consulting under Section 3(ii)) are permitted,
and Ariax Bio makes no claim on your generated Outputs (sequences, structures,
scores, or molecules). Execution Services and restricted Commercial Offerings
require a separate signed commercial license (`licensing@ariax.bio`).

- **Third-party notices:** [LICENSES/THIRD_PARTY_NOTICES.md](LICENSES/THIRD_PARTY_NOTICES.md)
- **AI agent & provider policy:** [AGENTS.md](AGENTS.md) and [CLAUDE.md](CLAUDE.md)
- **Policy rationale:** [docs/AI_POLICY_RATIONALE.md](docs/AI_POLICY_RATIONALE.md)

## Built on

- **[Biohub ESM](https://github.com/Biohub/esm)** — ESMFold2 model runtime and
  binder-design method.
- **[cytokineking/ariax-formers](https://github.com/cytokineking/ariax-formers)**
  — fused ESMFold2/ESMC attention and triangle kernels.
- **[molence/Mol-1](https://github.com/molence/Mol-1)** &
  **`sokrypton/colabfold-{cuda,metal,cpp}`** — default native structure
  validation (`cf-af3 --model=mol1`) and Cloud TPU `mol1_tpu` execution.
- **[cytokineking/Protenix](https://github.com/cytokineking/Protenix)** —
  template-capable Protenix fork for optional secondary validation.
- **scFv framework provenance:**
  [Thera-SAbDab](https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/therasabdab/search/?all=true).
