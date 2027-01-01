# Structure Targets & Hotspots

[← Back to README](../README.md) · [Documentation index](README.md)

## Target input modes

Target input supports two mutually exclusive modes:

**Direct sequence targets** provide a single-chain target protein sequence:

```yaml
target:
  name: custom_target
  sequence: ACDEFGHIKLMNPQRSTVWY
```

**Structure-derived targets** use a `.pdb`, `.cif`, or `.mmcif` file. The
pipeline parses the target, resolves chain and residue selectors, writes
normalized artifacts under `target/`, and attaches target distogram
conditioning during design and critic folds:

```yaml
target:
  name: custom_structure_target
  structure: /path/to/target.cif
  chains: [A, C]
```

## Full structure-target example

```yaml
target:
  name: il2rb_hotspot
  structure: /path/to/target.cif
  chains: [A]
  structure_indexing: auth_seq_id
  crop: ["1-130"]
  hotspots: "A:88,91"
  conditioning:
    mode: distogram

binder:
  scaffold: miniprotein
  length: 80-140

campaign:
  num_designs: 20
  inversion_model: cutoff2025
  critics:
    - cutoff2025
  steps: 150

loss:
  hotspot_loss_mode: entropy_hotspot
  hotspot_contact_weight: 2.0
  hotspot_distogram_contact_cutoff_angstrom: 20.0
  hotspot_critic_contact_cutoff_angstrom: 5.0
  hotspot_num_contacts: 1
  hotspot_contact_probability_target: 0.6

output: /path/to/runs/il2rb-hotspot-n20
```

## Hotspots

Hotspots accept chain-keyed mappings or BindCraft-style strings:

```yaml
target:
  hotspots:
    A: [88, 91]
```

```yaml
target:
  hotspots: "A:88,91"
```

Hotspots serve two roles:

- Steer the design loss toward the chosen epitope residues.
- Enable heavy-atom hotspot-contact gating during `select` and validation
  reporting (`Mol-1` and optional `Protenix V2`).

### Mosaic CDR contact mode for scFv and VHH

For `scfv` and `vhh` scaffolds, the default contact mode is `mosaic_cdr`, which
replaces the whole-binder target attraction with a CDR-scoped entropy contact
loss:

- Without `target.hotspots`: CDRs are attracted to any selected target residue.
- With `target.hotspots`: CDRs are attracted to the hotspot residues.
- Framework residues do not participate in the attractive term.

Set `loss.binder_target_contact_mode: legacy` to restore whole-binder target
attraction. In `mosaic_cdr` mode, legacy design-time hotspot losses are not
added on top; `hotspot_critic_contact_cutoff_angstrom` still controls final
hotspot pass/fail reporting.

To actively penalize framework-mediated target contacts, set a positive
`mosaic_framework_contact_penalty_weight` (`1.0` is a standard starting value):

```yaml
target:
  structure: /path/to/pmhc.pdb
  chains: [A, C]
  hotspots: "C:1-10"
  conditioning:
    mode: distogram
    assembly: auto

binder:
  scaffold: vhh
  frameworks: all

loss:
  binder_target_contact_mode: mosaic_cdr
  mosaic_cdr_contact_weight: 0.5
  mosaic_cdr_contact_cutoff_angstrom: 22.0
  mosaic_cdr_num_target_contacts: 3
  mosaic_framework_contact_penalty_weight: 1.0
  mosaic_framework_contact_penalty_scope: target_all
```

`mosaic_framework_contact_penalty_scope` (`auto`, `hotspot`, `target_all`)
controls only the penalty target mask; CDR attraction always targets configured
hotspots when present.

## Structure indexing

- `auth_seq_id`: match author residue numbering from the PDB/mmCIF file.
- `label_seq_id`: match mmCIF label numbering.
- `auto` (default): accept unambiguous selectors and fail if author and label
  numbering disagree.

## Distogram conditioning

Structure-target conditioning applies across `miniprotein`, `scfv`, and `vhh`
campaigns. Same-chain target distograms condition each selected target chain,
and `conditioning.assembly: auto` (default) also conditions selected
target-target chain-pair blocks on multichain targets during both design and
critic folds (`assembly: false` opts out). Target-binder geometry is always
predicted freely.

Target distances are injected as pair features before the folding trunk; if the
selected model lacks the required distance-bin embedding, the pipeline fails
fast. The normalized target file (`target/normalized_target.cif`) is also
reused automatically as the Slot-0 structural template during Mol-1 validation
(and optional Protenix V2 validation) when `use_template` is `auto` or `true`.

### Partial templates for unresolved residues

When a structure has missing coordinates whose full sequence register is
recoverable from mmCIF metadata, PDB `SEQRES`, or `target.structure.sequences`,
distogram conditioning masks out unresolved pairs automatically while keeping
the full target sequence in the folded complex.

Structure-backed targets default to `conditioning.mode: distogram`, including
YAML-free `launch --target-structure` runs. Set `conditioning.mode: none` to
disable conditioning, or set `conditioning.require_resolved: true` to reject
structures with any unresolved representative coordinates:

```yaml
target:
  conditioning:
    mode: distogram
    require_resolved: true
```

## PDB output limit

Selected target chains and the auto-assigned binder chain must map to unique
single-character PDB chain IDs; `check` fails early if chain IDs are
multi-character or collide.
