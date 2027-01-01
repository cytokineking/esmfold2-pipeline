<!-- SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2 -->
# Third-Party Notices for `esmfold2-pipeline`

`esmfold2-pipeline` is licensed under the **Ariax Bio Source-Available License 1.2 (`LicenseRef-AriaxBio-SAL-1.2`)** — see [LICENSE](../LICENSE).

Separately licensed third-party software, models, weights, and datasets used by or adapted within `esmfold2-pipeline` remain governed by their respective upstream terms (`LICENSE` Section 1 and Section 4).

---

## 1. Adapted In-Repository Material

### `esmfold2-mlx` (MIT License)

- **Upstream:** [abhi0raj/esmfold2-mlx](https://github.com/abhi0raj/esmfold2-mlx) (`Copyright (c) 2026 the esmfold2-mlx authors`, MIT License), incorporating notice for [Biohub/esm](https://github.com/Biohub/esm) (`Copyright 2026 Chan Zuckerberg Biohub, Inc.`, MIT License).
- **Use in repository:** Apple Silicon split-weight projection and transition optimization in `src/esmfold2_pipeline/esm_adapter/mps.py` (`optimize_mps_trunk`).
- **Accompanying license and notice files:**
  - [`src/esmfold2_pipeline/notices/esmfold2-mlx-LICENSE.txt`](../src/esmfold2_pipeline/notices/esmfold2-mlx-LICENSE.txt)
  - [`src/esmfold2_pipeline/notices/esmfold2-mlx-NOTICE.txt`](../src/esmfold2_pipeline/notices/esmfold2-mlx-NOTICE.txt)

---

## 2. Separately Installed & External Validation / Runtime Components

The following external tools, models, and weights are **not redistributed** inside this repository; they are cloned, built, or downloaded from their upstream sources during installation or runtime under their own licenses:

| Component | Upstream Source | License | Role in `esmfold2-pipeline` |
| --- | --- | --- | --- |
| **Mol-1** | [molence/Mol-1](https://github.com/molence/Mol-1) (quantized weights via [sokrypton/af3-any-model](https://huggingface.co/sokrypton/af3-any-model)) | Apache-2.0 | Default structure validator (`cf-af3 --model=mol1` and Cloud TPU `esmfold2_pipeline.validation.mol1_tpu`). |
| **`colabfold-cuda`, `colabfold-metal`, `colabfold-cpp`** | `sokrypton/colabfold-{cuda,metal,cpp}` (Sergey Ovchinnikov) | Beerware | Compiled standalone `cf-af3` and `af3-featurise` binaries built by `scripts/install_mol1.sh`. |
| **Protenix** | [cytokineking/Protenix](https://github.com/cytokineking/Protenix) | Apache-2.0 | Optional additional structure validator (`protenix-v2`), installed via `--with-protenix` or `--protenix-data`. |
| **Biohub ESM / ESMFold2 / ESMC** | [Biohub/esm](https://github.com/Biohub/esm) | MIT (code); upstream model card / Biohub Acceptable Use Policy (weights) | Core ESMFold2 and ESMC runtime and binder-design methodology. |
| **`ariax-formers`** | [cytokineking/ariax-formers](https://github.com/cytokineking/ariax-formers) | `LicenseRef-AriaxBio-SAL-1.2` | Default fused attention and triangle kernel accelerator for ESMFold2 and ESMC. |

---

## 3. Scientific & Data Attributions

- **[escalante-bio/mosaic](https://github.com/escalante-bio/mosaic)** — antibody CDR contact-targeting concepts informing the `mosaic_cdr` loss mode.
- **[Thera-SAbDab](https://opig.stats.ox.ac.uk/webapps/sabdab-sabpred/therasabdab/search/?all=true)** — clinical therapeutic antibody provenance for the bundled scFv framework panel (`src/esmfold2_pipeline/frameworks/scfv/`).
