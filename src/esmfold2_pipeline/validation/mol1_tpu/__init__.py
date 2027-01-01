# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).
#
# Ported from TurboCraft2 ``bindcraft._mol1_tpu``.
# Upstream provenance:
#   - Mol-1 (Molence Bio, https://github.com/molence/Mol-1): Apache-2.0.
#   - colabfold-cuda / colabfold-cpp (Sergey Ovchinnikov): Beerware license.

"""Vendored Cloud TPU Mol-1 inference engine (JAX + Pallas Mosaic).

Ports ``sokrypton/colabfold-cuda``'s fast ``cf-af3 --model=mol1`` execution graph
to Google Cloud TPUs (``v5e``, ``v6e`` Trillium, ``v5p`` Megacore), reusing
``sokrypton/colabfold-cpp``'s pure-CPU ``af3-featurise`` / ``fetch-weights``
front-end and optional ``ariax-formers`` / ``bindcraft._engine.tpu`` Flash
Triangle Attention kernels.

This package avoids importing ``jax`` at package import time so CPU-only
callers can use scoring, sidecar, weight verification, and CLI parsing helpers
without JAX installed.
"""
from __future__ import annotations

from .scoring import (
    LOGICAL_SCORE_SIDECAR_SUFFIX,
    logical_score_sidecar_path,
    write_logical_score_sidecar,
)
from .weights import verify_weight_sha256

__all__ = [
    "LOGICAL_SCORE_SIDECAR_SUFFIX",
    "logical_score_sidecar_path",
    "verify_weight_sha256",
    "write_logical_score_sidecar",
]
