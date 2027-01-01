from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

from esmfold2_pipeline.design.losses import get_mid_points


def binding_confidence_entropy(
    distogram_logits,
    bin_distance,
    cutoff: float,
    *,
    torch_module: Any | None = None,
):
    """Pair entropy within cutoff, matching the ESM tutorial proxy metric."""

    torch = _torch(torch_module)
    probs = torch.softmax(distogram_logits, dim=-1)
    if hasattr(bin_distance, "to") and hasattr(distogram_logits, "device"):
        bin_distance = bin_distance.to(distogram_logits.device)
    cutoff_mask = bin_distance < cutoff
    p_cut = probs[..., cutoff_mask]
    p_cut = p_cut / (p_cut.sum(-1, keepdim=True) + 1e-8)
    return -(p_cut * torch.log(p_cut + 1e-10)).sum(-1)


def entropy_to_confidence(mean_entropy: float) -> float:
    """Map mean pair entropy to [0, 1]; lower entropy means higher confidence."""

    return float(max(0.0, min(1.0, 1.0 - mean_entropy / math.log(51))))


def compute_distogram_iptm_proxy(
    distogram_logits,
    target_length: int,
    binder_sequence: str,
    is_antibody: bool | None,
    *,
    cdr_indices: tuple[int, ...] | None = None,
    bin_distance=None,
    batch_index: int = 0,
    torch_module: Any | None = None,
) -> dict[str, float]:
    """Algorithm 15 distogram iPTM proxy from the ESM tutorial.

    The tutorial derives antibody CDR indices through ANARCI. The local design
    loop already owns CDR accounting, so antibody callers must pass CDR indices
    explicitly.
    """

    torch = _torch(torch_module)
    if distogram_logits.ndim == 4:
        if batch_index < 0 or batch_index >= distogram_logits.shape[0]:
            raise IndexError(
                f"batch_index {batch_index} out of range for batch size "
                f"{distogram_logits.shape[0]}"
            )
        distogram_logits = distogram_logits[batch_index]
    elif batch_index != 0:
        raise ValueError(
            f"batch_index must be 0 for 3D distogram_logits, got {batch_index}"
        )

    binder_length = len(binder_sequence)
    if distogram_logits.shape[0] != target_length + binder_length:
        raise AssertionError(
            f"{distogram_logits.shape[0]} != {target_length + binder_length}"
        )

    if bin_distance is None:
        device = getattr(distogram_logits, "device", None)
        bin_distance = get_mid_points(torch, device=device)
        if hasattr(bin_distance, "to") and device is not None:
            bin_distance = bin_distance.to(device)
    binder_start = target_length

    def mean_lowest_k(entropies, k: int) -> float:
        sorted_entropies, _indices = torch.sort(entropies.reshape(-1))
        count = (
            int(sorted_entropies.numel())
            if hasattr(sorted_entropies, "numel")
            else int(sorted_entropies.size)
        )
        k = min(k, count)
        return float(sorted_entropies[:k].mean())

    binder_to_target_entropy = binding_confidence_entropy(
        distogram_logits[binder_start:, :target_length, :],
        bin_distance,
        cutoff=22.0,
        torch_module=torch,
    )
    distogram_iptm_proxy = entropy_to_confidence(
        mean_lowest_k(binder_to_target_entropy, k=binder_length)
    )

    if not is_antibody:
        cdr_distogram_iptm_proxy = float("nan")
    else:
        if not cdr_indices:
            raise ValueError("antibody distogram iPTM proxy requires CDR indices")
        cdr_rows = [binder_start + index for index in cdr_indices]
        cdr_to_target_entropy = binding_confidence_entropy(
            distogram_logits[cdr_rows, :target_length, :],
            bin_distance,
            cutoff=22.0,
            torch_module=torch,
        )
        cdr_distogram_iptm_proxy = entropy_to_confidence(
            mean_lowest_k(cdr_to_target_entropy, k=len(cdr_indices))
        )

    return {
        "distogram_iptm_proxy": distogram_iptm_proxy,
        "cdr_distogram_iptm_proxy": cdr_distogram_iptm_proxy,
    }


def _resolve_batch_cdr_indices(
    cdr_indices: tuple[int, ...] | Sequence[tuple[int, ...] | None] | None,
    batch_size: int,
) -> list[tuple[int, ...] | None]:
    if cdr_indices is None:
        return [None] * batch_size
    if not cdr_indices:
        return [()] * batch_size
    if cdr_indices[0] is None or isinstance(cdr_indices[0], (tuple, list)):
        if len(cdr_indices) != batch_size:
            raise ValueError(f"Expected {batch_size} per-lane cdr_indices entries, got {len(cdr_indices)}")
        return [None if e is None else tuple(e) for e in cdr_indices]
    return [tuple(int(i) for i in cdr_indices)] * batch_size


def compute_distogram_iptm_proxy_batch(
    distogram_logits,
    target_length: int,
    binder_sequences: Sequence[str],
    is_antibody: bool | None,
    *,
    cdr_indices: tuple[int, ...] | Sequence[tuple[int, ...] | None] | None = None,
    bin_distance=None,
    torch_module: Any | None = None,
) -> list[dict[str, Any]]:
    torch = _torch(torch_module)
    sequences = list(binder_sequences)
    if distogram_logits.ndim not in (3, 4):
        raise ValueError(f"Expected 3D or 4D distogram_logits, got shape {tuple(distogram_logits.shape)}")
    batch_size = int(distogram_logits.shape[0]) if distogram_logits.ndim == 4 else 1
    row_dim = 1 if distogram_logits.ndim == 4 else 0
    if distogram_logits.shape[row_dim] != distogram_logits.shape[row_dim + 1]:
        raise AssertionError(f"Expected square distogram matrix, got {distogram_logits.shape[row_dim]}x{distogram_logits.shape[row_dim + 1]}")
    if len(sequences) != batch_size:
        raise ValueError(f"Expected {batch_size} binder_sequences, got {len(sequences)}")
    if bin_distance is None:
        device = getattr(distogram_logits, "device", None)
        bin_distance = get_mid_points(torch, device=device)
        if hasattr(bin_distance, "to") and device is not None:
            bin_distance = bin_distance.to(device)
    lane_cdrs = _resolve_batch_cdr_indices(cdr_indices, batch_size)
    results: list[dict[str, Any]] = []
    for i, seq in enumerate(sequences):
        lane = distogram_logits[i] if distogram_logits.ndim == 4 else distogram_logits
        valid_len = target_length + len(seq)
        if valid_len > lane.shape[0]:
            raise AssertionError(f"{valid_len} > {lane.shape[0]}")
        results.append(
            compute_distogram_iptm_proxy(
                lane[:valid_len, :valid_len, :], target_length, seq, is_antibody,
                cdr_indices=lane_cdrs[i], bin_distance=bin_distance, batch_index=0, torch_module=torch,
            )
        )
    return results


def _torch(torch_module: Any | None):
    if torch_module is not None:
        return torch_module
    import torch  # type: ignore

    return torch
