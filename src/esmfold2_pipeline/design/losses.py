from __future__ import annotations

from collections.abc import Sequence
import contextlib
from typing import Any

import numpy as np

from esmfold2_pipeline.config import HOTSPOT_LOSS_MODES


LOSS_WEIGHTS = {"intra_contact": 0.5, "inter_contact": 0.5, "glob": 0.2}

_MAX_CACHE_ENTRIES = 128
_TENSOR_CACHE: dict[tuple[Any, ...], tuple[Any, Any]] = {}


def clear_loss_caches() -> None:
    _TENSOR_CACHE.clear()


def _cache_creation_context(torch_module: Any) -> contextlib.ExitStack:
    stack = contextlib.ExitStack()
    for attr, args in (("inference_mode", (False,)), ("no_grad", ())):
        fn = getattr(torch_module, attr, None)
        if callable(fn):
            stack.enter_context(fn(*args))
    return stack


def _has_inference_tensor(val: Any) -> bool:
    if isinstance(val, tuple):
        return any(_has_inference_tensor(v) for v in val)
    fn = getattr(val, "is_inference", None)
    return bool(fn()) if callable(fn) else False


def _get_cached_tensor(torch, key: tuple[Any, ...], builder):
    full_key = (id(torch), *key)
    cached = _TENSOR_CACHE.get(full_key)
    if cached is not None and cached[0] is torch and not _has_inference_tensor(cached[1]):
        return cached[1]
    # Never cache inference-mode tensors: warming inside torch.inference_mode()
    # would otherwise break subsequent differentiable backward passes.
    with _cache_creation_context(torch):
        val = builder()
    if len(_TENSOR_CACHE) >= _MAX_CACHE_ENTRIES:
        _TENSOR_CACHE.clear()
    _TENSOR_CACHE[full_key] = (torch, val)
    return val


def get_mid_points(
    torch_module: Any | None = None,
    *,
    device: Any | None = None,
    dtype: Any | None = None,
):
    torch = _torch(torch_module)

    def _build():
        boundaries = torch.linspace(2, 52.0, 127)
        exp_boundaries = torch.cat((torch.tensor([1.0]), boundaries, torch.tensor([57.0])))
        mid = (exp_boundaries[:-1] + exp_boundaries[1:]) / 2
        return mid.to(device=device, dtype=dtype) if (device is not None or dtype is not None) else mid

    return _get_cached_tensor(
        torch,
        ("mid", None if device is None else str(device), None if dtype is None else str(dtype)),
        _build,
    )


def _resolve_bin_distances(torch, bin_distances, distogram_logits, *, cast_dtype: bool = True):
    dev = distogram_logits.device
    dt = distogram_logits.dtype if cast_dtype else None
    if bin_distances is None:
        return get_mid_points(torch, device=dev, dtype=dt)
    if bin_distances.device != dev or (dt is not None and bin_distances.dtype != dt):
        return bin_distances.to(device=dev, dtype=dt) if dt is not None else bin_distances.to(dev)
    return bin_distances


def _cached_separation_mask(torch, full_len: int, min_sep: int, device):
    return _get_cached_tensor(
        torch,
        ("sep", full_len, min_sep, str(device)),
        lambda: torch.abs((p := torch.arange(full_len, device=device))[:, None] - p[None, :]) >= min_sep,
    )


def _cached_binder_target_masks(torch, full_len: int, binder_length: int, device):
    def _build():
        is_binder = torch.arange(full_len, device=device) >= (full_len - binder_length)
        return is_binder, ~is_binder

    return _get_cached_tensor(torch, ("bt", full_len, binder_length, str(device)), _build)


def _cached_index_tensor(torch, indices: tuple[int, ...], device):
    return _get_cached_tensor(
        torch,
        ("idx", indices, str(device)),
        lambda: torch.tensor(list(indices), device=device, dtype=torch.long),
    )


def _cached_index_mask(torch, full_len: int, indices: tuple[int, ...], device):
    def _build():
        mask = torch.zeros(full_len, dtype=torch.bool, device=device)
        if indices:
            mask[_cached_index_tensor(torch, indices, device)] = True
        return mask

    return _get_cached_tensor(torch, ("mask", full_len, indices, str(device)), _build)


def _normalize_token_mask(torch, mask, *, batch_size: int, full_len: int, device, name: str):
    norm = mask.to(device=device, dtype=torch.bool)
    if norm.ndim == 1 and norm.shape[0] == full_len:
        return norm
    if norm.ndim == 2 and norm.shape == (batch_size, full_len):
        return norm
    raise ValueError(f"Expected 1D ({full_len},) or 2D {(batch_size, full_len)} {name}, got {tuple(norm.shape)}")


def _resolve_binder_target_masks(
    torch,
    *,
    batch_size: int,
    full_len: int,
    binder_length: int,
    device,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    if binder_length <= 0 or binder_length > full_len:
        raise ValueError(f"binder_length {binder_length} is outside valid range [1, {full_len}]")
    target_length = full_len - binder_length
    eff_binder, eff_target = _cached_binder_target_masks(torch, full_len, binder_length, device)
    # Canonical layout: target [0, T), valid binder [T, T + L_i), padding [T + L_i, full_len).
    if binder_lengths is not None:
        lengths = tuple(int(x) for x in binder_lengths)
        if len(lengths) != batch_size:
            raise ValueError(f"Expected {batch_size} binder_lengths, got {len(lengths)}")
        for length in lengths:
            if length <= 0 or length > binder_length:
                raise ValueError(f"binder length {length} is outside valid range [1, {binder_length}]")
        if not all(length == binder_length for length in lengths):
            positions = torch.arange(full_len, device=device)
            ends = torch.tensor([target_length + x for x in lengths], device=device, dtype=torch.long)[:, None]
            len_valid = positions[None, :] < ends
            eff_binder = eff_binder[None, :] & len_valid
            eff_target = eff_target[None, :] & len_valid
    if binder_mask is not None:
        raw_b = _normalize_token_mask(torch, binder_mask, batch_size=batch_size, full_len=full_len, device=device, name="binder_mask")
        eff_binder, eff_target = eff_binder & raw_b, eff_target & (~raw_b)
    if chain_mask is not None:
        valid = _normalize_token_mask(torch, chain_mask, batch_size=batch_size, full_len=full_len, device=device, name="chain_mask")
        eff_binder, eff_target = eff_binder & valid, eff_target & valid
    return eff_binder, eff_target, (eff_binder[:, None, :] if eff_binder.ndim == 2 else eff_binder)


def _has_pad_masks(binder_lengths, binder_mask, chain_mask) -> bool:
    return binder_lengths is not None or binder_mask is not None or chain_mask is not None


def _masked_row_mean(torch, values, row_mask_source, row_indices):
    row_valid = row_mask_source.index_select(dim=-1, index=row_indices)
    if row_valid.ndim == 1:
        row_valid = row_valid[None, :]
    denom = row_valid.to(values.dtype).sum(dim=-1).clamp_min(1.0)
    return torch.where(row_valid, values, values.new_zeros(())).sum(dim=-1) / denom


def binned_entropy(
    dgram,
    bin_distance,
    cutoff: float,
    *,
    torch_module: Any | None = None,
):
    torch = _torch(torch_module)
    bin_distance = bin_distance.to(device=dgram.device, dtype=dgram.dtype)
    bin_mask = ~(bin_distance < cutoff)
    masked_dgram = dgram - (1e7 * bin_mask)
    px = torch.softmax(masked_dgram, dim=-1)
    log_px = torch.log_softmax(dgram, dim=-1)
    return -(px * log_px).sum(-1)


def masked_min_k(
    x,
    mask,
    k: int,
    *,
    torch_module: Any | None = None,
):
    torch = _torch(torch_module)
    mask = mask.bool()
    if k <= 0 or x.shape[-1] == 0:
        if x.requires_grad:
            return x.masked_fill(
                torch.ones((), dtype=torch.bool, device=x.device),
                0.0,
            ).sum(-1)
        return x.new_zeros(x.shape[:-1])
    if k < x.shape[-1]:
        # Replace NaN/invalid entries with +inf before topk so masked slots never
        # win selection and masked_fill backward produces exact zero gradients.
        valid_mask = mask & (~torch.isnan(x))
        masked_x = x.masked_fill(~valid_mask, float("inf"))
        vals = torch.topk(masked_x, k=k, dim=-1, largest=False).values
        finite_mask = torch.isfinite(vals)
        return torch.where(finite_mask, vals, vals.new_zeros(())).sum(-1) / (
            finite_mask.sum(-1) + 1e-8
        )
    valid_mask = mask & (~torch.isnan(x))
    return torch.where(valid_mask, x, x.new_zeros(())).sum(-1) / (
        valid_mask.sum(-1) + 1e-8
    )


def masked_average(
    x,
    mask,
    *,
    torch_module: Any | None = None,
):
    torch = _torch(torch_module)
    mask = mask.bool()
    return torch.where(mask, x, 0).sum(-1) / (torch.where(mask, 1, 0).sum(-1) + 1e-8)


def compute_contact_loss(
    distogram_logits,
    bin_distance,
    num_contacts: int,
    min_sep: int,
    cutoff: float,
    chain_mask,
    binder_mask,
    *,
    torch_module: Any | None = None,
):
    torch = _torch(torch_module)
    con_loss = binned_entropy(
        distogram_logits,
        bin_distance,
        cutoff,
        torch_module=torch,
    )
    if min_sep > 0:
        separation_mask = _cached_separation_mask(
            torch,
            int(distogram_logits.shape[1]),
            min_sep,
            distogram_logits.device,
        )
        binder_mask = torch.logical_and(separation_mask, binder_mask.bool())
    per_residue = masked_min_k(
        con_loss,
        mask=binder_mask,
        k=num_contacts,
        torch_module=torch,
    ).to(distogram_logits.device)
    return masked_average(
        per_residue,
        mask=chain_mask,
        torch_module=torch,
    ).to(distogram_logits.device)


def compute_intra_contact_loss(
    distogram_logits,
    binder_length: int,
    bin_distance,
    *,
    torch_module: Any | None = None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    is_binder, _is_target, binder_pair_mask = _resolve_binder_target_masks(
        torch,
        batch_size=int(distogram_logits.shape[0]),
        full_len=int(distogram_logits.shape[1]),
        binder_length=binder_length,
        device=distogram_logits.device,
        binder_lengths=binder_lengths,
        binder_mask=binder_mask,
        chain_mask=chain_mask,
    )
    return compute_contact_loss(
        distogram_logits,
        bin_distance,
        num_contacts=2,
        min_sep=9,
        cutoff=14.0,
        chain_mask=is_binder,
        binder_mask=binder_pair_mask,
        torch_module=torch,
    )


def compute_inter_contact_loss(
    distogram_logits,
    binder_length: int,
    bin_distance,
    *,
    torch_module: Any | None = None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    _is_binder, is_target, binder_pair_mask = _resolve_binder_target_masks(
        torch,
        batch_size=int(distogram_logits.shape[0]),
        full_len=int(distogram_logits.shape[1]),
        binder_length=binder_length,
        device=distogram_logits.device,
        binder_lengths=binder_lengths,
        binder_mask=binder_mask,
        chain_mask=chain_mask,
    )
    return compute_contact_loss(
        distogram_logits,
        bin_distance,
        num_contacts=1,
        min_sep=0,
        cutoff=22.0,
        chain_mask=is_target,
        binder_mask=binder_pair_mask,
        torch_module=torch,
    )


def compute_globularity_loss(
    distogram_logits,
    binder_length: int,
    bin_distance,
    *,
    torch_module: Any | None = None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    batch_size = int(distogram_logits.shape[0])
    full_len = int(distogram_logits.shape[1])
    if (
        binder_mask is not None
        or chain_mask is not None
        or binder_lengths is not None
    ):
        is_binder, _is_target, _binder_pair_mask = _resolve_binder_target_masks(
            torch,
            batch_size=batch_size,
            full_len=full_len,
            binder_length=binder_length,
            device=distogram_logits.device,
            binder_lengths=binder_lengths,
            binder_mask=binder_mask,
            chain_mask=chain_mask,
        )
        if (
            binder_mask is not None
            or chain_mask is not None
            or is_binder.ndim == 2
        ):
            disto_probs = torch.softmax(distogram_logits, dim=-1)
            clamped_bin_distance = bin_distance.clamp(max=27)
            e_sq_dist = torch.sum(disto_probs * torch.square(clamped_bin_distance), dim=-1)
            if is_binder.ndim == 1:
                pair_mask = is_binder[:, None] & is_binder[None, :]
                n = is_binder.sum().to(e_sq_dist.dtype)
            else:
                pair_mask = is_binder[:, :, None] & is_binder[:, None, :]
                n = is_binder.sum(dim=-1).to(e_sq_dist.dtype)
            masked_sq_dist = torch.where(pair_mask, e_sq_dist, e_sq_dist.new_zeros(()))
            sum_sq_dist = torch.sum(torch.tril(masked_sq_dist, diagonal=-1), dim=(1, 2))
            rg_term = torch.sqrt((sum_sq_dist / (n * n + 1e-8)).clamp_min(1e-12))
            rg_th = 2.38 * (n**0.365)
            return torch.nn.functional.elu(rg_term - rg_th)

    binder_disto = distogram_logits[:, -binder_length:, -binder_length:, :]
    n = binder_disto.shape[1]
    disto_probs = torch.softmax(binder_disto, dim=-1)
    bin_distance = bin_distance.clamp(max=27)
    e_sq_dist = torch.sum(disto_probs * torch.square(bin_distance), dim=-1)
    sum_sq_dist = torch.sum(torch.tril(e_sq_dist, diagonal=-1), dim=(1, 2))
    rg_term = torch.sqrt(sum_sq_dist / (n * n))
    rg_th = 2.38 * (n**0.365)
    return torch.nn.functional.elu(rg_term - rg_th)


def compute_structure_losses(
    distogram_logits,
    binder_length: int,
    *,
    bin_distance=None,
    torch_module: Any | None = None,
    include_inter_contact: bool = True,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
) -> dict[str, Any]:
    torch = _torch(torch_module)
    if bin_distance is None:
        bin_distance = get_mid_points(torch, device=distogram_logits.device, dtype=distogram_logits.dtype)
    else:
        bin_distance = _resolve_bin_distances(torch, bin_distance, distogram_logits)
    mask_kwargs = {k: v for k, v in (("binder_lengths", binder_lengths), ("binder_mask", binder_mask), ("chain_mask", chain_mask)) if v is not None}

    losses: dict[str, Any] = {}
    losses["intra_contact_loss"] = compute_intra_contact_loss(
        distogram_logits,
        binder_length,
        bin_distance,
        torch_module=torch,
        **mask_kwargs,
    )
    if include_inter_contact:
        losses["inter_contact_loss"] = compute_inter_contact_loss(
            distogram_logits,
            binder_length,
            bin_distance,
            torch_module=torch,
            **mask_kwargs,
        )
    losses["glob_loss"] = compute_globularity_loss(
        distogram_logits,
        binder_length,
        bin_distance,
        torch_module=torch,
        **mask_kwargs,
    )
    total = LOSS_WEIGHTS["intra_contact"] * losses["intra_contact_loss"]
    if include_inter_contact:
        total = total + LOSS_WEIGHTS["inter_contact"] * losses["inter_contact_loss"]
    total = total + LOSS_WEIGHTS["glob"] * losses["glob_loss"]
    losses["total_loss"] = total
    return losses


def compute_design_structure_losses(
    distogram_logits,
    binder_length: int,
    *,
    torch_module: Any | None = None,
    bin_distance=None,
    target_geometry_reference_distances: np.ndarray | None = None,
    target_geometry_pair_mask: np.ndarray | None = None,
    target_geometry_weight: float = 0.0,
    target_geometry_tolerance_angstrom: float | None = None,
    target_geometry_stiffness_angstrom: float | None = None,
    hotspot_indices: tuple[int, ...] = (),
    hotspot_contact_weight: float = 0.0,
    hotspot_contact_cutoff_angstrom: float | None = None,
    hotspot_num_contacts: int = 1,
    hotspot_contact_probability_target: float = 0.6,
    hotspot_loss_mode: str | None = None,
    binder_contact_indices: tuple[int, ...] | None = None,
    include_inter_contact: bool = True,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
) -> dict[str, Any]:
    base_kwargs: dict[str, Any] = {
        "torch_module": torch_module,
        "bin_distance": bin_distance,
        "include_inter_contact": include_inter_contact,
    }
    if binder_lengths is not None:
        base_kwargs["binder_lengths"] = binder_lengths
    if binder_mask is not None:
        base_kwargs["binder_mask"] = binder_mask
    if chain_mask is not None:
        base_kwargs["chain_mask"] = chain_mask
    losses = compute_structure_losses(
        distogram_logits,
        binder_length,
        **base_kwargs,
    )
    if target_geometry_weight > 0:
        if target_geometry_reference_distances is None:
            raise ValueError("target geometry drift requires reference distances")
        if target_geometry_pair_mask is None:
            raise ValueError("target geometry drift requires a pair mask")
        if target_geometry_tolerance_angstrom is None:
            raise ValueError("target geometry drift requires a tolerance")
        if target_geometry_stiffness_angstrom is None:
            raise ValueError("target geometry drift requires a stiffness")
        drift_loss, drift_rmse = compute_target_geometry_drift_loss(
            torch_module,
            distogram_logits,
            binder_length,
            reference_distances=target_geometry_reference_distances,
            pair_mask=target_geometry_pair_mask,
            tolerance_angstrom=target_geometry_tolerance_angstrom,
            stiffness_angstrom=target_geometry_stiffness_angstrom,
            bin_distances=bin_distance,
        )
        losses["target_geometry_drift_loss"] = drift_loss
        losses["target_geometry_drift_rmse"] = drift_rmse
        losses["total_loss"] = losses["total_loss"] + target_geometry_weight * drift_loss

    if hotspot_indices and hotspot_contact_weight > 0:
        if hotspot_contact_cutoff_angstrom is None:
            raise ValueError("hotspot contact loss requires a contact cutoff")
        if hotspot_loss_mode is None:
            raise ValueError("hotspot contact loss requires a loss mode")
        hotspot_kwargs: dict[str, Any] = {
            "hotspot_indices": hotspot_indices,
            "contact_cutoff_angstrom": hotspot_contact_cutoff_angstrom,
            "hotspot_num_contacts": hotspot_num_contacts,
            "contact_probability_target": hotspot_contact_probability_target,
            "hotspot_loss_mode": hotspot_loss_mode,
            "binder_contact_indices": binder_contact_indices,
            "bin_distances": bin_distance,
        }
        if binder_lengths is not None:
            hotspot_kwargs["binder_lengths"] = binder_lengths
        if binder_mask is not None:
            hotspot_kwargs["binder_mask"] = binder_mask
        if chain_mask is not None:
            hotspot_kwargs["chain_mask"] = chain_mask
        hotspot_loss = compute_hotspot_contact_loss(
            torch_module,
            distogram_logits,
            binder_length,
            **hotspot_kwargs,
        )
        losses["hotspot_contact_loss"] = hotspot_loss
        losses["total_loss"] = losses["total_loss"] + hotspot_contact_weight * hotspot_loss

    return losses


def compute_target_geometry_drift_loss(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    reference_distances: np.ndarray,
    pair_mask: np.ndarray,
    tolerance_angstrom: float,
    stiffness_angstrom: float,
    bin_distances=None,
):
    torch = _torch(torch_module)
    target_length = int(distogram_logits.shape[1]) - binder_length
    if target_length <= 0:
        raise ValueError("target length inferred from distogram logits is not positive")
    if reference_distances.shape != (target_length, target_length):
        raise ValueError(
            "target geometry reference distances do not match folded target length: "
            f"{reference_distances.shape} != {(target_length, target_length)}"
        )
    if pair_mask.shape != (target_length, target_length):
        raise ValueError(
            "target geometry pair mask does not match folded target length: "
            f"{pair_mask.shape} != {(target_length, target_length)}"
        )

    bin_distances = _resolve_bin_distances(torch, bin_distances, distogram_logits)
    if int(bin_distances.shape[0]) != int(distogram_logits.shape[-1]):
        raise ValueError(
            "ESMFold2 distogram bin count does not match get_mid_points(): "
            f"{distogram_logits.shape[-1]} != {bin_distances.shape[0]}"
        )
    target_logits = distogram_logits[:, :target_length, :target_length, :]
    predicted_distances = torch.softmax(target_logits, dim=-1).matmul(bin_distances)
    reference_tensor = torch.as_tensor(
        reference_distances,
        dtype=predicted_distances.dtype,
        device=predicted_distances.device,
    )
    reference_tensor = torch.minimum(reference_tensor, bin_distances[-1])
    mask_tensor = torch.as_tensor(
        pair_mask,
        dtype=torch.bool,
        device=predicted_distances.device,
    )
    if not bool(mask_tensor.any().item()):
        raise ValueError("target geometry drift loss selected no valid residue pairs")

    delta = predicted_distances - reference_tensor
    selected_delta = delta[:, mask_tensor]
    drift_rmse = torch.sqrt(selected_delta.pow(2).mean(dim=-1) + 1e-8)
    drift_loss = compute_target_geometry_drift_hinge_loss(
        torch,
        drift_rmse,
        tolerance_angstrom=tolerance_angstrom,
        stiffness_angstrom=stiffness_angstrom,
    )
    return drift_loss, drift_rmse


def compute_target_geometry_drift_hinge_loss(
    torch_module,
    drift_rmse,
    *,
    tolerance_angstrom: float,
    stiffness_angstrom: float,
):
    torch = _torch(torch_module)
    if tolerance_angstrom <= 0:
        raise ValueError("target geometry drift tolerance must be positive")
    if stiffness_angstrom <= 0:
        raise ValueError("target geometry drift stiffness must be positive")
    return torch.relu((drift_rmse - tolerance_angstrom) / stiffness_angstrom)


def _masked_topk_mean_prob(
    torch,
    scores,
    *,
    valid_col_mask,
    valid_row_mask,
    k: int,
):
    if valid_col_mask is not None:
        col_mask = valid_col_mask[:, None, :] if valid_col_mask.ndim == 2 else valid_col_mask[None, None, :]
        masked_scores = scores.masked_fill(~col_mask, float("-inf"))
        vals = torch.topk(masked_scores, k=k, dim=-1).values
        finite_mask = torch.isfinite(vals)
        denom = finite_mask.sum(dim=-1).to(vals.dtype).clamp_min(1.0)
        result = torch.where(finite_mask, vals, vals.new_zeros(())).sum(dim=-1) / denom
    else:
        result = torch.topk(scores, k=k, dim=-1).values.mean(dim=-1)
    if valid_row_mask is not None:
        row_mask = valid_row_mask if valid_row_mask.ndim == 2 else valid_row_mask[None, :]
        result = torch.where(row_mask, result, result.new_zeros(()))
    return result


def compute_hotspot_contact_loss(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    hotspot_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    hotspot_num_contacts: int,
    contact_probability_target: float,
    hotspot_loss_mode: str,
    binder_contact_indices: tuple[int, ...] | None = None,
    bin_distances=None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    if hotspot_loss_mode == "probability_hinge":
        return compute_hotspot_contact_probability_hinge_loss(
            torch_module,
            distogram_logits,
            binder_length,
            hotspot_indices=hotspot_indices,
            contact_cutoff_angstrom=contact_cutoff_angstrom,
            hotspot_num_contacts=hotspot_num_contacts,
            contact_probability_target=contact_probability_target,
            binder_contact_indices=binder_contact_indices,
            bin_distances=bin_distances,
            binder_lengths=binder_lengths,
            binder_mask=binder_mask,
            chain_mask=chain_mask,
        )
    if hotspot_loss_mode == "entropy_hotspot":
        return compute_hotspot_entropy_contact_loss(
            torch_module,
            distogram_logits,
            binder_length,
            hotspot_indices=hotspot_indices,
            contact_cutoff_angstrom=contact_cutoff_angstrom,
            hotspot_num_contacts=hotspot_num_contacts,
            binder_contact_indices=binder_contact_indices,
            bin_distances=bin_distances,
            binder_lengths=binder_lengths,
            binder_mask=binder_mask,
            chain_mask=chain_mask,
        )

    choices = ", ".join(sorted(HOTSPOT_LOSS_MODES))
    raise ValueError(f"hotspot_loss_mode must be one of: {choices}")


def compute_hotspot_entropy_contact_loss(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    hotspot_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    hotspot_num_contacts: int,
    binder_contact_indices: tuple[int, ...] | None = None,
    bin_distances=None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    target_length = _validate_hotspot_indices(
        distogram_logits,
        binder_length,
        hotspot_indices=hotspot_indices,
    )
    batch_size = int(distogram_logits.shape[0])
    full_len = int(distogram_logits.shape[1])
    contact_binder_mask = binder_contact_mask(
        torch,
        full_len=full_len,
        target_length=target_length,
        binder_length=binder_length,
        binder_contact_indices=binder_contact_indices,
        device=distogram_logits.device,
    )
    hotspot_mask = _cached_index_mask(
        torch,
        full_len,
        tuple(hotspot_indices),
        distogram_logits.device,
    )
    if _has_pad_masks(binder_lengths, binder_mask, chain_mask):
        eff_binder, eff_target, _ = _resolve_binder_target_masks(
            torch, batch_size=batch_size, full_len=full_len, binder_length=binder_length,
            device=distogram_logits.device, binder_lengths=binder_lengths, binder_mask=binder_mask, chain_mask=chain_mask,
        )
        contact_binder_bool = contact_binder_mask.bool() & eff_binder
        contact_binder_mask = contact_binder_bool[:, None, :] if contact_binder_bool.ndim == 2 else contact_binder_bool
        hotspot_mask = hotspot_mask & eff_target
    bin_distances = _resolve_bin_distances(torch, bin_distances, distogram_logits)
    return compute_contact_loss(
        distogram_logits,
        bin_distances,
        num_contacts=hotspot_num_contacts,
        min_sep=0,
        cutoff=contact_cutoff_angstrom,
        chain_mask=hotspot_mask,
        binder_mask=contact_binder_mask,
        torch_module=torch,
    )


def compute_hotspot_contact_probability_hinge_loss(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    hotspot_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    hotspot_num_contacts: int,
    contact_probability_target: float,
    binder_contact_indices: tuple[int, ...] | None = None,
    bin_distances=None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    per_hotspot_score = hotspot_contact_probability_scores(
        torch,
        distogram_logits,
        binder_length,
        hotspot_indices=hotspot_indices,
        contact_cutoff_angstrom=contact_cutoff_angstrom,
        hotspot_num_contacts=hotspot_num_contacts,
        binder_contact_indices=binder_contact_indices,
        bin_distances=bin_distances,
        binder_lengths=binder_lengths,
        binder_mask=binder_mask,
        chain_mask=chain_mask,
    )
    deficit = torch.relu(contact_probability_target - per_hotspot_score)
    sq_deficit = (deficit / contact_probability_target).pow(2)
    if _has_pad_masks(binder_lengths, binder_mask, chain_mask):
        _, eff_target, _ = _resolve_binder_target_masks(
            torch, batch_size=int(distogram_logits.shape[0]), full_len=int(distogram_logits.shape[1]),
            binder_length=binder_length, device=distogram_logits.device,
            binder_lengths=binder_lengths, binder_mask=binder_mask, chain_mask=chain_mask,
        )
        return _masked_row_mean(torch, sq_deficit, eff_target, _cached_index_tensor(torch, tuple(hotspot_indices), distogram_logits.device))
    return sq_deficit.mean(dim=-1)


def hotspot_contact_probability_scores(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    hotspot_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    hotspot_num_contacts: int,
    binder_contact_indices: tuple[int, ...] | None = None,
    bin_distances=None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    if hotspot_num_contacts <= 0:
        raise ValueError("hotspot_num_contacts must be positive")
    target_length = _validate_hotspot_indices(
        distogram_logits,
        binder_length,
        hotspot_indices=hotspot_indices,
    )
    if bin_distances is None:
        bin_distances = get_mid_points(torch, device=distogram_logits.device)
    elif bin_distances.device != distogram_logits.device:
        bin_distances = bin_distances.to(distogram_logits.device)
    contact_bins = bin_distances <= contact_cutoff_angstrom
    if not bool(contact_bins.any().item()):
        raise ValueError(
            "contact_cutoff_angstrom does not include any ESMFold2 distogram bins"
        )

    probs = torch.softmax(distogram_logits, dim=-1)
    contact_prob = probs[..., contact_bins].sum(dim=-1)
    binder_start = target_length
    if binder_contact_indices is None:
        binder_columns = torch.arange(
            binder_start,
            binder_start + binder_length,
            device=distogram_logits.device,
        )
    else:
        validate_binder_contact_indices(binder_contact_indices, binder_length)
        binder_columns = torch.tensor(
            [binder_start + index for index in binder_contact_indices],
            device=distogram_logits.device,
            dtype=torch.long,
        )
    hotspot_to_binder = contact_prob[:, list(hotspot_indices), :].index_select(
        dim=-1,
        index=binder_columns,
    )
    k = min(hotspot_num_contacts, int(binder_columns.numel()))
    valid_col_mask = None
    valid_row_mask = None
    if binder_lengths is not None or binder_mask is not None or chain_mask is not None:
        eff_binder, eff_target, _ = _resolve_binder_target_masks(
            torch,
            batch_size=int(distogram_logits.shape[0]),
            full_len=int(distogram_logits.shape[1]),
            binder_length=binder_length,
            device=distogram_logits.device,
            binder_lengths=binder_lengths,
            binder_mask=binder_mask,
            chain_mask=chain_mask,
        )
        hotspot_idx = _cached_index_tensor(
            torch,
            tuple(hotspot_indices),
            distogram_logits.device,
        )
        valid_col_mask = eff_binder.index_select(dim=-1, index=binder_columns)
        valid_row_mask = eff_target.index_select(dim=-1, index=hotspot_idx)
    return _masked_topk_mean_prob(
        torch,
        hotspot_to_binder,
        valid_col_mask=valid_col_mask,
        valid_row_mask=valid_row_mask,
        k=k,
    )


def compute_mosaic_cdr_contact_loss(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    cdr_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    num_target_contacts: int,
    hotspot_indices: tuple[int, ...] = (),
    bin_distances=None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    if contact_cutoff_angstrom <= 0:
        raise ValueError("contact_cutoff_angstrom must be positive")
    if num_target_contacts <= 0:
        raise ValueError("num_target_contacts must be positive")
    validate_binder_contact_indices(cdr_indices, binder_length)
    target_length = _validate_hotspot_indices(
        distogram_logits,
        binder_length,
        hotspot_indices=hotspot_indices,
    )
    batch_size = int(distogram_logits.shape[0])
    full_len = int(distogram_logits.shape[1])
    cdr_mask = _cached_index_mask(torch, full_len, tuple(target_length + i for i in cdr_indices), distogram_logits.device)
    target_mask = _cached_index_mask(torch, full_len, tuple(hotspot_indices) if hotspot_indices else tuple(range(target_length)), distogram_logits.device)
    if _has_pad_masks(binder_lengths, binder_mask, chain_mask):
        eff_binder, eff_target, _ = _resolve_binder_target_masks(
            torch, batch_size=batch_size, full_len=full_len, binder_length=binder_length,
            device=distogram_logits.device, binder_lengths=binder_lengths, binder_mask=binder_mask, chain_mask=chain_mask,
        )
        cdr_mask = cdr_mask & eff_binder
        target_mask = target_mask & eff_target
        if target_mask.ndim == 2:
            target_mask = target_mask[:, None, :]
    bin_distances = _resolve_bin_distances(torch, bin_distances, distogram_logits)
    return compute_contact_loss(
        distogram_logits,
        bin_distances,
        num_contacts=num_target_contacts,
        min_sep=0,
        cutoff=contact_cutoff_angstrom,
        chain_mask=cdr_mask,
        binder_mask=target_mask,
        torch_module=torch,
    )


def _binder_subset_contact_probability_scores(
    torch,
    distogram_logits,
    binder_length: int,
    *,
    binder_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    num_target_contacts: int,
    hotspot_indices: tuple[int, ...],
    bin_distances,
    binder_lengths,
    binder_mask,
    chain_mask,
):
    target_length = _validate_hotspot_indices(distogram_logits, binder_length, hotspot_indices=hotspot_indices)
    if not binder_indices:
        return distogram_logits.new_zeros((distogram_logits.shape[0], 0))
    contact_prob = _contact_probability_matrix(torch, distogram_logits, contact_cutoff_angstrom=contact_cutoff_angstrom, bin_distances=bin_distances)
    binder_rows = _binder_absolute_indices(torch, binder_length=binder_length, target_length=target_length, binder_indices=binder_indices, device=distogram_logits.device)
    target_columns = _target_contact_columns(torch, target_length=target_length, hotspot_indices=hotspot_indices, device=distogram_logits.device)
    sub_to_target = contact_prob.index_select(dim=1, index=binder_rows).index_select(dim=-1, index=target_columns)
    k = min(num_target_contacts, int(target_columns.numel()))
    valid_col_mask = valid_row_mask = None
    if _has_pad_masks(binder_lengths, binder_mask, chain_mask):
        eff_binder, eff_target, _ = _resolve_binder_target_masks(
            torch, batch_size=int(distogram_logits.shape[0]), full_len=int(distogram_logits.shape[1]),
            binder_length=binder_length, device=distogram_logits.device,
            binder_lengths=binder_lengths, binder_mask=binder_mask, chain_mask=chain_mask,
        )
        valid_row_mask = eff_binder.index_select(dim=-1, index=binder_rows)
        valid_col_mask = eff_target.index_select(dim=-1, index=target_columns)
    return _masked_topk_mean_prob(torch, sub_to_target, valid_col_mask=valid_col_mask, valid_row_mask=valid_row_mask, k=k)


def mosaic_cdr_contact_probability_scores(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    cdr_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    num_target_contacts: int,
    hotspot_indices: tuple[int, ...] = (),
    bin_distances=None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    if num_target_contacts <= 0:
        raise ValueError("num_target_contacts must be positive")
    validate_binder_contact_indices(cdr_indices, binder_length)
    return _binder_subset_contact_probability_scores(
        torch, distogram_logits, binder_length, binder_indices=cdr_indices,
        contact_cutoff_angstrom=contact_cutoff_angstrom, num_target_contacts=num_target_contacts,
        hotspot_indices=hotspot_indices, bin_distances=bin_distances,
        binder_lengths=binder_lengths, binder_mask=binder_mask, chain_mask=chain_mask,
    )


def compute_framework_contact_penalty_loss(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    cdr_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    num_target_contacts: int,
    contact_probability_threshold: float,
    hotspot_indices: tuple[int, ...] = (),
    bin_distances=None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    if not 0 < contact_probability_threshold <= 1:
        raise ValueError("contact_probability_threshold must be greater than 0 and at most 1")
    scores = framework_contact_probability_scores(
        torch, distogram_logits, binder_length, cdr_indices=cdr_indices,
        contact_cutoff_angstrom=contact_cutoff_angstrom, num_target_contacts=num_target_contacts,
        hotspot_indices=hotspot_indices, bin_distances=bin_distances,
        binder_lengths=binder_lengths, binder_mask=binder_mask, chain_mask=chain_mask,
    )
    if int(scores.shape[-1]) == 0:
        return distogram_logits.new_zeros((distogram_logits.shape[0],))
    sq_excess = torch.relu(scores - contact_probability_threshold).pow(2)
    if _has_pad_masks(binder_lengths, binder_mask, chain_mask):
        target_length = int(distogram_logits.shape[1]) - binder_length
        cdr_set = set(cdr_indices)
        fw_indices = tuple(i for i in range(binder_length) if i not in cdr_set)
        eff_binder, _, _ = _resolve_binder_target_masks(
            torch, batch_size=int(distogram_logits.shape[0]), full_len=int(distogram_logits.shape[1]),
            binder_length=binder_length, device=distogram_logits.device,
            binder_lengths=binder_lengths, binder_mask=binder_mask, chain_mask=chain_mask,
        )
        binder_rows = _binder_absolute_indices(torch, binder_length=binder_length, target_length=target_length, binder_indices=fw_indices, device=distogram_logits.device)
        return _masked_row_mean(torch, sq_excess, eff_binder, binder_rows)
    return sq_excess.mean(dim=-1)


def framework_contact_probability_scores(
    torch_module,
    distogram_logits,
    binder_length: int,
    *,
    cdr_indices: tuple[int, ...],
    contact_cutoff_angstrom: float,
    num_target_contacts: int,
    hotspot_indices: tuple[int, ...] = (),
    bin_distances=None,
    binder_lengths: Sequence[int] | None = None,
    binder_mask=None,
    chain_mask=None,
):
    torch = _torch(torch_module)
    if num_target_contacts <= 0:
        raise ValueError("num_target_contacts must be positive")
    validate_binder_contact_indices(cdr_indices, binder_length)
    cdr_set = set(cdr_indices)
    fw_indices = tuple(i for i in range(binder_length) if i not in cdr_set)
    return _binder_subset_contact_probability_scores(
        torch, distogram_logits, binder_length, binder_indices=fw_indices,
        contact_cutoff_angstrom=contact_cutoff_angstrom, num_target_contacts=num_target_contacts,
        hotspot_indices=hotspot_indices, bin_distances=bin_distances,
        binder_lengths=binder_lengths, binder_mask=binder_mask, chain_mask=chain_mask,
    )


def binder_contact_mask(
    torch_module,
    *,
    full_len: int,
    target_length: int,
    binder_length: int,
    binder_contact_indices: tuple[int, ...] | None,
    device,
):
    torch = _torch(torch_module)
    mask = torch.zeros(full_len, device=device)
    if binder_contact_indices is None:
        mask[-binder_length:] = 1.0
        return mask
    validate_binder_contact_indices(binder_contact_indices, binder_length)
    for index in binder_contact_indices:
        mask[target_length + index] = 1.0
    return mask


def _contact_probability_matrix(
    torch_module,
    distogram_logits,
    *,
    contact_cutoff_angstrom: float,
    bin_distances=None,
):
    torch = _torch(torch_module)
    if contact_cutoff_angstrom <= 0:
        raise ValueError("contact_cutoff_angstrom must be positive")
    bin_distances = _resolve_bin_distances(torch, bin_distances, distogram_logits)
    contact_bins = bin_distances < contact_cutoff_angstrom
    if not bool(contact_bins.any().item()):
        raise ValueError(
            "contact_cutoff_angstrom does not include any ESMFold2 distogram bins"
        )
    probs = torch.softmax(distogram_logits, dim=-1)
    return probs[..., contact_bins].sum(dim=-1)


def _binder_absolute_indices(
    torch_module,
    *,
    binder_length: int,
    target_length: int,
    binder_indices: tuple[int, ...],
    device,
):
    torch = _torch(torch_module)
    validate_binder_contact_indices(binder_indices, binder_length)
    return _cached_index_tensor(
        torch,
        tuple(target_length + index for index in binder_indices),
        device,
    )


def _target_contact_columns(
    torch_module,
    *,
    target_length: int,
    hotspot_indices: tuple[int, ...],
    device,
):
    torch = _torch(torch_module)
    if hotspot_indices:
        return _cached_index_tensor(torch, tuple(hotspot_indices), device)
    return _cached_index_tensor(torch, tuple(range(target_length)), device)


def validate_binder_contact_indices(
    binder_contact_indices: tuple[int, ...],
    binder_length: int,
) -> None:
    if not binder_contact_indices:
        raise ValueError("binder_contact_indices cannot be empty")
    for index in binder_contact_indices:
        if index < 0 or index >= binder_length:
            raise ValueError(
                f"binder contact index {index} is outside binder length {binder_length}"
            )


def _validate_hotspot_indices(
    distogram_logits,
    binder_length: int,
    *,
    hotspot_indices: tuple[int, ...],
) -> int:
    target_length = int(distogram_logits.shape[1]) - binder_length
    if target_length <= 0:
        raise ValueError("target length inferred from distogram logits is not positive")
    for index in hotspot_indices:
        if index < 0 or index >= target_length:
            raise ValueError(
                f"hotspot index {index} is outside target length {target_length}"
            )
    return target_length


def _torch(torch_module: Any | None):
    if torch_module is not None:
        return torch_module
    import torch  # type: ignore

    return torch
