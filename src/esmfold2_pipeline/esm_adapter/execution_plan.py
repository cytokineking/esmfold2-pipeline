"""Explicit ESMFold2 experimental forward execution plan without monkey-patching."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from enum import Enum
import random
from typing import Any, Iterator, Mapping

import numpy as np

_DEFAULT_CHAR_VOCAB_SIZE = 64
_DEFAULT_MAX_ATOMIC_NUMBER = 128
_DEFAULT_NUM_RES_TYPES = 33
_EXPERIMENTAL_REQUIRED_ATTRS = (
    "inputs_embedder",
    "z_init_1",
    "z_init_2",
    "rel_pos",
    "token_bonds",
    "pair_loop_proj",
    "folding_trunk",
    "distogram_head",
)


class FoldOutputMode(str, Enum):
    DISTOGRAM = "distogram"
    SELECTION = "selection"
    FULL = "full"


def resolve_fold_output_mode(*, calculate_confidence: bool, need_coordinates: bool = False) -> FoldOutputMode:
    if need_coordinates:
        return FoldOutputMode.FULL
    return FoldOutputMode.SELECTION if calculate_confidence else FoldOutputMode.DISTOGRAM


def _load_common_helpers() -> tuple[int, int, int, Any, Any, Any]:
    try:
        from transformers.models.esmfold2.modeling_esmfold2_common import (  # type: ignore
            CHAR_VOCAB_SIZE,
            MAX_ATOMIC_NUMBER,
            NUM_RES_TYPES,
            _seed_context,
            maybe_apply_msa_column_masking,
            maybe_subsample_msa,
        )

        return int(CHAR_VOCAB_SIZE), int(MAX_ATOMIC_NUMBER), int(NUM_RES_TYPES), _seed_context, maybe_apply_msa_column_masking, maybe_subsample_msa
    except Exception:
        return _DEFAULT_CHAR_VOCAB_SIZE, _DEFAULT_MAX_ATOMIC_NUMBER, _DEFAULT_NUM_RES_TYPES, _fallback_seed_context, _fallback_maybe_apply_msa_column_masking, _fallback_maybe_subsample_msa


@contextmanager
def _fallback_seed_context(seed: int | None, *, cuda: bool = True) -> Iterator[None]:
    if seed is None:
        yield
        return
    import torch

    py_s, np_s, th_s = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cu_s = torch.cuda.get_rng_state_all() if cuda and torch.cuda.is_available() else None
    s = int(seed) % (2**32)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if cuda and torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
    try:
        yield
    finally:
        random.setstate(py_s)
        np.random.set_state(np_s)
        torch.set_rng_state(th_s)
        if cu_s is not None:
            torch.cuda.set_rng_state_all(cu_s)


def _fallback_maybe_subsample_msa(msa: Any, mask: Any, hd: Any, dv: Any, *, max_depth: int | None, enabled: bool) -> tuple[Any, Any, Any, Any]:
    if not enabled or max_depth is None or msa.size(1) <= max(1, max_depth):
        return msa, mask, hd, dv
    import torch

    idx = torch.zeros(max_depth, dtype=torch.long, device=msa.device)
    idx[1:] = torch.randperm(msa.size(1) - 1, device=msa.device)[: max_depth - 1] + 1
    idx = idx.sort().values
    return msa[:, idx], (None if mask is None else mask[:, idx]), (None if hd is None else hd[:, idx]), (None if dv is None else dv[:, idx])


def _fallback_maybe_apply_msa_column_masking(msa_attention_mask: Any, rate: float) -> Any:
    if msa_attention_mask is None or rate <= 0.0 or msa_attention_mask.size(1) <= 1:
        return msa_attention_mask
    import torch

    b, _d, l = msa_attention_mask.shape
    keep = (torch.rand(b, l, device=msa_attention_mask.device) >= rate).unsqueeze(1).expand_as(msa_attention_mask).clone()
    keep[:, 0, :] = True
    return msa_attention_mask.bool() & keep


def is_experimental_model_compatible(model: Any) -> bool:
    return all(getattr(model, name, None) is not None for name in _EXPERIMENTAL_REQUIRED_ATTRS)


def _project_precomputed_lm_z(language_model: Any, precomputed_lm_z: Any, *, eff_lm_dropout: float, target_device: Any, use_amp: bool, functional: Any) -> Any:
    if language_model is None or getattr(language_model, "base_z_mlp", None) is None:
        raise RuntimeError("precomputed_lm_z requires model.language_model.base_z_mlp")
    x = precomputed_lm_z.detach()
    if hasattr(x, "is_inference") and x.is_inference():
        x = x.clone()
    if x.device != target_device:
        x = x.to(device=target_device)
    if not use_amp and (p := next(language_model.base_z_mlp.parameters(), None)) is not None and x.dtype != p.dtype:
        x = x.to(dtype=p.dtype)
    lm_z = language_model.base_z_mlp(x)
    return functional.dropout(lm_z, p=eff_lm_dropout, training=True) if eff_lm_dropout > 0.0 else lm_z


def forward_experimental_model(
    model: Any,
    *,
    inputs: Mapping[str, Any],
    num_loops: int,
    num_sampling_steps: int,
    num_diffusion_samples: int = 1,
    seed: int | None = None,
    output_mode: FoldOutputMode = FoldOutputMode.FULL,
    template_pair_bias: Any | None = None,
    precomputed_lm_z: Any | None = None,
    lm_dropout_override: float | None = None,
    seed_context: Any = None,
    lm_mask_pct: float | None = None,
    msa_max_depth: int = 1024,
    msa_column_mask_rate: float = 0.1,
    msa_subsample_at_inference: bool = True,
    early_exit: bool = False,
    provide_soft_sequence_to_msa_and_profile: bool = True,
) -> dict[str, Any]:
    """Execute ESMFold2ExperimentalModel with explicit mode, bias, and LM controls."""
    mode = output_mode if isinstance(output_mode, FoldOutputMode) else FoldOutputMode(output_mode)

    if not is_experimental_model_compatible(model):
        unsupported = [name for name, val in (("template_pair_bias", template_pair_bias), ("precomputed_lm_z", precomputed_lm_z), ("lm_dropout_override", lm_dropout_override)) if val is not None]
        cfg_mask = float(getattr(getattr(model, "config", None), "lm_mask_pct", 0.0) or 0.0)
        if lm_mask_pct is not None and (float(lm_mask_pct) != 0.0 or cfg_mask != 0.0):
            unsupported.append("lm_mask_pct")
        if unsupported:
            raise RuntimeError(f"Fallback model wrapper does not support explicit experimental execution controls: {', '.join(unsupported)}")
        return model(
            **dict(inputs),
            num_diffusion_samples=num_diffusion_samples,
            num_sampling_steps=num_sampling_steps,
            num_loops=num_loops,
            calculate_confidence=(mode is not FoldOutputMode.DISTOGRAM),
            seed=seed,
        )

    import torch
    import torch.nn.functional as F

    char_vocab_size, max_atomic_number, num_res_types, default_seed_ctx, maybe_col_mask, maybe_subsample = _load_common_helpers()
    active_seed_ctx = default_seed_ctx if seed_context is None else seed_context
    config = getattr(model, "config", None)

    token_index, residue_index = inputs["token_index"], inputs["residue_index"]
    asym_id, sym_id, entity_id, mol_type = inputs["asym_id"], inputs["sym_id"], inputs["entity_id"], inputs["mol_type"]
    res_type, token_bonds, tok_mask = inputs["res_type"], inputs["token_bonds"], inputs["token_attention_mask"]
    ref_pos, ref_element, ref_charge = inputs["ref_pos"], inputs["ref_element"], inputs["ref_charge"]
    ref_atom_name_chars, ref_space_uid = inputs["ref_atom_name_chars"], inputs["ref_space_uid"]
    atm_mask, atom_to_token, disto_idx = inputs["atom_attention_mask"], inputs["atom_to_token"], inputs["distogram_atom_idx"]

    deletion_mean = inputs.get("deletion_mean")
    msa, has_deletion, deletion_value, msa_attention_mask = inputs.get("msa"), inputs.get("has_deletion"), inputs.get("deletion_value"), inputs.get("msa_attention_mask")
    input_ids, lm_hidden_states, res_type_soft = inputs.get("input_ids"), inputs.get("lm_hidden_states"), inputs.get("res_type_soft")

    n_loops = int(num_loops if num_loops is not None else getattr(config, "num_loops"))
    n_samples = int(num_diffusion_samples if num_diffusion_samples is not None else getattr(config, "num_diffusion_samples"))
    eff_lm_dropout = float(lm_dropout_override if lm_dropout_override is not None else (getattr(config, "lm_dropout", 0.0) or 0.0))
    eff_lm_mask_pct = float(lm_mask_pct if lm_mask_pct is not None else (getattr(config, "lm_mask_pct", 0.0) or 0.0))
    if precomputed_lm_z is not None and eff_lm_mask_pct > 0.0:
        raise ValueError(f"precomputed_lm_z cannot be used when effective lm_mask_pct={eff_lm_mask_pct} > 0")
    disable_msa = bool(getattr(config, "disable_msa_features", False))

    res_type_oh = F.one_hot(res_type.long(), num_classes=num_res_types).float() * tok_mask.unsqueeze(-1).float() if res_type.dim() == 2 else res_type.float()
    if msa is not None:
        msa_oh_p = F.one_hot(msa.long(), num_classes=num_res_types).float()
        if msa_attention_mask is not None:
            profile = (msa_oh_p * msa_attention_mask.float().unsqueeze(-1)).sum(dim=1) / msa_attention_mask.float().sum(dim=1).clamp(min=1).unsqueeze(-1)
        else:
            profile = msa_oh_p.mean(dim=1)
    else:
        profile = res_type_oh

    if res_type_soft is not None:
        res_type_oh = res_type_soft.float()
        if not disable_msa and provide_soft_sequence_to_msa_and_profile:
            profile, msa, msa_attention_mask = res_type_oh, res_type_oh.unsqueeze(1), tok_mask.unsqueeze(1)
            del_shape = (msa.shape[0], 1, msa.shape[2])
            if has_deletion is not None:
                has_deletion = torch.zeros(del_shape, dtype=has_deletion.dtype, device=msa.device)
            if deletion_value is not None:
                deletion_value = torch.zeros(del_shape, dtype=deletion_value.dtype, device=msa.device)
    if deletion_mean is None:
        deletion_mean = torch.zeros(res_type.shape[0], res_type.shape[1], device=res_type.device)
    if disable_msa:
        profile, deletion_mean = torch.zeros_like(profile), torch.zeros_like(deletion_mean)

    atm_mask_f = atm_mask.float()
    ref_element_oh = F.one_hot(ref_element.long(), num_classes=max_atomic_number).float() * atm_mask_f.unsqueeze(-1)
    ref_atom_name_chars_oh = F.one_hot(ref_atom_name_chars.long(), num_classes=char_vocab_size).float() * atm_mask_f.unsqueeze(-1).unsqueeze(-1)
    masked_atom_to_token = atom_to_token * atm_mask.long()

    use_amp = ref_pos.device.type == "cuda"
    amp_ctx = torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16) if use_amp else nullcontext()
    with torch.set_grad_enabled(res_type_soft is not None), amp_ctx:
        x_inputs = model.inputs_embedder(
            aatype=res_type_oh, profile=profile.float(), deletion_mean=deletion_mean.float(),
            ref_pos=ref_pos, atom_attention_mask=atm_mask, ref_space_uid=ref_space_uid, ref_charge=ref_charge,
            ref_element=ref_element_oh, ref_atom_name_chars=ref_atom_name_chars_oh, atom_to_token=masked_atom_to_token,
        )
        z_init = model.z_init_1(x_inputs).unsqueeze(2) + model.z_init_2(x_inputs).unsqueeze(1)
        rel_pos_enc = model.rel_pos(residue_index=residue_index, asym_id=asym_id, sym_id=sym_id, entity_id=entity_id, token_index=token_index)
        tok_bonds_enc = model.token_bonds(token_bonds.float())
        z_init = z_init + rel_pos_enc + tok_bonds_enc

        language_model = getattr(model, "language_model", None)
        if precomputed_lm_z is not None:
            lm_z = _project_precomputed_lm_z(language_model, precomputed_lm_z, eff_lm_dropout=eff_lm_dropout, target_device=z_init.device, use_amp=use_amp, functional=F)
            z_init = z_init + lm_z.to(z_init.dtype)
        else:
            if lm_hidden_states is None and input_ids is not None and getattr(model, "_esmc", None) is not None:
                lm_hidden_states = model._compute_lm_hidden_states(input_ids, asym_id, residue_index, mol_type, tok_mask, lm_mask_pct=eff_lm_mask_pct)
            if lm_hidden_states is not None:
                if language_model is None:
                    raise RuntimeError("lm_hidden_states requires model.language_model")
                z_init = z_init + language_model(lm_hidden_states.detach(), lm_dropout=eff_lm_dropout).to(z_init.dtype)

        msa_encoder = getattr(model, "msa_encoder", None)
        if msa_encoder is not None and msa is not None:
            msa_attention_mask = maybe_col_mask(msa_attention_mask, rate=msa_column_mask_rate)

        pair_mask = tok_mask[:, :, None].float() * tok_mask[:, None, :].float()
        z = torch.zeros_like(z_init)
        prev_pair = prev_disto_probs = None
        for loop_num in range(n_loops + 1):
            z = z_init + model.pair_loop_proj(z)
            if msa_encoder is not None and msa is not None:
                msa_i, mask_i, hd_i, dv_i = maybe_subsample(msa, msa_attention_mask, has_deletion, deletion_value, max_depth=msa_max_depth, enabled=msa_subsample_at_inference)
                if msa_i.dim() == 4:
                    b_m, m_m, l_m, _ = msa_i.shape
                    msa_oh = msa_i.permute(0, 2, 1, 3).float()
                else:
                    b_m, m_m, l_m = msa_i.shape
                    msa_oh = F.one_hot(msa_i.permute(0, 2, 1).long(), num_classes=num_res_types).float()
                msa_attn = mask_i.permute(0, 2, 1).float() if mask_i is not None else tok_mask[:, :, None].expand(-1, -1, m_m).float()
                hd = hd_i.permute(0, 2, 1).float() if hd_i is not None else torch.zeros(b_m, l_m, m_m, device=msa_i.device)
                dv = dv_i.permute(0, 2, 1).float() if dv_i is not None else torch.zeros(b_m, l_m, m_m, device=msa_i.device)
                z = z + msa_encoder(x_pair=z, x_inputs=x_inputs, msa_oh=msa_oh * msa_attn.unsqueeze(-1), has_deletion=hd, deletion_value=dv, msa_attention_mask=msa_attn).to(z.dtype)

            if template_pair_bias is not None:
                if tuple(z.shape[:3]) != tuple(template_pair_bias.shape[:3]):
                    raise ValueError(f"template distogram pair bias shape does not match folding trunk input: {template_pair_bias.shape[:3]} != {z.shape[:3]}")
                z = z + template_pair_bias.to(device=z.device, dtype=z.dtype)

            z = model.folding_trunk(z, pair_attention_mask=pair_mask)

            if early_exit and loop_num < n_loops:
                l2_conv = bool(prev_pair is not None and loop_num > 0 and ((z.float() - prev_pair.float()).norm() / prev_pair.float().norm().clamp(min=1e-8)).item() < 0.25)
                prev_pair = z.detach().clone()
                cur_probs = F.softmax(model.distogram_head(z.float() + z.float().transpose(-2, -3)).float(), dim=-1)
                if prev_disto_probs is not None and loop_num > 0:
                    kl_p = (cur_probs * (cur_probs.clamp(min=1e-8) / prev_disto_probs.clamp(min=1e-8)).log()).sum(-1)
                    if l2_conv or ((kl_p + kl_p.transpose(-1, -2)).mean() / 2).item() < 0.05:
                        break
                prev_disto_probs = cur_probs.detach()

        distogram_logits = model.distogram_head(z + z.transpose(-2, -3))

    if mode is FoldOutputMode.DISTOGRAM:
        return {"distogram_logits": distogram_logits}

    structure_head = getattr(model, "structure_head", None)
    if structure_head is None:
        raise RuntimeError(f"output_mode={mode.value!r} requires model.structure_head")

    with torch.no_grad(), active_seed_ctx(seed):
        sample_coords = structure_head.sample(
            z_trunk=z.float(), s_inputs=x_inputs, s_trunk=None, relative_position_encoding=rel_pos_enc,
            ref_pos=ref_pos, ref_charge=ref_charge, ref_mask=atm_mask, ref_element=ref_element_oh,
            ref_atom_name_chars=ref_atom_name_chars_oh, ref_space_uid=ref_space_uid, tok_idx=masked_atom_to_token,
            asym_id=asym_id, residue_index=residue_index, entity_id=entity_id, token_index=token_index,
            sym_id=sym_id, token_attention_mask=tok_mask, num_diffusion_samples=n_samples,
            num_sampling_steps=num_sampling_steps, return_atom_repr=False,
            denoising_early_exit_rmsd=(0.10 if early_exit else None),
        )["sample_atom_coords"]
        if sample_coords is None:
            raise RuntimeError("structure_head.sample returned sample_atom_coords=None")
        output: dict[str, Any] = {"distogram_logits": distogram_logits, "sample_atom_coords": sample_coords}
        if (confidence_head := getattr(model, "confidence_head", None)) is not None:
            output.update(confidence_head(
                s_inputs=x_inputs.detach(), z=z.detach().float(), x_pred=sample_coords.detach(),
                distogram_atom_idx=disto_idx, token_attention_mask=tok_mask, atom_to_token=masked_atom_to_token,
                atom_attention_mask=atm_mask, asym_id=asym_id, mol_type=mol_type, num_diffusion_samples=n_samples,
                relative_position_encoding=rel_pos_enc.detach(), token_bonds_encoding=tok_bonds_enc.detach(),
            ))
        output["atom_pad_mask"] = atm_mask.unsqueeze(0) if atm_mask.dim() == 1 else atm_mask
        output["residue_index"] = residue_index
        output["entity_id"] = entity_id
        return output


__all__ = ["FoldOutputMode", "forward_experimental_model", "is_experimental_model_compatible", "resolve_fold_output_mode"]
