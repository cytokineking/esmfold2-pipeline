from __future__ import annotations

import contextlib
from dataclasses import dataclass
import math
from typing import Any, Callable

from esmfold2_pipeline.design.loop import ESMC_MASK_FRACTION, PROTEIN_1TO3, TOKENS
from esmfold2_pipeline.design.losses import _cache_creation_context, _has_inference_tensor

_MAX_CONTEXT_CACHE_ENTRIES = 64
_TOKENWISE_MODULE_TYPES: tuple[type, ...] | None = None


@dataclass(frozen=True)
class PlmStaticContext:
    vocab_matrix: Any
    cls_token_id: int
    eos_token_id: int
    mask_token: Any
    mask_token_id: int


_PLM_STATIC_CONTEXT_CACHE: dict[tuple[int, str, Any, int, int, int], tuple[Callable[[], Any], Any, PlmStaticContext]] = {}


def clear_plm_static_context_cache() -> None:
    _PLM_STATIC_CONTEXT_CACHE.clear()


def _build_vocab_matrix_from_tokenizer(tokenizer: Any, *, device, torch_module: Any):
    three_to_one = {v: k for k, v in PROTEIN_1TO3.items()}
    ft_aas = [three_to_one[t] for t in TOKENS[2:22]]
    lm_aas = [k for k, _ in sorted(tokenizer.vocab.items(), key=lambda kv: kv[1])[4:24]]
    matrix = torch_module.zeros(20, 20)
    for ft_i, aa in enumerate(ft_aas):
        matrix[ft_i, lm_aas.index(aa)] = 1
    return matrix.to(device=device)


def get_plm_static_context(
    *,
    tokenizer_factory: Callable[[], Any],
    device,
    model_dtype,
    lm_vocab_size: int,
    mask_token_id: int,
    torch_module: Any | None = None,
) -> PlmStaticContext:
    torch = _torch(torch_module)
    key = (id(tokenizer_factory), str(device), model_dtype, lm_vocab_size, mask_token_id, id(torch))
    cached = _PLM_STATIC_CONTEXT_CACHE.get(key)
    if (
        cached is not None
        and cached[0] is tokenizer_factory
        and cached[1] is torch
        and not _has_inference_tensor((cached[2].vocab_matrix, cached[2].mask_token))
    ):
        return cached[2]

    tokenizer = tokenizer_factory()
    with _cache_creation_context(torch):
        vocab_matrix = _build_vocab_matrix_from_tokenizer(tokenizer, device=device, torch_module=torch)
        mask_token = torch.zeros(lm_vocab_size, dtype=model_dtype, device=device)
        mask_token[mask_token_id] = 1
    ctx = PlmStaticContext(vocab_matrix, int(tokenizer.cls_token_id), int(tokenizer.eos_token_id), mask_token, int(mask_token_id))
    if len(_PLM_STATIC_CONTEXT_CACHE) >= _MAX_CONTEXT_CACHE_ENTRIES:
        _PLM_STATIC_CONTEXT_CACHE.clear()
    _PLM_STATIC_CONTEXT_CACHE[key] = (tokenizer_factory, torch, ctx)
    return ctx


def folding_trunk_to_lm_aa_vocab_matrix(
    *,
    device,
    torch_module: Any | None = None,
    tokenizer_factory: Callable[[], Any] | None = None,
):
    torch = _torch(torch_module)
    tokenizer_factory = tokenizer_factory or _esm_tokenizer_factory()
    return _build_vocab_matrix_from_tokenizer(
        tokenizer_factory(),
        device=device,
        torch_module=torch,
    )


def one_hot_from_probs(probs, *, functional: Any | None = None):
    functional = functional or _torch_functional()
    return functional.one_hot(
        probs.argmax(dim=-1),
        num_classes=probs.size(-1),
    ).to(probs.dtype)


def straight_through(discrete, continuous):
    return continuous + (discrete - continuous).detach()


def _is_known_tokenwise_lm_head(lm_head: Any, torch_module: Any) -> bool:
    global _TOKENWISE_MODULE_TYPES
    nn = getattr(torch_module, "nn", None)
    if nn is None or not isinstance(lm_head, nn.Module):
        return False
    if _TOKENWISE_MODULE_TYPES is None:
        names = ("Linear", "LayerNorm", "RMSNorm", "GELU", "SiLU", "ReLU", "LeakyReLU", "ELU", "Tanh", "Sigmoid", "Identity", "Dropout")
        _TOKENWISE_MODULE_TYPES = tuple(getattr(nn, n) for n in names if hasattr(nn, n))
    if isinstance(lm_head, _TOKENWISE_MODULE_TYPES):
        return True
    return isinstance(lm_head, nn.Sequential) and all(_is_known_tokenwise_lm_head(c, torch_module) for c in lm_head)


def _apply_lm_head_masked(lm_head: Any, hidden: Any, row_indices: Any, col_indices: Any, torch_module: Any):
    hidden_masked = hidden[:, 1:-1, :][row_indices, col_indices]
    if _is_known_tokenwise_lm_head(lm_head, torch_module):
        return lm_head(hidden_masked)
    nn = getattr(torch_module, "nn", None)
    if nn is not None and isinstance(lm_head, nn.Module):
        non_tw = (nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.MultiheadAttention, nn.RNNBase)
        if any(isinstance(m, non_tw) for m in lm_head.modules()):
            return lm_head(hidden)[:, 1:-1, :][row_indices, col_indices]
    try:
        out = lm_head(hidden_masked)
        if out.ndim == 2 and out.shape[0] == hidden_masked.shape[0]:
            return out
    except (IndexError, ValueError, RuntimeError, AssertionError):
        pass
    return lm_head(hidden)[:, 1:-1, :][row_indices, col_indices]


def compute_esmc_pseudoperplexity_nll(
    *,
    esmc_model,
    binder_design,
    score_mask,
    batch_size: int = 4,
    n_passes: int = 4,
    torch_module: Any | None = None,
    functional: Any | None = None,
    tokenizer_factory: Callable[[], Any] | None = None,
    mask_random_scores=None,
    flatten_batch: bool = True,
    chunk_batch_size: int | None = None,
):
    """Algorithm 14 ESMC pseudo-perplexity sequence regularization."""

    torch = _torch(torch_module)
    functional = functional or _torch_functional()
    tokenizer_factory = tokenizer_factory or _esm_tokenizer_factory()
    device = binder_design.device
    batch_count = int(binder_design.size(0))
    seq_len = int(binder_design.size(1))
    lm_vocab_size = int(esmc_model.config.vocab_size)
    mask_token_id = int(esmc_model.config.mask_token_id)
    model_dtype = esmc_model.esmc.embed.weight.dtype

    static_ctx = get_plm_static_context(
        tokenizer_factory=tokenizer_factory,
        device=device,
        model_dtype=model_dtype,
        lm_vocab_size=lm_vocab_size,
        mask_token_id=mask_token_id,
        torch_module=torch,
    )
    vocab_matrix = static_ctx.vocab_matrix
    if vocab_matrix.dtype != binder_design.dtype:
        vocab_matrix = vocab_matrix.to(dtype=binder_design.dtype)

    target_esm = binder_design @ vocab_matrix
    input_esm = straight_through(
        one_hot_from_probs(target_esm, functional=functional),
        target_esm,
    )
    input_ids = torch.zeros(
        (batch_count, seq_len + 2, lm_vocab_size),
        dtype=model_dtype,
        device=device,
    )
    input_ids[:, 0, static_ctx.cls_token_id] = 1
    input_ids[:, -1, static_ctx.eos_token_id] = 1
    input_ids[:, 1:-1, 4:24] = input_esm.to(model_dtype)

    if score_mask.ndim == 1:
        score_mask = score_mask.unsqueeze(0).expand(batch_count, -1)
    elif score_mask.shape != binder_design.shape[:2]:
        raise ValueError(
            f"Expected score_mask with shape "
            f"{(batch_count, seq_len)}, "
            f"got {tuple(score_mask.shape)}"
        )
    score_mask = score_mask.to(device=device, dtype=torch.bool)

    esmc = esmc_model.esmc
    embed_weight = esmc.embed.weight
    if embed_weight.dtype != model_dtype:
        embed_weight = embed_weight.to(model_dtype)

    pass_indices = torch.arange(n_passes, device=device)[:, None]
    pass_masks_list = []
    for batch_index in range(batch_count):
        position_indices = score_mask[batch_index].nonzero(as_tuple=False).flatten()
        num_positions = int(position_indices.numel())
        if num_positions == 0:
            raise ValueError(
                "ESMC pseudoperplexity score mask selected zero positions."
            )

        num_masked = max(1, math.ceil(ESMC_MASK_FRACTION * num_positions))
        if mask_random_scores is None:
            random_scores = torch.rand((n_passes, num_positions), device=device)
        else:
            random_scores = mask_random_scores[batch_index].to(device=device)
            if random_scores.shape != (n_passes, num_positions):
                raise ValueError("mask_random_scores must match passes and scored positions")
        masked_offsets = random_scores.topk(
            num_masked,
            dim=-1,
            largest=False,
        ).indices
        pass_masks = torch.zeros(
            (n_passes, seq_len),
            dtype=torch.bool,
            device=device,
        )
        pass_masks[pass_indices, position_indices[masked_offsets]] = True
        pass_masks_list.append(pass_masks)

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )

    def _run_chunk(
        chunk,
        chunk_pass_masks,
        lane_offset_fn,
    ):
        row_indices, col_indices = chunk_pass_masks.nonzero(as_tuple=True)
        with autocast_ctx:
            hidden, *_unused = esmc.transformer(
                chunk @ embed_weight,
                sequence_id=None,
                layers_to_collect=[],
                output_attentions=False,
            )
            masked_logits = _apply_lm_head_masked(
                esmc_model.lm_head,
                hidden,
                row_indices,
                col_indices,
                torch,
            )
        # Always compute log_softmax in FP32 for numerical stability with BF16 weights.
        masked_log_probs = masked_logits.float().log_softmax(dim=-1)[:, 4:24]
        lane_ids = lane_offset_fn(row_indices)
        masked_targets = target_esm[lane_ids, col_indices].to(
            device=masked_log_probs.device,
            dtype=masked_log_probs.dtype,
        )
        chunk_nlls = -(masked_log_probs * masked_targets).sum(dim=-1)
        return lane_ids, chunk_nlls

    if chunk_batch_size is not None:
        if chunk_batch_size <= 0:
            raise ValueError(f"chunk_batch_size must be positive, got {chunk_batch_size}")
        effective_chunk_size = chunk_batch_size
    elif flatten_batch and batch_count > 1:
        effective_chunk_size = max(batch_size, batch_count * n_passes)
    else:
        effective_chunk_size = batch_size

    if not flatten_batch or batch_count == 1:
        losses = []
        for batch_index in range(batch_count):
            pass_masks = pass_masks_list[batch_index]
            masked_sequences = input_ids[batch_index : batch_index + 1].repeat(
                n_passes,
                1,
                1,
            )
            mask_rows, mask_cols = pass_masks.nonzero(as_tuple=True)
            masked_sequences[mask_rows, mask_cols + 1] = static_ctx.mask_token

            masked_nlls = []
            for start in range(0, n_passes, effective_chunk_size):
                stop = min(start + effective_chunk_size, n_passes)
                _lane_ids, chunk_nlls = _run_chunk(
                    masked_sequences[start:stop],
                    pass_masks[start:stop],
                    lambda rows, idx=batch_index: torch.full_like(rows, idx),
                )
                masked_nlls.append(chunk_nlls)

            losses.append(torch.cat(masked_nlls, dim=0).mean())

        return torch.stack(losses, dim=0)

    total_sequences = batch_count * n_passes
    all_pass_masks = torch.cat(pass_masks_list, dim=0)
    all_masked_sequences = input_ids.repeat_interleave(n_passes, dim=0)
    all_mask_rows, all_mask_cols = all_pass_masks.nonzero(as_tuple=True)
    all_masked_sequences[all_mask_rows, all_mask_cols + 1] = static_ctx.mask_token

    lane_id_chunks = []
    nll_chunks = []
    for start in range(0, total_sequences, effective_chunk_size):
        stop = min(start + effective_chunk_size, total_sequences)
        lane_ids, chunk_nlls = _run_chunk(
            all_masked_sequences[start:stop],
            all_pass_masks[start:stop],
            lambda rows, row_start=start: (rows + row_start) // n_passes,
        )
        lane_id_chunks.append(lane_ids)
        nll_chunks.append(chunk_nlls)

    all_lane_ids = torch.cat(lane_id_chunks, dim=0)
    all_nlls = torch.cat(nll_chunks, dim=0)
    lane_sums = all_nlls.new_zeros(batch_count).scatter_add_(0, all_lane_ids, all_nlls)
    lane_counts = (
        all_pass_masks.sum(dim=1)
        .view(batch_count, n_passes)
        .sum(dim=1)
        .to(all_nlls.dtype)
    )
    return lane_sums / lane_counts


def _torch(torch_module: Any | None):
    if torch_module is not None:
        return torch_module
    import torch  # type: ignore

    return torch


def _torch_functional():
    import torch.nn.functional as functional

    return functional


def _esm_tokenizer_factory():
    from transformers.models.esmc.tokenization_esmc import ESMCTokenizer

    return ESMCTokenizer
