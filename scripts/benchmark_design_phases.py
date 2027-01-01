#!/usr/bin/env python3
"""Phase-resolved profiler and parity-before-timing benchmark for ESMFold2 design steps."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace
from typing import Any

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from esmfold2_pipeline.design.losses import (
    binned_entropy,
    compute_hotspot_contact_loss,
    masked_average,
    masked_min_k,
)
from esmfold2_pipeline.design.plm import (
    clear_plm_static_context_cache,
    compute_esmc_pseudoperplexity_nll,
)
from esmfold2_pipeline.esm_adapter.execution_plan import FoldOutputMode
from esmfold2_pipeline.esm_adapter.feature_cache import TemplateBiasCache
from esmfold2_pipeline.runtime.precision import resolve_precision_policy

PHASES: tuple[str, ...] = (
    "esmc_encode",
    "template_bias",
    "trunk_forward",
    "diffusion_and_confidence",
    "plm_loss",
    "structure_losses",
    "backward",
    "optimizer_step",
)
AA_ORDER = "LAGVSERTIDPKQNFYMHWC"


def _sync_device(torch: Any, device: Any) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()


def _make_fake_tokenizer() -> Any:
    vocab = {"<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3, "<mask>": 32, **{aa: 4 + i for i, aa in enumerate(AA_ORDER)}}
    return SimpleNamespace(vocab=vocab, cls_token_id=0, eos_token_id=2)


def _parity_threshold(dtype_name: str) -> float:
    return 1e-2 if dtype_name == "bf16" else 1e-4


@dataclass
class _SyntheticState:
    device: Any; compute_dtype: Any; target_len: int; binder_len: int; batch_size: int
    distogram_bins: int; d_model: int; pair_dim: int; n_passes: int; confidence_start_step: int
    esmc_model: Any; esmc_proj: Any; pair_proj: Any; trunk_layer: Any
    distogram_head: Any; diffusion_head: Any; confidence_head: Any
    template_coords: Any; template_mask: Any; template_weights: Any; boundaries: Any
    target_tokens: Any; hotspot_indices: tuple[int, ...]; bin_distances: Any
    binder_mask: Any; chain_mask: Any; plm_score_mask: Any; mask_random_scores: Any; structure_target: Any


def _build_synthetic_state(
    torch: Any, *, device_str: str, dtype_name: str, target_len: int, binder_len: int, batch_size: int, steps: int, seed: int = 17
) -> _SyntheticState:
    nn = torch.nn
    torch.manual_seed(seed)
    device = torch.device(device_str)
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float32
    d_model, pair_dim, bins, n_passes, vocab_size, mask_id = 48, 24, 32, 2, 33, 32

    class _MiniTransformer(nn.Module):
        def __init__(self, width: int) -> None:
            super().__init__()
            self.w1, self.w2, self.norm = nn.Linear(width, width), nn.Linear(width, width), nn.LayerNorm(width)

        def forward(self, x: Any, sequence_id: Any = None, layers_to_collect: Any = (), output_attentions: bool = False, seqlen_offset: int = 0) -> tuple[Any]:
            seq_len, width = x.shape[1], x.shape[-1]
            pos = torch.arange(seqlen_offset, seqlen_offset + seq_len, device=x.device, dtype=torch.float32).unsqueeze(-1)
            angles = pos * torch.exp(-torch.arange(0, width, 2, device=x.device, dtype=torch.float32) * (4.0 / max(width, 1)))
            x_pos = x + 0.05 * torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)[:, :width].to(dtype=x.dtype).unsqueeze(0)
            h = self.norm(x_pos + torch.tanh(self.w1(x_pos)))
            h = h + nn.functional.gelu(self.w2(h))
            if sequence_id is not None:
                attn = torch.matmul(h, h.transpose(-1, -2)) * (width ** -0.5)
                h = h + 0.1 * torch.matmul(attn.masked_fill(sequence_id.unsqueeze(-1) != sequence_id.unsqueeze(-2), -1e4).softmax(dim=-1), h)
            return (h,)

    esmc_model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=vocab_size, mask_token_id=mask_id),
        esmc=SimpleNamespace(
            embed=nn.Embedding(vocab_size, d_model).to(device=device, dtype=dtype),
            transformer=_MiniTransformer(d_model).to(device=device, dtype=dtype),
        ),
        lm_head=nn.Linear(d_model, vocab_size).to(device=device, dtype=dtype),
    )
    esmc_proj = nn.Linear(d_model, pair_dim).to(device=device, dtype=dtype)
    pair_proj = nn.Linear(pair_dim, pair_dim).to(device=device, dtype=dtype)
    trunk_layer = nn.Sequential(nn.LayerNorm(pair_dim), nn.Linear(pair_dim, pair_dim), nn.GELU(), nn.Linear(pair_dim, pair_dim)).to(device=device, dtype=dtype)
    distogram_head = nn.Linear(pair_dim, bins).to(device=device, dtype=dtype)
    diffusion_head = nn.Sequential(nn.Linear(pair_dim, pair_dim), nn.GELU(), nn.Linear(pair_dim, 3)).to(device=device, dtype=dtype)
    confidence_head = nn.Sequential(nn.Linear(pair_dim + 3, pair_dim), nn.GELU(), nn.Linear(pair_dim, 1)).to(device=device, dtype=dtype)
    for mod in (esmc_model.esmc.embed, esmc_model.esmc.transformer, esmc_model.lm_head, esmc_proj, pair_proj, trunk_layer, distogram_head, diffusion_head, confidence_head):
        for p in mod.parameters():
            p.requires_grad_(False)

    template_coords = torch.randn((target_len, 3), device=device, dtype=torch.float32)
    template_mask = torch.ones((target_len, target_len), device=device, dtype=torch.bool)
    total_len = target_len + binder_len
    # Canonical [target, binder] layout matching design/losses.py.
    binder_mask = torch.zeros((total_len, total_len), device=device, dtype=torch.bool)
    binder_mask[:target_len, target_len:] = True
    binder_mask[target_len:, :target_len] = True
    chain_mask = torch.zeros((total_len,), device=device, dtype=torch.bool)
    chain_mask[target_len:] = True
    chain_obj = SimpleNamespace(
        canonical_chain_id="A",
        sequence="A" * target_len,
        distogram=torch.cdist(template_coords, template_coords).detach().cpu().numpy(),
        distogram_mask=template_mask.detach().cpu().numpy(),
        residues=[SimpleNamespace(representative_coord=tuple(float(v) for v in row)) for row in template_coords.detach().cpu().tolist()],
    )
    return _SyntheticState(
        device=device, compute_dtype=dtype, target_len=target_len, binder_len=binder_len, batch_size=batch_size,
        distogram_bins=bins, d_model=d_model, pair_dim=pair_dim, n_passes=n_passes,
        confidence_start_step=steps if steps < 150 else 130,
        esmc_model=esmc_model, esmc_proj=esmc_proj, pair_proj=pair_proj, trunk_layer=trunk_layer,
        distogram_head=distogram_head, diffusion_head=diffusion_head, confidence_head=confidence_head,
        template_coords=template_coords, template_mask=template_mask,
        template_weights=torch.linspace(0.5, 1.5, bins, device=device, dtype=torch.float32).view(bins, 1),
        boundaries=torch.linspace(2.0, 22.0, bins - 1, device=device, dtype=torch.float32),
        target_tokens=torch.randint(4, 24, (1, target_len), device=device, dtype=torch.long),
        hotspot_indices=tuple(range(min(4, target_len))),
        bin_distances=torch.linspace(2.0, 22.0, bins, device=device, dtype=torch.float32),
        binder_mask=binder_mask, chain_mask=chain_mask,
        plm_score_mask=torch.ones((batch_size, binder_len), device=device, dtype=torch.bool),
        mask_random_scores=torch.rand((batch_size, n_passes, binder_len), device=device),
        structure_target=SimpleNamespace(chains=(chain_obj,)),
    )


def _compute_template_bias_tensor(torch: Any, state: _SyntheticState) -> Any:
    total_len = state.target_len + state.binder_len
    bin_idx = torch.bucketize(torch.cdist(state.template_coords, state.template_coords), state.boundaries)
    target_bias = torch.matmul(torch.nn.functional.one_hot(bin_idx, num_classes=state.distogram_bins).float(), state.template_weights).squeeze(-1)
    full = torch.zeros((1, total_len, total_len, state.pair_dim), device=state.device, dtype=state.compute_dtype)
    full[:, : state.target_len, : state.target_len, :] = target_bias.to(dtype=state.compute_dtype).unsqueeze(-1).expand(-1, -1, state.pair_dim)
    return full


def _naive_masked_min_k_contact_loss(torch: Any, distogram_logits: Any, state: _SyntheticState) -> Any:
    con_loss = binned_entropy(distogram_logits, state.bin_distances, 14.0, torch_module=torch)
    sorted_vals = torch.sort(con_loss.masked_fill(~state.binder_mask.bool(), float("inf")), dim=-1).values[..., :3]
    finite = torch.isfinite(sorted_vals)
    return masked_average(torch.where(finite, sorted_vals, sorted_vals.new_zeros(())).sum(-1) / (finite.sum(-1) + 1e-8), mask=state.chain_mask, torch_module=torch)


def _run_step(
    torch: Any, state: _SyntheticState, binder_logits: Any, optimizer: Any, *,
    step_idx: int, optimized: bool, template_cache: TemplateBiasCache | None,
    target_esmc_cache: dict[tuple[Any, ...], Any] | None, capture_outputs: bool = False,
) -> tuple[dict[str, float], dict[str, Any] | None]:
    timings: dict[str, float] = {}
    output_mode = FoldOutputMode.DISTOGRAM if (optimized and step_idx < state.confidence_start_step) else FoldOutputMode.FULL

    def _tick() -> float:
        _sync_device(torch, state.device)
        return time.perf_counter()

    t0 = _tick()
    binder_probs = torch.softmax(binder_logits, dim=-1)
    binder_tokens = binder_probs.argmax(dim=-1) + 4
    target_tokens_b = state.target_tokens.expand(state.batch_size, -1)
    with torch.no_grad():
        if optimized and target_esmc_cache is not None:
            ck = (tuple(state.target_tokens[0].tolist()), str(state.compute_dtype))
            target_h = target_esmc_cache.get(ck)
            if target_h is None:
                (target_h,) = state.esmc_model.esmc.transformer(state.esmc_model.esmc.embed(state.target_tokens), sequence_id=torch.zeros_like(state.target_tokens), seqlen_offset=0)
                target_esmc_cache[ck] = target_h
            (binder_h,) = state.esmc_model.esmc.transformer(state.esmc_model.esmc.embed(binder_tokens), sequence_id=torch.ones_like(binder_tokens), seqlen_offset=state.target_len)
            full_h = torch.cat([target_h.expand(state.batch_size, -1, -1), binder_h], dim=1)
        else:
            full_tokens = torch.cat([target_tokens_b, binder_tokens], dim=1)
            seq_id = torch.cat([torch.zeros_like(target_tokens_b), torch.ones_like(binder_tokens)], dim=1)
            (full_h,) = state.esmc_model.esmc.transformer(state.esmc_model.esmc.embed(full_tokens), sequence_id=seq_id, seqlen_offset=0)
        esmc_repr = state.esmc_proj(full_h)
    timings["esmc_encode"] = (_tick() - t0) * 1000.0

    t0 = _tick()
    if optimized and template_cache is not None:
        key = template_cache.make_key(
            structure_target=state.structure_target, assembly_pairs=None, binder_length=state.binder_len,
            batch_size=state.batch_size, device=state.device, dtype=state.compute_dtype,
            weight_version=int(getattr(state.template_weights, "_version", 0)),
            boundaries_version=int(getattr(state.boundaries, "_version", 0)),
        )
        hit, template_bias = template_cache.get(key)
        if not hit:
            template_bias = _compute_template_bias_tensor(torch, state)
            template_cache.put(key, template_bias)
    else:
        template_bias = _compute_template_bias_tensor(torch, state)
    timings["template_bias"] = (_tick() - t0) * 1000.0

    t0 = _tick()
    soft_binder_repr = state.esmc_proj(binder_probs.to(dtype=state.compute_dtype) @ state.esmc_model.esmc.embed.weight[4:24])
    target_repr = esmc_repr[:, : state.target_len, :]
    binder_repr = esmc_repr[:, state.target_len :, :] + soft_binder_repr
    if capture_outputs:
        binder_repr.retain_grad()
    esmc_with_grad = torch.cat([target_repr, binder_repr], dim=1)
    pair = state.pair_proj(0.5 * (esmc_with_grad.unsqueeze(2) + esmc_with_grad.unsqueeze(1)) + template_bias)
    pair = pair + state.trunk_layer(pair)
    distogram_logits = state.distogram_head(pair)
    timings["trunk_forward"] = (_tick() - t0) * 1000.0

    if output_mode == FoldOutputMode.DISTOGRAM:
        timings["diffusion_and_confidence"] = 0.0
    else:
        t0 = _tick()
        with torch.no_grad():
            mp = pair.mean(dim=2)
            _ = state.confidence_head(torch.cat([mp, state.diffusion_head(mp)], dim=-1))
        timings["diffusion_and_confidence"] = (_tick() - t0) * 1000.0

    t0 = _tick()
    plm_loss = compute_esmc_pseudoperplexity_nll(
        esmc_model=state.esmc_model, binder_design=binder_probs.float(), score_mask=state.plm_score_mask,
        batch_size=state.n_passes, n_passes=state.n_passes, torch_module=torch,
        tokenizer_factory=_make_fake_tokenizer, mask_random_scores=state.mask_random_scores, flatten_batch=optimized,
    ).mean()
    timings["plm_loss"] = (_tick() - t0) * 1000.0

    t0 = _tick()
    logits_fp32 = distogram_logits.float()
    if optimized:
        con_loss = binned_entropy(logits_fp32, state.bin_distances, 14.0, torch_module=torch)
        contact_term = masked_average(masked_min_k(con_loss, mask=state.binder_mask, k=3, torch_module=torch), mask=state.chain_mask, torch_module=torch)
    else:
        contact_term = _naive_masked_min_k_contact_loss(torch, logits_fp32, state)
    hotspot_term = compute_hotspot_contact_loss(
        torch, logits_fp32, state.binder_len, hotspot_indices=state.hotspot_indices,
        contact_cutoff_angstrom=14.0, hotspot_num_contacts=2, contact_probability_target=0.8,
        hotspot_loss_mode="probability_hinge", binder_contact_indices=None, bin_distances=state.bin_distances,
    )
    structure_loss = (contact_term + hotspot_term).mean()
    timings["structure_losses"] = (_tick() - t0) * 1000.0

    hs_grad = torch.autograd.grad(hotspot_term.mean(), logits_fp32, retain_graph=True)[0].detach().float().clone() if capture_outputs else None

    t0 = _tick()
    optimizer.zero_grad(set_to_none=True)
    (0.25 * plm_loss + structure_loss).backward()
    timings["backward"] = (_tick() - t0) * 1000.0

    captured = None
    if capture_outputs:
        captured = {
            "esmc_repr": esmc_repr.detach().float().clone(),
            "template_bias": template_bias.detach().float().clone(),
            "distogram_logits": distogram_logits.detach().float().clone(),
            "plm_loss": plm_loss.detach().float().clone(),
            "structure_loss": structure_loss.detach().float().clone(),
            "binder_logits_grad": binder_logits.grad.detach().float().clone(),
            "binder_repr_grad": binder_repr.grad.detach().float().clone() if binder_repr.grad is not None else None,
            "hotspot_distogram_grad": hs_grad,
            "target_repr_has_grad": target_repr.requires_grad or (target_repr.grad is not None),
        }

    t0 = _tick()
    optimizer.step()
    timings["optimizer_step"] = (_tick() - t0) * 1000.0
    return timings, captured


def _run_parity_check(torch: Any, state: _SyntheticState, *, dtype_name: str) -> tuple[bool, dict[str, float]]:
    threshold = _parity_threshold(dtype_name)
    torch.manual_seed(123)
    init = torch.randn((state.batch_size, state.binder_len, 20), device=state.device, dtype=torch.float32)
    b_log, o_log = init.clone().detach().requires_grad_(True), init.clone().detach().requires_grad_(True)
    _, base_out = _run_step(torch, state, b_log, torch.optim.Adam([b_log], lr=1e-2), step_idx=0, optimized=False, template_cache=None, target_esmc_cache=None, capture_outputs=True)
    _, opt_out = _run_step(torch, state, o_log, torch.optim.Adam([o_log], lr=1e-2), step_idx=0, optimized=True, template_cache=TemplateBiasCache(max_entries=8), target_esmc_cache={}, capture_outputs=True)
    assert base_out is not None and opt_out is not None
    max_abs = {k: float((base_out[k] - opt_out[k]).abs().max().item()) for k in base_out if k != "target_repr_has_grad"}
    if not all(v < threshold for v in max_abs.values()):
        bad = ", ".join(f"{k}={v:.3e} (limit {threshold:.1e})" for k, v in max_abs.items() if v >= threshold)
        raise RuntimeError(f"Parity-before-timing check FAILED ({dtype_name}): {bad}")
    t = state.target_len
    for label, out in (("baseline", base_out), ("optimized", opt_out)):
        if out["target_repr_has_grad"] or out["binder_repr_grad"] is None or out["binder_repr_grad"].abs().max().item() == 0.0 or out["binder_logits_grad"].abs().max().item() == 0.0:
            raise RuntimeError(f"Canonical [target, binder] gradient invariant failed ({label})")
        if out["template_bias"][:, t:, :, :].abs().max().item() != 0.0 or out["template_bias"][:, :, t:, :].abs().max().item() != 0.0:
            raise RuntimeError(f"Canonical [target, binder] template_bias leaked ({label})")
        if out["hotspot_distogram_grad"][:, t:, :, :].abs().max().item() != 0.0 or out["hotspot_distogram_grad"][:, :, :t, :].abs().max().item() != 0.0:
            raise RuntimeError(f"Canonical [target, binder] hotspot grad leaked ({label})")
    return True, max_abs


def _run_sequence(torch: Any, state: _SyntheticState, *, steps: int, optimized: bool, init_logits: Any) -> list[dict[str, float]]:
    logits = init_logits.clone().detach().requires_grad_(True)
    opt = torch.optim.Adam([logits], lr=1e-2)
    t_cache = TemplateBiasCache(max_entries=8) if optimized else None
    e_cache: dict[tuple[Any, ...], Any] | None = {} if optimized else None
    return [_run_step(torch, state, logits, opt, step_idx=i, optimized=optimized, template_cache=t_cache, target_esmc_cache=e_cache)[0] for i in range(steps)]


def _format_report(
    *, base_ms: dict[str, float] | None, opt_ms: dict[str, float], parity_max_abs: dict[str, float] | None,
    dtype_name: str, device_str: str, steps: int, trials: int,
) -> tuple[str, dict[str, Any]]:
    opt_total = sum(opt_ms.values())
    base_total = sum(base_ms.values()) if base_ms is not None else None
    speedup = (base_total / opt_total) if (base_total is not None and opt_total > 0.0) else None
    regression = speedup is not None and speedup < 1.0
    lines = [f"ESMFold2 design phase benchmark (mode=synthetic, device={device_str}, dtype={dtype_name}, steps={steps}, trials={trials})"]
    if parity_max_abs is not None:
        lines.append(f"Parity-before-timing PASSED (limit={_parity_threshold(dtype_name):.1e}, max_abs={max(parity_max_abs.values(), default=0.0):.3e})")
    speedups: dict[str, float | None] = {}
    if base_ms is not None and base_total is not None:
        lines += ["", f"{'phase':<26} {'base ms':>10} {'opt ms':>10} {'opt %':>8} {'speedup':>10}", "-" * 68]
        for p in PHASES:
            b, o = base_ms[p], opt_ms[p]
            sp = (b / o) if o > 0.0 else (float("inf") if b > 0.0 else 1.0)
            speedups[p] = None if sp == float("inf") else round(sp, 3)
            lines.append(f"{p:<26} {b:>10.3f} {o:>10.3f} {(100.0 * o / opt_total if opt_total else 0.0):>7.1f}% {'skip' if o == 0.0 and b > 0.0 else f'{sp:.2f}x':>10}")
        lines += ["-" * 68, f"{'TOTAL':<26} {base_total:>10.3f} {opt_total:>10.3f} {'100.0%':>8} {speedup:>9.2f}x"]
    else:
        lines += ["", f"{'phase':<26} {'opt ms':>10} {'opt %':>8}", "-" * 46]
        lines += [f"{p:<26} {opt_ms[p]:>10.3f} {(100.0 * opt_ms[p] / opt_total if opt_total else 0.0):>7.1f}%" for p in PHASES]
        lines += ["-" * 46, f"{'TOTAL':<26} {opt_total:>10.3f} {'100.0%':>8}"]
    payload: dict[str, Any] = {
        "mode": "synthetic", "device": device_str, "dtype": dtype_name, "steps": steps, "trials": trials,
        "parity_passed": parity_max_abs is not None, "parity_threshold": _parity_threshold(dtype_name), "parity_max_abs": parity_max_abs,
        "baseline_phases_ms": {k: round(v, 4) for k, v in base_ms.items()} if base_ms is not None else None,
        "optimized_phases_ms": {k: round(v, 4) for k, v in opt_ms.items()},
        "baseline_total_ms": round(base_total, 4) if base_total is not None else None,
        "optimized_total_ms": round(opt_total, 4),
        "speedups": speedups, "total_speedup": round(speedup, 4) if speedup is not None else None, "regression_detected": regression,
    }
    return "\n".join(lines), payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase-resolved ESMFold2 design benchmark with parity-before-timing.")
    parser.add_argument("--mode", choices=("synthetic", "live"), default="synthetic")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default=None)
    parser.add_argument("--target-len", type=int, default=48)
    parser.add_argument("--binder-len", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--trials", type=int, default=2)
    parser.add_argument("--compare-baseline", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.mode == "live":
        print(f"Live mode requires ESMFold2/ESMC checkpoints. Policy for {args.device}: {resolve_precision_policy(args.device).to_dict()}.", file=sys.stderr)
        return 2
    if args.target_len < 4 or args.binder_len < 4 or args.batch_size < 1 or args.steps < 1 or args.warmup < 0 or args.trials < 1:
        print("error: invalid benchmark dimensions/iteration counts", file=sys.stderr)
        return 2

    import torch

    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: --device cuda requested but CUDA is unavailable", file=sys.stderr)
        return 2
    if args.device == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        print("error: --device mps requested but MPS is unavailable", file=sys.stderr)
        return 2

    dtype_name = args.dtype or ("bf16" if args.device == "cuda" else "fp32")
    clear_plm_static_context_cache()
    state = _build_synthetic_state(torch, device_str=args.device, dtype_name=dtype_name, target_len=args.target_len, binder_len=args.binder_len, batch_size=args.batch_size, steps=args.steps)
    parity_max_abs = _run_parity_check(torch, state, dtype_name=dtype_name)[1] if args.compare_baseline else None

    torch.manual_seed(99)
    init_logits = torch.randn((args.batch_size, args.binder_len, 20), device=state.device, dtype=torch.float32)
    for _ in range(args.warmup):
        if args.compare_baseline:
            _run_sequence(torch, state, steps=1, optimized=False, init_logits=init_logits)
        _run_sequence(torch, state, steps=1, optimized=True, init_logits=init_logits)

    base_records: list[dict[str, float]] = []
    opt_records: list[dict[str, float]] = []
    for _ in range(args.trials):
        if args.compare_baseline:
            for opt_flag, dest in ((False, base_records), (True, opt_records), (True, opt_records), (False, base_records)):
                dest.extend(_run_sequence(torch, state, steps=args.steps, optimized=opt_flag, init_logits=init_logits))
        else:
            opt_records.extend(_run_sequence(torch, state, steps=args.steps, optimized=True, init_logits=init_logits))

    med = lambda recs: {p: float(statistics.median(r[p] for r in recs)) if recs else 0.0 for p in PHASES}
    report_text, payload = _format_report(
        base_ms=med(base_records) if args.compare_baseline else None, opt_ms=med(opt_records),
        parity_max_abs=parity_max_abs, dtype_name=dtype_name, device_str=args.device, steps=args.steps, trials=args.trials,
    )
    print(report_text)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
