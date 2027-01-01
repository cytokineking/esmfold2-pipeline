"""CPU unit tests for execution_plan, feature_cache, and encoder_cache."""

from __future__ import annotations

from contextlib import contextmanager
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from esmfold2_pipeline.esm_adapter.encoder_cache import (
    TargetBinderESMCEncoderCache,
    _ROTARY_PATCH_STATES,
    _esmc_seqlen_offset,
    build_protein_lm_input,
)
from esmfold2_pipeline.esm_adapter.execution_plan import (
    FoldOutputMode,
    forward_experimental_model,
    resolve_fold_output_mode,
)
from esmfold2_pipeline.esm_adapter.feature_cache import (
    StaticTargetFeatureCache,
    TargetStaticMetadata,
    TemplateBiasCache,
    decode_argmax_sequences,
    safe_max_atoms_for_inputs,
)


class _SingleToPair(nn.Module):
    def __init__(self, d_z: int) -> None:
        super().__init__()
        self.downproject = nn.Linear(d_z, d_z)
        self.output_mlp = nn.Sequential(nn.Linear(2 * d_z, d_z), nn.GELU(), nn.Linear(d_z, d_z))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.downproject(x)
        return self.output_mlp(torch.cat([x.unsqueeze(2) * x.unsqueeze(1), x.unsqueeze(2) - x.unsqueeze(1)], dim=3))


class _FakeLanguageModelShim(nn.Module):
    def __init__(self, d_z: int, d_model: int, num_layers: int) -> None:
        super().__init__()
        self.base_z_mlp = nn.Sequential(_SingleToPair(d_z), nn.LayerNorm(d_z))
        self.base_z_linear = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_z, bias=False))
        self.base_z_combine = nn.Parameter(torch.linspace(-0.2, 0.3, num_layers + 1))

    def forward(self, hidden_states: torch.Tensor, *, lm_dropout: float = 0.0) -> torch.Tensor:
        lm_z = self.base_z_mlp((self.base_z_combine.softmax(0) @ self.base_z_linear(hidden_states)).squeeze(-2))
        return F.dropout(lm_z, p=lm_dropout, training=True) if lm_dropout > 0 else lm_z


class _RotaryEmbedding(nn.Module):
    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        self.register_buffer("inv_freq", 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim)), persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, seqlen_offset: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
        t = torch.arange(seqlen_offset, seqlen_offset + q.shape[1], device=q.device, dtype=torch.float32)
        freqs = torch.outer(t, self.inv_freq)
        cos = torch.cos(freqs).unsqueeze(1).repeat(1, 1, 2).to(q.dtype)
        sin = torch.sin(freqs).unsqueeze(1).repeat(1, 1, 2).to(q.dtype)
        rot = lambda x: x * cos + torch.cat((-x.chunk(2, -1)[1], x.chunk(2, -1)[0]), -1) * sin
        return rot(q), rot(k)


class _FakeESMCBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads, self.d_head = n_heads, d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.ln1, self.ln2 = nn.LayerNorm(d_model, bias=False), nn.LayerNorm(d_model, bias=False)
        self.ffn = nn.Sequential(nn.Linear(d_model, d_model * 2, bias=False), nn.SiLU(), nn.Linear(d_model * 2, d_model, bias=False))
        self.rotary = _RotaryEmbedding(self.d_head)

    def forward(self, x: torch.Tensor, sequence_id: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).chunk(3, dim=-1)
        q, k = self.rotary(q.unflatten(-1, (self.n_heads, self.d_head)), k.unflatten(-1, (self.n_heads, self.d_head)))
        mask = (sequence_id.unsqueeze(-1) == sequence_id.unsqueeze(-2)).unsqueeze(1) | ~(sequence_id >= 0).unsqueeze(1).unsqueeze(-1)
        ctx = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.unflatten(-1, (self.n_heads, self.d_head)).transpose(1, 2), attn_mask=mask)
        x = x + self.out_proj(ctx.transpose(1, 2).reshape(b, s, d))
        return x + self.ffn(self.ln2(x))


class _FakeESMCModel(nn.Module):
    def __init__(self, vocab_size: int = 33, d_model: int = 16, n_heads: int = 2, n_layers: int = 2) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_FakeESMCBlock(d_model, n_heads) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model, bias=False)
        self.call_count = 0
        self._use_flash_attn = False

    def forward(self, input_ids: torch.Tensor, sequence_id: torch.Tensor, output_hidden_states: bool = True) -> Any:
        self.call_count += 1
        x, collected = self.embed(input_ids), []
        for block in self.blocks:
            if output_hidden_states:
                collected.append(x)
            x = block(x, sequence_id)
        x = self.norm(x)
        if output_hidden_states:
            collected.append(x)
        return SimpleNamespace(last_hidden_state=x, hidden_states=torch.stack(collected, dim=0) if output_hidden_states else None)


def _reference_lm_hs(
    esmc: _FakeESMCModel, input_ids: torch.Tensor, asym_id: torch.Tensor, residue_index: torch.Tensor, mol_type: torch.Tensor, token_mask: torch.Tensor
) -> torch.Tensor:
    b_size, length = input_ids.shape
    device = input_ids.device
    prot = (mol_type == 0) & token_mask.bool()
    seqs, maps = [], []
    for b in range(b_size):
        mb = prot[b]
        ids_b, asym_b = input_ids[b][mb], asym_id[b][mb]
        chain_ids = asym_b.unique(sorted=True)
        parts, pos, cursor = [torch.tensor([0], device=device)], torch.empty_like(ids_b), 1
        for i, cid in enumerate(chain_ids):
            idx = (asym_b == cid).nonzero(as_tuple=True)[0]
            parts.append(ids_b[idx])
            pos[idx] = torch.arange(cursor, cursor + idx.numel(), device=device)
            cursor += idx.numel()
            if i < len(chain_ids) - 1:
                parts.append(torch.tensor([2, 0], device=device))
                cursor += 2
        parts.append(torch.tensor([2], device=device))
        seqs.append(torch.cat(parts))
        emap = torch.full((length,), -1, device=device, dtype=torch.long)
        emap[mb.nonzero(as_tuple=True)[0]] = pos
        maps.append(emap)
    max_len = max(s.numel() for s in seqs)
    lm_ids = torch.full((b_size, max_len), 1, device=device, dtype=input_ids.dtype)
    for b, s in enumerate(seqs):
        lm_ids[b, : s.numel()] = s
    seq_id = ((lm_ids == 0).cumsum(dim=1) - 1).masked_fill(lm_ids == 1, -1)
    with torch.inference_mode():
        hs = esmc(input_ids=lm_ids, sequence_id=seq_id, output_hidden_states=True).hidden_states
    out = torch.zeros(b_size, length, hs.shape[0], hs.shape[-1], device=device, dtype=hs.dtype)
    for b in range(b_size):
        mb = prot[b]
        out[b, mb.nonzero(as_tuple=True)[0]] = hs[:, b, maps[b][mb], :].permute(1, 0, 2)
    return out.detach()


class _FakeInputsEmbedder(nn.Module):
    def __init__(self, d_inputs: int) -> None:
        super().__init__()
        self.aa_proj, self.profile_proj = nn.Linear(33, d_inputs, bias=False), nn.Linear(33, d_inputs, bias=False)
        self.del_proj, self.pos_proj = nn.Linear(1, d_inputs, bias=False), nn.Linear(3, d_inputs, bias=False)

    def forward(self, **kw: Any) -> torch.Tensor:
        aa, ref_pos, a2t = kw["aatype"], kw["ref_pos"], kw["atom_to_token"]
        pos_tok = torch.zeros((aa.shape[0], aa.shape[1], 3), device=aa.device, dtype=aa.dtype)
        for bi in range(aa.shape[0]):
            pos_tok[bi].index_add_(0, a2t[bi], ref_pos[bi])
        return self.aa_proj(aa) + self.profile_proj(kw["profile"]) + self.del_proj(kw["deletion_mean"].unsqueeze(-1)) + self.pos_proj(pos_tok)


class _FakeRelPos(nn.Module):
    def __init__(self, d_pair: int) -> None:
        super().__init__()
        self.proj = nn.Linear(4, d_pair, bias=False)

    def forward(self, residue_index, asym_id, sym_id, entity_id, token_index) -> torch.Tensor:
        return self.proj(torch.stack(((residue_index.unsqueeze(2) - residue_index.unsqueeze(1)).float(), (asym_id.unsqueeze(2) == asym_id.unsqueeze(1)).float(), (entity_id.unsqueeze(2) == entity_id.unsqueeze(1)).float(), (token_index.unsqueeze(2) - token_index.unsqueeze(1)).float()), dim=-1))


class _FakeMSAEncoder(nn.Module):
    def __init__(self, d_pair: int, d_inputs: int) -> None:
        super().__init__()
        self.msa_proj, self.in_proj = nn.Linear(35, d_pair, bias=False), nn.Linear(d_inputs, d_pair, bias=False)

    def forward(self, x_pair, x_inputs, msa_oh, has_deletion, deletion_value, msa_attention_mask) -> torch.Tensor:
        m = self.msa_proj(torch.cat([msa_oh, has_deletion.unsqueeze(-1), deletion_value.unsqueeze(-1)], dim=-1)).mean(dim=2)
        return 0.1 * (m.unsqueeze(2) + self.in_proj(x_inputs).unsqueeze(1) + torch.tanh(x_pair))


class _FakeFoldingTrunk(nn.Module):
    def __init__(self, d_pair: int) -> None:
        super().__init__()
        self.norm, self.proj = nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair, bias=False)

    def forward(self, z: torch.Tensor, pair_attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        out = z + torch.tanh(self.proj(self.norm(z)))
        return out * pair_attention_mask.unsqueeze(-1) if pair_attention_mask is not None else out


class _FakeExperimentalModel(nn.Module):
    def __init__(self, *, d_inputs: int = 8, d_pair: int = 12, d_model: int = 16, n_layers: int = 2, with_msa: bool = False, lm_dropout: float = 0.0, lm_mask_pct: float = 0.0) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_loops=1, num_diffusion_samples=1, lm_dropout=lm_dropout, lm_mask_pct=lm_mask_pct, disable_msa_features=False, esmc_id="fake/esmc")
        self.inputs_embedder = _FakeInputsEmbedder(d_inputs)
        self.z_init_1, self.z_init_2 = nn.Linear(d_inputs, d_pair, bias=False), nn.Linear(d_inputs, d_pair, bias=False)
        self.rel_pos, self.token_bonds = _FakeRelPos(d_pair), nn.Linear(1, d_pair, bias=False)
        self.language_model = _FakeLanguageModelShim(d_pair, d_model, n_layers)
        self._esmc = _FakeESMCModel(d_model=d_model, n_layers=n_layers)
        self.pair_loop_proj = nn.Sequential(nn.LayerNorm(d_pair), nn.Linear(d_pair, d_pair, bias=False))
        self.msa_encoder = _FakeMSAEncoder(d_pair, d_inputs) if with_msa else None
        self.folding_trunk = _FakeFoldingTrunk(d_pair)
        self.distogram_head = nn.Linear(d_pair, 16)
        self.structure_calls = 0
        self.confidence_calls = 0

        class _StructHead(nn.Module):
            def sample(inner, **kw: Any) -> dict[str, torch.Tensor]:
                self.structure_calls += 1
                return {"sample_atom_coords": kw["ref_pos"].unsqueeze(1).repeat(1, kw["num_diffusion_samples"], 1, 1)}

        class _ConfHead(nn.Module):
            def __init__(inner) -> None:
                super().__init__()
                inner.register_buffer("boundaries", torch.linspace(2.0, 20.0, 7))
                inner.dist_bin_pairwise_embed = nn.Embedding(8, d_pair)

            def forward(inner, **kw: Any) -> dict[str, torch.Tensor]:
                self.confidence_calls += 1
                b, n_tok = kw["token_attention_mask"].shape
                return {"plddt": torch.full((b, n_tok), 0.9), "ptm": torch.full((b,), 0.85)}

        self.structure_head, self.confidence_head = _StructHead(), _ConfHead()

    def _compute_lm_hidden_states(self, input_ids, asym_id, residue_index, mol_type, token_mask, lm_mask_pct=0.0):
        return _reference_lm_hs(self._esmc, input_ids, asym_id, residue_index, mol_type, token_mask)

    def forward(self, *, num_loops=None, num_diffusion_samples=1, num_sampling_steps=1, seed=None, **inputs):
        return forward_experimental_model(
            self, inputs=inputs, num_loops=self.config.num_loops if num_loops is None else num_loops,
            num_sampling_steps=num_sampling_steps, num_diffusion_samples=num_diffusion_samples, seed=seed,
            output_mode=FoldOutputMode.FULL,
        )


def _make_inputs(batch_size: int = 1, target_len: int = 4, binder_len: int = 3) -> dict[str, torch.Tensor]:
    total_len, n_atoms = target_len + binder_len, (target_len + binder_len) * 2
    asym = torch.tensor(([0] * target_len) + ([1] * binder_len), dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    res_idx = torch.tensor(list(range(target_len)) + list(range(binder_len)), dtype=torch.long).unsqueeze(0).repeat(batch_size, 1)
    ids = torch.randint(4, 24, (batch_size, total_len), dtype=torch.long)
    return {
        "token_index": torch.arange(total_len).unsqueeze(0).repeat(batch_size, 1),
        "residue_index": res_idx, "asym_id": asym, "sym_id": torch.zeros_like(asym), "entity_id": asym.clone(),
        "mol_type": torch.zeros_like(asym), "res_type": ids.clone(),
        "res_type_soft": F.softmax(torch.randn(batch_size, total_len, 33), dim=-1).requires_grad_(True),
        "token_bonds": torch.zeros(batch_size, total_len, total_len, 1),
        "token_attention_mask": torch.ones(batch_size, total_len, dtype=torch.bool),
        "ref_pos": torch.randn(batch_size, n_atoms, 3), "ref_element": torch.ones(batch_size, n_atoms, dtype=torch.long),
        "ref_charge": torch.zeros(batch_size, n_atoms), "ref_atom_name_chars": torch.zeros(batch_size, n_atoms, 4, dtype=torch.long),
        "ref_space_uid": torch.arange(n_atoms).unsqueeze(0).repeat(batch_size, 1),
        "atom_attention_mask": torch.ones(batch_size, n_atoms, dtype=torch.bool),
        "atom_to_token": torch.arange(total_len).repeat_interleave(2).unsqueeze(0).repeat(batch_size, 1),
        "distogram_atom_idx": torch.arange(0, n_atoms, 2).unsqueeze(0).repeat(batch_size, 1),
        "input_ids": ids,
    }


def _clone_inputs(src: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: (v.detach().clone().requires_grad_(True) if k == "res_type_soft" else v.clone()) for k, v in src.items()}


def _make_target() -> Any:
    return SimpleNamespace(
        chains=[
            SimpleNamespace(
                canonical_chain_id="A",
                sequence="AC",
                distogram=np.array([[0.0, 4.0], [4.0, 0.0]], dtype=np.float32),
                distogram_mask=np.array([[False, True], [True, False]], dtype=bool),
                residues=[SimpleNamespace(representative_coord=(0.0, 0.0, 0.0)), SimpleNamespace(representative_coord=(4.0, 0.0, 0.0))],
            )
        ]
    )


def _pack_lm_batch(target_ids: torch.Tensor, target_asym: torch.Tensor, target_res: torch.Tensor, b_seqs: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    bsz, b_len = len(b_seqs), b_seqs[0].numel()
    b_cid = int(target_asym.max().item()) + 1
    inp = torch.stack([torch.cat([target_ids, s]) for s in b_seqs], dim=0)
    asym = torch.cat([target_asym, torch.full((b_len,), b_cid, dtype=torch.long)]).unsqueeze(0).repeat(bsz, 1)
    res = torch.cat([target_res, torch.arange(b_len, dtype=torch.long)]).unsqueeze(0).repeat(bsz, 1)
    return dict(input_ids=inp, asym_id=asym, residue_index=res, mol_type=torch.zeros_like(asym), token_mask=torch.ones_like(asym, dtype=torch.bool))


def test_distogram_mode_skips_heads_and_matches_full_grad() -> None:
    assert resolve_fold_output_mode(calculate_confidence=False) is FoldOutputMode.DISTOGRAM
    assert resolve_fold_output_mode(calculate_confidence=True) is FoldOutputMode.SELECTION
    assert resolve_fold_output_mode(calculate_confidence=False, need_coordinates=True) is FoldOutputMode.FULL

    torch.manual_seed(7)
    model = _FakeExperimentalModel(with_msa=True)
    inp_full = _make_inputs()
    inp_dist = _clone_inputs(inp_full)

    out_full = forward_experimental_model(model, inputs=inp_full, num_loops=2, num_sampling_steps=4, seed=123, output_mode=FoldOutputMode.FULL)
    assert (model.structure_calls, model.confidence_calls) == (1, 1)
    out_full["distogram_logits"].square().mean().backward()

    model.structure_calls = model.confidence_calls = 0
    out_dist = forward_experimental_model(model, inputs=inp_dist, num_loops=2, num_sampling_steps=4, seed=123, output_mode=FoldOutputMode.DISTOGRAM)
    assert list(out_dist.keys()) == ["distogram_logits"] and (model.structure_calls, model.confidence_calls) == (0, 0)
    out_dist["distogram_logits"].square().mean().backward()

    assert torch.allclose(out_dist["distogram_logits"], out_full["distogram_logits"], atol=1e-6, rtol=1e-6)
    assert torch.allclose(inp_dist["res_type_soft"].grad, inp_full["res_type_soft"].grad, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("num_loops", [1, 3])
@pytest.mark.parametrize("with_msa", [False, True])
def test_post_msa_template_pair_bias_matches_legacy_trunk_patch(num_loops: int, with_msa: bool) -> None:
    torch.manual_seed(19)
    model = _FakeExperimentalModel(with_msa=with_msa)
    inp_a = _make_inputs(batch_size=2, target_len=5, binder_len=3)
    inp_b = _clone_inputs(inp_a)
    bias = torch.randn(2, 8, 8, 12)

    orig = model.folding_trunk.forward
    model.folding_trunk.forward = lambda pair, *a, **kw: orig(pair + bias.to(device=pair.device, dtype=pair.dtype), *a, **kw)  # type: ignore[method-assign]
    try:
        out_legacy = model(**inp_a, num_loops=num_loops, num_sampling_steps=1, num_diffusion_samples=1, seed=42)
    finally:
        model.folding_trunk.forward = orig  # type: ignore[method-assign]

    out_explicit = forward_experimental_model(
        model, inputs=inp_b, num_loops=num_loops, num_sampling_steps=1, num_diffusion_samples=1, seed=42,
        output_mode=FoldOutputMode.FULL, template_pair_bias=bias,
    )
    assert torch.equal(out_explicit["distogram_logits"], out_legacy["distogram_logits"])
    assert torch.equal(out_explicit["sample_atom_coords"], out_legacy["sample_atom_coords"])


def test_lm_dropout_override_and_depth2_msa_soft_injection() -> None:
    torch.manual_seed(11)
    model = _FakeExperimentalModel(with_msa=True, lm_dropout=0.5).eval()
    inputs = _make_inputs(batch_size=2, target_len=4, binder_len=3)
    torch.manual_seed(77)
    o0 = forward_experimental_model(model, inputs=inputs, num_loops=1, num_sampling_steps=1, output_mode=FoldOutputMode.DISTOGRAM, lm_dropout_override=0.0)
    torch.manual_seed(77)
    o25 = forward_experimental_model(model, inputs=inputs, num_loops=1, num_sampling_steps=1, output_mode=FoldOutputMode.DISTOGRAM, lm_dropout_override=0.25)
    assert model.config.lm_dropout == 0.5
    assert not torch.allclose(o0["distogram_logits"], o25["distogram_logits"])

    # Depth-2 MSA soft injection resets has_deletion/deletion_value to zero with depth=1.
    inputs["msa"] = torch.randint(4, 24, (2, 2, 7), dtype=torch.long)
    inputs["msa_attention_mask"] = torch.ones((2, 2, 7), dtype=torch.bool)
    inputs["has_deletion"] = torch.ones((2, 2, 7), dtype=torch.bool)
    inputs["deletion_value"] = torch.full((2, 2, 7), 0.75)
    seen = []
    orig_msa = model.msa_encoder.forward

    def _spy(*args: Any, **kw: Any) -> torch.Tensor:
        seen.append((tuple(kw["msa_oh"].shape), kw["has_deletion"].detach().clone(), kw["deletion_value"].detach().clone()))
        return orig_msa(*args, **kw)

    model.msa_encoder.forward = _spy  # type: ignore[method-assign]
    out = forward_experimental_model(model, inputs=inputs, num_loops=1, num_sampling_steps=1, output_mode=FoldOutputMode.DISTOGRAM, lm_dropout_override=0.0, msa_column_mask_rate=0.0)
    out["distogram_logits"].square().mean().backward()
    assert inputs["res_type_soft"].grad is not None and len(seen) == 2
    for shape, hd, dv in seen:
        assert shape == (2, 7, 1, 33) and torch.count_nonzero(hd) == 0 and torch.count_nonzero(dv) == 0


def test_fallback_and_precomputed_lm_z_guardrails() -> None:
    recorded: dict[str, Any] = {}
    mock = lambda **kw: (recorded.update(kw) or {"distogram_logits": torch.zeros(1, 4, 4, 8)})
    forward_experimental_model(mock, inputs={"res_type": torch.zeros(1, 4, dtype=torch.long)}, num_loops=2, num_sampling_steps=3, num_diffusion_samples=2, seed=99, output_mode=FoldOutputMode.DISTOGRAM)
    assert recorded["calculate_confidence"] is False and recorded["seed"] == 99

    for kw, name in (
        ({"template_pair_bias": torch.zeros(1, 4, 4, 8)}, "template_pair_bias"),
        ({"precomputed_lm_z": torch.zeros(1, 4, 8)}, "precomputed_lm_z"),
        ({"lm_dropout_override": 0.1}, "lm_dropout_override"),
        ({"lm_mask_pct": 0.15}, "lm_mask_pct"),
    ):
        with pytest.raises(RuntimeError, match=name):
            forward_experimental_model(mock, inputs={"res_type": torch.zeros(1, 4, dtype=torch.long)}, num_loops=1, num_sampling_steps=1, **kw)

    class _CfgWrap:
        config = SimpleNamespace(lm_mask_pct=0.15)
        __call__ = lambda self, **kw: {"distogram_logits": torch.zeros(1, 4, 4, 8)}

    with pytest.raises(RuntimeError, match="lm_mask_pct"):
        forward_experimental_model(_CfgWrap(), inputs={"res_type": torch.zeros(1, 4, dtype=torch.long)}, num_loops=1, num_sampling_steps=1, lm_mask_pct=0.0)

    # precomputed_lm_z rejects positive lm_mask_pct (both explicit and model.config).
    with pytest.raises(ValueError, match="lm_mask_pct"):
        forward_experimental_model(_FakeExperimentalModel(), inputs=_make_inputs(), num_loops=1, num_sampling_steps=1, precomputed_lm_z=torch.zeros(1, 7, 12), lm_mask_pct=0.15)
    with pytest.raises(ValueError, match="lm_mask_pct"):
        forward_experimental_model(_FakeExperimentalModel(lm_mask_pct=0.15), inputs=_make_inputs(), num_loops=1, num_sampling_steps=1, precomputed_lm_z=torch.zeros(1, 7, 12))


def test_feature_cache_helpers_and_template_bias_invalidation() -> None:
    assert safe_max_atoms_for_inputs([{"atom_to_token": torch.zeros(1390)}, {"atom_to_token": torch.zeros(1401)}], align=32) == 1408

    class _NoItem:
        def __init__(self, t: torch.Tensor) -> None:
            self._t = t
        detach = cpu = lambda self: self
        tolist = lambda self: self._t.tolist()
        item = lambda self: (_ for _ in ()).throw(AssertionError(".item() called"))

    assert decode_argmax_sequences(_NoItem(torch.tensor([[2, 3, 5, 4]])), tokens=["<pad>", "-", "ALA", "CYS", "ASP", "TRP"], protein_3to1={"ALA": "A", "CYS": "C", "ASP": "D", "TRP": "W"}) == ["ACWD"]

    # StaticTargetFeatureCache memoization + shallow copy isolation
    scache = StaticTargetFeatureCache(max_sequence_entries=4)
    builds = [0]
    f1 = scache.get_prepared_features("t1", "AAA", max_atoms=96, builder=lambda: (builds.__setitem__(0, builds[0] + 1) or {"token_index": torch.arange(7)}))
    f1["res_type_soft"] = torch.zeros(1)
    f2 = scache.get_prepared_features("t1", "AAA", max_atoms=96, builder=lambda: (_ for _ in ()).throw(AssertionError("missed")))
    assert builds[0] == 1 and "res_type_soft" not in f2
    scache.get_prepared_features("t1", "AAA", max_atoms=128, builder=lambda: (builds.__setitem__(0, builds[0] + 1) or {"token_index": torch.arange(7)}))
    assert builds[0] == 2

    # TemplateBiasCache: hit reuse, in-place mutation invalidation, and fresh _version==0 weight/boundaries replacement
    tcache = TemplateBiasCache(max_entries=2)
    target, embed, bounds = _make_target(), nn.Embedding(8, 6), torch.linspace(1.0, 10.0, 7)
    n_builds = 0

    def _builder() -> tuple[np.ndarray, np.ndarray]:
        nonlocal n_builds
        n_builds += 1
        d, m = np.zeros((4, 4), dtype=np.float32), np.zeros((4, 4), dtype=bool)
        d[0, 1] = d[1, 0] = 4.5
        m[0, 1] = m[1, 0] = True
        return d, m

    b1 = tcache.get_or_build(structure_target=target, binder_length=2, batch_size=1, device=torch.device("cpu"), embedding=embed, boundaries=bounds, matrix_builder=_builder)
    b2 = tcache.get_or_build(structure_target=target, binder_length=2, batch_size=1, device=torch.device("cpu"), embedding=embed, boundaries=bounds, matrix_builder=_builder)
    assert n_builds == 1 and torch.equal(b1, b2)

    with torch.no_grad():
        embed.weight.add_(0.5)
    b3 = tcache.get_or_build(structure_target=target, binder_length=2, batch_size=1, device=torch.device("cpu"), embedding=embed, boundaries=bounds, matrix_builder=_builder)
    assert n_builds == 2 and not torch.equal(b1, b3)

    new_bounds = torch.linspace(0.5, 4.0, 7)
    assert new_bounds._version == 0
    b4 = tcache.get_or_build(structure_target=target, binder_length=2, batch_size=1, device=torch.device("cpu"), embedding=embed, boundaries=new_bounds, matrix_builder=_builder)
    assert n_builds == 3 and not torch.equal(b3, b4)

    embed.weight = nn.Parameter(embed.weight.detach().clone() + 1.0)
    assert embed.weight._version == 0
    b5 = tcache.get_or_build(structure_target=target, binder_length=2, batch_size=1, device=torch.device("cpu"), embedding=embed, boundaries=new_bounds, matrix_builder=_builder)
    assert n_builds == 4 and not torch.equal(b4, b5)
    tcache.clear()
    assert tcache._entry_refs == {}


def test_encoder_cache_parity_autograd_eviction_and_shared_esmc(monkeypatch: pytest.MonkeyPatch) -> None:
    lm_ids, seq_id, pos = build_protein_lm_input([[5, 6], [7, 8, 9]], device=torch.device("cpu"), pad_to_multiple=8)
    assert lm_ids.tolist() == [[0, 5, 6, 2, 0, 7, 8, 9, 2, 1, 1, 1, 1, 1, 1, 1]] and pos == [1, 2, 5, 6, 7]

    torch.manual_seed(31)
    model = _FakeExperimentalModel(with_msa=True)
    cache = TargetBinderESMCEncoderCache(max_target_entries=4, max_binder_entries=16)

    # Positive lm_mask_pct bypasses cache cleanly
    assert cache.compute_lm_z(_FakeExperimentalModel(lm_mask_pct=0.15), target_length=4, **_pack_lm_batch(torch.tensor([5, 6, 7, 8]), torch.zeros(4, dtype=torch.long), torch.arange(4), [torch.tensor([10, 11, 12])])) is None
    assert cache.bypasses == 1

    # Target reuse + binder memoization + no scatter_reduce_ + non-inference tensor
    monkeypatch.setattr(torch.Tensor, "scatter_reduce_", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("scatter_reduce_")))
    t_ids, t_asym, t_res = torch.tensor([5, 6, 7, 8, 9]), torch.tensor([0, 0, 0, 1, 1]), torch.tensor([0, 1, 2, 0, 1])
    seq_a, seq_b, seq_c = torch.tensor([10, 11, 12]), torch.tensor([13, 14, 15]), torch.tensor([16, 17, 18])
    b_a, b_b, b_mix = _pack_lm_batch(t_ids, t_asym, t_res, [seq_a]), _pack_lm_batch(t_ids, t_asym, t_res, [seq_b]), _pack_lm_batch(t_ids, t_asym, t_res, [seq_a, seq_c, seq_a])

    lm_a = cache.compute_lm_z(model, target_length=5, **b_a)
    _ = cache.compute_lm_z(model, target_length=5, **b_a)
    lm_b = cache.compute_lm_z(model, target_length=5, **b_b)
    lm_mix = cache.compute_lm_z(model, target_length=5, **b_mix)
    assert lm_a is not None and not lm_a.is_inference()
    assert (cache.target_esmc_calls, cache.binder_esmc_calls) == (1, 3)

    monkeypatch.undo()
    for batch, out_z in ((b_a, lm_a), (b_b, lm_b), (b_mix, lm_mix)):
        ref_pair = model.language_model(_reference_lm_hs(model._esmc, **batch), lm_dropout=0.0)
        assert torch.allclose(model.language_model.base_z_mlp(out_z), ref_pair, atol=1e-5, rtol=1e-5)

    # End-to-end autograd parity (inference_mode backward safety)
    inp_ref = _make_inputs(batch_size=1, target_len=4, binder_len=3)
    inp_fast = _clone_inputs(inp_ref)
    pre = cache.compute_lm_z(model, input_ids=inp_fast.pop("input_ids"), asym_id=inp_fast["asym_id"], residue_index=inp_fast["residue_index"], mol_type=inp_fast["mol_type"], token_mask=inp_fast["token_attention_mask"], target_length=4)
    out_ref = forward_experimental_model(model, inputs=inp_ref, num_loops=2, num_sampling_steps=1, output_mode=FoldOutputMode.DISTOGRAM)
    out_fast = forward_experimental_model(model, inputs=inp_fast, num_loops=2, num_sampling_steps=1, output_mode=FoldOutputMode.DISTOGRAM, precomputed_lm_z=pre)
    out_ref["distogram_logits"].square().mean().backward()
    out_fast["distogram_logits"].square().mean().backward()
    assert torch.allclose(out_fast["distogram_logits"], out_ref["distogram_logits"], atol=1e-5, rtol=1e-5)
    assert torch.allclose(inp_fast["res_type_soft"].grad, inp_ref["res_type_soft"].grad, atol=1e-5, rtol=1e-5)

    # Shared ESMC backbone with distinct projection weights + fresh _version==0 Parameter replacement
    model_b = _FakeExperimentalModel()
    model_b._esmc = model._esmc
    inp_s = _make_inputs(batch_size=1, target_len=4, binder_len=3)
    ref_hs = _reference_lm_hs(model._esmc, inp_s["input_ids"], inp_s["asym_id"], inp_s["residue_index"], inp_s["mol_type"], inp_s["token_attention_mask"])
    for m in (model, model_b):
        z = cache.compute_lm_z(m, input_ids=inp_s["input_ids"], asym_id=inp_s["asym_id"], residue_index=inp_s["residue_index"], mol_type=inp_s["mol_type"], token_mask=inp_s["token_attention_mask"], target_length=4)
        assert torch.allclose(m.language_model.base_z_mlp(z), m.language_model(ref_hs, lm_dropout=0.0), atol=1e-5, rtol=1e-5)
    model.language_model.base_z_combine = nn.Parameter(torch.linspace(0.9, -0.9, 3))
    z2 = cache.compute_lm_z(model, input_ids=inp_s["input_ids"], asym_id=inp_s["asym_id"], residue_index=inp_s["residue_index"], mol_type=inp_s["mol_type"], token_mask=inp_s["token_attention_mask"], target_length=4)
    assert torch.allclose(model.language_model.base_z_mlp(z2), model.language_model(ref_hs, lm_dropout=0.0), atol=1e-5, rtol=1e-5)

    # max_binder_entries=1 eviction safety with 2 distinct binders in one batch
    tiny = TargetBinderESMCEncoderCache(max_target_entries=2, max_binder_entries=1)
    for b_pair in ([seq_a, seq_b], [seq_b, seq_c]):
        bp = _pack_lm_batch(t_ids[:4], torch.zeros(4, dtype=torch.long), torch.arange(4), b_pair)
        out_p = tiny.compute_lm_z(model, target_length=4, **bp)
        assert tiny.stats()["binder_cache_size"] == 1
        assert torch.allclose(model.language_model.base_z_mlp(out_p), model.language_model(_reference_lm_hs(model._esmc, **bp), lm_dropout=0.0), atol=1e-5, rtol=1e-5)


def test_esmc_seqlen_offset_thread_safe_and_restores_forward() -> None:
    seen: dict[str, list[int]] = {"t1": [], "t2": [], "t0": []}

    class _SpyRotary(nn.Module):
        def forward(self, q: torch.Tensor, k: torch.Tensor, seqlen_offset: int = 0):
            seen[threading.current_thread().name].append(int(seqlen_offset))
            return q, k

    class _SpyESMC(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rotary = _SpyRotary()

    esmc = _SpyESMC()
    orig_forward = esmc.rotary.forward
    barrier, t1_done, errors = threading.Barrier(3, timeout=5.0), threading.Event(), []

    def _run(offset: int, exit_first: bool) -> None:
        try:
            with _esmc_seqlen_offset(esmc, offset):
                barrier.wait()
                esmc.rotary(torch.zeros(1), torch.zeros(1))
                if not exit_first:
                    assert t1_done.wait(timeout=5.0)
                    esmc.rotary(torch.zeros(1), torch.zeros(1))
            if exit_first:
                t1_done.set()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(name=n, target=_run, args=(o, ef)) for n, o, ef in (("t1", 4, True), ("t2", 6, False), ("t0", 0, False))]
    for th in threads:
        th.start()
    for th in threads:
        th.join(timeout=10.0)
    assert errors == [] and seen == {"t1": [4], "t2": [6, 6], "t0": [0, 0]}
    assert esmc.rotary.forward == orig_forward and esmc.rotary not in _ROTARY_PATCH_STATES

    # Non-zero offset attaches a temporary forward_pre_hook on transformer.blocks[0] so ariax-formers falls back to RoPE offset, and cleans up even on error.
    class _SpyTransformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blk = nn.Module()
            blk.rotary = _SpyRotary()
            self.blocks = nn.ModuleList([blk])

    class _SpyHFESMC(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.transformer = _SpyTransformer()

    hf_esmc = _SpyHFESMC()
    blk0 = hf_esmc.transformer.blocks[0]
    assert len(blk0._forward_pre_hooks) == 0
    with _esmc_seqlen_offset(hf_esmc, 0):
        assert len(blk0._forward_pre_hooks) == 0
    with _esmc_seqlen_offset(hf_esmc, 12):
        assert len(blk0._forward_pre_hooks) == 1
    assert len(blk0._forward_pre_hooks) == 0
    with pytest.raises(RuntimeError, match="boom"):
        with _esmc_seqlen_offset(hf_esmc, 7):
            assert len(blk0._forward_pre_hooks) == 1
            raise RuntimeError("boom")
    assert len(blk0._forward_pre_hooks) == 0
