"""Target/binder split ESMC encoder cache exploiting chain-isolated attention."""

from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
import inspect
import threading
from typing import Any, Iterator, Sequence
import weakref

_BOS_TOKEN_ID, _PAD_TOKEN_ID, _EOS_TOKEN_ID = 0, 1, 2
_ROTARY_PATCH_LOCK = threading.Lock()
_ROTARY_PATCH_STATES: weakref.WeakKeyDictionary[Any, "_RotaryPatchState"] = weakref.WeakKeyDictionary()
_ROTARY_PATCH_STATES_FALLBACK: dict[int, "_RotaryPatchState"] = {}


def _make_identity_refs(objs: Sequence[Any]) -> tuple[tuple[bool, Any], ...]:
    out: list[tuple[bool, Any]] = []
    for obj in objs:
        if obj is None:
            out.append((False, None))
        else:
            try:
                out.append((True, weakref.ref(obj)))
            except TypeError:
                out.append((False, obj))
    return tuple(out)


def _identity_refs_match(saved: tuple[tuple[bool, Any], ...] | None, current: tuple[Any, ...]) -> bool:
    if saved is None or len(saved) != len(current):
        return False
    for (is_weak, ref), cur in zip(saved, current):
        if (ref() if is_weak else ref) is not cur:
            return False
    return True


def _language_model_projection_state(language_model: Any) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    base_z_linear = getattr(language_model, "base_z_linear", None)
    base_z_combine = getattr(language_model, "base_z_combine", None)
    tracked: list[Any] = [language_model, base_z_linear]
    versions: list[int] = []
    if base_z_linear is not None:
        for t in (*base_z_linear.parameters(), *base_z_linear.buffers()):
            tracked.append(t)
            versions.append(int(getattr(t, "_version", 0)))
    tracked.append(base_z_combine)
    if base_z_combine is not None:
        versions.append(int(getattr(base_z_combine, "_version", 0)))
    proj_refs = tuple(tracked)
    return (tuple(id(obj) for obj in proj_refs), tuple(versions)), proj_refs


class _RotaryPatchState:
    def __init__(self, orig_forward: Any) -> None:
        self.orig_forward = orig_forward
        self.refcount = 0
        self.local = threading.local()

        def _wrapped(q: Any, k: Any, seqlen_offset: int = 0) -> Any:
            return orig_forward(q, k, seqlen_offset=seqlen_offset + int(getattr(self.local, "offset", 0)))

        self.wrapper = _wrapped


def _supports_seqlen_offset_kwarg(obj: Any) -> bool:
    fwd = getattr(obj, "forward", None)
    if fwd is None:
        return False
    try:
        return "seqlen_offset" in inspect.signature(fwd).parameters
    except (TypeError, ValueError):
        return False


@contextmanager
def _esmc_seqlen_offset(esmc: Any, offset: int) -> Iterator[None]:
    """Apply ``seqlen_offset`` to ESMC RotaryEmbedding modules thread-safely."""
    if offset == 0 or _supports_seqlen_offset_kwarg(esmc):
        yield
        return
    rotary_mods = [
        (mod, mod.forward)
        for mod in (esmc.modules() if hasattr(esmc, "modules") else ())
        if "rotary" in mod.__class__.__name__.lower() and _supports_seqlen_offset_kwarg(mod)
    ]
    # If ariax-formers patched ESMCModel.transformer, its fused stack starts RoPE at 0
    # and bypasses RotaryEmbedding.forward unless a descendant hook triggers fallback.
    bypass_handle = None
    transformer = getattr(esmc, "transformer", esmc)
    blocks = getattr(transformer, "blocks", None) if transformer is not None else None
    entered: list[tuple[Any, _RotaryPatchState, bool, bool, int]] = []
    try:
        if rotary_mods and blocks is not None and len(blocks) > 0 and hasattr(blocks[0], "register_forward_pre_hook"):
            bypass_handle = blocks[0].register_forward_pre_hook(lambda *_args: None)
        with _ROTARY_PATCH_LOCK:
            for mod, orig_fwd in rotary_mods:
                try:
                    state, is_weak = _ROTARY_PATCH_STATES.get(mod), True
                except TypeError:
                    state, is_weak = _ROTARY_PATCH_STATES_FALLBACK.get(id(mod)), False
                if state is None:
                    state = _RotaryPatchState(orig_fwd)
                    (_ROTARY_PATCH_STATES if is_weak else _ROTARY_PATCH_STATES_FALLBACK)[mod if is_weak else id(mod)] = state
                    mod.forward = state.wrapper
                state.refcount += 1
                had_prev = hasattr(state.local, "offset")
                prev = int(getattr(state.local, "offset", 0))
                state.local.offset = int(offset)
                entered.append((mod, state, is_weak, had_prev, prev))
        yield
    finally:
        if bypass_handle is not None:
            bypass_handle.remove()
        with _ROTARY_PATCH_LOCK:
            for mod, state, is_weak, had_prev, prev in reversed(entered):
                if had_prev:
                    state.local.offset = prev
                elif hasattr(state.local, "offset"):
                    delattr(state.local, "offset")
                state.refcount -= 1
                if state.refcount == 0:
                    mod.forward = state.orig_forward
                    (_ROTARY_PATCH_STATES if is_weak else _ROTARY_PATCH_STATES_FALLBACK).pop(mod if is_weak else id(mod), None)


def build_protein_lm_input(
    chain_token_ids: Sequence[Sequence[int]],
    *,
    device: Any,
    dtype: Any | None = None,
    pad_to_multiple: int | None = None,
) -> tuple[Any, Any, list[int]]:
    import torch

    tokens: list[int] = [_BOS_TOKEN_ID]
    seq_ids: list[int] = [0]
    token_positions: list[int] = []
    cursor = 1
    n_chains = len(chain_token_ids)
    for idx, chain in enumerate(chain_token_ids):
        vals = [int(t) for t in chain]
        tokens.extend(vals)
        seq_ids.extend([idx] * len(vals))
        token_positions.extend(range(cursor, cursor + len(vals)))
        cursor += len(vals)
        if idx < n_chains - 1:
            tokens.extend((_EOS_TOKEN_ID, _BOS_TOKEN_ID))
            seq_ids.extend((idx, idx + 1))
            cursor += 2
    tokens.append(_EOS_TOKEN_ID)
    seq_ids.append(max(n_chains - 1, 0))
    if pad_to_multiple is not None and pad_to_multiple > 1:
        pad = (((len(tokens) + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple) - len(tokens)
        if pad > 0:
            tokens.extend([_PAD_TOKEN_ID] * pad)
            seq_ids.extend([-1] * pad)
    return torch.tensor([tokens], device=device, dtype=torch.long if dtype is None else dtype), torch.tensor([seq_ids], device=device, dtype=torch.long), token_positions


def _project_hidden_states_to_lm_z(language_model: Any, hidden_states: Any) -> Any:
    import torch

    use_amp = hidden_states.device.type == "cuda"
    base_z_linear, base_z_combine = language_model.base_z_linear, language_model.base_z_combine
    first_param = next(base_z_linear.parameters(), None)
    if not use_amp and first_param is not None and hidden_states.dtype != first_param.dtype:
        hidden_states = hidden_states.to(dtype=first_param.dtype)
    ctx = torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16) if use_amp else None
    if ctx is not None:
        ctx.__enter__()
    try:
        lm_z = base_z_linear(hidden_states)
        weights = base_z_combine.softmax(0)
        if weights.dtype != lm_z.dtype:
            weights = weights.to(dtype=lm_z.dtype)
        return (weights @ lm_z).squeeze(-2)
    finally:
        if ctx is not None:
            ctx.__exit__(None, None, None)


def _extract_unique_protein_chains(
    ids_list: list[int], asym_list: list[int], res_list: list[int], prot_positions: list[int]
) -> tuple[list[tuple[int, ...]], list[int]] | None:
    seen: set[tuple[int, int]] = set()
    by_chain: dict[int, list[tuple[int, int]]] = {}
    for idx, aid, rid, pos in zip(ids_list, asym_list, res_list, prot_positions):
        if (aid, rid) in seen:
            return None
        seen.add((aid, rid))
        by_chain.setdefault(aid, []).append((idx, pos))
    chains, ordered_pos = [], []
    for aid in sorted(by_chain):
        chains.append(tuple(i for i, _ in by_chain[aid]))
        ordered_pos.extend(p for _, p in by_chain[aid])
    return chains, ordered_pos


def _run_esmc_hidden_states(esmc: Any, lm_input_ids: Any, sequence_id: Any, *, seqlen_offset: int = 0) -> Any:
    import torch

    kw: dict[str, Any] = {"input_ids": lm_input_ids, "sequence_id": sequence_id, "output_hidden_states": True}
    if seqlen_offset != 0 and _supports_seqlen_offset_kwarg(esmc):
        kw["seqlen_offset"] = int(seqlen_offset)
    with torch.inference_mode(), _esmc_seqlen_offset(esmc, seqlen_offset):
        return esmc(**kw).hidden_states


class TargetBinderESMCEncoderCache:
    """Caches compact projected target and binder ESMC singles ``[1, L, C_z]``."""

    def __init__(self, *, max_target_entries: int = 8, max_binder_entries: int = 128) -> None:
        if max_target_entries <= 0 or max_binder_entries <= 0:
            raise ValueError("cache capacities must be positive")
        self._max_target_entries = int(max_target_entries)
        self._max_binder_entries = int(max_binder_entries)
        self._target_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._target_refs: dict[tuple[Any, ...], tuple[tuple[bool, Any], ...]] = {}
        self._binder_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._binder_refs: dict[tuple[Any, ...], tuple[tuple[bool, Any], ...]] = {}
        self.target_hits = self.target_misses = self.target_esmc_calls = 0
        self.binder_hits = self.binder_misses = self.binder_esmc_calls = self.bypasses = 0

    def _can_activate(self, model: Any, *, lm_mask_pct: float | None) -> bool:
        lm = getattr(model, "language_model", None)
        if getattr(model, "_esmc", None) is None or lm is None:
            return False
        if getattr(lm, "base_z_linear", None) is None or getattr(lm, "base_z_combine", None) is None:
            return False
        if float(getattr(getattr(model, "config", None), "lm_mask_pct", 0.0) or 0.0) != 0.0:
            return False
        return lm_mask_pct is None or float(lm_mask_pct) == 0.0

    def compute_lm_z(
        self,
        model: Any,
        *,
        input_ids: Any,
        asym_id: Any,
        residue_index: Any,
        mol_type: Any,
        token_mask: Any,
        target_length: int | None = None,
        target_sequences: Sequence[str] | None = None,
        lm_mask_pct: float | None = None,
        pad_to_multiple: int | None = None,
    ) -> Any | None:
        if not self._can_activate(model, lm_mask_pct=lm_mask_pct):
            self.bypasses += 1
            return None
        import torch

        if input_ids.dim() != 2 or int(input_ids.shape[0]) == 0 or int(input_ids.shape[1]) == 0:
            self.bypasses += 1
            return None
        batch_size, total_length = int(input_ids.shape[0]), int(input_ids.shape[1])
        ids_rows = input_ids.detach().cpu().tolist()
        asym_rows = asym_id.detach().cpu().tolist()
        res_rows = residue_index.detach().cpu().tolist()
        mol_rows = mol_type.detach().cpu().tolist()
        mask_rows = token_mask.detach().bool().cpu().tolist()

        if target_length is None:
            last_asym = asym_rows[0][-1]
            inferred = total_length
            while inferred > 0 and asym_rows[0][inferred - 1] == last_asym:
                inferred -= 1
            if inferred in (0, total_length):
                self.bypasses += 1
                return None
            target_len = inferred
        else:
            target_len = int(target_length)
        if not 0 <= target_len <= total_length:
            self.bypasses += 1
            return None
        binder_len = total_length - target_len

        ref_t = (ids_rows[0][:target_len], asym_rows[0][:target_len], res_rows[0][:target_len], mol_rows[0][:target_len], mask_rows[0][:target_len])
        if any((ids_rows[b][:target_len], asym_rows[b][:target_len], res_rows[b][:target_len], mol_rows[b][:target_len], mask_rows[b][:target_len]) != ref_t for b in range(1, batch_size)):
            self.bypasses += 1
            return None

        t_pos = [p for p in range(target_len) if ref_t[3][p] == 0 and ref_t[4][p]]
        parsed = _extract_unique_protein_chains([int(ref_t[0][p]) for p in t_pos], [int(ref_t[1][p]) for p in t_pos], [int(ref_t[2][p]) for p in t_pos], t_pos)
        if parsed is None:
            self.bypasses += 1
            return None
        target_chains, target_ordered_pos = parsed
        max_target_asym = max((int(ref_t[1][p]) for p in t_pos), default=-1)

        binder_token_tuples: list[tuple[int, ...]] = []
        if binder_len > 0:
            for b in range(batch_size):
                b_asym = asym_rows[b][target_len:]
                if any(m != 0 for m in mol_rows[b][target_len:]) or not all(mask_rows[b][target_len:]):
                    self.bypasses += 1
                    return None
                aid = int(b_asym[0])
                if aid <= max_target_asym or any(int(a) != aid for a in b_asym) or len(set(res_rows[b][target_len:])) != binder_len:
                    self.bypasses += 1
                    return None
                binder_token_tuples.append(tuple(int(t) for t in ids_rows[b][target_len:]))

        esmc, language_model = model._esmc, model.language_model
        esmc_id = getattr(getattr(model, "config", None), "esmc_id", None)
        esmc_key = f"{esmc_id or 'esmc'}:{id(esmc)}"
        esmc_param = next(esmc.parameters(), None)
        esmc_device = esmc_param.device if esmc_param is not None else input_ids.device
        esmc_dtype_str = str(esmc_param.dtype if esmc_param is not None else input_ids.dtype)
        proj_key, proj_refs = _language_model_projection_state(language_model)
        current_refs = (esmc, *proj_refs)
        out_device = input_ids.device
        flash_split = bool(getattr(esmc, "_use_flash_attn", False)) and len(target_chains) > 1

        tc_key = tuple(target_chains)
        t_key = (esmc_key, tuple(str(s) for s in target_sequences) if target_sequences is not None else tc_key, tc_key, tuple(target_ordered_pos), target_len, str(out_device), esmc_dtype_str, proj_key)
        if target_len == 0:
            lm_z_target = None
        elif t_key in self._target_cache and _identity_refs_match(self._target_refs.get(t_key), current_refs):
            self._target_cache.move_to_end(t_key)
            self.target_hits += 1
            lm_z_target = self._target_cache[t_key]
        else:
            self.target_misses += 1
            lm_z_target = self._encode_target_chains(
                esmc=esmc, language_model=language_model, target_chains=target_chains, target_ordered_pos=target_ordered_pos,
                target_len=target_len, esmc_device=esmc_device, out_device=out_device, input_dtype=input_ids.dtype,
                pad_to_multiple=pad_to_multiple, flash_split=flash_split,
            )
            self._target_cache[t_key] = lm_z_target
            self._target_cache.move_to_end(t_key)
            self._target_refs[t_key] = _make_identity_refs(current_refs)
            while len(self._target_cache) > self._max_target_entries:
                self._target_refs.pop(self._target_cache.popitem(last=False)[0], None)

        if binder_len == 0:
            assert lm_z_target is not None
            return lm_z_target.expand(batch_size, -1, -1)

        binder_offset = sum(len(c) + 2 for c in target_chains)
        miss_keys: dict[tuple[Any, ...], tuple[int, ...]] = {}
        batch_keys: list[tuple[Any, ...]] = []
        batch_tensors: dict[tuple[Any, ...], Any] = {}
        for bt in binder_token_tuples:
            b_key = (esmc_key, binder_offset, bt, str(out_device), esmc_dtype_str, proj_key)
            batch_keys.append(b_key)
            if b_key in self._binder_cache and _identity_refs_match(self._binder_refs.get(b_key), current_refs):
                self._binder_cache.move_to_end(b_key)
                self.binder_hits += 1
                batch_tensors[b_key] = self._binder_cache[b_key]
            else:
                self.binder_misses += 1
                miss_keys.setdefault(b_key, bt)

        if miss_keys:
            batch_tensors.update(
                self._encode_and_cache_binders(
                    esmc=esmc, language_model=language_model, miss_items=list(miss_keys.items()), binder_len=binder_len,
                    binder_seqlen_offset=binder_offset, esmc_device=esmc_device, out_device=out_device,
                    input_dtype=input_ids.dtype, pad_to_multiple=pad_to_multiple, identity_refs=current_refs,
                )
            )
        lm_z_binder = torch.cat([batch_tensors[k] for k in batch_keys], dim=0)
        return lm_z_binder if lm_z_target is None else torch.cat([lm_z_target.expand(batch_size, -1, -1), lm_z_binder], dim=1)

    def _encode_target_chains(
        self, *, esmc: Any, language_model: Any, target_chains: list[tuple[int, ...]], target_ordered_pos: list[int],
        target_len: int, esmc_device: Any, out_device: Any, input_dtype: Any, pad_to_multiple: int | None, flash_split: bool,
    ) -> Any:
        import torch

        lm_param = next(language_model.base_z_linear.parameters(), None)
        lm_device = lm_param.device if lm_param is not None else out_device
        if not target_chains:
            return torch.zeros((1, target_len, int(language_model.base_z_linear[-1].out_features)), device=out_device, dtype=lm_param.dtype if lm_param is not None else torch.float32)

        groups = [[c] for c in target_chains] if flash_split else [target_chains]
        pieces: list[Any] = []
        offset = 0
        for group in groups:
            lm_ids, seq_id, tok_pos = build_protein_lm_input(group, device=esmc_device, dtype=input_dtype, pad_to_multiple=pad_to_multiple)
            self.target_esmc_calls += 1
            hs = _run_esmc_hidden_states(esmc, lm_ids, seq_id, seqlen_offset=offset)
            gathered = hs[:, 0, tok_pos, :].permute(1, 0, 2).unsqueeze(0)
            with torch.no_grad():
                piece = _project_hidden_states_to_lm_z(language_model, gathered.to(device=lm_device))
            pieces.append(piece.detach().clone().to(device=out_device))
            offset += sum(len(c) + 2 for c in group)
        projected = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=1)
        if target_ordered_pos == list(range(target_len)):
            return projected
        result = torch.zeros((1, target_len, projected.shape[-1]), device=out_device, dtype=projected.dtype)
        result[0, torch.tensor(target_ordered_pos, device=out_device, dtype=torch.long)] = projected[0]
        return result

    def _encode_and_cache_binders(
        self, *, esmc: Any, language_model: Any, miss_items: list[tuple[tuple[Any, ...], tuple[int, ...]]], binder_len: int,
        binder_seqlen_offset: int, esmc_device: Any, out_device: Any, input_dtype: Any, pad_to_multiple: int | None, identity_refs: tuple[Any, ...],
    ) -> dict[tuple[Any, ...], Any]:
        import torch

        raw_len = binder_len + 2
        padded_len = (((raw_len + pad_to_multiple - 1) // pad_to_multiple) * pad_to_multiple) if (pad_to_multiple and pad_to_multiple > 1) else raw_len
        pad_count = padded_len - raw_len
        lm_ids = torch.tensor([[_BOS_TOKEN_ID, *toks, _EOS_TOKEN_ID] + [_PAD_TOKEN_ID] * pad_count for _, toks in miss_items], device=esmc_device, dtype=input_dtype)
        seq_id = torch.tensor([[0] * raw_len + [-1] * pad_count] * len(miss_items), device=esmc_device, dtype=torch.long)

        self.binder_esmc_calls += 1
        hs = _run_esmc_hidden_states(esmc, lm_ids, seq_id, seqlen_offset=binder_seqlen_offset)
        gathered = hs[:, :, 1 : 1 + binder_len, :].permute(1, 2, 0, 3)
        lm_param = next(language_model.base_z_linear.parameters(), None)
        with torch.no_grad():
            projected = _project_hidden_states_to_lm_z(language_model, gathered.to(device=lm_param.device if lm_param is not None else out_device))
        # Clone outside inference_mode so cached tensors are safe in autograd graphs.
        projected = projected.detach().clone().to(device=out_device)

        saved_refs = _make_identity_refs(identity_refs)
        encoded: dict[tuple[Any, ...], Any] = {}
        for i, (b_key, _) in enumerate(miss_items):
            t = projected[i : i + 1]
            encoded[b_key] = self._binder_cache[b_key] = t
            self._binder_cache.move_to_end(b_key)
            self._binder_refs[b_key] = saved_refs
        while len(self._binder_cache) > self._max_binder_entries:
            self._binder_refs.pop(self._binder_cache.popitem(last=False)[0], None)
        return encoded

    def clear(self) -> None:
        self._target_cache.clear()
        self._target_refs.clear()
        self._binder_cache.clear()
        self._binder_refs.clear()
        self.target_hits = self.target_misses = self.target_esmc_calls = 0
        self.binder_hits = self.binder_misses = self.binder_esmc_calls = self.bypasses = 0

    def stats(self) -> dict[str, int]:
        return {
            "target_hits": self.target_hits,
            "target_misses": self.target_misses,
            "target_esmc_calls": self.target_esmc_calls,
            "binder_hits": self.binder_hits,
            "binder_misses": self.binder_misses,
            "binder_esmc_calls": self.binder_esmc_calls,
            "bypasses": self.bypasses,
            "target_cache_size": len(self._target_cache),
            "binder_cache_size": len(self._binder_cache),
        }


__all__ = ["TargetBinderESMCEncoderCache", "build_protein_lm_input"]
