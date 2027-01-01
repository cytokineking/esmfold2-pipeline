"""Host-sync, atom-padding, template-bias, and target-feature caches."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
from typing import Any, Callable, Mapping, Sequence
import weakref

import numpy as np

TemplateCacheKey = tuple[bytes, tuple[tuple[str, str], ...], int, int, str, str, int, int]


def decode_argmax_sequences(
    token_lists: Any,
    *,
    tokens: Sequence[str],
    protein_3to1: Mapping[str, str],
) -> list[str]:
    if hasattr(token_lists, "detach"):
        rows = token_lists.detach().cpu().tolist()
    elif isinstance(token_lists, np.ndarray):
        rows = token_lists.tolist()
    else:
        rows = [[int(t) for t in row] for row in token_lists]
    return ["".join(protein_3to1[tokens[int(t)]] for t in row) for row in rows]


def safe_max_atoms_for_inputs(inputs_list: Sequence[Mapping[str, Any]], *, align: int = 32) -> int:
    if not inputs_list:
        raise ValueError("inputs_list must not be empty")
    if align <= 0:
        raise ValueError(f"align must be positive, got {align}")
    max_atoms = max(int(inp["atom_to_token"].shape[0]) for inp in inputs_list)
    return 0 if max_atoms == 0 else ((max_atoms + align - 1) // align) * align


def _normalize_assembly_pairs_key(assembly_pairs: Sequence[tuple[Any, Any]] | None) -> tuple[tuple[str, str], ...]:
    if not assembly_pairs:
        return ()
    norm = []
    for a, b in assembly_pairs:
        la, lb = str(getattr(a, "canonical_chain_id", a)), str(getattr(b, "canonical_chain_id", b))
        norm.append((la, lb) if la <= lb else (lb, la))
    return tuple(sorted(set(norm)))


def _update_digest_with_array(digest: Any, value: Any, *, dtype: np.dtype) -> None:
    arr = np.ascontiguousarray(np.asarray(value, dtype=dtype))
    digest.update(f"{arr.shape}{arr.dtype}".encode("utf-8"))
    digest.update(arr.tobytes())


def compute_structure_target_digest(structure_target: Any) -> bytes:
    digest = hashlib.sha256()
    for chain in getattr(structure_target, "chains", ()):
        digest.update(f"chain:{getattr(chain, 'canonical_chain_id', '')}:{getattr(chain, 'sequence', '')}:".encode("utf-8"))
        if hasattr(chain, "distogram"):
            _update_digest_with_array(digest, chain.distogram, dtype=np.dtype(np.float32))
        if hasattr(chain, "distogram_mask"):
            _update_digest_with_array(digest, chain.distogram_mask, dtype=np.dtype(np.bool_))
        if residues := getattr(chain, "residues", ()):
            coords = np.asarray([getattr(r, "representative_coord", None) or (0.0, 0.0, 0.0) for r in residues], dtype=np.float32)
            coord_mask = np.asarray(
                chain.representative_coord_mask
                if hasattr(chain, "representative_coord_mask")
                else [getattr(r, "representative_coord", None) is not None for r in residues],
                dtype=np.bool_,
            )
            _update_digest_with_array(digest, coords, dtype=np.dtype(np.float32))
            _update_digest_with_array(digest, coord_mask, dtype=np.dtype(np.bool_))
    return digest.digest()


class TemplateBiasCache:
    """Cross-device bounded LRU cache for template pair biases."""

    def __init__(self, max_entries: int = 16) -> None:
        if max_entries <= 0:
            raise ValueError(f"max_entries must be positive, got {max_entries}")
        self._max_entries = int(max_entries)
        self._entries: OrderedDict[TemplateCacheKey, Any] = OrderedDict()
        self._entry_refs: dict[TemplateCacheKey, tuple[Any, Any, Any]] = {}
        self._digest_cache: weakref.WeakKeyDictionary[Any, bytes] = weakref.WeakKeyDictionary()
        self.hits = 0
        self.misses = 0

    def structure_digest(self, structure_target: Any) -> bytes:
        try:
            if (cached := self._digest_cache.get(structure_target)) is not None:
                return cached
        except TypeError:
            return compute_structure_target_digest(structure_target)
        digest = compute_structure_target_digest(structure_target)
        try:
            self._digest_cache[structure_target] = digest
        except TypeError:
            pass
        return digest

    def make_key(
        self,
        *,
        structure_target: Any | None = None,
        structure_digest: bytes | None = None,
        assembly_pairs: Sequence[tuple[Any, Any]] | None = (),
        binder_length: int,
        batch_size: int,
        device: Any,
        dtype: Any,
        weight_version: int,
        boundaries_version: int,
    ) -> TemplateCacheKey:
        if structure_digest is None:
            if structure_target is None:
                raise ValueError("either structure_target or structure_digest must be provided")
            structure_digest = self.structure_digest(structure_target)
        return (
            structure_digest,
            _normalize_assembly_pairs_key(assembly_pairs),
            int(binder_length),
            int(batch_size),
            str(device),
            str(dtype),
            int(weight_version),
            int(boundaries_version),
        )

    def get(self, key: TemplateCacheKey) -> tuple[bool, Any]:
        if key in self._entries:
            self._entries.move_to_end(key)
            self.hits += 1
            return True, self._entries[key]
        self.misses += 1
        return False, None

    def _put_entry(self, key: TemplateCacheKey, value: Any, *, refs: tuple[Any, Any, Any] | None = None) -> Any:
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = value
        if refs is None:
            self._entry_refs.pop(key, None)
        else:
            self._entry_refs[key] = refs
        while len(self._entries) > self._max_entries:
            evicted_key, _ = self._entries.popitem(last=False)
            self._entry_refs.pop(evicted_key, None)
        return value

    def put(self, key: TemplateCacheKey, value: Any) -> Any:
        return self._put_entry(key, value, refs=None)

    def get_or_build(
        self,
        *,
        structure_target: Any | None = None,
        structure_digest: bytes | None = None,
        assembly_pairs: Sequence[tuple[Any, Any]] | None = (),
        binder_length: int,
        batch_size: int,
        device: Any,
        dtype: Any | None = None,
        embedding: Any,
        boundaries: Any,
        matrix_builder: Callable[[], tuple[np.ndarray, np.ndarray]],
        torch_module: Any | None = None,
        diagnostics_callback: Callable[[float, float, int], None] | None = None,
    ) -> Any:
        weight = getattr(embedding, "weight", None)
        eff_dtype = weight.dtype if dtype is None and weight is not None else dtype
        key = self.make_key(
            structure_target=structure_target,
            structure_digest=structure_digest,
            assembly_pairs=assembly_pairs,
            binder_length=binder_length,
            batch_size=batch_size,
            device=device,
            dtype=eff_dtype,
            weight_version=int(getattr(weight, "_version", 0)),
            boundaries_version=int(getattr(boundaries, "_version", 0)),
        )
        entry_refs = (weight, boundaries, embedding if weight is None else None)
        if key in self._entries and (cached_refs := self._entry_refs.get(key)) is not None and all(a is b for a, b in zip(cached_refs, entry_refs)):
            self._entries.move_to_end(key)
            self.hits += 1
            return self._entries[key]
        self.misses += 1

        distances_np, mask_np = matrix_builder()
        mask_bool = np.asarray(mask_np, dtype=bool)
        if not mask_bool.any():
            return self._put_entry(key, None, refs=entry_refs)

        torch = __import__("torch") if torch_module is None else torch_module
        with torch.no_grad():
            distances = torch.as_tensor(distances_np, dtype=torch.float32, device=device).unsqueeze(0)
            mask = torch.as_tensor(mask_np, dtype=torch.bool, device=device).unsqueeze(0)
            if batch_size != 1:
                distances = distances.repeat(batch_size, 1, 1)
                mask = mask.repeat(batch_size, 1, 1)
            bins = (distances.unsqueeze(-1) > boundaries.to(device=device, dtype=distances.dtype)).sum(dim=-1).long()
            pair_bias = embedding(bins).detach()
            if eff_dtype is not None and pair_bias.dtype != eff_dtype:
                pair_bias = pair_bias.to(dtype=eff_dtype)
            pair_bias = pair_bias * mask.unsqueeze(-1).to(dtype=pair_bias.dtype)
            if diagnostics_callback is not None:
                masked_pairs = int(mask_bool.sum())
                pb_f = pair_bias.float()
                active = masked_pairs * int(batch_size) * int(pair_bias.shape[-1])
                diagnostics_callback(float(pb_f.norm().item()), float(pb_f.abs().sum().item()) / active if active else 0.0, masked_pairs)
        return self._put_entry(key, pair_bias, refs=entry_refs)

    def clear(self) -> None:
        self._entries.clear()
        self._entry_refs.clear()
        self._digest_cache.clear()
        self.hits = self.misses = 0

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self._entries), "max_entries": self._max_entries}


@dataclass(frozen=True)
class TargetStaticMetadata:
    chain_ids: tuple[str, ...]
    chain_sequences: tuple[str, ...]
    total_length: int
    binder_chain_id: str | None = None


class StaticTargetFeatureCache:
    """Caches static target metadata, distogram arrays, token tensors, and features."""

    def __init__(self, *, max_sequence_entries: int = 128, max_distogram_entries: int = 16, max_static_entries: int = 16) -> None:
        if max_sequence_entries <= 0 or max_distogram_entries <= 0 or max_static_entries <= 0:
            raise ValueError("cache capacities must be positive")
        self._max_sequence_entries = int(max_sequence_entries)
        self._max_distogram_entries = int(max_distogram_entries)
        self._max_static_entries = int(max_static_entries)
        self._metadata: dict[str, TargetStaticMetadata] = {}
        self._distograms: OrderedDict[tuple[str, int, tuple[tuple[str, str], ...]], tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._static_tokens: OrderedDict[tuple[str, int], dict[str, Any]] = OrderedDict()
        self._prepared_features: OrderedDict[tuple[str, Any, int | None, str], dict[str, Any]] = OrderedDict()
        self.distogram_hits = self.distogram_misses = 0
        self.static_hits = self.static_misses = 0
        self.feature_hits = self.feature_misses = 0

    def get_target_metadata(self, target_key: str, *, builder: Callable[[], TargetStaticMetadata]) -> TargetStaticMetadata:
        if target_key not in self._metadata:
            self._metadata[target_key] = builder()
        return self._metadata[target_key]

    def _lru_get_or_build(self, store: OrderedDict, key: Any, max_entries: int, hit_attr: str, miss_attr: str, builder: Callable[[], Any]) -> Any:
        if key in store:
            store.move_to_end(key)
            setattr(self, hit_attr, getattr(self, hit_attr) + 1)
            return store[key]
        setattr(self, miss_attr, getattr(self, miss_attr) + 1)
        val = builder()
        store[key] = val
        while len(store) > max_entries:
            store.popitem(last=False)
        return val

    def get_distogram_matrices(
        self,
        target_key: str,
        *,
        binder_length: int,
        assembly_pairs: Sequence[tuple[Any, Any]] | None = (),
        builder: Callable[[], tuple[np.ndarray, np.ndarray]],
    ) -> tuple[np.ndarray, np.ndarray]:
        def _build() -> tuple[np.ndarray, np.ndarray]:
            d, m = builder()
            da, ma = np.asarray(d, dtype=np.float32), np.asarray(m, dtype=np.bool_)
            da.setflags(write=False)
            ma.setflags(write=False)
            return da, ma

        return self._lru_get_or_build(
            self._distograms, (target_key, int(binder_length), _normalize_assembly_pairs_key(assembly_pairs)),
            self._max_distogram_entries, "distogram_hits", "distogram_misses", _build,
        )

    def get_static_token_tensors(self, target_key: str, *, binder_length: int, builder: Callable[[], Mapping[str, Any]]) -> dict[str, Any]:
        return dict(self._lru_get_or_build(
            self._static_tokens, (target_key, int(binder_length)),
            self._max_static_entries, "static_hits", "static_misses", lambda: dict(builder()),
        ))

    def get_prepared_features(
        self,
        target_key: str,
        binder_sequence: str,
        *,
        max_atoms: int | None = None,
        condition_key: Any = (),
        builder: Callable[[], Mapping[str, Any]],
    ) -> dict[str, Any]:
        return dict(self._lru_get_or_build(
            self._prepared_features, (target_key, condition_key, None if max_atoms is None else int(max_atoms), str(binder_sequence)),
            self._max_sequence_entries, "feature_hits", "feature_misses", lambda: dict(builder()),
        ))

    def clear(self) -> None:
        self._metadata.clear()
        self._distograms.clear()
        self._static_tokens.clear()
        self._prepared_features.clear()
        self.distogram_hits = self.distogram_misses = self.static_hits = self.static_misses = self.feature_hits = self.feature_misses = 0

    def stats(self) -> dict[str, int]:
        return {
            "distogram_hits": self.distogram_hits,
            "distogram_misses": self.distogram_misses,
            "static_hits": self.static_hits,
            "static_misses": self.static_misses,
            "feature_hits": self.feature_hits,
            "feature_misses": self.feature_misses,
            "prepared_feature_size": len(self._prepared_features),
            "distogram_size": len(self._distograms),
            "static_token_size": len(self._static_tokens),
        }


__all__ = [
    "StaticTargetFeatureCache",
    "TargetStaticMetadata",
    "TemplateBiasCache",
    "TemplateCacheKey",
    "compute_structure_target_digest",
    "decode_argmax_sequences",
    "safe_max_atoms_for_inputs",
]
