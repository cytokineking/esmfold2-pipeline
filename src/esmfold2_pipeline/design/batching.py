"""Deterministic exact-length design bucketing and order-invariant lane RNG."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
from typing import Sequence


@dataclass(frozen=True)
class DesignLaneSpec:
    shard_id: str
    candidate_id: str
    seed: int
    batch_index: int
    target_key: str
    binder_sequence: str
    binder_length: int
    is_antibody: bool | None
    cdr_indices: tuple[int, ...] = ()
    framework_name: str | None = None

    def __post_init__(self) -> None:
        if self.batch_index < 0:
            raise ValueError("batch_index must be non-negative")
        if self.binder_length <= 0:
            raise ValueError("binder_length must be positive")
        if "|" in self.binder_sequence:
            raise ValueError("binder_sequence must be a single chain without '|'")
        if len(self.binder_sequence) != self.binder_length:
            raise ValueError(
                f"binder_length ({self.binder_length}) does not match "
                f"len(binder_sequence) ({len(self.binder_sequence)})"
            )


@dataclass(frozen=True)
class DesignBucket:
    target_key: str
    binder_length: int
    is_antibody: bool | None
    lanes: tuple[DesignLaneSpec, ...]


def padded_bucket_length(
    length: int,
    *,
    multiple: int = 16,
    max_length: int | None = None,
) -> int:
    if length <= 0 or multiple <= 0:
        raise ValueError("length and multiple must be positive")
    if max_length is not None and length > max_length:
        raise ValueError(f"length ({length}) exceeds max_length ({max_length})")
    padded = ((length + multiple - 1) // multiple) * multiple
    return min(padded, max_length) if max_length is not None else padded


def partition_design_buckets(
    lanes: Sequence[DesignLaneSpec],
    *,
    max_batch_size: int = 1,
    pad_multiple: int | None = None,
) -> list[DesignBucket]:
    if max_batch_size <= 0 or (pad_multiple is not None and pad_multiple <= 0):
        raise ValueError("max_batch_size and pad_multiple must be positive")

    grouped: dict[tuple[str, int, bool | None], list[DesignLaneSpec]] = defaultdict(list)
    for lane in lanes:
        bucket_length = (
            lane.binder_length
            if (pad_multiple is None or lane.is_antibody)
            else padded_bucket_length(lane.binder_length, multiple=pad_multiple)
        )
        grouped[(lane.target_key, bucket_length, lane.is_antibody)].append(lane)

    rank = {False: 0, None: 1, True: 2}
    buckets: list[DesignBucket] = []
    for target_key, bucket_length, is_antibody in sorted(
        grouped, key=lambda k: (k[0], k[1], rank[k[2]])
    ):
        ordered = sorted(
            grouped[(target_key, bucket_length, is_antibody)],
            key=lambda l: (l.seed, l.shard_id, l.candidate_id, l.batch_index),
        )
        for i in range(0, len(ordered), max_batch_size):
            buckets.append(
                DesignBucket(target_key, bucket_length, is_antibody, tuple(ordered[i : i + max_batch_size]))
            )
    return buckets


def lane_seed(base_seed: int, step: int) -> int:
    if isinstance(step, bool) or step < 0 or isinstance(base_seed, bool):
        raise ValueError("base_seed must be an integer and step a non-negative integer")
    digest = hashlib.sha256(f"{int(base_seed)}:{int(step)}".encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="big", signed=False)
