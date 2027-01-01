"""Candidate harvesting and deduplicated lineage tracking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import math
from typing import Any, Literal

CandidateOrigin = Literal[
    "trajectory_best",
    "trajectory_checkpoint",
    "backbone_resample",
    "trajectory_branch",
]

DEFAULT_LATE_WINDOW_START = 130
DEFAULT_LATE_WINDOW_END = 149


def compute_sequence_sha256(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("utf-8")).hexdigest()


def _finite_float_or_none(value: float | None) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    fval = float(value)
    return fval if math.isfinite(fval) else None


def _candidate_rank_key(candidate: HarvestedCandidate) -> tuple[Any, ...]:
    iptm = _finite_float_or_none(candidate.design_iptm)
    proxy = _finite_float_or_none(candidate.distogram_iptm_proxy)
    loss = _finite_float_or_none(candidate.total_loss)
    step = candidate.origin_step if candidate.origin_step is not None else math.inf
    return (
        0 if iptm is not None else 1,
        -(iptm or 0.0),
        0 if proxy is not None else 1,
        -(proxy or 0.0),
        0 if loss is not None else 1,
        loss or 0.0,
        step,
        candidate.sequence_sha256,
    )


@dataclass(frozen=True)
class HarvestedCandidate:
    sequence: str
    complex_sequence: str
    origin: CandidateOrigin
    origin_step: int | None
    design_iptm: float | None
    distogram_iptm_proxy: float | None
    total_loss: float | None
    sequence_sha256: str

    def __post_init__(self) -> None:
        if not self.sequence or "|" in self.sequence:
            raise ValueError("sequence must be a non-empty single binder chain without '|'")
        expected = compute_sequence_sha256(self.sequence)
        if self.sequence_sha256 != expected:
            raise ValueError(f"sequence_sha256 mismatch: expected {expected}, got {self.sequence_sha256}")

    @classmethod
    def create(
        cls,
        *,
        sequence: str,
        complex_sequence: str | None = None,
        origin: CandidateOrigin,
        origin_step: int | None = None,
        design_iptm: float | None = None,
        distogram_iptm_proxy: float | None = None,
        total_loss: float | None = None,
    ) -> HarvestedCandidate:
        return cls(
            sequence=sequence,
            complex_sequence=complex_sequence if complex_sequence is not None else sequence,
            origin=origin,
            origin_step=origin_step,
            design_iptm=_finite_float_or_none(design_iptm),
            distogram_iptm_proxy=_finite_float_or_none(distogram_iptm_proxy),
            total_loss=_finite_float_or_none(total_loss),
            sequence_sha256=compute_sequence_sha256(sequence),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class TrajectoryCandidateHarvester:
    """Collects deduplicated late-window sibling candidates alongside ``trajectory_best``."""

    def __init__(
        self,
        *,
        window_start: int = DEFAULT_LATE_WINDOW_START,
        window_end: int = DEFAULT_LATE_WINDOW_END,
        max_candidates_per_trajectory: int = 1,
        target_sequence: str | None = None,
    ) -> None:
        if window_start < 0 or window_end < window_start or max_candidates_per_trajectory < 1:
            raise ValueError("invalid window or max_candidates_per_trajectory")
        self.window_start = window_start
        self.window_end = window_end
        self.max_candidates_per_trajectory = max_candidates_per_trajectory
        self.target_sequence = target_sequence
        self._best_candidate: HarvestedCandidate | None = None
        self._best_iptm: float = -math.inf
        self._window_candidates: dict[str, HarvestedCandidate] = {}

    @property
    def best_candidate(self) -> HarvestedCandidate | None:
        return self._best_candidate

    @property
    def unique_window_count(self) -> int:
        return len(self._window_candidates)

    def observe(
        self,
        *,
        step: int,
        sequence: str,
        complex_sequence: str | None = None,
        design_iptm: float | None = None,
        distogram_iptm_proxy: float | None = None,
        total_loss: float | None = None,
    ) -> None:
        full_seq = (
            complex_sequence
            if complex_sequence is not None
            else (f"{self.target_sequence}|{sequence}" if self.target_sequence is not None else sequence)
        )
        finite_iptm = _finite_float_or_none(design_iptm)
        if finite_iptm is not None and finite_iptm > self._best_iptm:
            self._best_iptm = finite_iptm
            self._best_candidate = HarvestedCandidate.create(
                sequence=sequence,
                complex_sequence=full_seq,
                origin="trajectory_best",
                origin_step=step,
                design_iptm=finite_iptm,
                distogram_iptm_proxy=distogram_iptm_proxy,
                total_loss=total_loss,
            )
        if self.window_start <= step <= self.window_end:
            cand = HarvestedCandidate.create(
                sequence=sequence,
                complex_sequence=full_seq,
                origin="trajectory_checkpoint",
                origin_step=step,
                design_iptm=finite_iptm,
                distogram_iptm_proxy=distogram_iptm_proxy,
                total_loss=total_loss,
            )
            existing = self._window_candidates.get(cand.sequence_sha256)
            if existing is None or _candidate_rank_key(cand) < _candidate_rank_key(existing):
                self._window_candidates[cand.sequence_sha256] = cand

    def harvest(self, *, trajectory_best: HarvestedCandidate | None = None) -> list[HarvestedCandidate]:
        result: list[HarvestedCandidate] = []
        seen: set[str] = set()
        primary = trajectory_best if trajectory_best is not None else self._best_candidate
        if primary is not None:
            if primary.origin != "trajectory_best":
                primary = HarvestedCandidate(
                    **{**asdict(primary), "origin": "trajectory_best"}
                )
            result.append(primary)
            seen.add(primary.sequence_sha256)
        if len(result) < self.max_candidates_per_trajectory:
            siblings = sorted(
                (c for sha, c in self._window_candidates.items() if sha not in seen),
                key=_candidate_rank_key,
            )
            result.extend(siblings[: self.max_candidates_per_trajectory - len(result)])
        return result[: self.max_candidates_per_trajectory]
