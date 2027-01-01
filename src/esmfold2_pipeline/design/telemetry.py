"""Append-only per-step trajectory telemetry for ESMFold2 design loops."""

from __future__ import annotations

from dataclasses import dataclass, fields
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping

try:
    import fcntl
except ImportError:  # pragma: no cover
    fcntl = None  # type: ignore[assignment]

DEFAULT_SHADOW_LOG_FILENAME = "early_exit_shadow.jsonl"
DEFAULT_TELEMETRY_LOG_FILENAME = "trajectory_telemetry.jsonl"
TELEMETRY_SCHEMA_VERSION = "esmfold2_telemetry_v1"

_FLOAT_FEATURE_FIELDS = (
    "temperature",
    "structure_loss",
    "plm_loss",
    "total_loss",
    "distogram_iptm_proxy",
    "hotspot_contact_prob",
    "cdr_contact_prob",
    "target_drift_rmse",
    "mutable_entropy",
    "structure_grad_norm",
    "plm_grad_norm",
    "iptm",
    "elapsed_seconds",
)


def sanitize_json_value(value: Any, *, _path: str = "") -> tuple[Any, list[str]]:
    """Replace non-finite floats with ``None`` so JSONL writes stay strict RFC 8259."""
    if isinstance(value, (bool, int, str)) or value is None:
        return value, []
    if isinstance(value, float):
        return (value, []) if math.isfinite(value) else (None, [_path or "<root>"])
    if isinstance(value, Path):
        return str(value), []
    if isinstance(value, Mapping):
        sanitized: dict[str, Any] = {}
        non_finite: list[str] = []
        for k, v in value.items():
            ks = str(k)
            sv, nf = sanitize_json_value(v, _path=f"{_path}.{ks}" if _path else ks)
            sanitized[ks] = sv
            non_finite.extend(nf)
        return sanitized, non_finite
    if isinstance(value, (list, tuple)):
        out_list: list[Any] = []
        non_finite = []
        for i, v in enumerate(value):
            sv, nf = sanitize_json_value(v, _path=f"{_path}[{i}]")
            out_list.append(sv)
            non_finite.extend(nf)
        return out_list, non_finite
    if hasattr(value, "item"):
        return sanitize_json_value(value.item(), _path=_path)
    return value, []


@dataclass(frozen=True)
class StepTelemetryRecord:
    step: int
    temperature: float
    structure_loss: float | None = None
    plm_loss: float | None = None
    total_loss: float | None = None
    distogram_iptm_proxy: float | None = None
    hotspot_contact_prob: float | None = None
    cdr_contact_prob: float | None = None
    target_drift_rmse: float | None = None
    mutable_entropy: float | None = None
    structure_grad_norm: float | None = None
    plm_grad_norm: float | None = None
    sequence_changed: bool | None = None
    iptm: float | None = None
    elapsed_seconds: float | None = None

    def non_finite_fields(self) -> tuple[str, ...]:
        return tuple(
            name
            for name in _FLOAT_FEATURE_FIELDS
            if isinstance((val := getattr(self, name)), (int, float))
            and not isinstance(val, bool)
            and not math.isfinite(float(val))
        )

    def to_dict(self, *, sanitize_non_finite: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        bad: list[str] = []
        for f in fields(self):
            val = getattr(self, f.name)
            if sanitize_non_finite and isinstance(val, float) and not math.isfinite(val):
                payload[f.name] = None
                bad.append(f.name)
            else:
                payload[f.name] = val
        if bad:
            payload["non_finite_fields"] = bad
        return payload


class TrajectoryTelemetryWriter:
    """Strict append-only JSONL writer with flock protection and O(1) writes."""

    def __init__(
        self,
        path: str | Path,
        *,
        default_metadata: Mapping[str, Any] | None = None,
        fsync: bool = False,
    ) -> None:
        self.path = Path(path)
        self._default_metadata = dict(default_metadata or {})
        self._fsync = fsync
        self._records_written = 0

    @classmethod
    def for_shadow_log(cls, directory: str | Path, *, filename: str = DEFAULT_SHADOW_LOG_FILENAME, default_metadata: Mapping[str, Any] | None = None, fsync: bool = False) -> TrajectoryTelemetryWriter:
        return cls(Path(directory) / filename, default_metadata=default_metadata, fsync=fsync)

    @classmethod
    def for_trajectory_log(cls, directory: str | Path, *, filename: str = DEFAULT_TELEMETRY_LOG_FILENAME, default_metadata: Mapping[str, Any] | None = None, fsync: bool = False) -> TrajectoryTelemetryWriter:
        return cls(Path(directory) / filename, default_metadata=default_metadata, fsync=fsync)

    @property
    def records_written(self) -> int:
        return self._records_written

    def append_record(self, record: StepTelemetryRecord, *, extra: Mapping[str, Any] | None = None) -> Path:
        payload = record.to_dict(sanitize_non_finite=True)
        if extra:
            payload.update(extra)
        return self.append_mapping(payload)

    def append_mapping(self, record: Mapping[str, Any]) -> Path:
        merged: dict[str, Any] = {"schema_version": TELEMETRY_SCHEMA_VERSION, **self._default_metadata, **record}
        sanitized, non_finite_paths = sanitize_json_value(merged)
        if non_finite_paths:
            existing = sanitized.get("non_finite_fields")
            combined = [str(x) for x in existing] if isinstance(existing, (list, tuple)) else []
            combined.extend(x for x in non_finite_paths if x not in combined)
            sanitized["non_finite_fields"] = combined

        line = json.dumps(sanitized, sort_keys=False, allow_nan=False) + "\n"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            if fcntl is not None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.write(line)
                handle.flush()
                if self._fsync:
                    os.fsync(handle.fileno())
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        self._records_written += 1
        return self.path
