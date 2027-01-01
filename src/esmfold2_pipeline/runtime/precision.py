"""Precision policy and kernel-backend selection for ESMFold2 runs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import math
import os
import sys
from typing import Literal, Mapping

KernelBackend = Literal["auto", "ariax", "cuequivariance", "stock"]
PrecisionDtype = Literal["bf16", "fp32", "auto"]
EsmcResidency = Literal["auto", "resident", "staged"]

KERNEL_BACKENDS: tuple[KernelBackend, ...] = ("auto", "ariax", "cuequivariance", "stock")
DEFAULT_KERNEL_BACKEND: KernelBackend = "ariax"
VALID_PRECISION_DTYPES: tuple[PrecisionDtype, ...] = ("bf16", "fp32", "auto")
VALID_ESMC_RESIDENCIES: tuple[EsmcResidency, ...] = ("auto", "resident", "staged")

CUDA_RESIDENT_MIN_VRAM_GIB = 32.0
CUDA_STAGED_MAX_VRAM_GIB = 24.0

ENV_KERNEL_BACKEND = "ESMFOLD2_KERNEL_BACKEND"
ENV_MPS_ESMC_DTYPE = "ESMFOLD2_MPS_ESMC_DTYPE"
ENV_ESMC_RESIDENCY = "ESMFOLD2_ESMC_RESIDENCY"
ENV_ALLOW_FP8 = "ESMFOLD2_ALLOW_FP8"

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off"})


@dataclass(frozen=True)
class PrecisionPolicy:
    esmc_dtype: PrecisionDtype
    folding_trunk_dtype: PrecisionDtype
    loss_reductions_fp32: bool = True
    allow_fp8: bool = False
    esmc_residency: EsmcResidency = "auto"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def normalize_device_type(device: str) -> str:
    raw = str(device or "").strip().lower()
    if not raw:
        return "cpu"
    base = raw.split(":", 1)[0].strip()
    return {"gpu": "cuda", "metal": "mps"}.get(base, base)


def _parse_optional_bool(raw: str | None, *, default: bool = False) -> bool:
    norm = (raw or "").strip().lower()
    if not norm:
        return default
    if norm in _TRUTHY:
        return True
    if norm in _FALSY:
        return False
    raise ValueError(f"Expected boolean env value, got {raw!r}")


def _package_available(name: str) -> bool:
    if name in sys.modules:
        return sys.modules[name] is not None
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def _resolve_cuda_residency(total_vram_gib: float | None, env: Mapping[str, str]) -> EsmcResidency:
    override = (env.get(ENV_ESMC_RESIDENCY) or env.get("AFM_ESMC_RESIDENCY") or "").strip().lower()
    if override:
        if override not in VALID_ESMC_RESIDENCIES:
            raise ValueError(f"{ENV_ESMC_RESIDENCY} must be one of {VALID_ESMC_RESIDENCIES}; got {override!r}")
        return override  # type: ignore[return-value]
    if total_vram_gib is not None and math.isfinite(total_vram_gib) and total_vram_gib > 0.0:
        if total_vram_gib >= CUDA_RESIDENT_MIN_VRAM_GIB:
            return "resident"
        if total_vram_gib <= CUDA_STAGED_MAX_VRAM_GIB:
            return "staged"
    return "auto"


def resolve_precision_policy(
    device: str,
    *,
    total_vram_gib: float | None = None,
    env: Mapping[str, str] | None = None,
) -> PrecisionPolicy:
    mapping = os.environ if env is None else env
    dev = normalize_device_type(device)
    if dev == "cuda":
        return PrecisionPolicy(
            esmc_dtype="bf16",
            folding_trunk_dtype="bf16",
            allow_fp8=_parse_optional_bool(mapping.get(ENV_ALLOW_FP8)),
            esmc_residency=_resolve_cuda_residency(total_vram_gib, mapping),
        )
    if dev == "mps":
        raw_mps = (mapping.get(ENV_MPS_ESMC_DTYPE) or "fp32").strip().lower() or "fp32"
        if raw_mps not in VALID_PRECISION_DTYPES:
            raise ValueError(f"{ENV_MPS_ESMC_DTYPE} must be one of {', '.join(VALID_PRECISION_DTYPES)}; got {raw_mps!r}")
        return PrecisionPolicy(esmc_dtype=raw_mps, folding_trunk_dtype="fp32", esmc_residency="resident")  # type: ignore[arg-type]
    if dev == "tpu":
        return PrecisionPolicy(esmc_dtype="bf16", folding_trunk_dtype="bf16", esmc_residency="resident")
    return PrecisionPolicy(esmc_dtype="fp32", folding_trunk_dtype="fp32", esmc_residency="resident")


def resolve_kernel_backend(
    requested: str | None = None,
    *,
    device: str | None = None,
    env: Mapping[str, str] | None = None,
    require_native_dispatch: bool = False,
    ariax_available: bool | None = None,
    cueq_available: bool | None = None,
) -> KernelBackend:
    mapping = os.environ if env is None else env
    explicit_raw = requested if (requested is not None and str(requested).strip()) else mapping.get(ENV_KERNEL_BACKEND)
    explicit = explicit_raw is not None and bool(str(explicit_raw).strip())
    raw = explicit_raw if explicit else DEFAULT_KERNEL_BACKEND
    norm = str(raw or DEFAULT_KERNEL_BACKEND).strip().lower()
    if norm == "ariax_formers":
        norm = "ariax"
    if norm not in KERNEL_BACKENDS:
        raise ValueError(f"{ENV_KERNEL_BACKEND} must be one of {', '.join(KERNEL_BACKENDS)}; got {raw!r}")

    afm_off = (mapping.get("AFM_DISABLE") or "").strip().lower() in _TRUTHY
    eff_ariax = False if afm_off else (_package_available("ariax_formers") if ariax_available is None else bool(ariax_available))

    if norm in ("cuequivariance", "stock"):
        return norm  # type: ignore[return-value]
    if eff_ariax:
        return "ariax"
    if explicit and norm == "ariax" and require_native_dispatch:
        reason = "disabled by AFM_DISABLE=1" if afm_off else "not installed"
        raise RuntimeError(f"Kernel backend 'ariax' required (require_native_dispatch=True), but ariax-formers is {reason}")
    if device is not None and normalize_device_type(device) == "cuda":
        if _package_available("cuequivariance_torch") if cueq_available is None else bool(cueq_available):
            return "cuequivariance"
    return "stock"


__all__ = [
    "CUDA_RESIDENT_MIN_VRAM_GIB",
    "CUDA_STAGED_MAX_VRAM_GIB",
    "DEFAULT_KERNEL_BACKEND",
    "ENV_ALLOW_FP8",
    "ENV_ESMC_RESIDENCY",
    "ENV_KERNEL_BACKEND",
    "ENV_MPS_ESMC_DTYPE",
    "KERNEL_BACKENDS",
    "KernelBackend",
    "PrecisionPolicy",
    "normalize_device_type",
    "resolve_kernel_backend",
    "resolve_precision_policy",
]
