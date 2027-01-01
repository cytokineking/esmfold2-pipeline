"""Explicit Tier-1 ``ariax-formers`` bridge for ESMFold2 and ESMC."""
from __future__ import annotations

from dataclasses import dataclass
import gc
import importlib
import logging
import os
import sys
from typing import Any, Mapping

_LOGGER = logging.getLogger(__name__)

from esmfold2_pipeline import __ariax_formers_explicit_api_targets__
from esmfold2_pipeline.runtime.precision import (
    DEFAULT_KERNEL_BACKEND,
    PrecisionPolicy,
    _package_available,
    normalize_device_type,
    resolve_kernel_backend,
    resolve_precision_policy,
)

EXPLICIT_API_TARGETS: tuple[str, ...] = __ariax_formers_explicit_api_targets__
_TIER2_CONFLICTING_PLUGINS: tuple[str, ...] = ("esmfold2", "esmc", "hf_esmfold")


def _unpatch_active_tier2_plugins(
    plugin_names: tuple[str, ...] = _TIER2_CONFLICTING_PLUGINS,
) -> tuple[str, ...]:
    """Unpatch any already-active Tier-2 ariax-formers auto-hooks before Tier-1 activation or opt-out."""
    if sys.modules.get("ariax_formers") is None:
        return ()
    plugins_mod = sys.modules.get("ariax_formers.plugins")
    if plugins_mod is None:
        try:
            plugins_mod = importlib.import_module("ariax_formers.plugins")
        except Exception:
            return ()
    get_plugin = getattr(plugins_mod, "get_plugin", None)
    if not callable(get_plugin):
        return ()
    unpatched: list[str] = []
    for name in plugin_names:
        try:
            plugin = get_plugin(name)
        except Exception:
            continue
        if bool(getattr(plugin, "active", False)) and callable(getattr(plugin, "unpatch", None)):
            try:
                plugin.unpatch()
                unpatched.append(name)
            except Exception:
                continue
    return tuple(unpatched)


@dataclass(frozen=True)
class AfmActivationReport:
    available: bool
    active: bool
    backend: str
    converted_modules: tuple[str, ...]
    esmc_patched: bool
    mps_design_supported: bool
    declines: dict[str, int]
    notes: tuple[str, ...]


def is_ariax_formers_available() -> bool:
    return _package_available("ariax_formers")


def _set_kernel_backend(fold_model: Any, backend: str | None) -> bool:
    setter = getattr(fold_model, "set_kernel_backend", None)
    if not callable(setter):
        return False
    setter(backend)
    return True


def _detect_mps_design_support(afm_mod: Any, afm_torch: Any) -> bool:
    for owner in (afm_torch, afm_mod):
        if owner is None:
            continue
        if isinstance(flag := getattr(owner, "MPS_AUTOGRAD_SUPPORTED", None), bool):
            return flag
        for attr in ("mps_autograd_supported", "is_mps_autograd_supported"):
            if callable(fn := getattr(owner, attr, None)):
                try:
                    return bool(fn())
                except Exception:
                    return False
    bwd_fn = getattr(getattr(afm_torch, "ops", None), "is_mps_pairformer_bwd_available", None)
    if callable(bwd_fn):
        try:
            return bool(bwd_fn())
        except Exception:
            return False
    return False


def _collect_conversion_targets(fold_model: Any) -> list[tuple[str, Any]]:
    raw = [
        ("folding_trunk", getattr(fold_model, "folding_trunk", None)),
        ("confidence_head.folding_trunk", getattr(getattr(fold_model, "confidence_head", None), "folding_trunk", None)),
        ("structure_head.dit", getattr(getattr(fold_model, "structure_head", None), "dit", None)),
    ]
    seen: set[int] = set()
    out: list[tuple[str, Any]] = []
    for label, mod in raw:
        if mod is not None and id(mod) not in seen:
            seen.add(id(mod))
            out.append((label, mod))
    return out


def _empty_telemetry(*, available: bool) -> dict[str, Any]:
    return {"available": available, "dispatches": {}, "declines": {}, "total_dispatches": 0, "total_declines": 0, "by_plugin": {}}


def collect_afm_dispatch_telemetry() -> dict[str, Any]:
    if not is_ariax_formers_available():
        return _empty_telemetry(available=False)
    try:
        getter = getattr(importlib.import_module("ariax_formers.core.contract"), "get_dispatch_stats", None)
        if not callable(getter):
            return _empty_telemetry(available=True)
        return {**dict(getter()), "available": True}
    except Exception:
        return _empty_telemetry(available=False)


def _inactive_report(
    backend: str,
    *,
    available: bool,
    note: str,
    declines: dict[str, int] | None = None,
) -> AfmActivationReport:
    return AfmActivationReport(
        available=available,
        active=False,
        backend=backend,
        converted_modules=(),
        esmc_patched=False,
        mps_design_supported=False,
        declines=declines or {},
        notes=(note,),
    )


def activate_esmfold2_acceleration(
    fold_model: Any,
    *,
    esmc_model: Any | None = None,
    device: str,
    kernel_backend: str | None = None,
    precision: PrecisionPolicy | None = None,
    verify: bool = True,
    require_native: bool = False,
    warn_on_fallback: bool = True,
    tape_budget_gib: float | str = "auto",
    env: Mapping[str, str] | None = None,
) -> AfmActivationReport:
    eff_precision = resolve_precision_policy(device, env=env) if precision is None else precision
    eff_backend = resolve_kernel_backend(kernel_backend, device=device, env=env, require_native_dispatch=require_native)
    mapping = os.environ if env is None else env
    requested_label = kernel_backend if (kernel_backend is not None and str(kernel_backend).strip()) else (mapping.get("ESMFOLD2_KERNEL_BACKEND") or DEFAULT_KERNEL_BACKEND)
    requested_norm = str(requested_label).strip().lower()
    if requested_norm == "ariax_formers":
        requested_norm = "ariax"
    afm_disabled = (mapping.get("AFM_DISABLE") or "").strip().lower() in {"1", "true", "yes", "on"}
    want_ariax = requested_norm in ("auto", "ariax") and not afm_disabled
    unpatched_tier2 = _unpatch_active_tier2_plugins()
    tier2_notes = (
        (f"unpatched active Tier-2 ariax-formers plugins before Tier-1 setup: {', '.join(unpatched_tier2)}",)
        if unpatched_tier2
        else ()
    )

    if eff_backend == "stock":
        if require_native:
            if requested_norm == "stock":
                reason = "explicit kernel_backend='stock' cannot satisfy require_native=True"
            elif afm_disabled:
                reason = "ariax-formers disabled by AFM_DISABLE=1 and no cuequivariance fallback active"
            else:
                reason = f"no native kernel provider (ariax-formers / cuequivariance_torch) is available for device={device!r}"
            raise RuntimeError(f"Native kernel activation required (require_native=True, requested={requested_label!r}, resolved='stock'): {reason}")
        if warn_on_fallback and want_ariax:
            _LOGGER.warning(
                "ariax-formers is not installed; falling back to 'stock' kernel backend on %s "
                "(install ariax-formers, or pass --no-ariax-formers / ESMFOLD2_KERNEL_BACKEND=stock / AFM_DISABLE=1 to opt out).",
                device,
            )
        _set_kernel_backend(fold_model, None)
        rep = _inactive_report("stock", available=is_ariax_formers_available(), note="kernel_backend=stock; ariax-formers skipped")
        return AfmActivationReport(rep.available, rep.active, rep.backend, rep.converted_modules, rep.esmc_patched, rep.mps_design_supported, rep.declines, (*tier2_notes, *rep.notes))

    if eff_backend == "cuequivariance":
        if require_native and not _package_available("cuequivariance_torch"):
            raise RuntimeError(f"Native kernel activation required (require_native=True, requested={requested_label!r}, resolved='cuequivariance'): cuequivariance_torch is not installed")
        if not _set_kernel_backend(fold_model, "cuequivariance") and require_native:
            raise RuntimeError(f"Native kernel activation required (require_native=True, requested={requested_label!r}, resolved='cuequivariance'): fold_model does not expose set_kernel_backend()")
        if warn_on_fallback and want_ariax:
            _LOGGER.warning(
                "ariax-formers is not installed; falling back to 'cuequivariance' kernel backend on %s "
                "(install ariax-formers, or pass --no-ariax-formers / ESMFOLD2_KERNEL_BACKEND=cuequivariance / AFM_DISABLE=1 to opt out).",
                device,
            )
        rep = _inactive_report("cuequivariance", available=is_ariax_formers_available(), note="kernel_backend=cuequivariance; ariax-formers skipped")
        return AfmActivationReport(rep.available, rep.active, rep.backend, rep.converted_modules, rep.esmc_patched, rep.mps_design_supported, rep.declines, (*tier2_notes, *rep.notes))

    if not is_ariax_formers_available():
        if require_native:
            raise RuntimeError("ariax-formers is required (require_native=True) but is not installed")
        if warn_on_fallback and want_ariax:
            _LOGGER.warning(
                "ariax-formers is not installed; falling back to 'stock' kernel backend on %s "
                "(install ariax-formers, or pass --no-ariax-formers / ESMFOLD2_KERNEL_BACKEND=stock / AFM_DISABLE=1 to opt out).",
                device,
            )
        _set_kernel_backend(fold_model, None)
        return _inactive_report("stock", available=False, note="ariax-formers not installed; failed open to stock", declines={"ariax_formers_missing": 1})

    try:
        afm_mod = importlib.import_module("ariax_formers")
        afm_torch = importlib.import_module("ariax_formers.torch")
        convert_fn = getattr(afm_torch, "convert")
    except Exception as exc:
        if require_native:
            raise RuntimeError(f"Failed to import ariax_formers.torch.convert: {exc}") from exc
        if warn_on_fallback and want_ariax:
            _LOGGER.warning(
                "Failed to import ariax-formers (%s); falling back to 'stock' kernel backend on %s.",
                exc,
                device,
            )
        _set_kernel_backend(fold_model, None)
        return _inactive_report("stock", available=False, note=f"failed to import ariax_formers.torch: {exc}", declines={"ariax_import_error": 1})

    mps_design_supported = _detect_mps_design_support(afm_mod, afm_torch)
    converted_modules: list[str] = []
    declines: dict[str, int] = {}
    notes: list[str] = list(tier2_notes)
    trunk_converted = False

    def _inc_decline(key: str) -> None:
        declines[key] = declines.get(key, 0) + 1

    targets = _collect_conversion_targets(fold_model)
    if not targets:
        _inc_decline("no_conversion_targets")
        notes.append("fold_model exposed no folding_trunk or supported head modules")

    for label, target in targets:
        if callable(ev := getattr(target, "eval", None)):
            ev()
        try:
            report = convert_fn(target, mode="exact", verify=verify, allow_fp8=eff_precision.allow_fp8, vram_tape_budget_gb=tape_budget_gib, compile_glue=False)
        except Exception as exc:
            _inc_decline(f"{label}:convert_error")
            notes.append(f"convert({label}) failed: {exc}")
            if require_native and label == "folding_trunk":
                raise RuntimeError(f"ariax-formers convert() failed on {label}: {exc}") from exc
            continue
        if conv_items := (getattr(report, "converted", ()) or ()):
            trunk_converted = trunk_converted or (label == "folding_trunk")
            for desc in conv_items:
                sub = str(getattr(desc, "path", "") or "").strip()
                converted_modules.append(f"{label}.{sub}" if sub else label)
        for kind in ("rejected", "reverted"):
            for desc in getattr(report, kind, ()) or ():
                _inc_decline(f"{label}:{getattr(desc, 'reason', kind) or kind}")

    if trunk_converted:
        _set_kernel_backend(fold_model, None)
        notes.append("folding_trunk converted; cleared fold_model kernel backend to avoid conflicts")

    esmc_patched = False
    if esmc_model is not None:
        esmc_base = getattr(esmc_model, "esmc", None) or esmc_model
        esmc_candidates: list[Any] = [esmc_base]
        if (esmc_transformer := getattr(esmc_base, "transformer", None)) is not None and esmc_transformer is not esmc_base:
            esmc_candidates.append(esmc_transformer)
        for cand in esmc_candidates:
            if callable(ev := getattr(cand, "eval", None)):
                ev()
        try:
            esmc_plugin = importlib.import_module("ariax_formers.plugins.esmc")
            last_reason = "esmc_patch_declined"
            for cand in esmc_candidates:
                patch_res = esmc_plugin.patch_module(cand)
                if bool(getattr(patch_res, "active", False)):
                    esmc_patched = True
                    break
                last_reason = str(getattr(patch_res, "reason", "esmc_patch_declined"))
            if not esmc_patched:
                _inc_decline(f"esmc:{last_reason}")
                notes.append(f"esmc.patch_module inactive: {last_reason}")
        except Exception as exc:
            _inc_decline("esmc:patch_error")
            notes.append(f"esmc.patch_module failed: {exc}")
            if require_native:
                raise RuntimeError(f"ariax-formers esmc.patch_module() failed: {exc}") from exc

    if require_native:
        if not trunk_converted:
            raise RuntimeError(f"ariax-formers activation required native folding_trunk conversion (require_native=True), converted_modules={converted_modules!r}, declines={declines!r}")
        if esmc_model is not None and not esmc_patched:
            raise RuntimeError(f"ariax-formers activation required native ESMC patching (require_native=True), declines={declines!r}")

    if normalize_device_type(device) == "mps" and not mps_design_supported:
        notes.append("MPS F+B design unsupported by installed ariax-formers; keep fallback for gradients")
    active = bool(converted_modules or esmc_patched)
    final_backend = "ariax" if active else "stock"
    if warn_on_fallback and want_ariax and (not trunk_converted or (esmc_model is not None and not esmc_patched)):
        _LOGGER.warning(
            "ariax-formers partial/inactive activation on %s (backend=%s, trunk_converted=%s, esmc_patched=%s, declines=%s); falling back where declined.",
            device,
            final_backend,
            trunk_converted,
            esmc_patched,
            declines,
        )
    return AfmActivationReport(True, active, final_backend, tuple(converted_modules), esmc_patched, mps_design_supported, declines, tuple(notes))


def release_accelerator_memory(device: str) -> None:
    dev = normalize_device_type(device)
    if (ops_mod := sys.modules.get("ariax_formers.torch.ops")) is not None:
        for fn_name in ("release_temp_tapes", "clear_last_pf_route_stats"):
            if callable(fn := getattr(ops_mod, fn_name, None)):
                try:
                    fn()
                except Exception:
                    pass
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is None:
        return
    backend_mod = getattr(torch, dev, None) if dev in ("cuda", "mps") else None
    if backend_mod is not None and callable(getattr(backend_mod, "empty_cache", None)):
        try:
            if dev != "cuda" or bool(backend_mod.is_available()):
                backend_mod.empty_cache()
        except Exception:
            pass


__all__ = [
    "AfmActivationReport",
    "EXPLICIT_API_TARGETS",
    "activate_esmfold2_acceleration",
    "collect_afm_dispatch_telemetry",
    "is_ariax_formers_available",
    "release_accelerator_memory",
]
