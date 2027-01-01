"""Cross-platform GPU, unified-memory, and Cloud TPU isolation helpers."""
from __future__ import annotations

import ctypes
import ctypes.util
from decimal import Decimal, InvalidOperation
import glob
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from typing import Mapping

from esmfold2_pipeline.runtime.precision import normalize_device_type

_GIB = 1 << 30
_MACOS_RUSAGE_INFO_V4 = 4
_MACOS_RUSAGE_INFO_V4_SIZE = 296
_MACOS_PHYS_FOOTPRINT_OFFSET = 72
_CUDA_DISABLED_TOKENS = frozenset({"-1", "none", "null", "no", "false", "cpu", "off"})

DEFAULT_INLINE_MIN_CUDA_FREE_GIB = 9.0
DEFAULT_INLINE_MIN_CUDA_FREE_MSA_GIB = 18.0
DEFAULT_INLINE_MIN_METAL_TOTAL_GIB = 64.0
DEFAULT_INLINE_MIN_METAL_FREE_GIB = 9.0
DEFAULT_INLINE_MIN_METAL_FREE_MSA_GIB = 18.0

_RESERVE_ENV_KEYS = (
    "ESMFOLD2_METAL_RESERVE_GIB",
    "AFM_METAL_RESERVE_GIB",
    "TC2_METAL_RESERVE_GIB",
    "BINDCRAFT_METAL_RESERVE_GIB",
)
_INLINE_ALWAYS_TOKENS = frozenset({"1", "true", "yes", "on", "always"})
_INLINE_NEVER_TOKENS = frozenset({"0", "false", "no", "off", "never"})


def _extract_cuda_device_ordinal(device: object) -> str | None:
    raw = str(device or "").strip()
    if ":" not in raw:
        return None
    base, ordinal = raw.split(":", 1)
    return ordinal.strip() or None if base.strip().lower() in ("cuda", "gpu") else None


def _parse_cuda_visible_devices(env: Mapping[str, str] | None = None) -> list[str] | None:
    raw_vis = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if raw_vis is None:
        return None
    tokens = [p.strip() for p in raw_vis.strip().split(",") if p.strip()]
    return [] if (not tokens or tokens[0].lower() in _CUDA_DISABLED_TOKENS) else tokens


def _resolve_device_cuda_gpu_id(
    device: object,
    gpu_id: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[str | None, bool]:
    if gpu_id is not None:
        return gpu_id, True
    ordinal = _extract_cuda_device_ordinal(device)
    if ordinal is None:
        return None, True
    vis = _parse_cuda_visible_devices(env=env)
    if vis is not None and ordinal.isdigit() and int(ordinal) >= len(vis):
        return None, False
    return ordinal, True


def _resolve_cuda_probe_targets(
    gpu_id: str | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[int | None, str | None, bool]:
    """Return ``(torch_device_index, nvidia_smi_token, allow_torch)``."""
    vis = _parse_cuda_visible_devices(env=env)
    token = "" if gpu_id is None else str(gpu_id).split(",", 1)[0].strip()
    if not token:
        if vis is None:
            return None, "", True
        return (None, vis[0], True) if vis else (None, None, False)
    if token.lower() in _CUDA_DISABLED_TOKENS:
        return None, None, False
    if not token.isdigit():
        return None, token, False
    idx = int(token)
    if vis is None:
        return idx, token, True
    if not vis:
        return None, None, False
    if idx < len(vis):
        return idx, vis[idx], True
    if token in vis:
        return vis.index(token), token, True
    return None, token, False


def _query_nvidia_smi_rows(fields: str, *, timeout: float = 10.0) -> list[list[str]]:
    try:
        proc = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=timeout, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return []
    return [[p.strip() for p in line.split(",")] for line in proc.stdout.splitlines() if line.strip()]


def _torch_cuda_mem_get_info(gpu_id: str | None = None, *, dev_index: int | None = None) -> tuple[float, float] | None:
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None) if torch is not None else None
    if cuda is None:
        return None
    try:
        if not bool(cuda.is_available()):
            return None
        dev_arg = dev_index
        if dev_arg is None and gpu_id is not None:
            tok = str(gpu_id).split(",", 1)[0].strip()
            if tok.lower() in _CUDA_DISABLED_TOKENS or (tok and not tok.isdigit()):
                return None
            if tok.isdigit():
                dev_arg = int(tok)
        free_b, total_b = cuda.mem_get_info() if dev_arg is None else cuda.mem_get_info(dev_arg)
        return float(free_b) / float(_GIB), float(total_b) / float(_GIB)
    except Exception:
        return None


def _query_cuda_memory_gib(field: str, *, gpu_id: str | None = None, env: Mapping[str, str] | None = None) -> float | None:
    torch_dev_idx, target, allow_torch = _resolve_cuda_probe_targets(gpu_id=gpu_id, env=env)
    if target is None:
        return None
    if allow_torch:
        mem_pair = _torch_cuda_mem_get_info(dev_index=torch_dev_idx)
        if mem_pair is not None:
            return mem_pair[0] if field == "memory.free" else mem_pair[1]
    rows: list[tuple[str, str, float]] = []
    for parts in _query_nvidia_smi_rows(f"index,uuid,{field}"):
        if len(parts) == 3:
            try:
                rows.append((parts[0], parts[1], float(parts[2]) / 1024.0))
            except ValueError:
                pass
    if not rows:
        return None
    if not target:
        return rows[0][2]
    return next((gib for idx, uuid, gib in rows if target in (idx, uuid)), None)


def live_cuda_free_gib(gpu_id: str | None = None, *, env: Mapping[str, str] | None = None) -> float | None:
    return _query_cuda_memory_gib("memory.free", gpu_id=gpu_id, env=env)


def total_cuda_vram_gib(gpu_id: str | None = None, *, env: Mapping[str, str] | None = None) -> float | None:
    return _query_cuda_memory_gib("memory.total", gpu_id=gpu_id, env=env)


def _parse_proc_status_kb(text: str, key: str) -> float | None:
    prefix = f"{key}:"
    for line in text.splitlines():
        if line.startswith(prefix):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    return float(int(parts[1])) / float(1024 * 1024)
                except ValueError:
                    return None
    return None


def total_system_memory_gib() -> float | None:
    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL(ctypes.util.find_library("System") or "libc.dylib")
            fn = libc.sysctlbyname
            fn.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.c_void_p, ctypes.c_size_t]
            fn.restype = ctypes.c_int
            val = ctypes.c_uint64(0)
            size = ctypes.c_size_t(ctypes.sizeof(val))
            if fn(b"hw.memsize", ctypes.byref(val), ctypes.byref(size), None, 0) == 0 and val.value > 0:
                return float(val.value) / float(_GIB)
        except (AttributeError, OSError):
            pass
        try:
            total_b = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5, check=True).stdout.strip())
            return float(total_b) / float(_GIB) if total_b > 0 else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    try:
        mem_total = _parse_proc_status_kb(Path("/proc/meminfo").read_text(encoding="utf-8"), "MemTotal")
        if mem_total is not None:
            return mem_total
    except OSError:
        pass
    sysconf = getattr(os, "sysconf", None)
    if callable(sysconf):
        try:
            pages, page_size = int(sysconf("SC_PHYS_PAGES")), int(sysconf("SC_PAGE_SIZE"))
            if pages > 0 and page_size > 0:
                return float(pages * page_size) / float(_GIB)
        except (OSError, ValueError):
            pass
    return None


def process_phys_footprint_gib(pid: int | None = None) -> float | None:
    target_pid = os.getpid() if pid is None else int(pid)
    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL(ctypes.util.find_library("System") or "libc.dylib")
            fn = libc.proc_pid_rusage
            fn.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
            fn.restype = ctypes.c_int
            buf = ctypes.create_string_buffer(_MACOS_RUSAGE_INFO_V4_SIZE)
            if fn(target_pid, _MACOS_RUSAGE_INFO_V4, buf) != 0:
                return None
            return float(struct.unpack_from("<Q", buf.raw, _MACOS_PHYS_FOOTPRINT_OFFSET)[0]) / float(_GIB)
        except (AttributeError, OSError, ValueError):
            return None
    try:
        return _parse_proc_status_kb(Path("/proc/self/status" if pid is None else f"/proc/{target_pid}/status").read_text(encoding="utf-8"), "VmRSS")
    except OSError:
        return None


def metal_working_set_fraction(total_gib: float) -> float:
    return 0.85 if total_gib >= 64.0 else (0.70 if total_gib >= 32.0 else 0.60)


def _metal_reserve_gib(total_gib: float, env: Mapping[str, str] | None = None) -> float:
    mapping = os.environ if env is None else env
    for key in _RESERVE_ENV_KEYS:
        raw = (mapping.get(key) or "").strip()
        if raw:
            try:
                val = Decimal(raw)
                if val.is_finite() and val >= 0:
                    return float(val)
            except InvalidOperation:
                pass
    return 16.0 if total_gib >= DEFAULT_INLINE_MIN_METAL_TOTAL_GIB else 8.0


def _env_positive_int(keys: tuple[str, ...], env: Mapping[str, str]) -> int | None:
    for key in keys:
        text = (env.get(key) or "").strip()
        if text.isdigit() and int(text) > 0:
            return int(text)
    return None


def metal_memory_ceiling_gib(*, total_mem_gib: float | None = None, env: Mapping[str, str] | None = None) -> float | None:
    mapping = os.environ if env is None else env
    total = total_system_memory_gib() if total_mem_gib is None else float(total_mem_gib)
    if total is None or not math.isfinite(total) or total <= 0.0:
        return None
    ceiling = min(total * metal_working_set_fraction(total), max(0.0, total - _metal_reserve_gib(total, mapping)))
    for keys in (("AFM_METAL_MEM_SYS_MB", "METALJAX_MEM_SYS_MB"), ("AFM_METAL_MEM_BUDGET_MB", "METALJAX_MEM_BUDGET_MB")):
        cap_mb = _env_positive_int(keys, mapping)
        if cap_mb is not None:
            ceiling = min(ceiling, float(cap_mb) / 1024.0)
    return ceiling


def _available_system_memory_gib() -> float | None:
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return float(min(int(vm.available), int(vm.total))) / float(_GIB)
    except Exception:
        pass
    try:
        return _parse_proc_status_kb(Path("/proc/meminfo").read_text(encoding="utf-8"), "MemAvailable")
    except OSError:
        return None


def live_metal_headroom_gib(
    *,
    pid: int | None = None,
    system_ram_gib: float | None = None,
    ceiling_gib: float | None = None,
    footprint_gib: float | None = None,
    available_ram_gib: float | None = None,
    env: Mapping[str, str] | None = None,
) -> float | None:
    mapping = os.environ if env is None else env
    eff_total = system_ram_gib if system_ram_gib is not None else total_system_memory_gib()
    eff_ceiling = metal_memory_ceiling_gib(total_mem_gib=eff_total, env=mapping) if ceiling_gib is None else ceiling_gib
    eff_footprint = process_phys_footprint_gib(pid) if footprint_gib is None else footprint_gib
    candidates: list[float] = []
    if eff_ceiling is not None and eff_footprint is not None and math.isfinite(eff_ceiling) and math.isfinite(eff_footprint):
        candidates.append(max(0.0, float(eff_ceiling) - max(0.0, float(eff_footprint))))
    eff_avail = (
        float(available_ram_gib)
        if available_ram_gib is not None
        else (_available_system_memory_gib() if (system_ram_gib is None and footprint_gib is None and ceiling_gib is None) else None)
    )
    if eff_avail is not None and math.isfinite(eff_avail):
        reserve = _metal_reserve_gib(float(eff_total), mapping) if eff_total is not None else 16.0
        candidates.append(max(0.0, eff_avail - reserve))
    return min(candidates) if candidates else None


def recommend_design_batch_size(
    *,
    device: str,
    total_length: int,
    total_mem_gib: float | None = None,
    pressure_level: int = 0,
    opt_in_large_batch: bool = False,
    max_batch_size: int | None = None,
    gpu_id: str | None = None,
    env: Mapping[str, str] | None = None,
) -> int:
    if pressure_level >= 2 or total_length <= 0 or total_length > 384:
        return 1
    dev = normalize_device_type(device)
    if dev == "mps":
        mem = total_system_memory_gib() if total_mem_gib is None else total_mem_gib
        if mem is None or not math.isfinite(mem) or mem <= 48.0:
            batch = 1
        elif mem >= 120.0:
            batch = (4 if opt_in_large_batch else 2) if total_length <= 256 else (2 if opt_in_large_batch else 1)
        elif mem >= 64.0:
            batch = 2 if total_length <= 256 else 1
        else:
            batch = 1
    elif dev in ("cuda", "tpu"):
        if total_mem_gib is None and dev == "cuda":
            eff_gpu_id, valid = _resolve_device_cuda_gpu_id(device, gpu_id, env=env)
            mem = None if not valid else (total_cuda_vram_gib(eff_gpu_id) if env is None else total_cuda_vram_gib(eff_gpu_id, env=env))
        else:
            mem = total_mem_gib
        if mem is None or not math.isfinite(mem) or mem < 32.0:
            batch = 1
        elif mem >= 48.0:
            batch = (4 if opt_in_large_batch else 2) if total_length <= 256 else (2 if opt_in_large_batch else 1)
        else:
            batch = 2 if (total_length <= 256 and opt_in_large_batch) else 1
    else:
        batch = 1
    return max(1, min(batch, int(max_batch_size))) if max_batch_size is not None else batch


def tpu_chip_isolation_env(chip_index: int) -> dict[str, str]:
    if isinstance(chip_index, bool) or not isinstance(chip_index, int) or chip_index < 0:
        raise ValueError(f"chip_index must be a non-negative integer; got {chip_index!r}")
    return {"TPU_VISIBLE_CHIPS": str(chip_index), "TPU_CHIPS_PER_HOST_BOUNDS": "1,1,1", "TPU_HOST_BOUNDS": "1,1,1"}


def detect_tpu_host(*, env: Mapping[str, str] | None = None) -> bool:
    mapping = os.environ if env is None else env
    if any(str(mapping.get(k, "")).strip() for k in ("TPU_NAME", "TPU_VISIBLE_CHIPS", "TPU_CHIPS_PER_HOST_BOUNDS", "TPU_ACCELERATOR_TYPE", "CLOUD_TPU_TASK_ID")):
        return True
    if str(mapping.get("PJRT_DEVICE", "")).strip().upper() == "TPU":
        return True
    if any(tok.strip() == "tpu" for tok in str(mapping.get("JAX_PLATFORMS", "")).lower().split(",") if tok.strip()):
        return True
    if glob.glob("/dev/accel[0-9]*"):
        return True
    for vendor_path in glob.glob("/sys/bus/pci/devices/*/vendor"):
        try:
            if Path(vendor_path).read_text(encoding="utf-8").strip().lower() == "0x1ae0":
                return True
        except OSError:
            pass
    return False


def _normalize_inline_mode(inline_mode: str) -> str:
    norm = str(inline_mode or "auto").strip().lower()
    if norm == "auto":
        return "auto"
    if norm in _INLINE_ALWAYS_TOKENS:
        return "always"
    if norm in _INLINE_NEVER_TOKENS:
        return "never"
    raise ValueError(f"inline_mode must be 'auto', 'always', or 'never'; got {inline_mode!r}")


def should_run_inline_mol1(
    *,
    device: str,
    use_msa: bool,
    gpu_id: str | None = None,
    worker_count: int = 1,
    inline_mode: str = "auto",
    free_cuda_gib: float | None = None,
    free_metal_gib: float | None = None,
    system_ram_gib: float | None = None,
    is_tpu: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> tuple[bool, str]:
    dev = normalize_device_type(device)
    eff_tpu = (dev == "tpu") if is_tpu is None else bool(is_tpu)
    if not eff_tpu and is_tpu is None and dev == "auto" and detect_tpu_host(env=env):
        eff_tpu = True
    if eff_tpu:
        return False, "Cloud TPU chips are VFIO-exclusive per process; deferring Mol-1 to post-worker catch-up"
    mode = _normalize_inline_mode(inline_mode)
    if mode == "never":
        return False, "deferred by inline_mode=never"
    if mode == "always":
        return True, "forced by inline_mode=always"
    if worker_count > 1:
        return False, f"accelerator shared across {worker_count} design workers; deferring Mol-1"

    mode_label = "target MSA" if use_msa else "no-MSA"
    if dev == "mps":
        ram = total_system_memory_gib() if system_ram_gib is None else system_ram_gib
        if ram is None or not math.isfinite(ram):
            return False, "unable to query Apple Silicon unified memory; deferring Mol-1 to catch-up"
        if ram < DEFAULT_INLINE_MIN_METAL_TOTAL_GIB:
            return False, f"Apple Silicon unified memory {ram:.0f} GiB < {DEFAULT_INLINE_MIN_METAL_TOTAL_GIB:.0f} GiB inline threshold"
        min_metal = DEFAULT_INLINE_MIN_METAL_FREE_MSA_GIB if use_msa else DEFAULT_INLINE_MIN_METAL_FREE_GIB
        headroom = live_metal_headroom_gib(env=env) if free_metal_gib is None else free_metal_gib
        if headroom is None or not math.isfinite(headroom):
            return False, "unable to query live Apple Silicon unified-memory headroom; deferring Mol-1 to catch-up"
        if headroom < min_metal:
            return False, f"only {headroom:.1f} GiB live Apple Silicon headroom (< {min_metal:.1f} GiB for {mode_label})"
        return True, f"single-worker Apple Silicon Metal with sufficient headroom ({headroom:.1f} GiB)"

    if dev == "cuda":
        min_gib = DEFAULT_INLINE_MIN_CUDA_FREE_MSA_GIB if use_msa else DEFAULT_INLINE_MIN_CUDA_FREE_GIB
        if free_cuda_gib is None:
            eff_gpu_id, valid = _resolve_device_cuda_gpu_id(device, gpu_id, env=env)
            free_gib = live_cuda_free_gib(eff_gpu_id, env=env) if valid else None
        else:
            free_gib = free_cuda_gib
        if free_gib is None or not math.isfinite(free_gib):
            return False, "unable to query live free CUDA VRAM; deferring Mol-1 to catch-up"
        if free_gib < min_gib:
            return False, f"only {free_gib:.1f} GiB live free CUDA VRAM (< {min_gib:.1f} GiB for {mode_label})"
        return True, f"single-worker CUDA with sufficient free VRAM ({free_gib:.1f} GiB)"

    return False, f"device {dev!r} is ineligible for inline Mol-1; deferring to catch-up"


__all__ = [
    "DEFAULT_INLINE_MIN_CUDA_FREE_GIB",
    "DEFAULT_INLINE_MIN_CUDA_FREE_MSA_GIB",
    "DEFAULT_INLINE_MIN_METAL_FREE_GIB",
    "DEFAULT_INLINE_MIN_METAL_FREE_MSA_GIB",
    "DEFAULT_INLINE_MIN_METAL_TOTAL_GIB",
    "detect_tpu_host",
    "live_cuda_free_gib",
    "live_metal_headroom_gib",
    "metal_memory_ceiling_gib",
    "metal_working_set_fraction",
    "process_phys_footprint_gib",
    "recommend_design_batch_size",
    "should_run_inline_mol1",
    "total_cuda_vram_gib",
    "total_system_memory_gib",
    "tpu_chip_isolation_env",
]
