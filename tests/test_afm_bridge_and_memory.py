from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from esmfold2_pipeline.esm_adapter import afm_bridge
from esmfold2_pipeline.runtime import (
    detect_tpu_host,
    live_cuda_free_gib,
    live_metal_headroom_gib,
    metal_memory_ceiling_gib,
    process_phys_footprint_gib,
    recommend_design_batch_size,
    resolve_kernel_backend,
    resolve_precision_policy,
    should_run_inline_mol1,
    total_cuda_vram_gib,
    tpu_chip_isolation_env,
)
from esmfold2_pipeline.runtime import memory as memory_mod


class _FakeModule:
    def __init__(self, name: str, **attrs: Any) -> None:
        self.name = name
        self.eval_called = 0
        for k, v in attrs.items():
            setattr(self, k, v)

    def eval(self) -> "_FakeModule":
        self.eval_called += 1
        return self


class _FakeFoldModel:
    def __init__(self, *, with_heads: bool = True) -> None:
        self.folding_trunk = _FakeModule("folding_trunk")
        self.confidence_head = _FakeModule("confidence_head", folding_trunk=_FakeModule("conf_trunk")) if with_heads else None
        self.structure_head = _FakeModule("structure_head", dit=_FakeModule("dit")) if with_heads else None
        self.backend_calls: list[str | None] = []

    def set_kernel_backend(self, backend: str | None) -> None:
        self.backend_calls.append(backend)


def _install_fake_ariax(
    monkeypatch: pytest.MonkeyPatch,
    *,
    version: str = "1.1.1",
    mps_autograd_supported: bool | None = None,
    convert_impl: Any | None = None,
    patch_result: Any | None = None,
) -> dict[str, Any]:
    calls: dict[str, Any] = {"convert": [], "patch_module": []}
    afm = types.ModuleType("ariax_formers")
    afm.__version__ = version
    afm_torch = types.ModuleType("ariax_formers.torch")
    if mps_autograd_supported is not None:
        afm_torch.MPS_AUTOGRAD_SUPPORTED = mps_autograd_supported  # type: ignore[attr-defined]
    afm_torch.convert = (  # type: ignore[attr-defined]
        convert_impl
        if convert_impl is not None
        else lambda mod, **kw: (
            calls["convert"].append((mod, kw))
            or types.SimpleNamespace(converted=[types.SimpleNamespace(path="", reason="ok")], rejected=[], reverted=[])
        )
    )
    afm_plugins = types.ModuleType("ariax_formers.plugins")
    afm_esmc = types.ModuleType("ariax_formers.plugins.esmc")
    afm_esmc.patch_module = lambda mod: (  # type: ignore[attr-defined]
        calls["patch_module"].append(mod)
        or (patch_result if patch_result is not None else types.SimpleNamespace(active=True, reason="patched"))
    )
    afm_core = types.ModuleType("ariax_formers.core")
    afm_contract = types.ModuleType("ariax_formers.core.contract")
    afm_contract.get_dispatch_stats = lambda: {  # type: ignore[attr-defined]
        "dispatches": {"esmc:hf_esmc_model:cuda": 2},
        "declines": {"esmfold2:trunk:test_decline": 1},
        "total_dispatches": 2,
        "total_declines": 1,
        "by_plugin": {},
    }
    for name, mod in (
        ("ariax_formers", afm),
        ("ariax_formers.torch", afm_torch),
        ("ariax_formers.plugins", afm_plugins),
        ("ariax_formers.plugins.esmc", afm_esmc),
        ("ariax_formers.core", afm_core),
        ("ariax_formers.core.contract", afm_contract),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    return calls


def _clear_ariax_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in list(sys.modules):
        if name == "ariax_formers" or name.startswith("ariax_formers."):
            monkeypatch.setitem(sys.modules, name, None)  # type: ignore[arg-type]


def test_precision_policy_and_kernel_backend_resolution() -> None:
    assert resolve_precision_policy("cuda:0", total_vram_gib=80.0, env={}).esmc_residency == "resident"
    assert resolve_precision_policy("cuda", total_vram_gib=24.0, env={}).esmc_residency == "staged"
    assert resolve_precision_policy("cuda", total_vram_gib=28.0, env={}).esmc_residency == "auto"
    override = resolve_precision_policy(
        "cuda", total_vram_gib=16.0, env={"ESMFOLD2_ESMC_RESIDENCY": "resident", "ESMFOLD2_ALLOW_FP8": "1"}
    )
    assert override.esmc_residency == "resident" and override.allow_fp8 is True

    assert resolve_precision_policy("mps", env={}).esmc_dtype == "fp32"
    mps_bf16 = resolve_precision_policy("mps", env={"ESMFOLD2_MPS_ESMC_DTYPE": "bf16", "ESMFOLD2_ALLOW_FP8": "1"})
    assert mps_bf16.esmc_dtype == "bf16" and mps_bf16.allow_fp8 is False
    with pytest.raises(ValueError, match="ESMFOLD2_MPS_ESMC_DTYPE"):
        resolve_precision_policy("mps", env={"ESMFOLD2_MPS_ESMC_DTYPE": "fp8"})
    cpu = resolve_precision_policy("cpu", env={"ESMFOLD2_ALLOW_FP8": "1"})
    assert cpu.esmc_dtype == "fp32" and cpu.allow_fp8 is False

    assert resolve_kernel_backend(None, device="cuda", ariax_available=True, cueq_available=True, env={}) == "ariax"
    assert resolve_kernel_backend("auto", device="cuda", ariax_available=True, cueq_available=True, env={}) == "ariax"
    assert resolve_kernel_backend(None, device="cuda", ariax_available=False, cueq_available=True, env={}) == "cuequivariance"
    assert resolve_kernel_backend("auto", device="mps", ariax_available=False, cueq_available=True, env={}) == "stock"
    assert resolve_kernel_backend(None, device="cuda", ariax_available=False, cueq_available=True, env={"ESMFOLD2_KERNEL_BACKEND": "stock"}) == "stock"
    assert resolve_kernel_backend(None, device="cuda", ariax_available=True, cueq_available=True, env={"AFM_DISABLE": "1"}) == "cuequivariance"
    assert resolve_kernel_backend("ariax", device="cuda", ariax_available=True, cueq_available=True, env={"AFM_DISABLE": "1"}) == "cuequivariance"
    with pytest.raises(RuntimeError, match="require_native_dispatch=True"):
        resolve_kernel_backend("ariax", device="cuda", ariax_available=False, env={}, require_native_dispatch=True)
    with pytest.raises(RuntimeError, match="AFM_DISABLE=1"):
        resolve_kernel_backend("ariax", device="cuda", ariax_available=True, env={"AFM_DISABLE": "1"}, require_native_dispatch=True)


def test_afm_bridge_convert_patch_telemetry_and_release_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _install_fake_ariax(monkeypatch, version="1.1.1")
    fold = _FakeFoldModel(with_heads=True)
    esmc_inner = _FakeModule("esmc_inner")
    report = afm_bridge.activate_esmfold2_acceleration(
        fold,
        esmc_model=_FakeModule("esmc_wrapper", esmc=esmc_inner),
        device="cuda",
        kernel_backend="auto",
        precision=resolve_precision_policy("cuda", total_vram_gib=80.0, env={}),
        verify=True,
        require_native=True,
        tape_budget_gib=4.0,
        env={},
    )
    assert report.active is True and report.backend == "ariax" and report.esmc_patched is True
    assert report.converted_modules == ("folding_trunk", "confidence_head.folding_trunk", "structure_head.dit")
    assert fold.backend_calls == [None] and fold.folding_trunk.eval_called == 1 and esmc_inner.eval_called == 1
    assert calls["patch_module"] == [esmc_inner]
    assert all(
        kw == {"mode": "exact", "verify": True, "allow_fp8": False, "vram_tape_budget_gb": 4.0, "compile_glue": False}
        for _m, kw in calls["convert"]
    )

    # Bare ESMC + MPS autograd flag
    calls2 = _install_fake_ariax(monkeypatch, version="1.2.0", mps_autograd_supported=True)
    bare_esmc = _FakeModule("bare_esmc")
    rep_mps = afm_bridge.activate_esmfold2_acceleration(
        _FakeFoldModel(with_heads=False), esmc_model=bare_esmc, device="mps", kernel_backend="ariax", env={}
    )
    assert rep_mps.active is True and rep_mps.mps_design_supported is True and calls2["patch_module"] == [bare_esmc]

    # HF ESMCModel exposes TransformerStack at esmc.transformer: fall through cleanly from esmc to esmc.transformer.
    calls3 = _install_fake_ariax(monkeypatch, version="1.1.1")
    esmc_transformer = _FakeModule("transformer")
    esmc_hf = _FakeModule("hf_esmc_model", transformer=esmc_transformer)
    sys.modules["ariax_formers.plugins.esmc"].patch_module = lambda mod: (  # type: ignore[attr-defined]
        calls3["patch_module"].append(mod)
        or (
            types.SimpleNamespace(active=True, reason="patched_esmc")
            if mod is esmc_transformer
            else types.SimpleNamespace(active=False, reason="structural_signature_mismatch")
        )
    )
    rep_hf = afm_bridge.activate_esmfold2_acceleration(
        _FakeFoldModel(with_heads=False), esmc_model=_FakeModule("wrapper", esmc=esmc_hf), device="cuda", kernel_backend="auto", require_native=True, env={}
    )
    assert rep_hf.active is True and rep_hf.esmc_patched is True and rep_hf.declines == {}
    assert calls3["patch_module"] == [esmc_hf, esmc_transformer] and esmc_transformer.eval_called == 1

    # Active Tier-2 auto-hooks are unpatched before Tier-1 convert() and before explicit stock opt-out.
    events: list[str] = []
    calls4 = _install_fake_ariax(
        monkeypatch,
        convert_impl=lambda mod, **kw: (
            events.append(f"convert:{mod.name}")
            or types.SimpleNamespace(converted=[types.SimpleNamespace(path="", reason="ok")], rejected=[], reverted=[])
        ),
    )

    class _FakePlugin:
        def __init__(self, name: str, active: bool) -> None:
            self.name = name
            self.active = active

        def unpatch(self) -> None:
            events.append(f"unpatch:{self.name}")
            self.active = False

    plugins_map = {"esmfold2": _FakePlugin("esmfold2", True), "esmc": _FakePlugin("esmc", True), "hf_esmfold": _FakePlugin("hf_esmfold", False)}
    sys.modules["ariax_formers.plugins"].get_plugin = lambda name: plugins_map[name]  # type: ignore[attr-defined]
    rep_t2 = afm_bridge.activate_esmfold2_acceleration(_FakeFoldModel(with_heads=False), device="cuda", env={})
    assert rep_t2.active is True and events[:3] == ["unpatch:esmfold2", "unpatch:esmc", "convert:folding_trunk"]
    assert any("unpatched active Tier-2" in n for n in rep_t2.notes)

    plugins_map["esmfold2"].active = True
    events.clear()
    rep_optout = afm_bridge.activate_esmfold2_acceleration(_FakeFoldModel(with_heads=False), device="cuda", kernel_backend="stock", env={})
    assert rep_optout.backend == "stock" and events == ["unpatch:esmfold2"] and calls4["convert"] == []

    assert afm_bridge.collect_afm_dispatch_telemetry()["total_dispatches"] == 2
    _clear_ariax_modules(monkeypatch)
    assert afm_bridge.collect_afm_dispatch_telemetry()["available"] is False

    emptied: list[str] = []
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True, empty_cache=lambda: emptied.append("cuda"))  # type: ignore[attr-defined]
    fake_torch.mps = types.SimpleNamespace(empty_cache=lambda: emptied.append("mps"))  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    afm_bridge.release_accelerator_memory("cuda:0")
    afm_bridge.release_accelerator_memory("mps")
    assert emptied == ["cuda", "mps"]


def test_afm_bridge_env_overrides_and_require_native_fail_loud(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    calls = _install_fake_ariax(monkeypatch)
    fold_env = _FakeFoldModel()
    with caplog.at_level("WARNING", logger=afm_bridge.__name__):
        rep_env = afm_bridge.activate_esmfold2_acceleration(
            fold_env, device="cuda", env={"ESMFOLD2_KERNEL_BACKEND": "stock"}
        )
    assert rep_env.backend == "stock" and rep_env.active is False and fold_env.backend_calls == [None] and calls["convert"] == []
    assert caplog.records == []  # explicit stock opt-out stays silent

    # Rejection on folding_trunk or inactive ESMC fails loud when require_native=True, and warns when require_native=False.
    _install_fake_ariax(
        monkeypatch,
        convert_impl=lambda mod, **kw: types.SimpleNamespace(
            converted=[], rejected=[types.SimpleNamespace(path="trunk", reason="unsupported")], reverted=[]
        ),
    )
    caplog.clear()
    with caplog.at_level("WARNING", logger=afm_bridge.__name__):
        rep_declined = afm_bridge.activate_esmfold2_acceleration(_FakeFoldModel(), device="cuda", kernel_backend="auto", require_native=False, env={})
    assert rep_declined.active is False and any("partial/inactive" in r.message for r in caplog.records)
    with pytest.raises(RuntimeError, match="folding_trunk"):
        afm_bridge.activate_esmfold2_acceleration(_FakeFoldModel(), device="cuda", kernel_backend="ariax", require_native=True, env={})

    _install_fake_ariax(monkeypatch, patch_result=types.SimpleNamespace(active=False, reason="mismatch"))
    with pytest.raises(RuntimeError, match="ESMC"):
        afm_bridge.activate_esmfold2_acceleration(
            _FakeFoldModel(), esmc_model=_FakeModule("esmc"), device="cuda", kernel_backend="ariax", require_native=True, env={}
        )

    # Missing ariax + missing cuequivariance: auto warns and fails open, AFM_DISABLE=1 stays silent, require_native fails loud.
    _clear_ariax_modules(monkeypatch)
    monkeypatch.setitem(sys.modules, "cuequivariance_torch", None)  # type: ignore[arg-type]
    caplog.clear()
    with caplog.at_level("WARNING", logger=afm_bridge.__name__):
        assert afm_bridge.activate_esmfold2_acceleration(_FakeFoldModel(), device="cuda", kernel_backend="auto", require_native=False, env={}).backend == "stock"
    assert any("falling back to 'stock'" in r.message for r in caplog.records)
    caplog.clear()
    with caplog.at_level("WARNING", logger=afm_bridge.__name__):
        assert afm_bridge.activate_esmfold2_acceleration(_FakeFoldModel(), device="cuda", kernel_backend="auto", require_native=False, env={"AFM_DISABLE": "1"}).backend == "stock"
    assert caplog.records == []
    for env_dict, match in (({}, "require_native=True"), ({"ESMFOLD2_KERNEL_BACKEND": "stock"}, "stock"), ({"AFM_DISABLE": "1"}, "AFM_DISABLE=1")):
        with pytest.raises(RuntimeError, match=match):
            afm_bridge.activate_esmfold2_acceleration(_FakeFoldModel(), device="cuda", require_native=True, env=env_dict)

    # Installed cuequivariance satisfies require_native when setter exists; fails without setter.
    monkeypatch.setitem(sys.modules, "cuequivariance_torch", types.ModuleType("cuequivariance_torch"))
    fold_cueq = _FakeFoldModel()
    caplog.clear()
    with caplog.at_level("WARNING", logger=afm_bridge.__name__):
        rep_cueq = afm_bridge.activate_esmfold2_acceleration(fold_cueq, device="cuda", require_native=True, env={})
    assert rep_cueq.backend == "cuequivariance" and fold_cueq.backend_calls == ["cuequivariance"]
    assert any("falling back to 'cuequivariance'" in r.message for r in caplog.records)
    with pytest.raises(RuntimeError, match="set_kernel_backend"):
        afm_bridge.activate_esmfold2_acceleration(types.SimpleNamespace(), device="cuda", require_native=True, env={})


def test_metal_tpu_and_batch_size_memory_policies(monkeypatch: pytest.MonkeyPatch) -> None:
    assert math.isclose(metal_memory_ceiling_gib(total_mem_gib=64.0, env={}), 48.0, abs_tol=1e-6)
    assert math.isclose(metal_memory_ceiling_gib(total_mem_gib=128.0, env={"METALJAX_MEM_BUDGET_MB": "65536"}), 64.0, abs_tol=1e-6)
    assert math.isclose(
        live_metal_headroom_gib(system_ram_gib=64.0, ceiling_gib=48.0, footprint_gib=20.0, available_ram_gib=30.0, env={}),
        14.0,
        abs_tol=1e-6,
    )
    assert memory_mod._parse_proc_status_kb("Name:\tpy\nVmRSS:\t2097152 kB\n", "VmRSS") == pytest.approx(2.0)

    # Batch size sizing rules (MPS / CUDA / pressure / opt-in)
    assert recommend_design_batch_size(device="mps", total_length=200, total_mem_gib=48.0) == 1
    assert recommend_design_batch_size(device="mps", total_length=256, total_mem_gib=64.0) == 2
    assert recommend_design_batch_size(device="mps", total_length=320, total_mem_gib=64.0) == 1
    assert recommend_design_batch_size(device="mps", total_length=256, total_mem_gib=128.0, opt_in_large_batch=True) == 4
    assert recommend_design_batch_size(device="mps", total_length=200, total_mem_gib=128.0, pressure_level=2) == 1
    assert recommend_design_batch_size(device="cuda", total_length=256, total_mem_gib=80.0, opt_in_large_batch=True) == 4
    assert recommend_design_batch_size(device="cpu", total_length=100, total_mem_gib=256.0) == 1

    # Inline Mol-1 gating (TPU VFIO, multi-worker, CUDA 9/18 GiB, Metal >=64 GiB + headroom)
    assert should_run_inline_mol1(device="tpu", use_msa=False, inline_mode="always", free_cuda_gib=80.0)[0] is False
    assert should_run_inline_mol1(device="cuda", use_msa=False, worker_count=2, free_cuda_gib=40.0)[0] is False
    assert should_run_inline_mol1(device="cuda", use_msa=False, free_cuda_gib=8.9)[0] is False
    assert should_run_inline_mol1(device="cuda", use_msa=False, free_cuda_gib=9.0)[0] is True
    assert should_run_inline_mol1(device="cuda", use_msa=True, free_cuda_gib=17.9)[0] is False
    assert should_run_inline_mol1(device="cuda", use_msa=True, free_cuda_gib=18.0)[0] is True
    assert should_run_inline_mol1(device="mps", use_msa=False, system_ram_gib=48.0, free_metal_gib=20.0)[0] is False
    assert should_run_inline_mol1(device="mps", use_msa=True, system_ram_gib=64.0, free_metal_gib=18.0)[0] is True

    assert tpu_chip_isolation_env(3) == {
        "TPU_VISIBLE_CHIPS": "3",
        "TPU_CHIPS_PER_HOST_BOUNDS": "1,1,1",
        "TPU_HOST_BOUNDS": "1,1,1",
    }
    with pytest.raises(ValueError):
        tpu_chip_isolation_env(-1)
    assert detect_tpu_host(env={"PJRT_DEVICE": "TPU"}) is True and detect_tpu_host(env={}) is False

    fp = process_phys_footprint_gib()
    if sys.platform == "darwin" or Path("/proc/self/status").exists():
        assert fp is not None and fp > 0.0


def test_cuda_ordinal_and_visible_devices_preserved_in_memory_probes(monkeypatch: pytest.MonkeyPatch) -> None:
    gib = float(1 << 30)
    queried: list[int | None] = []

    def _mem_get_info(*args: Any) -> tuple[int, int]:
        idx = args[0] if args else None
        queried.append(idx)
        return (int(20 * gib), int(80 * gib)) if idx in (None, 0) else (int(4 * gib), int(24 * gib))

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True, mem_get_info=_mem_get_info)  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert live_cuda_free_gib("-1", env={}) is None
    assert should_run_inline_mol1(device="cuda:0", use_msa=False, env={})[0] is True and queried[-1] == 0
    assert should_run_inline_mol1(device="cuda:1", use_msa=False, env={})[0] is False and queried[-1] == 1
    assert recommend_design_batch_size(device="cuda:0", total_length=256, env={}) == 2 and queried[-1] == 0
    assert recommend_design_batch_size(device="cuda:1", total_length=256, env={}) == 1 and queried[-1] == 1

    # nvidia-smi fallback aligns logical cuda:1 to physical GPU 3 under CUDA_VISIBLE_DEVICES=2,3 and fails closed OOB.
    monkeypatch.setitem(sys.modules, "torch", None)  # type: ignore[arg-type]
    monkeypatch.setattr(
        memory_mod,
        "_query_nvidia_smi_rows",
        lambda fields, timeout=10.0: [
            ["0", "GPU-0", "20480" if "free" in fields else "81920"],
            ["1", "GPU-1", "1024" if "free" in fields else "16384"],
            ["2", "GPU-2", "2048" if "free" in fields else "16384"],
            ["3", "GPU-3", "16384" if "free" in fields else "81920"],
        ],
    )
    assert live_cuda_free_gib("GPU-3", env={}) == pytest.approx(16.0)
    assert total_cuda_vram_gib("3", env={}) == pytest.approx(80.0)
    assert live_cuda_free_gib("1", env={"CUDA_VISIBLE_DEVICES": "2,3"}) == pytest.approx(16.0)
    assert should_run_inline_mol1(device="cuda:1", use_msa=False, env={"CUDA_VISIBLE_DEVICES": "2,3"})[0] is True
    assert should_run_inline_mol1(device="cuda:1", use_msa=False, env={"CUDA_VISIBLE_DEVICES": "2"})[0] is False
    assert recommend_design_batch_size(device="cuda:1", total_length=256, env={"CUDA_VISIBLE_DEVICES": "2,3"}) == 2
