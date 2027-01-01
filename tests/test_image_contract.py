from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy" / "image"


@pytest.mark.parametrize(
    "script_relpath",
    [
        "install.sh",
        "install-macos.sh",
        "scripts/install_mol1.sh",
        "deploy/image/bootstrap-image.sh",
        "deploy/image/qualify-image.sh",
    ],
)
def test_shell_scripts_are_valid_bash(script_relpath: str) -> None:
    result = subprocess.run(
        ["bash", "-n", str(ROOT / script_relpath)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_installers_default_to_mol1_and_ariax_with_protenix_opt_in() -> None:
    linux = (ROOT / "install.sh").read_text()
    for tok in (
        'INSTALL_ARIAX_FORMERS="${ESMFOLD2_INSTALL_ARIAX_FORMERS:-1}"',
        'DEFAULT_ARIAX_FORMERS_SOURCE="git+https://github.com/cytokineking/ariax-formers.git"',
        'INSTALL_MOL1="${ESMFOLD2_INSTALL_MOL1:-1}"',
        '"$SCRIPT_DIR/scripts/install_mol1.sh"',
        "--skip-mol1-weights|--no-mol1-weights)",
        'INSTALL_PROTENIX="${ESMFOLD2_INSTALL_PROTENIX:-0}"',
        "--with-protenix)",
        'INSTALL_HMMER="$INSTALL_PROTENIX"',
        "git+https://github.com/cytokineking/Protenix.git@bce9578697fa4d19154f2dceec996ea272f76b7f",
    ):
        assert tok in linux

    macos = (ROOT / "install-macos.sh").read_text()
    for tok in (
        'install_ariax_formers="${ESMFOLD2_INSTALL_ARIAX_FORMERS:-1}"',
        'install_mol1="${ESMFOLD2_INSTALL_MOL1:-1}"',
        '"$source_dir/scripts/install_mol1.sh"',
        "scripts/install-macos-protenix.sh",
    ):
        assert tok in macos


def test_installer_pins_qualified_esm_runtime() -> None:
    script = (ROOT / "install.sh").read_text()

    assert "ba4d7124864eed323a93bf3cfefcd958f573b75a" in script
    assert "ef32577f55da19a4989cd7b22e004dc43a4998cb" in script
    assert "github.com/EvolutionaryScale/transformers.git" in script
    assert '--overrides "$TRANSFORMERS_OVERRIDE"' in script
    assert 'uv pip install --reinstall "$TRANSFORMERS_SOURCE"' in script


def test_bootstrap_records_sanitized_reproducibility_evidence() -> None:
    script = (DEPLOY / "bootstrap-image.sh").read_text()

    assert "map({name,version}) | sort_by(.name)" in script
    assert "editable_project_location" not in script
    assert "esmfold2-pipeline-sbom.json" in script
    assert "esmfold2-os-packages.txt" in script
    assert "esmfold2-models.sha256" in script
    assert 'INSTALL_PROTENIX="${ESMFOLD2_IMAGE_INSTALL_PROTENIX:-0}"' in script
    assert 'INSTALL_MOL1="${ESMFOLD2_IMAGE_INSTALL_MOL1:-1}"' in script
    assert "ariax_formers_version" in script
    assert "mol1_weights_sha256" in script
    assert "mol1_installed" in script
    assert "protenix_installed" in script
    assert "protenix_checkpoint_sha256" in script
    assert "protenix_cuda_runtime" in script
    assert "protenix_cuequivariance_version" in script
    assert "--with-protenix" in script
    assert "--mol1-weights-dir" in script
    assert "--mol1-archs" in script
    assert 'check-mol1' in script
    assert 'CUDA_VERSION="${ESMFOLD2_IMAGE_CUDA_VERSION:-12.8}"' in script
    assert 'EXPECTED_TORCH_BACKEND="cu130"' in script
    assert 'EXPECTED_ACCELERATOR_BACKEND="cu13"' in script
    assert "CUDA 13 removes offline compilation support for pre-Ampere targets" in script
    assert '--argjson cuda_arch_targets "${CUDA_ARCH_TARGETS_JSON}"' in script
    assert '22.04) CUDA_REPOSITORY_DISTRO="ubuntu2204"' in script
    assert '24.04) CUDA_REPOSITORY_DISTRO="ubuntu2404"' in script
    assert "repos/${CUDA_REPOSITORY_DISTRO}/x86_64" in script
    assert 'STALE_CUDA_PACKAGE_SUFFIX="12-8"' in script
    assert 'rm -rf "/usr/local/cuda-${STALE_CUDA_VERSION}"' in script
    assert '"cuda-nvcc-${CUDA_PACKAGE_SUFFIX}"' in script
    assert '"cuda-cuobjdump-${CUDA_PACKAGE_SUFFIX}"' in script
    assert '[[ ! -x "${CUDA_TOOLKIT_ROOT}/bin/cuobjdump" ]]' in script
    assert 'ESMFOLD2_TORCH_BACKEND="${TORCH_BACKEND}"' in script
    assert "torch_backend" in script
    assert "accelerator_backend" in script
    assert "model_manifest_sha256" in script
    assert "uv_lock_sha256" in script
    assert '--argjson models_preloaded "${models_preloaded_json}"' in script
    assert "models_preloaded:$models_preloaded" in script
    assert 'DECLARED_DISK_GB="${ESMFOLD2_IMAGE_DISK_GB:-}"' in script
    assert 'MINIMUM_ROOT_GB="${ESMFOLD2_IMAGE_MIN_ROOT_GB:-}"' in script
    assert 'utilities_json=\'["cuobjdump","curl"' in script
    assert 'hf_hub_download(repo_id="biohub/ESMFold2", filename="ccd.pkl")' in script
    assert 'test -s "${ccd_path}"' in script
    assert script.index('hf_hub_download(repo_id="biohub/ESMFold2"') < script.index(
        "export HF_HUB_OFFLINE=1"
    )
    assert script.index('hf_hub_download(repo_id="biohub/ESMFold2"') < script.index(
        'find "${hf_cache_root}/hub"'
    )


def test_hosted_image_worker_environment_is_offline_after_preload() -> None:
    script = (DEPLOY / "bootstrap-image.sh").read_text()
    installer = (ROOT / "install.sh").read_text()

    install_index = script.index("./install.sh")
    offline_index = script.index("export HF_HUB_OFFLINE=1")
    assert offline_index > install_index
    assert "export TRANSFORMERS_OFFLINE=1" in script
    assert "export HF_HUB_OFFLINE=1" not in installer
    assert "export TRANSFORMERS_OFFLINE=1" not in installer


def test_full_qualification_verifies_evidence_models_mol1_and_optional_protenix() -> None:
    script = (DEPLOY / "qualify-image.sh").read_text()

    assert 'sha256sum --quiet -c "${model_manifest}"' in script
    assert 'cmp "${os_packages}"' in script
    assert "actual_cuda_compiler" in script
    assert '.torch_backend == "cu128" or .torch_backend == "cu130"' in script
    assert '.accelerator_backend == "cu12" or .accelerator_backend == "cu13"' in script
    assert 'expected = f"cuequivariance-ops-torch-{sys.argv[1]}"' in script
    assert 'for accelerator_python in "${accelerator_pythons[@]}"; do' in script
    assert 'accelerator_pythons+=("${PROTENIX_PYTHON}")' in script
    assert "test ! -e /usr/local/cuda-12.8" in script
    assert "test ! -e /usr/local/cuda-13.0" in script
    assert "done < <(jq -r '.models_preloaded[]'" in script
    assert "miniprotein.yaml vhh.yaml scfv.yaml" in script

    # Mol-1 + ariax-formers verification.
    assert "ariax_formers_version" in script
    assert "mol1_weights_sha256" in script
    assert '"${CF_AF3_BIN}" --help' in script
    assert "esmfold2_pipeline.validation.mol1_tpu" in script
    assert '"${executable}" check-mol1' in script
    assert 'smoke_validator="mol-1"' in script

    # Protenix checks gated cleanly on protenix_installed.
    assert 'if [[ "${protenix_installed}" == "true" ]]; then' in script
    assert ".cuda_runtime == .protenix_cuda_runtime" in script
    assert "PROTENIX_EXTENSION_CUDART" in script
    assert '"${protenix_site_packages}/protenix/model/layer_norm"' in script
    assert "/etc/esmfold2-pipeline/esmfold2-pipeline-qualification.json" in script
    assert "grep -q 'sm_100'" in script
    assert "grep -q 'sm_120'" in script
    assert "package_inventory_verified:true" in script
    assert "model_inventory_verified:true" in script
    assert "ariax_formers_verified:$ariax_formers_verified" in script
    assert "mol1_verified:$mol1_verified" in script
    assert "protenix_verified:$protenix_verified" in script
    assert "remote_round_trip:$remote_qualified" in script
    assert "from esm.models.esmfold2.conformers import load_ccd" in script
    assert "cached ESMFold2 CCD is empty" in script
    assert script.index("from esm.models.esmfold2.conformers import load_ccd") < script.index(
        '"${executable}" plan-gpu-smoke'
    )
    assert 'importlib.metadata.version("transformers")' in script
    assert "ba4d7124864eed323a93bf3cfefcd958f573b75a" in script
    assert "offset-seqres.pdb" in script


def test_qualify_image_manifest_jq_filter_accepts_valid_and_rejects_malformed() -> None:
    jq_bin = shutil.which("jq")
    if jq_bin is None:
        pytest.skip("jq is not installed on PATH")
    match = re.search(r"jq -e '([^']+)' \"\$\{image_manifest\}\"", (DEPLOY / "qualify-image.sh").read_text())
    assert match is not None
    jq_filter = match.group(1)

    sha = "a" * 64
    base = {
        "schema_version": 2, "models_preloaded": ["fast-cutoff2025", "cutoff2025"],
        "declared_disk_gb": None, "minimum_root_gb": 100, "torch_backend": "cu128",
        "accelerator_backend": "cu12", "cuda_compiler": "12.8", "cuda_runtime": "12.8",
        "cuequivariance_version": "0.10.0", "mol1_installed": False, "mol1_weights_sha256": None,
        "protenix_installed": False, "protenix_checkpoint_sha256": None,
        "protenix_cuda_runtime": None, "protenix_cuequivariance_version": None,
        "model_file_count": 2, "model_bytes": 1024,
    }
    px_ok = {"protenix_installed": True, "protenix_checkpoint_sha256": sha, "protenix_cuda_runtime": "12.8", "protenix_cuequivariance_version": "0.10.0"}
    for overrides in (
        {"mol1_installed": True, "mol1_weights_sha256": sha},
        px_ok,
        {"mol1_installed": True, "mol1_weights_sha256": sha, **px_ok},
        {},
    ):
        res = subprocess.run([jq_bin, "-e", jq_filter], input=json.dumps({**base, **overrides}), capture_output=True, text=True, check=False)
        assert res.returncode == 0, res.stderr

    for overrides in (
        {"mol1_installed": True, "mol1_weights_sha256": None},
        {"mol1_installed": True, "mol1_weights_sha256": "short"},
        {**px_ok, "protenix_cuda_runtime": "13.0"},
        {**px_ok, "protenix_cuequivariance_version": "0.9.0"},
        {"schema_version": 1},
    ):
        res = subprocess.run([jq_bin, "-e", jq_filter], input=json.dumps({**base, **overrides}), capture_output=True, text=True, check=False)
        assert res.returncode != 0


def test_installer_skip_mol1_weights_skips_check_mol1_and_checks_binary(tmp_path: Path) -> None:
    match = re.search(
        r'  if \[\[ "\$INSTALL_MOL1" -eq 1 \]\]; then\n    export CF_AF3_BIN="\$MOL1_BIN".*?\n  fi',
        (ROOT / "install.sh").read_text(),
        flags=re.DOTALL,
    )
    assert match is not None
    block = match.group(0)
    stub = tmp_path / "bin"
    stub.mkdir()
    for name, body in (
        ("uv", '#!/usr/bin/env bash\necho "uv: $*" >&2\nexit 99\n'),
        ("cf-ok", '#!/usr/bin/env bash\n[[ "${1:-}" == "--help" ]] && echo "--model"\n'),
        ("cf-bad", "#!/usr/bin/env bash\nexit 2\n"),
    ):
        p = stub / name
        p.write_text(body)
        p.chmod(0o755)

    def _run(fetch: int, bin_path: Path):
        harness = (
            f"set -Eeuo pipefail\nlog() {{ echo \"$*\"; }}\ndie() {{ echo \"$*\" >&2; exit 1; }}\n"
            f"PATH={str(stub)!r}:$PATH\nINSTALL_MOL1=1\nFETCH_MOL1_WEIGHTS={fetch}\n"
            f"MOL1_BIN={str(bin_path)!r}\nMOL1_EFFECTIVE_WEIGHTS_DIR={str(tmp_path / 'w')!r}\n{block}\n"
        )
        return subprocess.run(["bash", "-c", harness], capture_output=True, text=True, check=False)

    assert _run(0, stub / "cf-ok").returncode == 0
    assert _run(0, stub / "cf-bad").returncode != 0
    assert _run(0, tmp_path / "missing").returncode != 0
    res_with = _run(1, stub / "cf-ok")
    assert res_with.returncode == 99 and "check-mol1" in res_with.stderr


def test_benchmark_design_phases_smoke_and_canonical_target_binder_layout(tmp_path: Path) -> None:
    import torch

    json_out = tmp_path / "bench.json"
    env = {**os.environ, "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "benchmark_design_phases.py"), "--mode", "synthetic", "--device", "cpu", "--steps", "3", "--warmup", "1", "--trials", "1", "--json-out", str(json_out)],
        capture_output=True, text=True, env=env, timeout=30, check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "Parity-before-timing PASSED" in proc.stdout and "parity_passed" in json_out.read_text()

    spec = importlib.util.spec_from_file_location("benchmark_design_phases", ROOT / "scripts" / "benchmark_design_phases.py")
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    sys.modules["benchmark_design_phases"] = bench
    try:
        spec.loader.exec_module(bench)
        bench.clear_plm_static_context_cache()
        t_len, b_len = 12, 6
        state = bench._build_synthetic_state(torch, device_str="cpu", dtype_name="fp32", target_len=t_len, binder_len=b_len, batch_size=2, steps=2)
        assert not bool(state.chain_mask[:t_len].any()) and bool(state.chain_mask[t_len:].all())
        bias = bench._compute_template_bias_tensor(torch, state)
        assert float(bias[:, :t_len, :t_len, :].abs().max()) > 0.0 and float(bias[:, t_len:, :, :].abs().max()) == 0.0
        passed, max_abs = bench._run_parity_check(torch, state, dtype_name="fp32")
        assert passed and max(max_abs.values()) < 1e-5

        torch.manual_seed(123)
        logits = torch.randn((2, b_len, 20), requires_grad=True)
        _, cap = bench._run_step(torch, state, logits, torch.optim.Adam([logits], lr=1e-2), step_idx=0, optimized=True, template_cache=bench.TemplateBiasCache(max_entries=4), target_esmc_cache={}, capture_outputs=True)
        assert cap is not None and cap["target_repr_has_grad"] is False and float(cap["binder_repr_grad"].abs().max()) > 0.0
        hs_g = cap["hotspot_distogram_grad"]
        assert float(hs_g[:, t_len:, :, :].abs().max()) == 0.0 and float(hs_g[:, list(state.hotspot_indices), t_len:, :].abs().max()) > 0.0
    finally:
        sys.modules.pop("benchmark_design_phases", None)
