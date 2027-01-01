from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import platform
import shlex
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

import numpy as np

from esmfold2_pipeline.artifact_layout import (
    VALIDATION_PASSING_DIR,
    VALIDATION_REJECTED_DIR,
    VALIDATION_STAGING_DIR,
    validator_dir,
    validator_msa_cache_dir,
    validator_slug,
    validator_structure_status_dir,
)
from esmfold2_pipeline.artifacts import write_bytes_atomic, write_json_atomic
from esmfold2_pipeline.db import CampaignStore, ValidationClaim, ValidationLeaseLostError, initialize_database
from esmfold2_pipeline.runtime.memory import detect_tpu_host, tpu_chip_isolation_env
from esmfold2_pipeline.validation.hotspots import score_validation_hotspots, validation_hotspot_context
from esmfold2_pipeline.validation.logical_scoring import (
    LOGICAL_IPSAE_AGGREGATION,
    LOGICAL_IPTM_AGGREGATION,
    LOGICAL_METRIC_SCOPE,
    logical_cross_role_tm_score,
    logical_ipsae_from_pae,
    logical_role_masks,
)
from esmfold2_pipeline.validation.mol1_inputs import (
    CHAIN_LETTERS,
    DEFAULT_COLABFOLD_MSA_SERVER,
    Mol1JobSpec,
    Mol1MsaConfig,
    build_mol1_af3_json,
    build_mol1_job_spec,
    resolve_mol1_target_msas,
)
from esmfold2_pipeline.validation.pose import (
    DEFAULT_MAX_EPITOPE_RMSD,
    DEFAULT_MAX_IB_RMSD,
    DEFAULT_MIN_FNAT,
    POSE_GATE_SCHEMA,
    InterfacePoseMetrics,
    evaluate_interface_pose,
    read_structure_chains,
)
from esmfold2_pipeline.validation.target_sequences import effective_target_sequences

DEFAULT_MOL1_MODEL = "mol-1"
DEFAULT_MOL1_SEEDS = (101,)
DEFAULT_MOL1_SAMPLES = 5
DEFAULT_MOL1_RECYCLES = 19
DEFAULT_MOL1_STEPS = 200
DEFAULT_MOL1_TIMEOUT_SECONDS = 900
DEFAULT_MOL1_WEIGHTS_FILENAME = "mol1.int8.bin.zst"
_REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Mol1RunnerConfig:
    model_name: str = DEFAULT_MOL1_MODEL
    validation_config_hash: str | None = None
    cf_af3_binary: Path | str | None = None
    weights_dir: Path | str | None = None
    scratch_root: Path | None = None
    keep_debug: bool = False
    seeds: tuple[int, ...] = DEFAULT_MOL1_SEEDS
    samples: int = DEFAULT_MOL1_SAMPLES
    recycles: int = DEFAULT_MOL1_RECYCLES
    steps: int = DEFAULT_MOL1_STEPS
    no_fp8: bool = False
    use_msa: bool = True
    msa_server_url: str = DEFAULT_COLABFOLD_MSA_SERVER
    target_msa_dir: Path | None = None
    target_msa_map_csv: Path | None = None
    msa_cache_root: Path | None = None
    use_template: bool = True
    use_target_template: bool = True
    use_binder_template: bool = True
    pose_gate_enabled: bool = True
    max_ib_rmsd: float = DEFAULT_MAX_IB_RMSD
    max_epitope_rmsd: float = DEFAULT_MAX_EPITOPE_RMSD
    min_fnat: float = DEFAULT_MIN_FNAT
    min_validation_iptm: float | None = None
    min_validation_ipsae: float | None = None
    ipsae_pae_cutoff: float = 15.0
    validation_hotspot_cutoff_angstrom: float | None = None
    require_complete_samples: bool = True
    memory_gb: int | None = None
    batch_size: int = 1
    max_tasks: int | None = None
    timeout_seconds: int = DEFAULT_MOL1_TIMEOUT_SECONDS
    heartbeat_interval_seconds: float = 30.0
    expected_weights_sha256: str | None = None
    env: dict[str, str] | None = None

    def __post_init__(self) -> None:
        if not self.model_name:
            raise ValueError("model_name must be non-empty")
        if self.validation_config_hash is not None and not self.validation_config_hash.strip():
            raise ValueError("validation_config_hash must be non-empty when provided")
        if not self.seeds or any(s < 0 for s in self.seeds):
            raise ValueError("Mol-1 requires non-empty non-negative seeds")
        if self.samples <= 0 or self.recycles < 0 or self.steps <= 0:
            raise ValueError("samples/steps must be positive and recycles non-negative")
        if (self.pose_gate_enabled and self.max_ib_rmsd <= 0) or self.max_epitope_rmsd <= 0:
            raise ValueError("max_ib_rmsd (when enabled) and max_epitope_rmsd must be positive")
        if not (0.0 <= self.min_fnat <= 1.0):
            raise ValueError("min_fnat must be within [0, 1]")
        if self.min_validation_ipsae is not None and self.min_validation_ipsae < 0:
            raise ValueError("min_validation_ipsae must be non-negative")
        if self.ipsae_pae_cutoff <= 0 or (self.validation_hotspot_cutoff_angstrom is not None and self.validation_hotspot_cutoff_angstrom <= 0):
            raise ValueError("cutoffs must be positive")
        if (self.memory_gb is not None and self.memory_gb <= 0) or self.batch_size <= 0 or (self.max_tasks is not None and self.max_tasks < 0):
            raise ValueError("invalid memory_gb, batch_size, or max_tasks")
        if self.timeout_seconds <= 0 or self.heartbeat_interval_seconds <= 0:
            raise ValueError("timeout_seconds and heartbeat_interval_seconds must be positive")
        if self.target_msa_dir is not None and self.target_msa_map_csv is not None:
            raise ValueError("use target_msa_dir or target_msa_map_csv, not both")

    def msa_config(self, *, campaign_dir: Path | None = None) -> Mol1MsaConfig:
        cache_dir = self.msa_cache_root or (campaign_dir / validator_msa_cache_dir(self.model_name) if campaign_dir is not None else None)
        return Mol1MsaConfig(
            enabled=bool(self.use_msa or self.target_msa_dir or self.target_msa_map_csv),
            offline=not self.use_msa, server_url=self.msa_server_url, cache_dir=cache_dir,
            target_msa_dir=self.target_msa_dir, target_msa_map_csv=self.target_msa_map_csv,
        )


@dataclass(frozen=True)
class Mol1EnvCheck:
    ok: bool
    checks: dict[str, Any]
    errors: list[str]

    def to_json(self) -> str:
        return json.dumps({"ok": self.ok, "checks": self.checks, "errors": self.errors}, indent=2, sort_keys=True)


@dataclass(frozen=True)
class Mol1TaskInput:
    validation_id: str
    candidate_id: str
    model_name: str
    selection_rank: int | None
    designed_sequence: str
    target_sequences: tuple[str, ...]
    target_labels: tuple[str, ...]
    seed: int
    binder_scaffold: str | None = None
    framework: str | None = None
    framework_source: str | None = None
    custom_framework_cif: str | None = None
    cdr_indices: Any = None
    cyclize_peptide: bool = False
    reference_structure_path: str | None = None
    ref_target_chains: tuple[str, ...] = ()
    ref_binder_chain: str = "A"
    validation_config_hash: str = ""
    needs_config_suffix: bool = False

    @property
    def sample_name(self) -> str:
        return f"{_safe_identifier(self.validation_id, max_len=110)}_mol1"

    @property
    def chain_role_map(self) -> dict[str, list[str]]:
        n_t = len(self.target_sequences)
        return {"target": list(CHAIN_LETTERS[:n_t]), "binder": [CHAIN_LETTERS[n_t]]}


@dataclass(frozen=True)
class Mol1StructureResult:
    validation_id: str
    candidate_id: str
    structure_id: str
    seed: int
    sample_rank: int
    status: str  # passing | rejected
    cif_path: Path
    metrics: dict[str, Any]


@dataclass(frozen=True)
class Mol1ValidationRunResult:
    completed_tasks: int
    recorded_structures: int
    failed_tasks: int
    skipped_tasks: int
    retryable_failed_attempts: int
    skipped_no_pending: bool


def resolve_cf_af3_binary(explicit: str | Path | None = None) -> Path | None:
    cands = [
        explicit, os.environ.get("CF_AF3_BIN", ""),
        _REPO_ROOT / ".esmfold2-tools" / "cf-af3", Path(sys.prefix) / "tools" / "cf-af3",
        shutil.which("cf-af3"), "/opt/colabfold-cuda/cf-af3", "/opt/colabfold-metal/cf-af3",
    ]
    for raw in cands:
        if (text := str(raw or "").strip()):
            p = Path(text).expanduser()
            if p.is_file() and os.access(p, os.X_OK):
                return p.resolve()
    return None


def resolve_mol1_weights_dir(explicit: str | Path | None = None) -> Path:
    for raw in (explicit, os.environ.get("LOCALFOLD_WEIGHTS_DIR")):
        if (text := str(raw or "").strip()):
            return Path(text).expanduser().resolve()
    return (Path.home() / ".cache" / "localfold" / "af3am-mol1").resolve()


def _find_weights_file(weights_dir: Path) -> Path | None:
    return next((c for c in (weights_dir / DEFAULT_MOL1_WEIGHTS_FILENAME, weights_dir / "af3am-mol1" / DEFAULT_MOL1_WEIGHTS_FILENAME) if c.is_file()), None)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _detect_expected_sha256_from_manifest(weights_dir: Path, filename: str) -> str | None:
    if (mj := weights_dir / "manifest.json").is_file():
        try:
            payload = json.loads(mj.read_text(encoding="utf-8"))
            if isinstance(payload, dict):
                files = payload["files"] if isinstance(payload.get("files"), dict) else payload
                entry = files.get(filename)
                if isinstance(entry, str) and len(entry.strip()) == 64:
                    return entry.strip().lower()
                if isinstance(entry, dict) and isinstance(entry.get("sha256"), str):
                    return entry["sha256"].strip().lower()
        except (OSError, ValueError):
            pass
    if (ss := weights_dir / "SHA256SUMS").is_file():
        try:
            for line in ss.read_text(encoding="utf-8").splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and os.path.basename(parts[-1]) == filename and len(parts[0]) == 64:
                    return parts[0].lower()
        except OSError:
            pass
    return None


def _detect_devices(gpu_id: str | None = None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "platform": platform.system(), "machine": platform.machine(), "requested_gpu_id": gpu_id,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "metal_available": platform.system() == "Darwin" and platform.machine() == "arm64",
        "tpu_detected": detect_tpu_host() or any(
            v.read_text(encoding="utf-8").strip() == "0x1ae0"
            for v in Path("/sys/class/vfio-dev").glob("vfio*/device/vendor")
            if v.is_file()
        ),
        "tpu_module_available": importlib.util.find_spec("esmfold2_pipeline.validation.mol1_tpu") is not None,
    }
    if nsmi := shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run([nsmi, "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=5, check=False)
            if proc.returncode == 0:
                info["cuda_gpus"] = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        except (OSError, subprocess.SubprocessError):
            pass
    return info


def check_mol1_environment(
    *, cf_af3_binary: str | Path | None = None, weights_dir: str | Path | None = None,
    expected_sha256: str | None = None, verify_sha256: bool = False, gpu_id: str | None = None,
) -> Mol1EnvCheck:
    checks: dict[str, Any] = {}
    errors: list[str] = []
    binary = resolve_cf_af3_binary(cf_af3_binary)
    checks["cf_af3_binary"] = str(binary) if binary is not None else None
    if binary is None:
        errors.append("cf-af3 binary not found. Install via `bash scripts/install_mol1.sh` or set CF_AF3_BIN.")
    else:
        try:
            probe = subprocess.run([str(binary), "--help"], capture_output=True, text=True, timeout=15, check=False)
            ok = probe.returncode == 0 and "--model" in f"{probe.stdout or ''}\n{probe.stderr or ''}"
            checks["binary_help_ok"] = ok
            if not ok:
                errors.append(f"cf-af3 binary at {binary} failed `--help` check (expected exit 0 and `--model`).")
        except (OSError, subprocess.SubprocessError) as exc:
            checks["binary_help_ok"] = False
            errors.append(f"cf-af3 binary at {binary} could not execute `--help`: {exc}")

    wdir = resolve_mol1_weights_dir(weights_dir)
    wfile = _find_weights_file(wdir)
    checks["weights_dir"] = str(wdir)
    checks["weights_file"] = str(wfile) if wfile is not None else None
    if wfile is None:
        errors.append(f"Mol-1 weights file {DEFAULT_MOL1_WEIGHTS_FILENAME} not found under {wdir}.")
    else:
        expected = expected_sha256.strip().lower() if expected_sha256 else _detect_expected_sha256_from_manifest(wfile.parent, wfile.name)
        checks["expected_weights_sha256"] = expected
        if verify_sha256 or expected_sha256:
            actual = _sha256_file(wfile)
            checks["actual_weights_sha256"] = actual
            if expected and actual != expected:
                errors.append(f"Mol-1 weights SHA-256 mismatch for {wfile}: expected {expected}, got {actual}")
    checks["device"] = _detect_devices(gpu_id)
    return Mol1EnvCheck(ok=not errors, checks=checks, errors=errors)


def build_cf_af3_command(
    binary: str | Path, *, out_path: str | Path | None = None, sequences: Sequence[str] = (),
    job_json_path: str | Path | None = None, batch_file: str | Path | None = None, template_arg: str = "",
    a3m_paths: Sequence[str | Path] = (), recycles: int = DEFAULT_MOL1_RECYCLES, samples: int = DEFAULT_MOL1_SAMPLES,
    steps: int = DEFAULT_MOL1_STEPS, seed: int = DEFAULT_MOL1_SEEDS[0], no_fp8: bool = False,
    weights_dir: str | Path | None = None, memory_gb: int | None = None,
) -> list[str]:
    cmd = [str(binary), "--model=mol1", f"--recycles={int(recycles)}", f"--samples={int(samples)}", f"--steps={int(steps)}"]
    if batch_file is not None:
        cmd.append(f"--batch={batch_file}")
    else:
        if out_path is None:
            raise ValueError("out_path is required when batch_file is not specified")
        cmd.append(f"--out={out_path}")
        if job_json_path is not None:
            cmd.append(f"--job={job_json_path}")
            if template_arg:
                cmd.append(f"--template={template_arg}")
        else:
            if not sequences:
                raise ValueError("sequences or job_json_path is required for cf-af3 command")
            cmd.extend([f"--sequence={':'.join(sequences)}", f"--seed={int(seed)}"])
            if template_arg:
                cmd.append(f"--template={template_arg}")
            if a3m_paths:
                cmd.append(f"--a3m={','.join(str(p) for p in a3m_paths)}")
    if no_fp8:
        cmd.append("--no-fp8")
    if weights_dir is not None and str(weights_dir).strip():
        cmd.append(f"--weights-dir={weights_dir}")
    if memory_gb is not None and int(memory_gb) > 0:
        cmd.append(f"--memory={int(memory_gb)}")
    return cmd


def _finite_float(value: Any) -> float | None:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _normalize_plddt(value: float | None) -> float | None:
    return None if (value is None or not math.isfinite(value)) else (value / 100.0 if value > 1.0 else value)


def _matrix_entry(mat: Any, i: int, j: int) -> float | None:
    if isinstance(mat, list) and i < len(mat) and isinstance(mat[i], list) and j < len(mat[i]):
        return _finite_float(mat[i][j])
    return None


def _parse_summary_fallback_metrics(
    summary: Mapping[str, Any], *, target_indices: Sequence[int], binder_indices: Sequence[int], binder_lengths: Sequence[int] = ()
) -> dict[str, Any]:
    pair_iptm, pair_pae = summary.get("chain_pair_iptm"), summary.get("chain_pair_pae_min")
    cross_iptm: list[float] = []
    if isinstance(pair_iptm, list) and pair_iptm:
        for t in target_indices:
            for b in binder_indices:
                if vals := [v for v in (_matrix_entry(pair_iptm, t, b), _matrix_entry(pair_iptm, b, t)) if v is not None]:
                    cross_iptm.append(statistics.fmean(vals))
    elif len(target_indices) == 1 and len(binder_indices) == 1 and (top := _finite_float(summary.get("iptm"))) is not None:
        cross_iptm.append(top)

    pae_vals = [
        v for t in target_indices for b in binder_indices
        for v in (_matrix_entry(pair_pae, t, b), _matrix_entry(pair_pae, b, t)) if v is not None
    ] if isinstance(pair_pae, list) and pair_pae else []

    binder_plddt: float | None = None
    if isinstance(cplddt := summary.get("chain_plddt"), list) and binder_indices:
        weighted = [
            (val, float(binder_lengths[pos]) if pos < len(binder_lengths) and binder_lengths[pos] > 0 else 1.0)
            for pos, b in enumerate(binder_indices)
            if b < len(cplddt) and (val := _normalize_plddt(_finite_float(cplddt[b]))) is not None
        ]
        if weighted:
            binder_plddt = sum(v * w for v, w in weighted) / sum(w for _, w in weighted)

    raw_clash = summary.get("has_clash")
    has_clash = raw_clash if isinstance(raw_clash, bool) else ((cn > 0.0) if (cn := _finite_float(raw_clash)) is not None else None)
    return {
        "chain_pair_iptm": statistics.fmean(cross_iptm) if cross_iptm else None,
        "i_pae_min": min(pae_vals) if pae_vals else None,
        "binder_plddt": binder_plddt,
        "ptm": _finite_float(summary.get("ptm")),
        "global_iptm": _finite_float(summary.get("iptm")),
        "ranking_score": _finite_float(summary.get("ranking_score")),
        "has_clash": has_clash,
    }


def _resolve_token_role_masks(token_asym_ids: Sequence[Any], *, chain_role_map: Mapping[str, Sequence[str]], chain_ids_override: Sequence[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    uniq_raw = list(dict.fromkeys(token_asym_ids))
    if uniq_raw and all(isinstance(v, (str, np.str_)) for v in uniq_raw):
        return logical_role_masks(token_asym_ids, asym_id_to_chain_id={v: str(v) for v in uniq_raw}, chain_role_map=chain_role_map)
    uniq_int = sorted({int(v) for v in token_asym_ids})
    if chain_ids_override and len(uniq_int) == len(chain_ids_override):
        return logical_role_masks(token_asym_ids, asym_id_to_chain_id=dict(zip(uniq_int, (str(c) for c in chain_ids_override))), chain_role_map=chain_role_map)
    if uniq_int and uniq_int[0] == 1 and len(uniq_int) <= len(CHAIN_LETTERS):
        asym_map = {v: CHAIN_LETTERS[v - 1] for v in uniq_int}
    else:
        asym_map = {v: (CHAIN_LETTERS[v] if 0 <= v < len(CHAIN_LETTERS) else str(v)) for v in uniq_int}
    try:
        return logical_role_masks(token_asym_ids, asym_id_to_chain_id=asym_map, chain_role_map=chain_role_map)
    except ValueError:
        ordered = [*chain_role_map.get("target", ()), *chain_role_map.get("binder", ())]
        if len(uniq_int) == len(ordered):
            return logical_role_masks(token_asym_ids, asym_id_to_chain_id=dict(zip(uniq_int, ordered)), chain_role_map=chain_role_map)
        raise


def _load_logical_scores_npz(path: Path) -> dict[str, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def _filter_valid_logical_tokens(matrix: np.ndarray, asym_raw: Sequence[Any], source_valid: np.ndarray | None, logical_npz: Mapping[str, np.ndarray] | None) -> tuple[np.ndarray, list[Any], np.ndarray | None]:
    length = int(matrix.shape[-1])
    if len(asym_raw) != length:
        raise ValueError(f"token label length {len(asym_raw)} != matrix dimension {length}")
    valid_mask: np.ndarray | None = None
    if logical_npz is not None:
        for key in ("token_valid_mask", "valid_token_mask", "seq_mask"):
            if key in logical_npz:
                raw = np.asarray(logical_npz[key])
                if raw.shape != (length,):
                    raise ValueError(f"{key} shape {raw.shape} != ({length},)")
                kv = raw.astype(bool) if raw.dtype == np.bool_ else (np.isfinite(raw.astype(np.float64)) & (raw.astype(np.float64) > 0.0))
                valid_mask = kv if valid_mask is None else (valid_mask & kv)
    if valid_mask is None or bool(np.all(valid_mask)):
        return matrix, list(asym_raw), source_valid
    idx = np.nonzero(valid_mask)[0]
    if idx.size == 0:
        raise ValueError("logical_scores.npz contains no valid tokens")
    fmat = matrix[np.ix_(idx, idx)] if matrix.ndim == 2 else matrix[..., idx[:, None], idx[None, :]]
    return fmat, [asym_raw[int(i)] for i in idx], (source_valid[idx] if source_valid is not None else None)


def _npz_token_asym(logical_npz: Mapping[str, np.ndarray] | None) -> list[Any] | None:
    if logical_npz is None:
        return None
    if "token_chain_ids" in logical_npz:
        return [str(c) for c in logical_npz["token_chain_ids"].tolist()]
    return list(logical_npz["token_asym_id"]) if "token_asym_id" in logical_npz else None


def _score_sample_confidences(
    *, summary: Mapping[str, Any], confidences: Mapping[str, Any] | None, logical_npz: Mapping[str, np.ndarray] | None,
    chain_role_map: Mapping[str, Sequence[str]], target_indices: Sequence[int], binder_indices: Sequence[int],
    binder_lengths: Sequence[int], ipsae_pae_cutoff: float,
) -> dict[str, Any]:
    sm = _parse_summary_fallback_metrics(summary, target_indices=target_indices, binder_indices=binder_indices, binder_lengths=binder_lengths)
    sc = summary.get("chain_ids")
    chain_override = [str(c) for c in sc] if isinstance(sc, list) and sc else None
    npz_chains = [str(c) for c in logical_npz["chain_ids"].tolist()] if (logical_npz is not None and "chain_ids" in logical_npz) else chain_override
    npz_frame = np.asarray(logical_npz["token_has_frame"], dtype=bool) if (logical_npz is not None and "token_has_frame" in logical_npz) else None

    iptm_value, iptm_source, iptm_error = None, "missing", None
    if logical_npz is not None and "token_pair_tm_expected" in logical_npz:
        try:
            tm_arr = np.asarray(logical_npz["token_pair_tm_expected"], dtype=np.float64)
            asym_raw = _npz_token_asym(logical_npz) or (list(confidences["token_chain_ids"]) if confidences and confidences.get("token_chain_ids") is not None else None)
            if asym_raw is None:
                raise ValueError("missing token_chain_ids/token_asym_id in logical_scores.npz")
            if "token_pair_tm_normalization_count" in logical_npz and int(np.asarray(logical_npz["token_pair_tm_normalization_count"]).item()) != tm_arr.shape[-1]:
                raise ValueError("token_pair_tm_normalization_count mismatch")
            tm_arr, asym_raw, sv = _filter_valid_logical_tokens(tm_arr, asym_raw, npz_frame, logical_npz)
            bmask, tmask = _resolve_token_role_masks(asym_raw, chain_role_map=chain_role_map, chain_ids_override=npz_chains)
            iptm_value = float(logical_cross_role_tm_score(tm_arr, binder_mask=bmask, target_mask=tmask, source_valid_mask=sv, denominator_epsilon=1e-8)) if (sv is None or bool(sv.any())) else 0.0
            iptm_source = "logical_expected_tm"
        except (TypeError, ValueError) as exc:
            iptm_error = f"logical_scores.npz expected-TM scoring failed: {exc}"
    if iptm_value is None and sm["chain_pair_iptm"] is not None:
        iptm_value, iptm_source = float(sm["chain_pair_iptm"]), "chain_pair_iptm"

    from_npz_pae = logical_npz is not None and ("token_pair_pae" in logical_npz or "pae" in logical_npz)
    pae_matrix = (
        np.asarray(logical_npz["token_pair_pae" if "token_pair_pae" in logical_npz else "pae"], dtype=np.float64)
        if from_npz_pae and logical_npz is not None
        else (np.asarray(confidences["pae"], dtype=np.float64) if confidences and confidences.get("pae") is not None else None)
    )
    pae_asym = (_npz_token_asym(logical_npz) if from_npz_pae else None) or (
        list(confidences["token_chain_ids"]) if confidences and confidences.get("token_chain_ids") is not None
        else (list(confidences["token_asym_id"]) if confidences and confidences.get("token_asym_id") is not None else None)
    )
    ipsae_res, ipsae_err = None, None
    if pae_matrix is not None and pae_asym is not None:
        try:
            pae_matrix, pae_asym, psv = _filter_valid_logical_tokens(pae_matrix, pae_asym, npz_frame if from_npz_pae else None, logical_npz if from_npz_pae else None)
            bmask, tmask = _resolve_token_role_masks(pae_asym, chain_role_map=chain_role_map, chain_ids_override=npz_chains if from_npz_pae else chain_override)
            ipsae_res = logical_ipsae_from_pae(pae_matrix, binder_mask=bmask, target_mask=tmask, pae_cutoff=ipsae_pae_cutoff, source_valid_mask=psv)
        except (TypeError, ValueError) as exc:
            ipsae_err = f"logical binder-target ipSAE failed: {exc}"

    out: dict[str, Any] = {
        "validation_iptm": iptm_value, "validation_iptm_source": iptm_source, "validation_global_iptm": sm["global_iptm"],
        "ptm": sm["ptm"], "ranking_score": sm["ranking_score"], "i_pae_min": sm["i_pae_min"],
        "binder_plddt": sm["binder_plddt"], "has_clash": sm["has_clash"], "validation_metric_scope": LOGICAL_METRIC_SCOPE,
        "validation_iptm_aggregation": LOGICAL_IPTM_AGGREGATION if iptm_source == "logical_expected_tm" else "chain_pair_iptm_mean",
        "validation_ipSAE_aggregation": LOGICAL_IPSAE_AGGREGATION,
    }
    if iptm_error:
        out["validation_iptm_error"] = iptm_error
    if ipsae_res is not None:
        out.update({
            "validation_ipSAE": float(ipsae_res["value"]), "validation_ipSAE_min": float(ipsae_res["min"]),
            "validation_ipSAE_max": float(ipsae_res["max"]), "validation_ipSAE_mean": float(ipsae_res["mean"]),
            "validation_ipSAE_best_direction": ipsae_res["best_direction"],
            "validation_ipSAE_source_key": "logical_scores.npz" if from_npz_pae else "confidences.json",
        })
    elif ipsae_err:
        out["validation_ipSAE_error"] = ipsae_err
    return out


def _discover_sample_artifacts(output_cif: Path, *, samples: int, seed: int) -> list[tuple[int, Path, Path, Path, Path]]:
    stem = output_cif.with_suffix("")
    found: list[tuple[int, Path, Path, Path, Path]] = []
    for k in range(max(1, int(samples))):
        for tag in (f"_seed{seed}_sample{k}", f"_sample{k}"):
            summary_path = Path(f"{stem}{tag}_summary_confidences.json")
            if not summary_path.is_file():
                continue
            cif_path = Path(f"{stem}{tag}{output_cif.suffix}")
            if not cif_path.is_file() and output_cif.is_file() and samples == 1:
                cif_path = output_cif
            if cif_path.is_file():
                found.append((k, cif_path, summary_path, Path(f"{stem}{tag}_confidences.json"), Path(f"{stem}{tag}_logical_scores.npz")))
                break
    if not found and output_cif.is_file():
        top_summary = Path(f"{stem}_summary_confidences.json")
        if top_summary.is_file() and not any(output_cif.parent.glob(f"{stem.name}_seed*_sample*_summary_confidences.json")):
            found.append((0, output_cif, top_summary, Path(f"{stem}_confidences.json"), Path(f"{stem}_logical_scores.npz")))
    return found


def _evaluate_thresholds(metrics: dict[str, Any], *, pose_metrics: InterfacePoseMetrics, config: Mol1RunnerConfig) -> tuple[bool, list[str]]:
    fails: list[str] = []
    if pose_metrics.has_clash or pose_metrics.status == "clash":
        fails.append("steric clash detected")
    if pose_metrics.status == "pose_mismatch":
        fails.append(f"interface_v1 pose_mismatch: {pose_metrics.reason}")
    elif pose_metrics.status == "failed":
        fails.append(f"interface_v1 pose failed: {pose_metrics.reason}")
    elif pose_metrics.status == "unverified_pose" and config.pose_gate_enabled:
        fails.append(f"interface_v1 unverified_pose: {pose_metrics.reason}")

    iptm_val = _finite_float(metrics.get("validation_iptm"))
    if iptm_val is None:
        fails.append("missing validation_iptm")
    elif config.min_validation_iptm is not None and iptm_val < config.min_validation_iptm:
        fails.append(f"validation_iptm {iptm_val:.4f} below threshold {config.min_validation_iptm:.4f}")

    if config.min_validation_ipsae is not None:
        ipsae_val = _finite_float(metrics.get("validation_ipSAE"))
        if ipsae_val is None:
            metrics["validation_ipSAE_pass"] = False
            fails.append("missing logical binder-target validation_ipSAE")
        else:
            ok = ipsae_val >= config.min_validation_ipsae
            metrics["validation_ipSAE_pass"] = ok
            if not ok:
                fails.append(f"validation_ipSAE {ipsae_val:.4f} below threshold {config.min_validation_ipsae:.4f}")

    if metrics.get("validation_hotspot_pass") is False:
        fails.append(str(metrics.get("validation_hotspot_fail_reason") or "validation hotspot check failed"))
    return (not fails), fails


def collect_mol1_structures(
    *, output_cif: str | Path, task: Mol1TaskInput, chain_role_map: dict[str, list[str]], config: Mol1RunnerConfig,
    seed: int | None = None, reference_structure_path: str | Path | None = None,
    ref_target_chains: Sequence[str] | None = None, ref_binder_chain: str | Sequence[str] | None = None,
    campaign_dir: str | Path | None = None,
) -> tuple[Mol1StructureResult, ...]:
    eff_seed = int(task.seed if seed is None else seed)
    sample_artifacts = _discover_sample_artifacts(Path(output_cif), samples=config.samples, seed=eff_seed)
    if config.require_complete_samples and len(sample_artifacts) != config.samples:
        raise RuntimeError(f"incomplete Mol-1 samples for {task.validation_id}: expected {config.samples}, found {len(sample_artifacts)}")
    if not sample_artifacts:
        raise RuntimeError(f"no Mol-1 CIF/summary outputs found for {task.validation_id}")

    n_t = len(task.target_sequences)
    ref_path = Path(reference_structure_path) if reference_structure_path is not None else (Path(task.reference_structure_path) if task.reference_structure_path else None)
    eff_ref_t = tuple(ref_target_chains) if ref_target_chains is not None else task.ref_target_chains
    eff_ref_b = ref_binder_chain if ref_binder_chain is not None else task.ref_binder_chain
    hotspot_ctx = validation_hotspot_context(campaign_dir, chain_role_map=chain_role_map, contact_cutoff_angstrom=config.validation_hotspot_cutoff_angstrom) if campaign_dir is not None else None

    results: list[Mol1StructureResult] = []
    for sample_rank, cif_path, summary_path, conf_path, npz_path in sample_artifacts:
        metrics = _score_sample_confidences(
            summary=_load_json(summary_path),
            confidences=_load_json(conf_path) if conf_path.is_file() else None,
            logical_npz=_load_logical_scores_npz(npz_path),
            chain_role_map=chain_role_map, target_indices=tuple(range(n_t)), binder_indices=(n_t,),
            binder_lengths=(len(task.designed_sequence),), ipsae_pae_cutoff=config.ipsae_pae_cutoff,
        )
        if hotspot_ctx is not None:
            metrics.update(score_validation_hotspots(cif_path, context=hotspot_ctx))
        pose = evaluate_interface_pose(
            ref_path or "", cif_path, ref_target_chains=eff_ref_t, ref_binder_chain=eff_ref_b,
            pred_target_chains=chain_role_map.get("target", ()), pred_binder_chain=chain_role_map.get("binder", ()),
            has_clash=bool(metrics.get("has_clash")), max_ib_rmsd=config.max_ib_rmsd,
            max_epitope_rmsd=config.max_epitope_rmsd, min_fnat=config.min_fnat, pose_gate_enabled=config.pose_gate_enabled,
        )
        metrics.update({
            "pose_schema": pose.pose_schema, "pose_status": pose.status, "ib_rmsd": pose.ib_rmsd,
            "epitope_rmsd": pose.epitope_rmsd, "fnat": pose.fnat, "global_binder_rmsd": pose.global_binder_rmsd,
            "native_contact_count": pose.native_contact_count, "epitope_residue_count": pose.epitope_residue_count,
            "binder_interface_residue_count": pose.binder_interface_residue_count, "pose_reason": pose.reason,
            "validation_model": task.model_name, "validation_chain_role_map": chain_role_map,
            "source_summary_path": str(summary_path), "source_cif_path": str(cif_path),
            "binder_scaffold": task.binder_scaffold, "framework": task.framework,
        })
        passed, fails = _evaluate_thresholds(metrics, pose_metrics=pose, config=config)
        metrics["validation_passed"] = passed
        metrics["pass_reason" if passed else "fail_reason"] = "Mol-1 confidence and interface_v1 pose gate passed" if passed else "; ".join(fails)
        results.append(Mol1StructureResult(task.validation_id, task.candidate_id, f"seed{eff_seed}_sample{sample_rank}", eff_seed, sample_rank, "passing" if passed else "rejected", cif_path, metrics))
    return tuple(sorted(results, key=lambda x: (x.seed, x.sample_rank)))


def aggregate_mol1_sample_metrics(structures: Sequence[Mol1StructureResult], *, config: Mol1RunnerConfig) -> tuple[Mol1StructureResult, dict[str, Any]]:
    if not structures:
        raise ValueError("cannot aggregate empty Mol-1 structure results")
    mean_of = lambda key: statistics.fmean(vals) if (vals := [float(v) for s in structures if (v := _finite_float(s.metrics.get(key))) is not None]) else None
    iptms = [float(v) for s in structures if (v := _finite_float(s.metrics.get("validation_iptm"))) is not None]
    best = max(
        structures,
        key=lambda x: (x.status == "passing", x.metrics.get("pose_status") == "ok", _finite_float(x.metrics.get("validation_iptm")) or -1.0, _finite_float(x.metrics.get("validation_ipSAE")) or -1.0, _finite_float(x.metrics.get("ranking_score")) or -1.0, -x.seed, -x.sample_rank),
    )
    bm = best.metrics
    best_pose = InterfacePoseMetrics(
        pose_schema=str(bm.get("pose_schema") or POSE_GATE_SCHEMA), status=str(bm.get("pose_status") or "failed"),
        ib_rmsd=_finite_float(bm.get("ib_rmsd")), epitope_rmsd=_finite_float(bm.get("epitope_rmsd")),
        fnat=_finite_float(bm.get("fnat")), global_binder_rmsd=_finite_float(bm.get("global_binder_rmsd")),
        native_contact_count=int(bm.get("native_contact_count") or 0), epitope_residue_count=int(bm.get("epitope_residue_count") or 0),
        binder_interface_residue_count=int(bm.get("binder_interface_residue_count") or 0),
        has_clash=bool(bm.get("has_clash")), reason=str(bm.get("pose_reason") or ""),
    )
    sources = sorted({str(s.metrics.get("validation_iptm_source") or "missing") for s in structures})
    agg: dict[str, Any] = {
        **bm,
        "validation_iptm": statistics.fmean(iptms) if iptms else None,
        "validation_best_iptm": max(iptms) if iptms else None,
        "validation_iptm_source": sources[0] if len(sources) == 1 else "mixed",
        "validation_ipSAE": mean_of("validation_ipSAE"), "ptm": mean_of("ptm"),
        "i_pae_min": mean_of("i_pae_min"), "binder_plddt": mean_of("binder_plddt"),
        "samples_parsed": len(structures), "structure_count": len(structures),
        "sample_pose_pass_fraction": sum(1 for s in structures if s.metrics.get("pose_status") == "ok") / len(structures),
        "best_structure_id": best.structure_id,
    }
    passed, fails = _evaluate_thresholds(agg, pose_metrics=best_pose, config=config)
    agg["validation_passed"] = passed
    if passed:
        agg["pass_reason"] = "Mol-1 mean confidence and interface_v1 pose gate passed"
        agg.pop("fail_reason", None)
    else:
        agg["fail_reason"] = "; ".join(fails)
        agg.pop("pass_reason", None)
    return best, agg


def _base_diag(msa_warnings: Sequence[str], cfg: Mol1RunnerConfig, *, template_warnings: list[str] | None = None, msa_used: bool = False, msa_hits: int = 0, template_used: bool = False) -> dict[str, Any]:
    return {
        "msa_warnings": list(msa_warnings), "template_warnings": template_warnings or [],
        "msa_used": msa_used, "msa_target_hits": msa_hits, "template_used": template_used,
        "seeds": [int(s) for s in cfg.seeds], "expected_samples": len(cfg.seeds) * cfg.samples,
    }


def run_local_mol1_validation(campaign_dir: str | Path, *, worker_id: str = "mol1-validation-worker-0", gpu_id: str | None = None, config: Mol1RunnerConfig | None = None) -> Mol1ValidationRunResult:
    cfg, root = config or Mol1RunnerConfig(), Path(campaign_dir)
    binary = resolve_cf_af3_binary(cfg.cf_af3_binary)
    if binary is None:
        raise FileNotFoundError("cf-af3 binary not found; install via `bash scripts/install_mol1.sh` or set CF_AF3_BIN")
    weights_dir = resolve_mol1_weights_dir(cfg.weights_dir)
    msa_cfg = cfg.msa_config(campaign_dir=root)
    msa_cache_dir = msa_cfg.cache_dir or (root / validator_msa_cache_dir(cfg.model_name))

    conn = initialize_database(root / "campaign.sqlite")
    store = CampaignStore(conn)
    completed = failed = skipped = retryable_failed_attempts = attempts_processed = recorded_structures = 0

    def _record_failed(validation_id: str, attempt_id: int, message: str, *, expected_attempt_count: int | None = None, diagnostics: Mapping[str, Any] | None = None) -> None:
        nonlocal failed, retryable_failed_attempts, attempts_processed
        try:
            next_status = store.fail_validation_task(validation_id=validation_id, attempt_id=attempt_id, error_message=message, worker_id=worker_id, expected_attempt_count=expected_attempt_count)
        except ValidationLeaseLostError as exc:
            print(f"[mol1] skipping stale task failure update for {validation_id}: {exc}", file=sys.stderr, flush=True)
            attempts_processed += 1
            return
        if diagnostics is not None:
            payload = json.dumps(dict(diagnostics), sort_keys=True)
            if expected_attempt_count is not None:
                conn.execute(
                    "UPDATE validation_tasks SET metrics_json = ? WHERE validation_id = ? AND status = ? AND attempt_count = ? AND claim_worker_id IS NULL",
                    (payload, validation_id, next_status, int(expected_attempt_count)),
                )
            else:
                conn.execute("UPDATE validation_tasks SET metrics_json = ? WHERE validation_id = ?", (payload, validation_id))
            conn.commit()
        attempts_processed += 1
        if next_status == "failed":
            failed += 1
        else:
            retryable_failed_attempts += 1

    try:
        target_sequences, target_labels, target_name = _target_metadata(root, conn)
        target_msa_by_seq: dict[str, str] = {}
        msa_warnings: tuple[str, ...] = ()
        if msa_cfg.enabled and target_sequences:
            target_msa_by_seq, msa_warnings = resolve_mol1_target_msas(root, target_sequences=target_sequences, target_labels=target_labels, target_name=target_name, config=msa_cfg, model_name=cfg.model_name, quiet=True)

        while cfg.max_tasks is None or attempts_processed < cfg.max_tasks:
            rem = None if cfg.max_tasks is None else cfg.max_tasks - attempts_processed
            batch_size = cfg.batch_size if rem is None else min(cfg.batch_size, rem)
            if batch_size <= 0:
                break
            claims = store.claim_next_pending_validation_tasks(
                worker_id=worker_id, batch_size=batch_size, hostname=socket.gethostname(), pid=os.getpid(),
                gpu_id=gpu_id, model_name=cfg.model_name, validation_config_hash=cfg.validation_config_hash,
            )
            if not claims:
                break
            try:
                tasks = _fetch_mol1_task_inputs(conn, root=root, claims=claims, target_sequences=target_sequences, target_labels=target_labels, expected_model_name=cfg.model_name)
            except Exception as exc:
                diag = _base_diag(msa_warnings, cfg)
                for c in claims:
                    _record_failed(c.validation_id, c.attempt_id, str(exc), expected_attempt_count=c.attempt_count, diagnostics=diag)
                continue

            runnable = list(zip(claims, tasks))
            scratch_dir = _scratch_dir(root, worker_id=worker_id, config=cfg)
            scratch_dir.mkdir(parents=True, exist_ok=True)
            start = time.monotonic()
            task_diags: dict[str, dict[str, Any]] = {}
            try:
                prepared: list[tuple[ValidationClaim, Mol1TaskInput, Mol1JobSpec, int, Path, Path | None]] = []
                grouped: list[tuple[ValidationClaim, Mol1TaskInput, list[tuple[Mol1JobSpec, int, Path]]]] = []
                multi_seed = len(cfg.seeds) > 1
                for claim, task in runnable:
                    if claim.model_name != cfg.model_name or task.model_name != cfg.model_name:
                        raise ValueError(f"refusing to execute task {task.validation_id} for model {task.model_name!r} in {cfg.model_name!r} worker")
                    seed_entries: list[tuple[Mol1JobSpec, int, Path]] = []
                    for seed_val in (int(s) for s in cfg.seeds):
                        job_name = f"{task.sample_name}_seed{seed_val}" if multi_seed else task.sample_name
                        spec = build_mol1_job_spec(
                            job_name=job_name, campaign_dir=root, target_sequences=task.target_sequences,
                            binder_sequences=(task.designed_sequence,), target_msa_by_seq=target_msa_by_seq,
                            msa_cache_dir=msa_cache_dir, binder_scaffold=task.binder_scaffold, framework=task.framework,
                            framework_source=task.framework_source, custom_framework_cif=task.custom_framework_cif,
                            cdr_indices=task.cdr_indices, use_target_template=cfg.use_template and cfg.use_target_template,
                            use_binder_template=cfg.use_template and cfg.use_binder_template, cyclize_peptide=task.cyclize_peptide,
                            recycles=cfg.recycles, samples=cfg.samples, steps=cfg.steps, seed=seed_val, no_fp8=cfg.no_fp8, model_name=task.model_name,
                        )
                        task_dir = (scratch_dir / task.sample_name / f"seed_{seed_val}") if multi_seed else (scratch_dir / task.sample_name)
                        task_dir.mkdir(parents=True, exist_ok=True)
                        out_cif = task_dir / f"{task.sample_name}.cif"
                        job_json: Path | None = None
                        if task.cyclize_peptide:
                            job_json = task_dir / f"{task.sample_name}_job.json"
                            write_json_atomic(job_json, build_mol1_af3_json(job_name=job_name, target_sequences=task.target_sequences, binder_sequences=(task.designed_sequence,), seed=seed_val, target_unpaired_msa_paths=spec.target_a3m_paths, cyclize_peptide=True), indent=2)
                        prepared.append((claim, task, spec, seed_val, out_cif, job_json))
                        seed_entries.append((spec, seed_val, out_cif))
                    s0 = seed_entries[0][0]
                    task_diags[claim.validation_id] = _base_diag(
                        msa_warnings, cfg,
                        template_warnings=list(dict.fromkeys(w for sp, _, _ in seed_entries for w in sp.warnings)),
                        msa_used=bool(s0.a3m_paths), msa_hits=sum(1 for p in s0.target_a3m_paths if p), template_used=bool(s0.template_arg),
                    )
                    grouped.append((claim, task, seed_entries))

                weights_arg = weights_dir if weights_dir.is_dir() else None
                cmd_for = lambda sp, sd, oc, jj: build_cf_af3_command(
                    binary, out_path=oc, sequences=sp.all_sequences, job_json_path=jj, template_arg=sp.template_arg,
                    a3m_paths=sp.a3m_paths, recycles=cfg.recycles, samples=cfg.samples, steps=cfg.steps,
                    seed=sd, no_fp8=cfg.no_fp8, weights_dir=weights_arg, memory_gb=cfg.memory_gb,
                )
                if len(prepared) == 1:
                    _, _, sp, sd, oc, jj = prepared[0]
                    cmd, timeout_s = cmd_for(sp, sd, oc, jj), cfg.timeout_seconds
                else:
                    batch_file = scratch_dir / "batch.txt"
                    lines = [" ".join(shlex.quote(tok) for tok in (str(oc), *(t for t in cmd_for(sp, sd, oc, jj)[2:] if not t.startswith("--out=")))) for _, _, sp, sd, oc, jj in prepared]
                    batch_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
                    cmd = build_cf_af3_command(binary, batch_file=batch_file, recycles=cfg.recycles, samples=cfg.samples, steps=cfg.steps, no_fp8=cfg.no_fp8, weights_dir=weights_arg, memory_gb=cfg.memory_gb)
                    timeout_s = min(14400, max(cfg.timeout_seconds, cfg.timeout_seconds * len(prepared)))

                _heartbeat_claims(store, runnable)
                rc, stdout, stderr = _run_cf_af3_subprocess(cmd, env=cfg.env, gpu_id=gpu_id, timeout_seconds=timeout_s, heartbeat_interval_seconds=cfg.heartbeat_interval_seconds, on_heartbeat=lambda: _heartbeat_claims(store, runnable))
                runtime_seconds = time.monotonic() - start
                if cfg.keep_debug:
                    write_json_atomic(root / validator_dir(cfg.model_name) / "debug" / f"{scratch_dir.name}.json", {"worker_id": worker_id, "gpu_id": gpu_id, "command": cmd, "returncode": rc, "stdout_tail": stdout[-1200:], "stderr_tail": stderr[-1200:]}, indent=2)
                err_msg = f"cf-af3 exited with code {rc}: {(stderr or stdout).strip()[-600:]}" if rc != 0 else ""
                expected_total = len(cfg.seeds) * cfg.samples

                for claim, task, seed_entries in grouped:
                    diag = task_diags[claim.validation_id]
                    if rc != 0 and any(not oc.is_file() for _, _, oc in seed_entries):
                        _record_failed(claim.validation_id, claim.attempt_id, err_msg, expected_attempt_count=claim.attempt_count, diagnostics=diag)
                        continue
                    try:
                        if task.model_name != cfg.model_name:
                            raise ValueError(f"refusing to publish task {task.validation_id} for model {task.model_name!r} in {cfg.model_name!r} worker")
                        all_structures: list[Mol1StructureResult] = []
                        for sp, sd, oc in seed_entries:
                            if not oc.is_file():
                                if cfg.require_complete_samples:
                                    raise RuntimeError(f"missing Mol-1 output CIF for {task.validation_id} seed={sd}: {oc}")
                                continue
                            all_structures.extend(replace(s, metrics={**s.metrics, **diag}) for s in collect_mol1_structures(output_cif=oc, task=task, chain_role_map=sp.chain_role_map, config=cfg, seed=sd, campaign_dir=root))
                        if cfg.require_complete_samples and len(all_structures) != expected_total:
                            raise RuntimeError(f"incomplete Mol-1 samples for {task.validation_id}: expected {expected_total}, found {len(all_structures)}")
                        if not all_structures:
                            raise RuntimeError(f"no Mol-1 CIF/summary outputs found for {task.validation_id}")
                        all_structures.sort(key=lambda x: (x.seed, x.sample_rank))
                        best, agg_metrics = aggregate_mol1_sample_metrics(all_structures, config=cfg)
                        agg_metrics.update(diag)
                        if not store.has_active_validation_lease(validation_id=claim.validation_id, worker_id=worker_id, expected_attempt_count=claim.attempt_count):
                            raise ValidationLeaseLostError(f"lost validation lease for {claim.validation_id} before publishing")
                        best_path = _publish_all_structures(root, store, task, all_structures, best, expected_model_name=cfg.model_name, worker_id=worker_id, expected_attempt_count=claim.attempt_count)
                        store.complete_validation_task(validation_id=claim.validation_id, attempt_id=claim.attempt_id, output_structure_path=best_path, metrics=agg_metrics, runtime_seconds=runtime_seconds, worker_id=worker_id, expected_attempt_count=claim.attempt_count)
                        recorded_structures += len(all_structures)
                        completed += 1
                        attempts_processed += 1
                    except ValidationLeaseLostError as exc:
                        print(f"[mol1] skipping stale task publication for {claim.validation_id}: {exc}", file=sys.stderr, flush=True)
                        attempts_processed += 1
                    except Exception as exc:
                        _record_failed(claim.validation_id, claim.attempt_id, str(exc), expected_attempt_count=claim.attempt_count, diagnostics=diag)
            except Exception as exc:
                fallback = _base_diag(msa_warnings, cfg)
                for claim, _ in runnable:
                    _record_failed(claim.validation_id, claim.attempt_id, str(exc), expected_attempt_count=claim.attempt_count, diagnostics=task_diags.get(claim.validation_id, fallback))
            finally:
                if not cfg.keep_debug:
                    shutil.rmtree(scratch_dir, ignore_errors=True)
    finally:
        conn.close()

    return Mol1ValidationRunResult(completed, recorded_structures, failed, skipped, retryable_failed_attempts, attempts_processed == 0)


def _publish_all_structures(root: Path, store: CampaignStore, task: Mol1TaskInput, structures: Sequence[Mol1StructureResult], best: Mol1StructureResult, *, expected_model_name: str | None = None, worker_id: str | None = None, expected_attempt_count: int | None = None) -> str:
    if expected_model_name is not None and task.model_name != expected_model_name:
        raise ValueError(f"refusing to publish task {task.validation_id} with model_name {task.model_name!r} != {expected_model_name!r}")
    best_path: str | None = None
    for s in structures:
        rel = _publish_structure(root=root, store=store, task=task, structure=s, worker_id=worker_id, expected_attempt_count=expected_attempt_count)
        if s.structure_id == best.structure_id:
            best_path = rel
    if best_path is None:
        raise RuntimeError(f"best Mol-1 structure was not published for {task.validation_id}")
    return best_path


def _publish_structure(*, root: Path, store: CampaignStore, task: Mol1TaskInput, structure: Mol1StructureResult, worker_id: str | None = None, expected_attempt_count: int | None = None) -> str:
    fenced = worker_id is not None or expected_attempt_count is not None
    if fenced and not store.has_active_validation_lease(validation_id=task.validation_id, worker_id=worker_id, expected_attempt_count=expected_attempt_count):
        raise ValidationLeaseLostError(f"lost validation lease for {task.validation_id} before publishing {structure.structure_id}")
    stem = _structure_stem(task, structure)
    pending_rel = validator_structure_status_dir(task.model_name, VALIDATION_STAGING_DIR) / f"{stem}.cif"
    final_rel = validator_structure_status_dir(task.model_name, VALIDATION_PASSING_DIR if structure.status == "passing" else VALIDATION_REJECTED_DIR) / f"{stem}.cif"
    data = structure.cif_path.read_bytes()
    write_bytes_atomic(root / pending_rel, data)
    store.record_validation_structure(validation_id=task.validation_id, structure_id=structure.structure_id, candidate_id=task.candidate_id, model_name=task.model_name, seed=structure.seed, sample_rank=structure.sample_rank, status="pending", structure_path=pending_rel.as_posix(), metrics=structure.metrics)
    if fenced and not store.has_active_validation_lease(validation_id=task.validation_id, worker_id=worker_id, expected_attempt_count=expected_attempt_count):
        (root / pending_rel).unlink(missing_ok=True)
        raise ValidationLeaseLostError(f"lost validation lease for {task.validation_id} before promoting {structure.structure_id}")
    write_bytes_atomic(root / final_rel, data)
    store.record_validation_structure(validation_id=task.validation_id, structure_id=structure.structure_id, candidate_id=task.candidate_id, model_name=task.model_name, seed=structure.seed, sample_rank=structure.sample_rank, status=structure.status, structure_path=final_rel.as_posix(), metrics=structure.metrics)
    (root / pending_rel).unlink(missing_ok=True)
    return final_rel.as_posix()


def _structure_stem(task: Mol1TaskInput, structure: Mol1StructureResult) -> str:
    cfg_part = f"__cfg-{_safe_identifier(task.validation_config_hash, max_len=12)}" if task.needs_config_suffix else ""
    return f"{_safe_identifier(task.candidate_id, max_len=80)}__{validator_slug(task.model_name)}{cfg_part}__seed{structure.seed}__sample{structure.sample_rank:02d}"


def _target_metadata(root: Path, conn) -> tuple[tuple[str, ...], tuple[str, ...], str | None]:
    row = conn.execute("SELECT resolved_config_json FROM campaign WHERE id = 1").fetchone()
    cfg_dict = resolved if isinstance(resolved := (json.loads(row["resolved_config_json"] or "{}") if row else {}), dict) else {}
    sequences, labels = effective_target_sequences(root, cfg_dict)
    tb = cfg_dict.get("target")
    return sequences, labels, (str(tb["name"]) if isinstance(tb, dict) and tb.get("name") else None)


def _fetch_mol1_task_inputs(conn, *, root: Path, claims: Sequence[ValidationClaim], target_sequences: tuple[str, ...], target_labels: tuple[str, ...], expected_model_name: str | None = None) -> list[Mol1TaskInput]:
    tasks: list[Mol1TaskInput] = []
    for claim in claims:
        if expected_model_name is not None and claim.model_name != expected_model_name:
            raise ValueError(f"validation claim {claim.validation_id} model_name {claim.model_name!r} != {expected_model_name!r}")
        row = conn.execute(
            """
            SELECT vt.validation_id, vt.candidate_id, vt.model_name, vt.validation_config_hash, vt.selection_rank,
                   c.designed_sequence, c.binder_chain_id, c.design_metrics_json, s.seed,
                   (SELECT COUNT(DISTINCT vt2.validation_config_hash) FROM validation_tasks AS vt2
                    WHERE vt2.candidate_id = vt.candidate_id AND vt2.model_name = vt.model_name) AS validation_config_variant_count
            FROM validation_tasks AS vt
            JOIN candidates AS c ON c.candidate_id = vt.candidate_id
            JOIN shards AS s ON s.shard_id = c.shard_id
            WHERE vt.validation_id = ?
            """,
            (claim.validation_id,),
        ).fetchone()
        if row is None:
            raise LookupError(f"unknown validation task: {claim.validation_id}")
        if expected_model_name is not None and row["model_name"] != expected_model_name:
            raise ValueError(f"validation task {claim.validation_id} model_name {row['model_name']!r} != {expected_model_name!r}")
        dm = json.loads(row["design_metrics_json"] or "{}")
        ref_path, ref_t, ref_b = _resolve_reference_structure(conn, root=root, candidate_id=str(row["candidate_id"]), binder_chain_id=str(row["binder_chain_id"] or "A"), target_count=len(target_sequences))
        tasks.append(Mol1TaskInput(
            validation_id=row["validation_id"], candidate_id=row["candidate_id"], model_name=row["model_name"],
            validation_config_hash=row["validation_config_hash"], needs_config_suffix=int(row["validation_config_variant_count"] or 0) > 1,
            selection_rank=int(row["selection_rank"]) if row["selection_rank"] is not None else None,
            designed_sequence=row["designed_sequence"], target_sequences=target_sequences, target_labels=target_labels,
            seed=int(row["seed"]), binder_scaffold=dm.get("binder_scaffold"),
            framework=dm.get("framework") or dm.get("framework_name"), framework_source=dm.get("framework_source"),
            custom_framework_cif=dm.get("custom_framework_cif"), cdr_indices=dm.get("cdr_indices"),
            cyclize_peptide=bool(dm.get("cyclize_peptide", False)),
            reference_structure_path=str(ref_path) if ref_path is not None else None,
            ref_target_chains=ref_t, ref_binder_chain=ref_b,
        ))
    return tasks


def _resolve_reference_structure(conn, *, root: Path, candidate_id: str, binder_chain_id: str, target_count: int) -> tuple[Path | None, tuple[str, ...], str]:
    row = conn.execute(
        "SELECT structure_path, metrics_json FROM critic_metrics WHERE candidate_id = ? AND status = 'completed' AND structure_path IS NOT NULL ORDER BY completed_at DESC, rowid DESC LIMIT 1",
        (candidate_id,),
    ).fetchone()
    if row is None:
        return None, (), binder_chain_id
    raw = Path(str(row["structure_path"]))
    resolved = raw if raw.is_absolute() else (root / raw)
    if not resolved.is_file():
        return None, (), binder_chain_id
    ref_b, ref_t = binder_chain_id, ()
    try:
        cm = json.loads(row["metrics_json"] or "{}")
    except (TypeError, ValueError):
        cm = {}
    if isinstance(rm := (cm.get("chain_role_map") if isinstance(cm, dict) else None), dict):
        if isinstance(bl := rm.get("binder"), list) and bl:
            ref_b = str(bl[0])
        if isinstance(tl := rm.get("target"), list) and tl:
            ref_t = tuple(str(c) for c in tl)
    if not ref_t and target_count > 0:
        try:
            ref_t = tuple(c for c in read_structure_chains(resolved) if c != ref_b)[:target_count]
        except Exception:
            ref_t = tuple(CHAIN_LETTERS[1 : 1 + target_count])
    return resolved.resolve(), ref_t, ref_b


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    for sig, fallback, wait_s in ((signal.SIGTERM, proc.terminate, 3.0), (signal.SIGKILL, proc.kill, 2.0)):
        try:
            os.killpg(proc.pid, sig)
        except OSError:
            try:
                fallback()
            except OSError:
                pass
        try:
            proc.wait(timeout=wait_s)
            return
        except subprocess.TimeoutExpired:
            pass


def _run_cf_af3_subprocess(
    cmd: Sequence[str], *, env: Mapping[str, str] | None, gpu_id: str | None,
    timeout_seconds: int, heartbeat_interval_seconds: float, on_heartbeat: Callable[[], None] | None = None,
) -> tuple[int, str, str]:
    run_env = os.environ.copy()
    if env:
        run_env.update(env)
    if gpu_id is not None:
        if detect_tpu_host(env=run_env):
            run_env.pop("CUDA_VISIBLE_DEVICES", None)
            try:
                chip_index = int(str(gpu_id).strip())
            except ValueError as exc:
                raise ValueError(f"TPU chip id must be a non-negative integer; got {gpu_id!r}") from exc
            run_env.update(tpu_chip_isolation_env(chip_index))
        else:
            run_env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    proc = subprocess.Popen(list(cmd), env=run_env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    start = time.monotonic()
    deadline, next_hb = start + timeout_seconds, start + heartbeat_interval_seconds
    try:
        while True:
            now = time.monotonic()
            rem = deadline - now
            if rem <= 0:
                raise subprocess.TimeoutExpired(proc.args, timeout_seconds)
            try:
                stdout, stderr = proc.communicate(timeout=min(max(0.05, next_hb - now), rem))
                return int(proc.returncode or 0), stdout or "", stderr or ""
            except subprocess.TimeoutExpired:
                now = time.monotonic()
                if now >= deadline:
                    raise
                if on_heartbeat is not None and now >= next_hb:
                    on_heartbeat()
                    next_hb = now + heartbeat_interval_seconds
    except BaseException:
        _terminate_process_group(proc)
        raise


def _heartbeat_claims(store: CampaignStore, runnable: Sequence[tuple[ValidationClaim, Mol1TaskInput]]) -> None:
    for claim, _ in runnable:
        store.heartbeat_validation_task(validation_id=claim.validation_id, attempt_id=claim.attempt_id)


def _scratch_dir(root: Path, *, worker_id: str, config: Mol1RunnerConfig) -> Path:
    base = config.scratch_root or (root / ".scratch" / "mol1_validation")
    return base / _safe_identifier(worker_id, max_len=80) / f"batch_{time.strftime('%Y%m%dT%H%M%S')}_{uuid.uuid4().hex[:8]}"


def _safe_identifier(value: str, *, max_len: int) -> str:
    text = "".join(c.lower() if c.isalnum() else "_" for c in value.strip()).strip("_")
    while "__" in text:
        text = text.replace("__", "_")
    return (text or "item")[:max_len].strip("_") or "item"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object in {path}")
    return payload
