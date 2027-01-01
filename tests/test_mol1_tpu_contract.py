# Copyright (c) 2026 Ariax Bio, LLC. All rights reserved.
# SPDX-License-Identifier: LicenseRef-AriaxBio-SAL-1.2
# Governed by the Ariax Bio Source-Available License 1.2 (see LICENSE).

"""Offline CPU/NumPy contract tests for ``esmfold2_pipeline.validation.mol1_tpu``."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from esmfold2_pipeline.validation import logical_scoring
from esmfold2_pipeline.validation.mol1_tpu import (
    LOGICAL_SCORE_SIDECAR_SUFFIX,
    cli,
    logical_score_sidecar_path,
    scoring,
    weights,
    write_logical_score_sidecar,
)


def _write_synthetic_featurised_dir(
    data_dir: Path,
    *,
    asym_ids: list[int],
    res_ids: list[int],
    chain_names: list[str],
    seq_mask: list[float] | None = None,
) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    t_len, dense = len(asym_ids), 24
    atom_names = np.zeros((t_len * dense, 4), dtype=np.int32)
    pred_mask = np.zeros((t_len * dense,), dtype=np.float32)
    for t in range(t_len):
        atom_names[t * dense, :2] = [ord("C") - 32, ord("A") - 32]
        pred_mask[t * dense] = 1.0
    arrays_f32 = {
        "batch.seqMask": np.asarray(seq_mask if seq_mask is not None else [1.0] * t_len, dtype=np.float32),
        "batch.predDenseAtomMask": pred_mask,
    }
    arrays_i32 = {
        "batch.asymId": np.asarray(asym_ids, dtype=np.int32),
        "batch.residueIndex": np.asarray(res_ids, dtype=np.int32),
        "batch.aatype": np.zeros((t_len,), dtype=np.int32),
        "batch.refElement": np.full((t_len * dense,), 6, dtype=np.int32),
        "batch.refAtomNameChars": atom_names.reshape(-1),
    }
    idx_lines = [f"m batch.tokens {t_len}", f"m batch.dense {dense}"]
    blob = bytearray()
    for tag, mapping, dtype in (("t", arrays_f32, np.float32), ("i", arrays_i32, np.int32)):
        for name, arr in mapping.items():
            arr_c = np.ascontiguousarray(arr, dtype=dtype)
            off = len(blob) // 4
            blob.extend(arr_c.tobytes())
            idx_lines.append(f"{tag} {name} {off} {arr_c.size}")
    (data_dir / "model.idx").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")
    (data_dir / "model.bin").write_bytes(bytes(blob))
    (data_dir / "chain_ids.txt").write_text("\n".join(chain_names) + "\n", encoding="utf-8")


def _make_fake_tpu_runner(compiled_fn) -> cli._Mol1TpuRunner:
    class _FakeRandom:
        PRNGKey = staticmethod(lambda seed: np.asarray([0, seed], dtype=np.uint32))
        split = staticmethod(lambda key, n: np.tile(key, (n, 1)))

    runner = object.__new__(cli._Mol1TpuRunner)
    runner._jax = types.SimpleNamespace(random=_FakeRandom(), device_get=lambda x: x)
    runner._jnp = types.SimpleNamespace(
        float32=np.float32,
        int32=np.int32,
        asarray=lambda x, dtype=None: np.asarray(x, dtype=dtype),
    )
    runner._prepare_inputs = lambda _m, _t, seed, n_passes: {}
    runner._get_compiled = lambda steps: compiled_fn
    runner.params = {}
    return runner


def test_package_imports_and_module_help_without_jax() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    code = (
        "import sys; sys.modules['jax'] = None; sys.modules['jax.numpy'] = None; "
        "import esmfold2_pipeline.validation.mol1_tpu as pkg, "
        "esmfold2_pipeline.validation.mol1_tpu.scoring, "
        "esmfold2_pipeline.validation.mol1_tpu.weights, "
        "esmfold2_pipeline.validation.mol1_tpu.cli; "
        "assert sys.modules['jax'] is None and hasattr(pkg, 'write_logical_score_sidecar')"
    )
    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    help_proc = subprocess.run(
        [sys.executable, "-m", "esmfold2_pipeline.validation.mol1_tpu.cli", "--help"],
        env=env, capture_output=True, text=True, check=False,
    )
    assert help_proc.returncode == 0 and "--model" in help_proc.stdout
    assert "-m esmfold2_pipeline.validation.mol1_tpu.cli" in (repo_root / "scripts" / "install_mol1.sh").read_text(encoding="utf-8")


def test_logical_score_sidecar_roundtrip_and_scoring_parity(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    token_asym = np.asarray([1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int32)
    token_chains = ["H", "H", "L", "L", "A", "A", "B", "B"]
    has_frame = np.asarray([True, True, False, True, True, True, True, True], dtype=bool)
    tm_exp = rng.uniform(0.111111, 0.949876, size=(8, 8)).astype(np.float32)
    tm_exp[0, 4] = np.float32(0.7348427)
    pae = rng.uniform(0.51234, 18.98765, size=(8, 8)).astype(np.float32)
    pae[1, 5] = np.float32(4.24891)

    out = write_logical_score_sidecar(
        tmp_path / "design_0.cif",
        token_pair_tm_expected=tm_exp,
        token_pair_pae=pae,
        token_has_frame=has_frame,
        token_asym_id=token_asym,
        token_chain_ids=token_chains,
    )
    assert out == tmp_path / f"design_0{LOGICAL_SCORE_SIDECAR_SUFFIX}"
    assert logical_score_sidecar_path(tmp_path / "design_0.pdb") == out
    assert write_logical_score_sidecar(
        "/dev/null",
        token_pair_tm_expected=tm_exp,
        token_pair_pae=pae,
        token_has_frame=has_frame,
        token_asym_id=token_asym,
        token_chain_ids=token_chains,
    ) is None

    with np.load(out, allow_pickle=False) as loaded:
        rt_tm, rt_pae = loaded["token_pair_tm_expected"], loaded["token_pair_pae"]
        rt_frame, rt_asym, rt_chains = loaded["token_has_frame"], loaded["token_asym_id"], loaded["token_chain_ids"]
    assert np.array_equal(rt_tm, tm_exp) and np.array_equal(rt_pae, pae)
    assert abs(float(rt_tm[0, 4]) - 0.7348427) < 1e-6

    b_mask, t_mask = logical_scoring.logical_role_masks(
        rt_asym.tolist(),
        asym_id_to_chain_id=dict(zip(rt_asym.tolist(), rt_chains.tolist())),
        chain_role_map={"binder": ["H", "L"], "target": ["A", "B"]},
    )
    assert abs(
        float(logical_scoring.logical_cross_role_tm_score(rt_tm, binder_mask=b_mask, target_mask=t_mask, source_valid_mask=rt_frame))
        - float(logical_scoring.logical_cross_role_tm_score(tm_exp, binder_mask=b_mask, target_mask=t_mask, source_valid_mask=has_frame))
    ) < 1e-6
    assert abs(
        float(logical_scoring.logical_ipsae_from_pae(rt_pae, binder_mask=b_mask, target_mask=t_mask, pae_cutoff=10.0, source_valid_mask=rt_frame)["value"])
        - float(logical_scoring.logical_ipsae_from_pae(pae, binder_mask=b_mask, target_mask=t_mask, pae_cutoff=10.0, source_valid_mask=has_frame)["value"])
    ) < 1e-6

    # score_sample matches logical_cross_role_tm_score
    asym6 = np.asarray([1, 1, 1, 2, 2, 2], dtype=np.int32)
    seq6 = np.ones((6,), dtype=np.float32)
    frame6 = np.asarray([True, True, True, True, False, True], dtype=bool)
    layout, _, _ = scoring.build_tm_tables(asym6, seq6)
    tm6 = rng.uniform(0.1, 0.95, size=(6, 6)).astype(np.float32)
    pm6 = np.zeros((6 * 24,), dtype=np.float32)
    pm6[::24] = 1.0
    sc = scoring.score_sample(
        coords=np.arange(6 * 24 * 3, dtype=np.float32).reshape((6 * 24, 3)) * 10.0,
        plddt=np.full((6 * 24,), 85.0, dtype=np.float32),
        pae=rng.uniform(0.5, 20.0, size=(6, 6)).astype(np.float32),
        tm_global=tm6,
        tm_chain=tm6,
        contact_probs=np.zeros((6, 6), dtype=np.float32),
        layout=layout,
        frame_mask=frame6,
        seq_mask=seq6,
        asym_global=asym6,
        pred_atom_mask=pm6,
        atoms=[],
        chains=[],
    )
    expected_iptm = logical_scoring.logical_cross_role_tm_score(
        sc["tm_global"], binder_mask=(asym6 == 2), target_mask=(asym6 == 1), source_valid_mask=frame6
    )
    assert abs(float(sc["iptm"]) - float(expected_iptm)) < 1e-6


def test_weights_resolution_sha256_dequant_and_featurised_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LOCALFOLD_WEIGHTS_DIR", str(tmp_path / "root"))
    assert weights.default_weights_dir() == tmp_path / "root" / "af3am-mol1"

    nested = tmp_path / "parent"
    (nested / "af3am-mol1").mkdir(parents=True)
    blob = nested / "af3am-mol1" / "mol1.int8.bin.zst"
    payload = b"mol1-weights-contract-fixture"
    blob.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()

    assert weights.find_mol1_blob(nested) == blob
    assert weights.verify_weight_sha256(blob, f"sha256:{digest.upper()}") == digest
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        weights.verify_weight_sha256(blob, "0" * 64)
    with pytest.raises(FileNotFoundError, match="install_mol1.sh --tpu"):
        weights.find_mol1_blob(tmp_path / "empty")

    codes = np.asarray([[1, -2, 3, -4], [5, -6, 7, -8]], dtype=np.int8)
    sc1d = np.asarray([0.5, 0.25, 1.0, 2.0], dtype=np.float32)
    np.testing.assert_allclose(weights._dequantize_int8(codes.tobytes(), (2, 4), sc1d), codes.astype(np.float32) * sc1d[None, :])
    sc2d = np.asarray([[0.5] * 4, [2.0] * 4], dtype=np.float32)
    np.testing.assert_allclose(weights._dequantize_int8(codes.tobytes(), (2, 4), sc2d), codes.astype(np.float32) * sc2d)

    feat_dir = tmp_path / "feat"
    _write_synthetic_featurised_dir(feat_dir, asym_ids=[1, 1, 2], res_ids=[1, 2, 1], chain_names=["A", "B"])
    meta, tensors = weights.load_featurised_dir(feat_dir)
    assert meta["batch.tokens"] == 3.0 and tensors["batch.asymId"].tolist() == [1, 1, 2]


def test_cli_flag_and_seed_parsing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["--model=af3"]) == 2 and "mol1" in capsys.readouterr().err.lower()
    cfg = cli._parse_job_flags([
        "--model=mol1", "--batch=/tmp/b.txt", "--recycles=19", "--samples=5",
        "--steps=200", "--seed=101", "--template=target.cif", "--no-logical-sidecar", "--out=/tmp/o.cif",
    ])
    assert (cfg["model"], cfg["recycles"], cfg["samples"], cfg["steps"], cfg["logical_sidecar"]) == ("mol1", 19, 5, 200, False)
    assert "--template=target.cif" in cfg["featurise_args"]
    assert cli._parse_job_flags(["--model=mol1", "--defaults", "--recycles=7"])["recycles"] == 7

    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps({"modelSeeds": [11, 22]}), encoding="utf-8")
    assert cli._resolve_job_seeds(cli._parse_job_flags([f"--job={job_path}"])) == [11, 22]
    assert cli._resolve_job_seeds(cli._parse_job_flags([f"--job={job_path}", "--seeds=3,4"])) == [3, 4]
    with pytest.raises(ValueError, match="Unknown argument"):
        cli._parse_job_flags(["--nope"])


def test_fold_dir_sidecar_unpadded_stripping_and_mol1_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from esmfold2_pipeline.validation.mol1 import (
        DEFAULT_MOL1_MODEL,
        Mol1RunnerConfig,
        Mol1TaskInput,
        collect_mol1_structures,
    )

    # Token 2 is padded (seq_mask=0.0) with zero PAE that would corrupt ipSAE if leaked.
    feat_dir = tmp_path / "feat_pad"
    _write_synthetic_featurised_dir(
        feat_dir, asym_ids=[1, 2, 1], res_ids=[1, 1, 2], chain_names=["A", "B"], seq_mask=[1.0, 1.0, 0.0]
    )
    monkeypatch.setattr(cli, "build_token_frame_mask", lambda _m, _t: np.asarray([True, False, True], dtype=bool))

    def _compiled(params, inp, rng_keys):
        n_s = int(rng_keys.shape[0])
        coords = np.zeros((n_s, 3 * 24, 3), dtype=np.float32)
        for t in range(3):
            coords[:, t * 24, 0] = float(t * 25.0)
        tm = np.full((n_s, 3, 3), 0.12, dtype=np.float32)
        tm[:, 0, 1], tm[:, 1, 0] = 0.625, 0.500
        pae = np.zeros((n_s, 3, 3), dtype=np.float32)
        pae[:, 0, 1] = pae[:, 1, 0] = 25.0
        return {
            "coords": coords, "pae": pae, "tm_global": tm, "tm_chain": tm,
            "plddt": np.full((n_s, 3 * 24), 82.0, dtype=np.float32),
            "contact_probs": np.zeros((3, 3), dtype=np.float32),
        }

    runner = _make_fake_tpu_runner(_compiled)
    out_cif = tmp_path / "on" / "pred.cif"
    runner.fold_dir(feat_dir, out_path=str(out_cif), recycles=1, samples=1, steps=5, seeds=[101], logical_sidecar=True)
    sidecar = out_cif.parent / "pred_logical_scores.npz"
    with np.load(sidecar, allow_pickle=False) as loaded:
        assert loaded["token_pair_tm_expected"].shape == (2, 2)
        assert loaded["token_has_frame"].tolist() == [True, False]
        assert loaded["token_chain_ids"].tolist() == ["A", "B"]

    # Opt-out skips sidecar
    out_off = tmp_path / "off" / "pred.cif"
    runner.fold_dir(feat_dir, out_path=str(out_off), recycles=1, samples=1, steps=5, seeds=[101], logical_sidecar=False)
    assert out_off.is_file() and not (out_off.parent / "pred_logical_scores.npz").exists()

    # Drop chain_ids from summary so collect_mol1_structures must honor token_chain_ids directly.
    summary_path = out_cif.parent / "pred_summary_confidences.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.pop("chain_ids", None)
    summary_path.write_text(json.dumps(summary), encoding="utf-8")

    task = Mol1TaskInput(
        validation_id="val_pad", candidate_id="cand_pad", model_name=DEFAULT_MOL1_MODEL,
        selection_rank=1, designed_sequence="G", target_sequences=("A",), target_labels=("A",), seed=101,
    )
    res = collect_mol1_structures(
        output_cif=out_cif, task=task, chain_role_map={"target": ["A"], "binder": ["B"]},
        config=Mol1RunnerConfig(samples=1, pose_gate_enabled=False), seed=101,
    )
    assert res[0].metrics["validation_iptm_source"] == "logical_expected_tm"
    assert res[0].metrics["validation_iptm"] == pytest.approx(0.625, abs=1e-6)
    assert res[0].metrics["validation_ipSAE"] == pytest.approx(0.0, abs=1e-6)

    # Explicit token_valid_mask in sidecar also strips padded rows/cols in mol1.py.
    np.savez(
        sidecar,
        token_pair_tm_expected=np.asarray([[0.1, 0.4, 0.99], [0.4, 0.1, 0.99], [0.99, 0.99, 0.1]], dtype=np.float32),
        token_pair_pae=np.asarray([[0.0, 25.0, 0.0], [25.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float32),
        token_has_frame=np.asarray([True, True, True], dtype=bool),
        token_asym_id=np.asarray([1, 2, 1], dtype=np.int32),
        token_chain_ids=np.asarray(["A", "B", "A"], dtype=str),
        token_valid_mask=np.asarray([True, True, False], dtype=bool),
    )
    masked = collect_mol1_structures(
        output_cif=out_cif, task=task, chain_role_map={"target": ["A"], "binder": ["B"]},
        config=Mol1RunnerConfig(samples=1, pose_gate_enabled=False), seed=101,
    )
    assert masked[0].metrics["validation_iptm"] == pytest.approx(0.4, abs=1e-6)
    assert masked[0].metrics["validation_ipSAE"] == pytest.approx(0.0, abs=1e-6)


def test_load_score_atoms_insertion_code_and_template_free_elements(tmp_path: Path) -> None:
    pdb_dir = tmp_path / "pdb_ins"
    pdb_dir.mkdir()
    (pdb_dir / "chain_ids.txt").write_text("A\n", encoding="utf-8")
    (pdb_dir / "template.pdb").write_text(
        "ATOM      1  CA  ALA A 100A      0.000   0.000   0.000  1.00 80.00           C\n"
        "ATOM      2  CA  GLY A10000     24.000   0.000   0.000  1.00 80.00           C\n",
        encoding="utf-8",
    )
    atoms_pdb, *_ = scoring.load_score_atoms(
        pdb_dir, {"batch.tokens": 2.0, "batch.dense": 24.0}, {"batch.asymId": np.asarray([1, 1], dtype=np.int32)}
    )
    assert [(a.seq, a.icode) for a in atoms_pdb] == [(100, "A"), (10000, " ")]

    no_tmpl = tmp_path / "no_tmpl"
    no_tmpl.mkdir()
    (no_tmpl / "chain_ids.txt").write_text("A\n", encoding="utf-8")
    ref_elem = np.zeros((24,), dtype=np.int32)
    ref_mask = np.zeros((24,), dtype=np.float32)
    ref_names = np.zeros((24, 4), dtype=np.int32)
    for slot, (anum, aname) in enumerate([(1, "H"), (6, "CA"), (7, "N"), (8, "O"), (15, "P"), (16, "SG"), (34, "SE"), (0, "NZ")]):
        ref_elem[slot], ref_mask[slot] = anum, 1.0
        for ci, ch in enumerate(aname):
            ref_names[slot, ci] = ord(ch) - 32
    atoms_fb, *_ = scoring.load_score_atoms(
        no_tmpl,
        {"batch.tokens": 1.0, "batch.dense": 24.0},
        {
            "batch.asymId": np.asarray([1], dtype=np.int32),
            "batch.aatype": np.asarray([0], dtype=np.int32),
            "batch.refAtomNameChars": ref_names.reshape(-1),
            "batch.refElement": ref_elem,
            "batch.predDenseAtomMask": ref_mask,
            "batch.residueIndex": np.asarray([1], dtype=np.int32),
        },
    )
    assert [a.element for a in atoms_fb] == ["H", "C", "N", "O", "P", "S", "Se", "N"]
