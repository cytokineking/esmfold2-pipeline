from __future__ import annotations

import hashlib
import io
import json
import math
import os
import stat
import subprocess
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from esmfold2_pipeline.db import CampaignStore, ValidationClaim, initialize_database
from esmfold2_pipeline.frameworks import (
    get_scfv_framework_template_cif,
    get_vhh_framework_template_cif,
)
from esmfold2_pipeline.validation.logical_scoring import (
    logical_cross_role_tm_score,
    logical_ipsae_from_pae,
)
from esmfold2_pipeline.validation.mol1 import (
    DEFAULT_MOL1_MODEL,
    DEFAULT_MOL1_RECYCLES,
    DEFAULT_MOL1_SAMPLES,
    DEFAULT_MOL1_STEPS,
    Mol1RunnerConfig,
    Mol1TaskInput,
    _fetch_mol1_task_inputs,
    _publish_all_structures,
    _run_cf_af3_subprocess,
    build_cf_af3_command,
    check_mol1_environment,
    collect_mol1_structures,
    resolve_cf_af3_binary,
    resolve_mol1_weights_dir,
    run_local_mol1_validation,
)
from esmfold2_pipeline.validation.mol1_inputs import (
    build_mol1_af3_json,
    build_mol1_job_spec,
    build_mol1_template_plan,
    clear_msa_failure_cache,
    fetch_colabfold_target_msas,
    resolve_mol1_target_msas,
    strip_framework_cdr_residues,
    write_single_sequence_a3m,
)
from esmfold2_pipeline.validation.pose import (
    DEFAULT_MAX_IB_RMSD,
    DEFAULT_MIN_FNAT,
    POSE_GATE_SCHEMA,
    evaluate_interface_pose,
    read_structure_chains,
)

AA1_TO_3 = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
DEFAULT_TARGET_SEQ = "ACDEFGHIKLMNPQRSTVWY"
DEFAULT_BINDER_SEQ = "MNPQRSTVWY"


def _make_helix(
    chain_id: str,
    sequence: str,
    *,
    origin: np.ndarray,
    res_ids: list[int] | None = None,
    ins_codes: list[str] | None = None,
    phase: float = 0.0,
) -> list[dict]:
    d = np.array([0.0, 0.0, 1.0])
    u, v = np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0])
    out: list[dict] = []
    for i, aa in enumerate(sequence):
        theta = phase + i * 1.7453
        radial = math.cos(theta) * u + math.sin(theta) * v
        tangent = -math.sin(theta) * u + math.cos(theta) * v
        c = origin + d * (i * 1.5) + 2.3 * radial
        out.append({
            "chain_id": chain_id,
            "res_id": res_ids[i] if res_ids is not None else (i + 1),
            "ins_code": ins_codes[i] if ins_codes is not None else "",
            "res_name": AA1_TO_3[aa],
            "atoms": [
                ("N", "N", c - 0.55 * d - 0.35 * tangent),
                ("CA", "C", c),
                ("C", "C", c + 0.55 * d + 0.35 * tangent),
                ("O", "O", c + 0.90 * d + 0.85 * tangent + 0.25 * radial),
                ("CB", "C", c + 1.45 * radial + 0.2 * d),
            ],
        })
    return out


def _transform(residues: list[dict], *, rot: np.ndarray | None = None, shift: np.ndarray | None = None, pivot: np.ndarray | None = None) -> list[dict]:
    r = np.eye(3) if rot is None else rot
    t = np.zeros(3) if shift is None else shift
    p = np.zeros(3) if pivot is None else pivot
    return [{**res, "atoms": [(n, e, ((c - p) @ r.T) + p + t) for n, e, c in res["atoms"]]} for res in residues]


def _rot_z(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _rot_x(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def _write_pdb(path: Path, residues: list[dict]) -> None:
    lines, num = [], 1
    for res in residues:
        ic = res["ins_code"] or " "
        for name, elem, coord in res["atoms"]:
            lines.append(
                f"ATOM  {num:5d}  {name:<3s} {res['res_name']:>3s} {res['chain_id']:1s}{res['res_id']:4d}{ic:1s}   "
                f"{coord[0]:8.3f}{coord[1]:8.3f}{coord[2]:8.3f}  1.00 80.00          {elem:>2s}"
            )
            num += 1
    path.write_text("\n".join([*lines, "END"]) + "\n", encoding="utf-8")


def _write_cif(path: Path, residues: list[dict]) -> None:
    lines = [
        "data_model", "#", "loop_",
        "_atom_site.group_PDB", "_atom_site.id", "_atom_site.type_symbol", "_atom_site.label_atom_id",
        "_atom_site.label_comp_id", "_atom_site.label_asym_id", "_atom_site.label_entity_id",
        "_atom_site.label_seq_id", "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id", "_atom_site.auth_comp_id", "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id", "_atom_site.pdbx_PDB_model_num",
    ]
    chain_ent: dict[str, int] = {}
    num = 1
    for res in residues:
        cid = res["chain_id"]
        ent = chain_ent.setdefault(cid, len(chain_ent) + 1)
        ic = res["ins_code"] or "?"
        for name, elem, coord in res["atoms"]:
            lines.append(
                f"ATOM {num} {elem} {name} {res['res_name']} {cid} {ent} {res['res_id']} {ic} "
                f"{coord[0]:.3f} {coord[1]:.3f} {coord[2]:.3f} 80.00 {res['res_id']} {res['res_name']} {cid} {name} 1"
            )
            num += 1
    path.write_text("\n".join([*lines, "#"]) + "\n", encoding="utf-8")


def _build_interface_pair(
    target_seq: str = DEFAULT_TARGET_SEQ, binder_seq: str = DEFAULT_BINDER_SEQ
) -> tuple[list[dict], list[dict], list[dict]]:
    t_epi = _make_helix("B", target_seq[:10], origin=np.array([0.0, 0.0, 0.0]))
    t_dist = _make_helix("B", target_seq[10:], origin=np.array([0.0, 18.0, 16.0]), res_ids=list(range(11, 1 + len(target_seq))), phase=0.4)
    b = _make_helix("A", binder_seq, origin=np.array([6.0, 0.0, 0.0]), phase=math.pi)
    pred_t = [{**r, "chain_id": "A"} for r in (t_epi + t_dist)]
    pred_b = [{**r, "chain_id": "B"} for r in b]
    return b + t_epi + t_dist, pred_t, pred_b


def _setup_mol1_campaign(
    root: Path,
    *,
    tasks: list[tuple[str, str, str, str]],
    target_seq: str = DEFAULT_TARGET_SEQ,
    binder_seq: str = DEFAULT_BINDER_SEQ,
    with_target_dir: bool = False,
    max_attempts: int = 2,
) -> tuple[Path, Path]:
    """Create a campaign.sqlite with ref.pdb, pred.cif, and (vid, cid, model, cfg_hash) tasks."""
    ref_res, pred_t, pred_b = _build_interface_pair(target_seq, binder_seq)
    if with_target_dir:
        t_dir = root / "target"
        t_dir.mkdir(parents=True, exist_ok=True)
        _write_cif(t_dir / "normalized_target.cif", pred_t)
        (t_dir / "chain_summary.json").write_text(
            json.dumps({"chains": [{"canonical_chain_id": "A", "sequence": target_seq}]}), encoding="utf-8"
        )
    ref_pdb = root / "ref.pdb"
    pred_cif = root / "pred.cif"
    _write_pdb(ref_pdb, ref_res)
    _write_cif(pred_cif, pred_t + pred_b)

    conn = initialize_database(root / "campaign.sqlite", resolved_config={"target": {"name": "demo", "sequence": target_seq}})
    store = CampaignStore(conn)
    store.create_shard(shard_id="s000", seed=101, batch_index=0, target_key="demo", binder_key="mini", critic_set=["esmfold2"])
    seen_cids: set[str] = set()
    for idx, (vid, cid, model_name, cfg_hash) in enumerate(tasks):
        if cid not in seen_cids:
            seen_cids.add(cid)
            store.record_completed_candidate(
                candidate_id=cid, shard_id="s000", candidate_index=idx, designed_sequence=binder_seq,
                sequence_path=None, binder_chain_id="A", design_metrics={"binder_scaffold": "miniprotein"},
            )
            store.record_completed_critic(candidate_id=cid, critic_name="esmfold2", structure_path="ref.pdb", metrics={"iptm": 0.85})
        store.create_validation_task(
            validation_id=vid, candidate_id=cid, model_name=model_name,
            validation_config_hash=cfg_hash, selection_rank=idx + 1, max_attempts=max_attempts,
        )
    conn.close()
    return ref_pdb, pred_cif


def _write_fake_cf_af3(path: Path, body: str) -> Path:
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


class InterfacePoseGateTest(unittest.TestCase):
    def _eval(self, root: Path, ref_res: list[dict], pred_res: list[dict], **kw):
        ref_pdb, pred_cif = root / "ref.pdb", root / "pred.cif"
        _write_pdb(ref_pdb, ref_res)
        _write_cif(pred_cif, pred_res)
        defaults = dict(ref_target_chains=["B"], ref_binder_chain="A", pred_target_chains=["A"], pred_binder_chain="B")
        defaults.update(kw)
        return evaluate_interface_pose(ref_pdb, pred_cif, **defaults)

    def test_exact_match_mismatch_clash_disabled_and_sparse(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_res, pred_t, pred_b = _build_interface_pair()

            ok = self._eval(root, ref_res, pred_t + pred_b)
            self.assertEqual((ok.pose_schema, ok.status, ok.has_clash), (POSE_GATE_SCHEMA, "ok", False))
            self.assertLess(ok.ib_rmsd, 0.01)
            self.assertAlmostEqual(ok.fnat, 1.0, places=6)

            clash = self._eval(root, ref_res, pred_t + pred_b, has_clash=True)
            self.assertEqual(clash.status, "clash")

            shifted = _transform(pred_b, rot=_rot_z(60.0), shift=np.array([7.0, 5.0, 0.0]))
            mm = self._eval(root, ref_res, pred_t + shifted)
            self.assertEqual(mm.status, "pose_mismatch")
            self.assertGreater(mm.ib_rmsd, DEFAULT_MAX_IB_RMSD)
            self.assertLess(mm.fnat, DEFAULT_MIN_FNAT)

            # Disabled gate allows mismatch, still vetoes clash.
            self.assertEqual(self._eval(root, ref_res, pred_t + shifted, pose_gate_enabled=False).status, "ok")
            self.assertEqual(self._eval(root, ref_res, pred_t + shifted, pose_gate_enabled=False, has_clash=True).status, "clash")

            # Sparse interface (<6 native contacts) -> unverified_pose.
            t_far = _make_helix("B", "ACDEFGHIKL", origin=np.array([0.0, 0.0, 0.0]))
            b_far = _make_helix("A", "MNPQRSTVWY", origin=np.array([25.0, 0.0, 0.0]))
            sp = self._eval(root, b_far + t_far, [{**r, "chain_id": "A"} for r in t_far] + [{**r, "chain_id": "B"} for r in b_far])
            self.assertEqual(sp.status, "unverified_pose")

    def test_domain_hinge_rescue_and_homodimer_symmetry(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_res, pred_t, pred_b = _build_interface_pair(target_seq="ACDEFGHIKLMNPQRSTVWYACDEFGHIKL")
            distal_hinged = _transform(pred_t[10:], rot=_rot_z(45.0), shift=np.array([15.0, -8.0, 6.0]), pivot=np.array([0.0, 18.0, 16.0]))
            pred_hinged = _transform(pred_t[:10] + distal_hinged + pred_b, rot=_rot_x(25.0) @ _rot_z(30.0), shift=np.array([12.0, -7.0, 9.0]))
            m = self._eval(root, ref_res, pred_hinged)
            self.assertEqual(m.status, "ok")
            self.assertGreater(m.global_binder_rmsd, 3.0)
            self.assertLess(m.ib_rmsd, 1.0)
            self.assertGreaterEqual(m.fnat, 0.8)

            # Homodimer target chain swap rescued by symmetry permutation.
            t1 = _make_helix("B", "ACDEFGHIKL", origin=np.array([0.0, 0.0, 0.0]))
            t2 = _make_helix("C", "ACDEFGHIKL", origin=np.array([0.0, 22.0, 0.0]))
            b = _make_helix("A", "MNPQRSTVWY", origin=np.array([6.0, 0.0, 0.0]), phase=math.pi)
            pred_swap = [{**r, "chain_id": "A"} for r in t2] + [{**r, "chain_id": "B"} for r in t1] + [{**r, "chain_id": "C"} for r in b]
            sym = self._eval(
                root, b + t1 + t2, pred_swap,
                ref_target_chains=["B", "C"], ref_binder_chain="A", pred_target_chains=["A", "B"], pred_binder_chain="C",
            )
            self.assertEqual(sym.status, "ok")
            self.assertLess(sym.ib_rmsd, 0.01)
            self.assertAlmostEqual(sym.fnat, 1.0, places=6)

    def test_missing_reference_fails_closed_on_enabled_pose_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_res, pred_t, pred_b = _build_interface_pair()
            ref_pdb, pred_cif = root / "ref.pdb", root / "pred.cif"
            _write_pdb(ref_pdb, ref_res)
            _write_cif(pred_cif, pred_t + pred_b)

            self.assertEqual(
                evaluate_interface_pose("", pred_cif, ref_target_chains=(), ref_binder_chain="A", pred_target_chains=["A"], pred_binder_chain="B").status,
                "unverified_pose",
            )
            self.assertEqual(
                evaluate_interface_pose(ref_pdb, pred_cif, ref_target_chains=(), ref_binder_chain="A", pred_target_chains=["A"], pred_binder_chain="B").status,
                "unverified_pose",
            )
            self.assertEqual(
                evaluate_interface_pose("", pred_cif, ref_target_chains=(), ref_binder_chain="A", pred_target_chains=(), pred_binder_chain="B").status,
                "ok",
            )

            (root / "pred_summary_confidences.json").write_text(
                json.dumps({"chain_pair_iptm": [[0.9, 0.8], [0.8, 0.9]], "has_clash": 0.0}), encoding="utf-8"
            )
            task = Mol1TaskInput(
                validation_id="val_noref", candidate_id="cand_noref", model_name=DEFAULT_MOL1_MODEL, selection_rank=1,
                designed_sequence=DEFAULT_BINDER_SEQ, target_sequences=(DEFAULT_TARGET_SEQ,), target_labels=("A",),
                seed=101, reference_structure_path=None, ref_target_chains=(),
            )
            collected = collect_mol1_structures(
                output_cif=pred_cif, task=task, chain_role_map={"target": ["A"], "binder": ["B"]},
                config=Mol1RunnerConfig(samples=1, pose_gate_enabled=True),
            )
            self.assertEqual((collected[0].status, collected[0].metrics["validation_passed"], collected[0].metrics["pose_status"]), ("rejected", False, "unverified_pose"))


class Mol1InputsTest(unittest.TestCase):
    def tearDown(self) -> None:
        clear_msa_failure_cache()

    def test_slot0_slot1_templates_and_insertion_code_cdr_stripping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t_dir = root / "target"
            t_dir.mkdir()
            norm = t_dir / "normalized_target.cif"
            _write_cif(norm, _make_helix("A", "ACDEFGHIKL", origin=np.zeros(3)) + _make_helix("B", "MNPQRSTVWY", origin=np.array([10.0, 0.0, 0.0])))
            (t_dir / "chain_summary.json").write_text(
                json.dumps({"chains": [{"canonical_chain_id": "A", "sequence": "ACDEFGHIKL"}, {"canonical_chain_id": "B", "sequence": "MNPQRSTVWY"}]}),
                encoding="utf-8",
            )
            vhh_cif = get_vhh_framework_template_cif("caplacizumab_vhh")
            scfv_cif = get_scfv_framework_template_cif("trastuzumab")
            assert vhh_cif is not None and scfv_cif is not None
            vhh_plan = build_mol1_template_plan(
                root, target_sequences=("ACDEFGHIKL", "MNPQRSTVWY"), binder_count=1,
                binder_scaffold="vhh", framework="caplacizumab_vhh", framework_source="builtin",
            )
            self.assertEqual(vhh_plan.template_arg, f"{norm.resolve()}:A@0+{norm.resolve()}:B@1,{vhh_cif.resolve()}:A@2")
            scfv_plan = build_mol1_template_plan(
                root, target_sequences=("ACDEFGHIKL", "MNPQRSTVWY"), binder_count=1,
                binder_scaffold="scfv", framework="trastuzumab", framework_source="builtin",
            )
            self.assertEqual(scfv_plan.binder_template_path, scfv_cif.resolve())

            # Insertion-code CDR stripping (tuple and JSON-decoded list forms) + cache hit
            src_cif = root / "custom_fw.cif"
            _write_cif(src_cif, _make_helix("A", "ACDEF", origin=np.zeros(3), res_ids=[99, 100, 100, 100, 102], ins_codes=["", "", "A", "B", ""]))
            stripped1, kept = strip_framework_cdr_residues(src_cif, {"A": [(100, "A")]}, root / "tpl_cache")
            stripped2, _ = strip_framework_cdr_residues(src_cif, json.loads('{"A": [[100, "A"]]}'), root / "tpl_cache")
            self.assertEqual((kept, stripped1), (["A"], stripped2))
            chains = read_structure_chains(stripped1)
            self.assertEqual((chains["A"].sequence, chains["A"].res_ids, chains["A"].ins_codes), ("ACEF", (99, 100, 100, 102), ("", "", "B", "")))

    def test_cached_target_msa_multichain_csv_and_failure_cooldown(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cache_dir = root / "msa_cache"
            binder_seq = "EVQLVESGGGLVQPG"
            self.assertEqual(write_single_sequence_a3m(binder_seq, cache_dir).read_text(encoding="utf-8"), f">query\n{binder_seq}\n")

            long_t, short_t = DEFAULT_TARGET_SEQ, "WWWWWGGGGG"
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
                payload = f">101\n{long_t}\n>hit1\n{long_t}\n".encode()
                info = tarfile.TarInfo("uniref.a3m")
                info.size = len(payload)
                tf.addfile(info, io.BytesIO(payload))
            calls: list[str] = []

            def _fake_http(url: str, *, data: bytes | None = None, timeout: float = 15.0) -> bytes:
                calls.append(url)
                if url.endswith("/ticket/msa"):
                    assert data is not None and binder_seq.encode() not in data and short_t.encode() not in data
                    return json.dumps({"id": "t1", "status": "COMPLETE"}).encode()
                return tar_buf.getvalue()

            with patch("esmfold2_pipeline.validation.mol1_inputs._http_request_bytes", side_effect=_fake_http):
                fetched, warns = fetch_colabfold_target_msas([long_t, short_t], cache_dir, server_url="https://msa.example.org", quiet=True)
            self.assertEqual((warns, list(fetched), len(calls)), ((), [long_t], 2))
            with patch("esmfold2_pipeline.validation.mol1_inputs._http_request_bytes", side_effect=AssertionError("network")):
                self.assertEqual(fetch_colabfold_target_msas([long_t], cache_dir, server_url="https://msa.example.org", quiet=True)[0][long_t], fetched[long_t])

            # Multi-chain CSV + fallback row + local target_msa_dir
            seq_b, seq_c = "MNPQRSTVWYACDEFGHIKL", "VVVVVVVVVVVVVVVVVVVV"
            a_a3m, b_a3m, fb_a3m = root / "A.a3m", root / "B.a3m", root / "fb.a3m"
            for p, s in ((a_a3m, long_t), (b_a3m, seq_b), (fb_a3m, seq_c)):
                p.write_text(f">q\n{s}\n", encoding="utf-8")
            map_csv = root / "map.csv"
            map_csv.write_text(f"target_name,chain,unpaired_msa_path\nDemo,A,{a_a3m}\nDemo,B,{b_a3m}\nDemo,,{fb_a3m}\n", encoding="utf-8")
            res_csv, w_csv = resolve_mol1_target_msas(
                root, target_sequences=(long_t, seq_b, seq_c), target_labels=("A", "B", "C"), target_name="Demo",
                config=Mol1RunnerConfig(use_msa=False, target_msa_map_csv=map_csv).msa_config(campaign_dir=root),
            )
            self.assertEqual(w_csv, ())
            self.assertEqual({k: Path(v) for k, v in res_csv.items()}, {long_t: a_a3m.resolve(), seq_b: b_a3m.resolve(), seq_c: fb_a3m.resolve()})

            # Failure cooldown prevents repeated stalls
            fail_calls = 0

            def _fail(*a, **kw):
                nonlocal fail_calls
                fail_calls += 1
                raise OSError("down")

            with patch("esmfold2_pipeline.validation.mol1_inputs._http_request_bytes", side_effect=_fail):
                r1, w1 = fetch_colabfold_target_msas([seq_c], cache_dir, server_url="https://msa.example.org", quiet=True)
                r2, w2 = fetch_colabfold_target_msas([seq_c], cache_dir, server_url="https://msa.example.org", quiet=True)
            self.assertEqual((r1, r2, fail_calls), ({}, {}, 1))
            self.assertTrue(w1 and w2)

    def test_af3_json_job_spec_commands_and_preflight(self) -> None:
        payload = build_mol1_af3_json(
            job_name="demo", target_sequences=("ACDEFGHIKL", "MNPQRSTVWY"), binder_sequences=("GGGSGGGSGG",),
            seed=101, target_unpaired_msa_paths=("/tmp/t0.a3m", "/tmp/t1.a3m"), cyclize_peptide=True,
        )
        self.assertEqual(payload["chain_role_map"], {"target": ["A", "B"], "binder": ["C"]})
        self.assertEqual(payload["bondedAtomPairs"], [[["C", 1, "N"], ["C", 10, "C"]]])

        cmd = build_cf_af3_command(
            "/opt/cf-af3", out_path="/tmp/o.cif", sequences=("ACDEF", "MNPQR"), template_arg="/tmp/t.cif:A@0",
            a3m_paths=("/tmp/t.a3m", "/tmp/b.a3m"), recycles=DEFAULT_MOL1_RECYCLES, samples=DEFAULT_MOL1_SAMPLES,
            steps=DEFAULT_MOL1_STEPS, seed=101, no_fp8=True, weights_dir="/weights", memory_gb=24,
        )
        self.assertEqual(cmd[:5], ["/opt/cf-af3", "--model=mol1", "--recycles=19", "--samples=5", "--steps=200"])
        for flag in ("--sequence=ACDEF:MNPQR", "--seed=101", "--template=/tmp/t.cif:A@0", "--a3m=/tmp/t.a3m,/tmp/b.a3m", "--no-fp8", "--memory=24"):
            self.assertIn(flag, cmd)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            t_a3m = root / "t.a3m"
            t_a3m.write_text(f">q\n{DEFAULT_TARGET_SEQ}\n", encoding="utf-8")
            spec = build_mol1_job_spec(
                job_name="s", campaign_dir=root, target_sequences=(DEFAULT_TARGET_SEQ,),
                binder_sequences=(DEFAULT_BINDER_SEQ,), target_msa_by_seq={DEFAULT_TARGET_SEQ: str(t_a3m)},
            )
            self.assertEqual(Path(spec.a3m_paths[0]), t_a3m.resolve())
            self.assertEqual(Path(spec.a3m_paths[1]).read_text(encoding="utf-8"), f">query\n{DEFAULT_BINDER_SEQ}\n")

            fake_bin = _write_fake_cf_af3(root / "cf-af3", "print('usage: cf-af3 --model=mol1')\n")
            wdir = root / "weights"
            wdir.mkdir()
            (wdir / "mol1.int8.bin.zst").write_bytes(b"mol1-bytes")
            sha = hashlib.sha256(b"mol1-bytes").hexdigest()
            with patch.dict(os.environ, {"CF_AF3_BIN": str(fake_bin), "LOCALFOLD_WEIGHTS_DIR": str(wdir)}):
                self.assertEqual((resolve_cf_af3_binary(), resolve_mol1_weights_dir()), (fake_bin.resolve(), wdir.resolve()))
            self.assertTrue(check_mol1_environment(cf_af3_binary=fake_bin, weights_dir=wdir, expected_sha256=sha).ok)
            self.assertFalse(check_mol1_environment(cf_af3_binary=fake_bin, weights_dir=wdir, expected_sha256="0" * 64).ok)


class Mol1RunnerTest(unittest.TestCase):
    def test_end_to_end_batched_npz_and_json_fallback_plus_incomplete_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, good_cif = _setup_mol1_campaign(
                root,
                tasks=[
                    ("val_cand_pass", "cand_pass", DEFAULT_MOL1_MODEL, "cfg0123456789abc"),
                    ("val_cand_bad_pose", "cand_bad_pose", DEFAULT_MOL1_MODEL, "cfg0123456789abc"),
                ],
                with_target_dir=True,
            )
            _, pred_t, pred_b = _build_interface_pair()
            bad_cif = root / "bad.cif"
            _write_cif(bad_cif, pred_t + _transform(pred_b, rot=_rot_z(75.0), shift=np.array([8.0, 6.0, 0.0])))

            n_t, n_b = len(DEFAULT_TARGET_SEQ), len(DEFAULT_BINDER_SEQ)
            n_tok = n_t + n_b
            asym = np.array([0] * n_t + [1] * n_b, dtype=np.int32)
            has_frame = np.ones((n_tok,), dtype=bool)
            npz_dir = root / "npz"
            npz_dir.mkdir()
            exp_iptms, exp_ipsaes = [], []
            for k in range(5):
                tm = np.full((n_tok, n_tok), 0.70 + 0.02 * k, dtype=np.float64)
                pae = np.full((n_tok, n_tok), 0.5 + 0.1 * k, dtype=np.float64)
                np.savez(
                    npz_dir / f"s{k}.npz",
                    token_pair_tm_expected=tm, token_asym_id=asym, token_has_frame=has_frame,
                    token_pair_tm_normalization_count=np.array(n_tok, dtype=np.int32),
                    token_pair_pae=pae, chain_ids=np.array(["A", "B"]),
                )
                exp_iptms.append(float(logical_cross_role_tm_score(tm, binder_mask=asym == 1, target_mask=asym == 0, source_valid_mask=has_frame, denominator_epsilon=1e-8)))
                exp_ipsaes.append(float(logical_ipsae_from_pae(pae, binder_mask=asym == 1, target_mask=asym == 0, pae_cutoff=15.0, source_valid_mask=has_frame)["value"]))

            inv_log = root / "inv.log"
            fake_bin = _write_fake_cf_af3(
                root / "fake_cf_af3.py",
                f"""import json, shlex, shutil, sys
from pathlib import Path
with open({str(inv_log)!r}, "a") as f: f.write("1\\n")
bf = Path([a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--batch=")][0])
for ln in [l.strip() for l in bf.read_text().splitlines() if l.strip()]:
    out_cif = Path(shlex.split(ln)[0]); stem = out_cif.with_suffix("")
    is_pass = "cand_pass" in str(out_cif)
    src = Path({str(good_cif)!r} if is_pass else {str(bad_cif)!r})
    shutil.copyfile(src, out_cif)
    for k in range(5):
        shutil.copyfile(src, f"{{stem}}_sample{{k}}.cif")
        Path(f"{{stem}}_sample{{k}}_summary_confidences.json").write_text(json.dumps({{
            "chain_ids": ["A", "B"], "chain_pair_iptm": [[0.99, 0.50 + 0.03 * k], [0.50 + 0.03 * k, 0.99]],
            "ptm": 0.72 + 0.01 * k, "iptm": 0.95, "ranking_score": 0.65 + 0.02 * k, "has_clash": 0.0,
        }}))
        if is_pass:
            shutil.copyfile(Path({str(npz_dir)!r}) / f"s{{k}}.npz", f"{{stem}}_sample{{k}}_logical_scores.npz")
        else:
            Path(f"{{stem}}_sample{{k}}_confidences.json").write_text(json.dumps({{
                "token_chain_ids": ["A"] * {n_t} + ["B"] * {n_b}, "pae": [[3.0] * {n_tok} for _ in range({n_tok})],
            }}))
""",
            )
            res = run_local_mol1_validation(
                root, worker_id="w-test",
                config=Mol1RunnerConfig(cf_af3_binary=fake_bin, use_msa=False, samples=5, batch_size=2, min_validation_iptm=0.50, min_validation_ipsae=0.30),
            )
            self.assertEqual((res.completed_tasks, res.recorded_structures, res.failed_tasks), (2, 10, 0))
            self.assertEqual(len(inv_log.read_text().splitlines()), 1)

            conn = initialize_database(root / "campaign.sqlite")
            try:
                rows = {r["validation_id"]: r for r in conn.execute("SELECT validation_id, output_structure_path, metrics_json FROM validation_tasks")}
            finally:
                conn.close()
            pm, bm = json.loads(rows["val_cand_pass"]["metrics_json"]), json.loads(rows["val_cand_bad_pose"]["metrics_json"])
            self.assertTrue(pm["validation_passed"] and pm["pose_status"] == "ok" and pm["validation_iptm_source"] == "logical_expected_tm")
            self.assertAlmostEqual(pm["validation_iptm"], sum(exp_iptms) / 5.0, places=5)
            self.assertAlmostEqual(pm["validation_ipSAE"], sum(exp_ipsaes) / 5.0, places=5)
            self.assertTrue(str(rows["val_cand_pass"]["output_structure_path"]).startswith("validation/mol_1/structures/passing/"))

            self.assertFalse(bm["validation_passed"])
            self.assertEqual((bm["pose_status"], bm["validation_iptm_source"]), ("pose_mismatch", "chain_pair_iptm"))
            self.assertAlmostEqual(bm["validation_iptm"], 0.56, places=5)
            self.assertTrue(str(rows["val_cand_bad_pose"]["output_structure_path"]).startswith("validation/mol_1/structures/rejected/"))

            # Incomplete sample guard
            inc = root / "inc.cif"
            inc.write_text("data_x\n")
            (root / "inc_sample0.cif").write_text("data_x\n")
            (root / "inc_sample0_summary_confidences.json").write_text(json.dumps({"chain_pair_iptm": [[0.9, 0.7], [0.7, 0.9]], "has_clash": 0.0}))
            with self.assertRaisesRegex(RuntimeError, "incomplete Mol-1 samples"):
                collect_mol1_structures(
                    output_cif=inc,
                    task=Mol1TaskInput("v", "c", DEFAULT_MOL1_MODEL, 1, "MNPQR", ("ACDEF",), ("A",), 101),
                    chain_role_map={"target": ["A"], "binder": ["B"]},
                    config=Mol1RunnerConfig(samples=5, require_complete_samples=True),
                )

    def test_multi_seed_aggregation_and_persisted_warnings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, pred_cif = _setup_mol1_campaign(
                root,
                tasks=[("val_ms", "cand_ms", DEFAULT_MOL1_MODEL, "cfg1"), ("val_cand_fail", "cand_fail", DEFAULT_MOL1_MODEL, "cfg1")],
                with_target_dir=True,
                max_attempts=1,
            )
            # Trigger template chain-count warning (drop chain_summary so CIF chains are inspected)
            _, pred_t, _ = _build_interface_pair()
            (root / "target" / "chain_summary.json").unlink()
            _write_cif(root / "target" / "normalized_target.cif", pred_t + _make_helix("Z", "GGGGGGGGGG", origin=np.array([30.0, 0.0, 0.0])))

            batch_log = root / "batch.json"
            fake_bin = _write_fake_cf_af3(
                root / "fake_ms.py",
                f"""import json, shlex, shutil, sys
from pathlib import Path
bf = Path([a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--batch=")][0])
lines = [l.strip() for l in bf.read_text().splitlines() if l.strip()]
Path({str(batch_log)!r}).write_text(json.dumps(lines))
for ln in lines:
    toks = shlex.split(ln); out_cif = Path(toks[0])
    if "cand_fail" in str(out_cif): continue
    seed = int([t.split("=", 1)[1] for t in toks if t.startswith("--seed=")][0])
    stem = out_cif.with_suffix(""); shutil.copyfile({str(pred_cif)!r}, out_cif)
    base = 0.60 if seed == 101 else 0.80
    for k in range(2):
        shutil.copyfile({str(pred_cif)!r}, f"{{stem}}_seed{{seed}}_sample{{k}}.cif")
        Path(f"{{stem}}_seed{{seed}}_sample{{k}}_summary_confidences.json").write_text(
            json.dumps({{"chain_pair_iptm": [[0.9, base + 0.04 * k], [base + 0.04 * k, 0.9]], "has_clash": 0.0}})
        )
    Path(f"{{stem}}_summary_confidences.json").write_text(json.dumps({{"chain_pair_iptm": [[0.9, 0.11], [0.11, 0.9]], "has_clash": 0.0}}))
sys.exit(1)
""",
            )
            with patch("esmfold2_pipeline.validation.mol1.resolve_mol1_target_msas", return_value=({}, ("simulated msa timeout",))):
                res = run_local_mol1_validation(
                    root, worker_id="w-ms",
                    config=Mol1RunnerConfig(cf_af3_binary=fake_bin, use_msa=True, seeds=(101, 202), samples=2, batch_size=2),
                )
            self.assertEqual((res.completed_tasks, res.recorded_structures, res.failed_tasks), (1, 4, 1))
            conn = initialize_database(root / "campaign.sqlite")
            try:
                m_ok = json.loads(conn.execute("SELECT metrics_json FROM validation_tasks WHERE validation_id='val_ms'").fetchone()[0])
                m_fail = json.loads(conn.execute("SELECT metrics_json FROM validation_tasks WHERE validation_id='val_cand_fail'").fetchone()[0])
                sids = sorted(r[0] for r in conn.execute("SELECT structure_id FROM validation_structures WHERE validation_id='val_ms'"))
            finally:
                conn.close()
            self.assertEqual((m_ok["samples_parsed"], m_ok["seeds"]), (4, [101, 202]))
            self.assertAlmostEqual(m_ok["validation_iptm"], 0.72, places=6)
            self.assertAlmostEqual(m_ok["validation_best_iptm"], 0.84, places=6)
            self.assertEqual(sids, ["seed101_sample0", "seed101_sample1", "seed202_sample0", "seed202_sample1"])
            for m in (m_ok, m_fail):
                self.assertEqual(m["msa_warnings"], ["simulated msa timeout"])
                self.assertTrue(m["template_warnings"] and not m["template_used"])

    def test_model_hash_isolation_rejection_reason_and_lease_fencing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, pred_cif = _setup_mol1_campaign(
                root,
                tasks=[
                    ("val_px", "cand_1", "protenix-v2", "hash_px"),
                    ("val_m4", "cand_1", DEFAULT_MOL1_MODEL, "hash_4s"),
                    ("val_m1", "cand_1", DEFAULT_MOL1_MODEL, "hash_1s"),
                ],
            )
            fake_bin = _write_fake_cf_af3(
                root / "fake_cfg.py",
                f"""import json, shutil, sys
from pathlib import Path
out_cif = Path([a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")][0])
shutil.copyfile({str(pred_cif)!r}, out_cif)
Path(f"{{out_cif.with_suffix('')}}_summary_confidences.json").write_text(
    json.dumps({{"chain_pair_iptm": [[0.9, 0.50], [0.50, 0.9]], "has_clash": 0.0}})
)
""",
            )
            res = run_local_mol1_validation(
                root, worker_id="w-cfg",
                config=Mol1RunnerConfig(
                    cf_af3_binary=fake_bin, validation_config_hash="hash_1s", use_msa=False,
                    samples=1, batch_size=4, seeds=(101,), min_validation_iptm=0.80,
                ),
            )
            self.assertEqual((res.completed_tasks, res.recorded_structures), (1, 1))
            conn = initialize_database(root / "campaign.sqlite")
            try:
                rows = {r["validation_id"]: r for r in conn.execute("SELECT validation_id, status, rejection_reason FROM validation_tasks")}
                self.assertEqual((rows["val_px"]["status"], rows["val_m4"]["status"], rows["val_m1"]["status"]), ("pending", "pending", "completed"))
                self.assertIn("validation_iptm 0.5000 below threshold 0.8000", rows["val_m1"]["rejection_reason"])
                # Explicit model-mismatch guards
                with self.assertRaisesRegex(ValueError, "model_name"):
                    _fetch_mol1_task_inputs(
                        conn, root=root,
                        claims=[ValidationClaim("val_px", 1, "cand_1", "protenix-v2", "hash_px", 1)],
                        target_sequences=(DEFAULT_TARGET_SEQ,), target_labels=("A",), expected_model_name=DEFAULT_MOL1_MODEL,
                    )
                with self.assertRaisesRegex(ValueError, "refusing to publish"):
                    _publish_all_structures(
                        root, CampaignStore(conn),
                        Mol1TaskInput("v", "c", "protenix-v2", 1, DEFAULT_BINDER_SEQ, (DEFAULT_TARGET_SEQ,), ("A",), 101),
                        (), None, expected_model_name=DEFAULT_MOL1_MODEL,  # type: ignore[arg-type]
                    )
            finally:
                conn.close()

        # Lease loss fencing: stale worker must not overwrite replacement worker artifacts/DB row.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, pred_cif = _setup_mol1_campaign(root, tasks=[("val_race", "cand_race", DEFAULT_MOL1_MODEL, "cfg_race")])
            sentinel_rel = "validation/mol_1/structures/passing/cand_race__mol_1__seed101__sample00.cif"
            sentinel_path = root / sentinel_rel
            db_path = root / "campaign.sqlite"
            fake_stale = _write_fake_cf_af3(
                root / "fake_stale.py",
                f"""import json, shutil, sys
from pathlib import Path
from esmfold2_pipeline.db import CampaignStore, connect_database
out_cif = Path([a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--out=")][0])
shutil.copyfile({str(pred_cif)!r}, out_cif)
Path(f"{{out_cif.with_suffix('')}}_summary_confidences.json").write_text(json.dumps({{"chain_pair_iptm": [[0.9, 0.82], [0.82, 0.9]], "has_clash": 0.0}}))
conn = connect_database({str(db_path)!r}); store = CampaignStore(conn)
store.recover_stale_validation_tasks(stale_before="9999-01-01T00:00:00.000Z")
active = store.claim_next_pending_validation_task(worker_id="mol1-active", model_name={DEFAULT_MOL1_MODEL!r})
Path({str(sentinel_path)!r}).parent.mkdir(parents=True, exist_ok=True)
Path({str(sentinel_path)!r}).write_bytes(b"active_sentinel\\n")
am = {{"validation_iptm": 0.93, "pose_status": "ok", "validation_passed": True}}
store.record_validation_structure(validation_id=active.validation_id, structure_id="seed101_sample0", candidate_id=active.candidate_id, model_name=active.model_name, seed=101, sample_rank=0, status="passing", structure_path={sentinel_rel!r}, metrics=am)
store.complete_validation_task(validation_id=active.validation_id, attempt_id=active.attempt_id, output_structure_path={sentinel_rel!r}, metrics=am, worker_id="mol1-active", expected_attempt_count=active.attempt_count)
conn.close()
""",
            )
            res = run_local_mol1_validation(
                root, worker_id="mol1-stale",
                config=Mol1RunnerConfig(cf_af3_binary=fake_stale, use_msa=False, samples=1, batch_size=1, seeds=(101,), env={"PYTHONPATH": os.pathsep.join(sys.path)}),
            )
            self.assertEqual((res.completed_tasks, res.failed_tasks, res.recorded_structures), (0, 0, 0))
            self.assertEqual(sentinel_path.read_bytes(), b"active_sentinel\n")
            conn = initialize_database(db_path)
            try:
                row = conn.execute("SELECT status, claim_worker_id, attempt_count, iptm FROM validation_tasks WHERE validation_id='val_race'").fetchone()
                self.assertEqual((row["status"], row["claim_worker_id"], row["attempt_count"]), ("completed", "mol1-active", 2))
                self.assertAlmostEqual(row["iptm"], 0.93)
            finally:
                conn.close()

    def test_tpu_subprocess_isolation_and_install_script(self) -> None:
        captured: dict[str, dict[str, str]] = {}

        class _FakeProc:
            def __init__(self, args, env, **kw):
                captured["env"] = dict(env)
                self.args, self.pid, self.returncode = args, 123, 0
            communicate = lambda self, timeout=None: ("ok", "")

        clean_env = {k: v for k, v in os.environ.items() if k not in {"TPU_ACCELERATOR_TYPE", "TPU_VISIBLE_CHIPS", "TPU_NAME", "PJRT_DEVICE"}}
        clean_env["CUDA_VISIBLE_DEVICES"] = "9"
        with patch.dict(os.environ, clean_env, clear=True), patch("esmfold2_pipeline.validation.mol1.subprocess.Popen", side_effect=_FakeProc):
            rc, _, _ = _run_cf_af3_subprocess(["cf-af3"], env={"TPU_ACCELERATOR_TYPE": "v5litepod-4"}, gpu_id="1", timeout_seconds=10, heartbeat_interval_seconds=5.0)
        self.assertEqual((rc, captured["env"]["TPU_VISIBLE_CHIPS"]), (0, "1"))
        self.assertNotIn("CUDA_VISIBLE_DEVICES", captured["env"])

        with tempfile.TemporaryDirectory() as tmp:
            vf = Path(tmp) / "vendor"
            vf.write_text("0x1ae0\n")
            with (
                patch.dict(os.environ, clean_env, clear=True),
                patch("esmfold2_pipeline.runtime.memory.glob.glob", side_effect=lambda p: [str(vf)] if p == "/sys/bus/pci/devices/*/vendor" else []),
                patch("esmfold2_pipeline.validation.mol1.subprocess.Popen", side_effect=_FakeProc),
            ):
                rc, _, _ = _run_cf_af3_subprocess(["cf-af3"], env=None, gpu_id="2", timeout_seconds=10, heartbeat_interval_seconds=5.0)
            self.assertEqual((rc, captured["env"]["TPU_VISIBLE_CHIPS"]), (0, "2"))
            self.assertNotIn("CUDA_VISIBLE_DEVICES", captured["env"])

        script = Path(__file__).resolve().parents[1] / "scripts" / "install_mol1.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(script)], capture_output=True, check=False).returncode, 0)
        hp = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True, check=False)
        self.assertEqual(hp.returncode, 0)
        for token in ("--tpu", "--expected-sha256", "--ref", "mol1_tpu"):
            self.assertIn(token, hp.stdout)


if __name__ == "__main__":
    unittest.main()
