from __future__ import annotations

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from esmfold2_pipeline.artifact_layout import structure_relpath
from esmfold2_pipeline.artifacts import write_text_atomic
from esmfold2_pipeline.db import CampaignStore, connect_database
from esmfold2_pipeline.esm_adapter import DesignCandidateArtifact
from esmfold2_pipeline.execution import run_campaign
from esmfold2_pipeline.planning import plan_campaign
from esmfold2_pipeline.validation import (
    DEFAULT_VALIDATE_MODEL,
    MOL1_VALIDATE_MODEL,
    PROTENIX_VALIDATE_MODEL,
    ValidationPlanConfig,
    is_mol1_model,
    is_protenix_model,
    plan_validation_tasks,
)


class ValidationPlanningTest(unittest.TestCase):
    def test_validation_config_hash_ignores_clone_dependent_mtimes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            checkpoint_dir = Path(tmpdir) / "checkpoints"
            checkpoint_dir.mkdir()
            checkpoint = checkpoint_dir / "protenix-v2.pt"
            checkpoint.write_bytes(b"checkpoint")

            initial_hash = ValidationPlanConfig(
                model_name="protenix-v2",
                checkpoint_dir=checkpoint_dir,
            ).validation_config_hash

            checkpoint.touch()
            checkpoint_dir.touch()
            touched_hash = ValidationPlanConfig(
                model_name="protenix-v2",
                checkpoint_dir=checkpoint_dir,
            ).validation_config_hash
            self.assertEqual(initial_hash, touched_hash)

            checkpoint.unlink()
            checkpoint_dir.rmdir()
            checkpoint_dir.mkdir()
            checkpoint = checkpoint_dir / "protenix-v2.pt"
            checkpoint.write_bytes(b"checkpoint")
            recreated_hash = ValidationPlanConfig(
                model_name="protenix-v2",
                checkpoint_dir=checkpoint_dir,
            ).validation_config_hash
            self.assertEqual(initial_hash, recreated_hash)

            checkpoint.write_bytes(b"CHECKPOINT")
            changed_hash = ValidationPlanConfig(
                model_name="protenix-v2",
                checkpoint_dir=checkpoint_dir,
            ).validation_config_hash
            self.assertNotEqual(initial_hash, changed_hash)

    def test_validation_config_hash_includes_runtime_msa_and_filter_settings(self) -> None:
        base = ValidationPlanConfig(
            model_name="protenix-v2",
            top_k=2,
            min_esm_iptm=0.6,
        )

        self.assertEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=3,
                min_esm_iptm=0.6,
            ).validation_config_hash,
        )
        self.assertNotEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=2,
                min_esm_iptm=0.7,
            ).validation_config_hash,
        )
        self.assertNotEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=2,
                min_esm_iptm=0.6,
                seeds=(101, 202),
            ).validation_config_hash,
        )
        self.assertNotEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=2,
                min_esm_iptm=0.6,
                n_sample=2,
            ).validation_config_hash,
        )
        self.assertNotEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=2,
                min_esm_iptm=0.6,
                target_msa_mode="server",
                msa_server_url="https://msa.example/",
            ).validation_config_hash,
        )
        self.assertNotEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=2,
                min_esm_iptm=0.6,
                binder_msa_mode="single_sequence",
                use_msa=True,
            ).validation_config_hash,
        )
        self.assertNotEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=2,
                min_esm_iptm=0.6,
                validation_hotspot_cutoff_angstrom=4.0,
            ).validation_config_hash,
        )
        self.assertNotEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=2,
                min_esm_iptm=0.6,
                use_template="false",
            ).validation_config_hash,
        )
        self.assertNotEqual(
            base.validation_config_hash,
            ValidationPlanConfig(
                model_name="protenix-v2",
                top_k=2,
                min_esm_iptm=0.6,
                ipsae_pae_cutoff=12.0,
            ).validation_config_hash,
        )

    def test_validate_plan_filters_deduplicates_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = _run_fake_campaign(Path(tmpdir), num_designs=4)

            result = plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(
                    model_name="protenix-v2",
                    top_k=2,
                    min_esm_iptm=0.6,
                ),
            )

            self.assertEqual(result.candidate_count, 3)
            self.assertEqual(result.selected_count, 2)
            self.assertEqual(result.created_count, 2)
            self.assertEqual(result.existing_count, 0)

            rows = _validation_rows(campaign_dir)
            self.assertEqual(
                [(row["selection_rank"], row["candidate_id"]) for row in rows],
                [
                    (1, "ctla4_mp_seed3"),
                    (2, "ctla4_mp_seed2"),
                ],
            )
            self.assertEqual(
                {row["validation_config_hash"] for row in rows},
                {result.validation_config_hash},
            )
            self.assertNotEqual(
                result.validation_config_hash,
                ValidationPlanConfig(
                    model_name="protenix-v2",
                    top_k=2,
                    min_esm_iptm=0.6,
                    min_validation_ipsae=0.6,
                ).validation_config_hash,
            )

            second = plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(
                    model_name="protenix-v2",
                    top_k=2,
                    min_esm_iptm=0.6,
                ),
            )
            self.assertEqual(second.created_count, 0)
            self.assertEqual(second.existing_count, 2)

            expanded = plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(
                    model_name="protenix-v2",
                    top_k=3,
                    min_esm_iptm=0.6,
                ),
            )
            self.assertEqual(expanded.created_count, 1)
            self.assertEqual(expanded.existing_count, 2)
            expanded_rows = _validation_rows(campaign_dir)
            self.assertEqual(
                [(row["selection_rank"], row["candidate_id"]) for row in expanded_rows],
                [
                    (1, "ctla4_mp_seed3"),
                    (2, "ctla4_mp_seed2"),
                    (3, "ctla4_mp_seed1"),
                ],
            )

    def test_changed_validation_runtime_config_creates_distinct_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = _run_fake_campaign(Path(tmpdir), num_designs=1)

            first = plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(model_name="protenix-v2", n_sample=1),
            )
            second = plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(model_name="protenix-v2", n_sample=2),
            )

            self.assertEqual(first.created_count, 1)
            self.assertEqual(second.created_count, 1)
            rows = _validation_rows(campaign_dir)
            self.assertEqual(len(rows), 2)
            self.assertEqual(
                len({row["validation_config_hash"] for row in rows}),
                2,
            )

    def test_validation_claims_recover_as_stale(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = _run_fake_campaign(Path(tmpdir), num_designs=3)
            plan_validation_tasks(campaign_dir)

            conn = connect_database(campaign_dir / "campaign.sqlite")
            store = CampaignStore(conn)
            claims = store.claim_next_pending_validation_tasks(
                worker_id="validation-worker",
                batch_size=2,
                hostname="localhost",
                pid=1234,
                gpu_id="0",
            )
            self.assertEqual(len(claims), 2)
            self.assertEqual({claim.selection_rank for claim in claims}, {1, 2})

            recovered = store.recover_stale_validation_tasks(
                stale_before="9999-01-01T00:00:00.000Z",
                error_message="validation stale timeout",
            )
            self.assertEqual(recovered, 2)

            rows = _validation_rows(campaign_dir)
            self.assertEqual({row["status"] for row in rows}, {"pending"})
            self.assertEqual({row["attempt_count"] for row in rows}, {1})

            attempts = conn.execute(
                """
                SELECT stage, status
                FROM attempts
                WHERE stage = 'validation'
                ORDER BY attempt_id
                """
            ).fetchall()
            self.assertEqual(
                [(row["stage"], row["status"]) for row in attempts],
                [("validation", "stale"), ("validation", "stale")],
            )
            conn.close()

    def test_protenix_validation_rejects_scfv_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = _run_fake_campaign(
                Path(tmpdir),
                num_designs=1,
                binder_scaffold="scfv",
            )

            with self.assertRaisesRegex(
                ValueError,
                "requires a bundled scFv framework structural template",
            ):
                plan_validation_tasks(
                    campaign_dir,
                    config=ValidationPlanConfig(model_name="protenix-v2"),
                )

            self.assertEqual(_validation_rows(campaign_dir), [])

    def test_protenix_validation_allows_builtin_scfv_template_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = _run_fake_campaign(
                Path(tmpdir),
                num_designs=1,
                binder_scaffold="scfv",
                framework="anifrolumab_framework_vhvl",
                framework_source="builtin",
            )

            result = plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(model_name="protenix-v2"),
            )

            self.assertEqual(result.created_count, 1)
            self.assertEqual(len(_validation_rows(campaign_dir)), 1)

            with self.assertRaisesRegex(
                ValueError,
                "requires a bundled scFv framework structural template",
            ):
                plan_validation_tasks(
                    campaign_dir,
                    config=ValidationPlanConfig(
                        model_name="protenix-v2",
                        use_template="false",
                    ),
                )

            with self.assertRaisesRegex(
                ValueError,
                "scFv binder MSA support is not implemented",
            ):
                plan_validation_tasks(
                    campaign_dir,
                    config=ValidationPlanConfig(
                        model_name="protenix-v2",
                        use_msa=True,
                    ),
                )

            target_msa_only = plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(
                    model_name="protenix-v2",
                    use_msa=True,
                    binder_msa_mode="none",
                ),
            )
            self.assertEqual(target_msa_only.created_count, 1)

    def test_mol1_default_hashing_coexistence_and_env_weight_tracking(self) -> None:
        self.assertEqual((DEFAULT_VALIDATE_MODEL, MOL1_VALIDATE_MODEL, PROTENIX_VALIDATE_MODEL), ("mol-1", "mol-1", "protenix-v2"))
        self.assertTrue(is_mol1_model("mol-1-fp16") and not is_mol1_model("protenix-v2") and is_protenix_model("protenix-v2"))

        base = ValidationPlanConfig()
        self.assertEqual(base.validation_config_payload()["schema"], "mol1_validation_v1")
        for kw in (dict(mol1_samples=2), dict(mol1_recycles=10), dict(mol1_no_fp8=True), dict(pose_gate_enabled=False), dict(max_ib_rmsd=3.0), dict(min_fnat=0.6), dict(use_msa=True), dict(use_template="false")):
            self.assertNotEqual(base.validation_config_hash, ValidationPlanConfig(**kw).validation_config_hash)
        for bad in (dict(mol1_samples=0), dict(mol1_recycles=-1), dict(max_ib_rmsd=0.0), dict(min_fnat=1.2), dict(mol1_memory_gb=0)):
            with self.assertRaises(ValueError):
                ValidationPlanConfig(**bad)

        # Legacy Protenix v2 hash is unaffected by Mol-1-only knobs.
        px = ValidationPlanConfig(model_name="protenix-v2")
        self.assertEqual(px.validation_config_payload()["schema"], "protenix_validation_v2")
        self.assertEqual(px.validation_config_hash, ValidationPlanConfig(model_name="protenix-v2", mol1_samples=9, pose_gate_enabled=False).validation_config_hash)

        # Mol-1 allows scFv without template and coexists with Protenix.
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(plan_validation_tasks(_run_fake_campaign(Path(tmpdir), num_designs=1, binder_scaffold="scfv")).created_count, 1)
        with tempfile.TemporaryDirectory() as tmpdir:
            cdir = _run_fake_campaign(Path(tmpdir), num_designs=1, binder_scaffold="scfv", framework="anifrolumab_framework_vhvl", framework_source="builtin")
            self.assertEqual((plan_validation_tasks(cdir).created_count, plan_validation_tasks(cdir, config=ValidationPlanConfig(model_name="protenix-v2")).created_count), (1, 1))
            self.assertEqual(sorted(r["model_name"] for r in _validation_rows(cdir)), ["mol-1", "protenix-v2"])

        # Mol-1 hash tracks CF_AF3_BIN and nested weights blob updates.
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            bin_a, bin_b = root / "a" / "cf-af3", root / "b" / "cf-af3"
            for p, content in ((bin_a, b"#!/bin/sh\n#a\n"), (bin_b, b"#!/bin/sh\n#b\n")):
                p.parent.mkdir(parents=True); p.write_bytes(content); p.chmod(p.stat().st_mode | stat.S_IXUSR)
            wroot = root / "weights"
            wblob = wroot / "af3am-mol1" / "mol1.int8.bin.zst"
            wblob.parent.mkdir(parents=True); wblob.write_bytes(b"w1")
            with patch.dict(os.environ, {"CF_AF3_BIN": str(bin_a), "LOCALFOLD_WEIGHTS_DIR": str(wroot)}, clear=False):
                h_a = ValidationPlanConfig(model_name="mol-1").validation_config_hash
            with patch.dict(os.environ, {"CF_AF3_BIN": str(bin_b), "LOCALFOLD_WEIGHTS_DIR": str(wroot)}, clear=False):
                h_b = ValidationPlanConfig(model_name="mol-1").validation_config_hash
            wblob.write_bytes(b"w2")
            with patch.dict(os.environ, {"CF_AF3_BIN": str(bin_a), "LOCALFOLD_WEIGHTS_DIR": str(wroot)}, clear=False):
                h_w2 = ValidationPlanConfig(model_name="mol-1").validation_config_hash
            self.assertNotEqual(h_a, h_b)
            self.assertNotEqual(h_a, h_w2)


def _run_fake_campaign(
    root: Path,
    *,
    num_designs: int,
    binder_scaffold: str = "miniprotein",
    framework: str | None = None,
    framework_source: str | None = None,
) -> Path:
    campaign_dir = root / "campaign"
    config_path = root / "config.yaml"
    config_path.write_text(
        f"""
target:
  name: ctla4
binder:
  scaffold: miniprotein
campaign:
  num_designs: {num_designs}
  critics:
    - ESMFold2-Experimental-Fast
  steps: 1
output: {campaign_dir}
""".lstrip()
    )
    plan_campaign(config_path)
    with patch(
        "esmfold2_pipeline.execution.local.run_binder_design_artifact",
        side_effect=lambda **kwargs: _fake_design_artifact(
            **{
                **kwargs,
                "binder_scaffold": binder_scaffold,
                "framework": framework,
                "framework_source": framework_source,
            }
        ),
    ):
        run_campaign(campaign_dir, worker_id="validation-plan-test", gpu_id="0")
    return campaign_dir


def _fake_design_artifact(**kwargs) -> DesignCandidateArtifact:
    root = Path(kwargs["campaign_dir"])
    seed = int(kwargs["seed"])
    cid = kwargs["candidate_id"]
    structure_path = structure_relpath(kwargs.get("artifact_stem", cid))
    write_text_atomic(
        root / structure_path,
        f"HEADER    FAKE VALIDATION SOURCE {seed}\nEND\n",
    )
    sequence = (
        "DUPLICATESEQ"
        if seed in {0, 1}
        else f"UNIQUESEQ{seed}"
    )
    return DesignCandidateArtifact(
        candidate_id=cid,
        designed_sequence=sequence,
        sequence_path=None,
        critic_name=kwargs["critic_name"],
        structure_path=structure_path.as_posix(),
        design_metrics={
            "target_name": "ctla4",
            "binder_scaffold": kwargs.get("binder_scaffold", "miniprotein"),
            "binder_type": kwargs.get("binder_scaffold", "miniprotein"),
            "framework": kwargs.get("framework"),
            "framework_name": kwargs.get("framework"),
            "framework_source": kwargs.get("framework_source"),
            "binder_chain_id": "B",
            "final_loss": 1.0 - (0.1 * seed),
        },
        critic_metrics={
            "iptm": 0.5 + (0.1 * seed),
            "iptm_scope": "binder_target",
            "complex_iptm": 0.7 + (0.05 * seed),
            "ptm": 0.4 + (0.05 * seed),
            "plddt_complex": 80.0 + seed,
            "plddt_binder": 70.0 + seed,
            "plddt_target": 90.0 + seed,
            "distogram_iptm_proxy": 0.45 + (0.1 * seed),
        },
    )


def _validation_rows(campaign_dir: Path):
    conn = connect_database(campaign_dir / "campaign.sqlite")
    try:
        return conn.execute(
            """
            SELECT *
            FROM validation_tasks
            ORDER BY selection_rank
            """
        ).fetchall()
    finally:
        conn.close()


if __name__ == "__main__":
    unittest.main()
