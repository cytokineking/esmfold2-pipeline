from __future__ import annotations

import csv
import json
import sqlite3
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from esmfold2_pipeline.config import AnalysisRankingConfig
from esmfold2_pipeline.db import CampaignStore, connect_database
from esmfold2_pipeline.execution.mock_worker import (
    plan_one_mock_shard,
    run_one_mock_shard,
)
from esmfold2_pipeline.reports import exports as exports_module
from esmfold2_pipeline.reports import (
    analyze_campaign,
    inspect_campaign,
    report_validation,
)
from esmfold2_pipeline.validation import (
    MOCK_VALIDATION_MODEL,
    ValidationPlanConfig,
    plan_validation_tasks,
    run_mock_validation,
)


class ValidationReportTest(unittest.TestCase):
    def test_report_validation_writes_task_structure_and_summary_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            run_one_mock_shard(campaign_dir)
            plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(model_name=MOCK_VALIDATION_MODEL),
            )
            run_mock_validation(campaign_dir)

            result = report_validation(campaign_dir)

            self.assertEqual(result.task_rows, 1)
            self.assertEqual(result.structure_rows, 2)
            self.assertEqual(
                result.validated_dir,
                campaign_dir / "validation" / "mock_protenix_v2",
            )
            self.assertTrue(result.manifest_csv.exists())
            self.assertTrue(result.structures_manifest_csv.exists())
            self.assertTrue(result.summary_json.exists())

            with result.manifest_csv.open() as handle:
                task_rows = list(csv.DictReader(handle))
            self.assertEqual(len(task_rows), 1)
            task = task_rows[0]
            self.assertEqual(task["validator_model"], MOCK_VALIDATION_MODEL)
            self.assertEqual(task["validator_iptm"], "0.8")
            self.assertEqual(task["validator_ipsae"], "0.6")
            self.assertEqual(task["validator_metric_scope"], "binder_target")
            self.assertEqual(task["binder_length"], "20")
            self.assertIn("esm_hotspot_distance_angstrom", task)
            self.assertIn("pose_agreement_error", task)
            self.assertEqual(
                task["source_structure_path"],
                "esmfold2/structures/s000_seed000_c000.pdb",
            )
            self.assertTrue(
                task["validated_structure_path"].startswith(
                    "validation/mock_protenix_v2/structures/passing/"
                )
            )
            self.assertIn("binder_ca_rmsd_after_target_alignment", task)

            with result.structures_manifest_csv.open() as handle:
                structure_rows = list(csv.DictReader(handle))
            self.assertEqual(len(structure_rows), 2)
            self.assertEqual(
                [row["structure_status"] for row in structure_rows],
                ["passing", "rejected"],
            )
            self.assertEqual(
                [row["validator_ipsae"] for row in structure_rows],
                ["0.6", "0.12"],
            )
            for row in structure_rows:
                self.assertTrue((campaign_dir / row["structure_path"]).exists())

            summary = json.loads(result.summary_json.read_text())
            self.assertEqual(summary["counts"]["completed_count"], 1)
            self.assertEqual(summary["counts"]["passing_structure_count"], 1)
            self.assertEqual(summary["counts"]["rejected_structure_count"], 1)
            self.assertEqual(
                summary["validation"]["models"],
                {MOCK_VALIDATION_MODEL: 1},
            )
            self.assertEqual(summary["issues"], [])
            self.assertEqual(
                summary["top_validation_rows"][0]["validator_ipsae"],
                0.6,
            )
            self.assertEqual(summary["pose_agreement"]["rows"], 2)
            self.assertEqual(summary["pose_agreement"]["rows_with_binder_ca_rmsd"], 0)
            self.assertTrue(summary["pose_agreement"]["errors"])

    def test_report_validation_writes_one_report_per_validator_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            run_one_mock_shard(campaign_dir)
            plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(model_name="mock-protenix-v1"),
            )
            plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(model_name="mock-protenix-v2"),
            )
            run_mock_validation(campaign_dir)

            result = report_validation(campaign_dir)

            self.assertEqual(result.task_rows, 2)
            self.assertEqual(result.structure_rows, 4)
            self.assertEqual(
                [report.model_name for report in result.model_reports],
                ["mock-protenix-v1", "mock-protenix-v2"],
            )
            for report in result.model_reports:
                self.assertEqual(report.task_rows, 1)
                self.assertEqual(report.structure_rows, 2)
                self.assertTrue(report.manifest_csv.exists())
                self.assertTrue(report.structures_manifest_csv.exists())
                summary = json.loads(report.summary_json.read_text())
                self.assertEqual(summary["counts"]["planned_validation_count"], 1)
                self.assertEqual(summary["counts"]["completed_count"], 1)
                self.assertEqual(summary["counts"]["passing_structure_count"], 1)
                self.assertEqual(summary["counts"]["rejected_structure_count"], 1)
                self.assertEqual(
                    summary["validation"]["models"],
                    {report.model_name: 1},
                )

    def test_analyze_campaign_ranks_all_designs_and_copies_top_k(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            run_one_mock_shard(campaign_dir)
            plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(model_name=MOCK_VALIDATION_MODEL),
            )
            run_mock_validation(campaign_dir)
            long_candidate_id = "target_" + ("long_candidate_" * 8) + "seed0"
            with sqlite3.connect(campaign_dir / "campaign.sqlite") as conn:
                validation_id, raw_metrics = conn.execute(
                    "SELECT validation_id, metrics_json FROM validation_tasks"
                ).fetchone()
                validation_metrics = json.loads(raw_metrics)
                validation_metrics.update(
                    {
                        "best_structure_id": "seed000_sample0",
                        "validation_metric_scope": "logical_binder_target",
                        "validation_iptm_aggregation": (
                            "native_expected_tm_cross_role_source_row_max"
                        ),
                        "validation_ipSAE_aggregation": (
                            "native_ipsae_cross_role_directional_max"
                        ),
                        "validation_iptm_source_key": "token_pair_tm_expected",
                        "validation_ipSAE_source_key": "token_pair_pae",
                        "validation_iptm_pairs": [
                            {
                                "binder_chain": "A",
                                "target_chain": "B",
                                "value": 0.8,
                                "directional_values": [0.8, 0.79],
                            }
                        ],
                        "validation_ipSAE_pairs": [
                            {
                                "binder_chain": "A",
                                "target_chain": "B",
                                "ipSAE": 0.6,
                            }
                        ],
                        "validation_chain_role_map": {
                            "binder": ["A"],
                            "target": ["B"],
                        },
                    }
                )
                conn.execute(
                    "UPDATE validation_tasks SET metrics_json = ? WHERE validation_id = ?",
                    (json.dumps(validation_metrics), validation_id),
                )
                conn.execute("PRAGMA foreign_keys = OFF")
                for table in (
                    "candidates",
                    "critic_metrics",
                    "validation_tasks",
                    "validation_structures",
                    "attempts",
                    "validation_msa_job_candidates",
                ):
                    update = (
                        f"UPDATE {table} "
                        "SET candidate_id = ? "
                        "WHERE candidate_id IS NOT NULL"
                    )
                    conn.execute(update, (long_candidate_id,))
                conn.commit()
                conn.execute("PRAGMA foreign_keys = ON")

            with patch.object(
                exports_module,
                "_pose_agreement_metrics",
                return_value={"binder_ca_rmsd_after_target_alignment": 1.0},
            ):
                result = analyze_campaign(campaign_dir, top_k=1)

            self.assertEqual(result.ranked_count, 1)
            self.assertEqual(result.diagnostic_count, 1)
            self.assertEqual(result.copied_designs, 1)
            with result.combined_ranking_csv.open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["rank"], "1")
            self.assertTrue(float(rows[0]["consensus_score"]) > 0)
            self.assertEqual(rows[0]["validator_rank"], "1")
            self.assertEqual(rows[0]["design_name"], long_candidate_id)
            self.assertEqual(rows[0]["binder_length"], "20")
            self.assertIn("binder_rmsd_angstrom", rows[0])
            self.assertEqual(
                list(rows[0])[:3],
                ["rank", "design_name", "sequence"],
            )
            self.assertNotIn("ranking_eligible", rows[0])
            self.assertNotIn("analysis_rank", rows[0])
            self.assertNotIn("validator_model", rows[0])
            self.assertTrue(
                (
                    result.plots_dir
                    / "esmfold2_iptm_vs_mock_protenix_v2_iptm_colored_by_rmsd.png"
                ).exists()
            )
            self.assertTrue(
                (
                    result.plots_dir
                    / "esmfold2_iptm_vs_mock_protenix_v2_ipsae_colored_by_rmsd.png"
                ).exists()
            )
            esm_structures = sorted(
                (result.top_ranked_dir / "esmfold2").glob("rank0001_*_esmfold2.pdb")
            )
            validator_structures = sorted(
                (result.top_ranked_dir / "mock_protenix_v2").glob(
                    "rank0001_*_mock_protenix_v2.cif"
                )
            )
            self.assertEqual(len(esm_structures), 1)
            self.assertEqual(len(validator_structures), 1)
            self.assertIn(long_candidate_id, esm_structures[0].name)
            self.assertIn(long_candidate_id, validator_structures[0].name)
            with result.diagnostics_csv.open() as handle:
                diagnostic_rows = list(csv.DictReader(handle))
            self.assertEqual(len(diagnostic_rows), 1)
            self.assertEqual(diagnostic_rows[0]["final_rank"], "1")
            self.assertEqual(diagnostic_rows[0]["ranking_eligible"], "true")
            self.assertEqual(
                diagnostic_rows[0]["validator_model"],
                MOCK_VALIDATION_MODEL,
            )
            self.assertEqual(diagnostic_rows[0]["validation_id"], validation_id)
            self.assertEqual(
                diagnostic_rows[0]["best_structure_id"],
                "seed000_sample0",
            )
            self.assertEqual(
                diagnostic_rows[0]["validation_metric_scope"],
                "logical_binder_target",
            )
            self.assertEqual(
                diagnostic_rows[0]["validation_iptm_aggregation"],
                "native_expected_tm_cross_role_source_row_max",
            )
            self.assertEqual(
                diagnostic_rows[0]["validation_ipSAE_aggregation"],
                "native_ipsae_cross_role_directional_max",
            )
            self.assertEqual(
                diagnostic_rows[0]["validation_iptm_source_key"],
                "token_pair_tm_expected",
            )
            self.assertEqual(
                diagnostic_rows[0]["validation_ipSAE_source_key"],
                "token_pair_pae",
            )
            self.assertEqual(
                json.loads(diagnostic_rows[0]["validation_iptm_pairs"])[0],
                {
                    "binder_chain": "A",
                    "target_chain": "B",
                    "value": 0.8,
                    "directional_values": [0.8, 0.79],
                },
            )
            self.assertEqual(
                json.loads(diagnostic_rows[0]["validation_ipSAE_pairs"])[0][
                    "ipSAE"
                ],
                0.6,
            )
            self.assertEqual(
                json.loads(diagnostic_rows[0]["validation_chain_role_map"]),
                {"binder": ["A"], "target": ["B"]},
            )
            self.assertEqual(
                diagnostic_rows[0]["copied_esmfold2_structure"],
                esm_structures[0].relative_to(campaign_dir).as_posix(),
            )
            self.assertEqual(
                diagnostic_rows[0]["copied_validator_structure"],
                validator_structures[0].relative_to(campaign_dir).as_posix(),
            )
            self.assertFalse(any(result.top_ranked_dir.glob("**/metadata.json")))
            summary = json.loads(result.summary_json.read_text())
            self.assertEqual(summary["counts"]["ranked_designs"], 1)
            self.assertEqual(summary["counts"]["diagnostic_rows"], 1)
            self.assertEqual(summary["counts"]["top_k"], 1)
            self.assertEqual(summary["counts"]["copied_designs"], 1)
            self.assertEqual(summary["pose_agreement"]["rows"], 1)
            self.assertTrue(
                (
                    result.plots_dir
                    / "mock_protenix_v2_iptm_vs_binder_rmsd.png"
                ).exists()
            )

    def test_analyze_campaign_defaults_top_k_to_100_without_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            run_one_mock_shard(campaign_dir)
            plan_validation_tasks(
                campaign_dir,
                config=ValidationPlanConfig(model_name=MOCK_VALIDATION_MODEL),
            )
            run_mock_validation(campaign_dir)

            with patch.object(
                exports_module,
                "_pose_agreement_metrics",
                return_value={"binder_ca_rmsd_after_target_alignment": 1.0},
            ):
                result = analyze_campaign(campaign_dir)

            summary = json.loads(result.summary_json.read_text())
            self.assertEqual(summary["counts"]["top_k"], 100)
            self.assertEqual(result.copied_designs, 1)

    def test_consensus_ranking_gates_rmsd_and_rewards_closer_agreement(self) -> None:
        rows = [
            {
                "candidate_id": "close",
                "_validator_status": "completed",
                "validator_passed": True,
                "esm_iptm": 0.8,
                "validator_iptm": 0.9,
                "validator_ipsae": 0.8,
                "binder_ca_rmsd_after_target_alignment": 1.0,
            },
            {
                "candidate_id": "near_gate",
                "_validator_status": "completed",
                "validator_passed": True,
                "esm_iptm": 0.8,
                "validator_iptm": 0.9,
                "validator_ipsae": 0.8,
                "binder_ca_rmsd_after_target_alignment": 2.4,
            },
            {
                "candidate_id": "over_gate",
                "_validator_status": "completed",
                "validator_passed": True,
                "esm_iptm": 0.9,
                "validator_iptm": 0.95,
                "validator_ipsae": 0.9,
                "binder_ca_rmsd_after_target_alignment": 2.6,
            },
        ]

        scored = exports_module._score_analysis_rows(
            rows,
            config=AnalysisRankingConfig(),
        )
        by_id = {row["candidate_id"]: row for row in scored}

        self.assertTrue(by_id["close"]["ranking_eligible"])
        self.assertTrue(by_id["near_gate"]["ranking_eligible"])
        self.assertFalse(by_id["over_gate"]["ranking_eligible"])
        self.assertIn("exceeds 2.500 angstrom", by_id["over_gate"]["ranking_exclusion_reason"])
        self.assertGreater(by_id["close"]["final_score"], by_id["near_gate"]["final_score"])
        self.assertAlmostEqual(
            by_id["close"]["evaluator_score"],
            (0.9 * 0.8) ** 0.5,
        )
        self.assertAlmostEqual(
            by_id["close"]["confidence_score"],
            (0.8 * (0.9 * 0.8) ** 0.5) ** 0.5,
        )
        ranked = sorted(scored, key=exports_module._combined_ranking_sort_key)
        self.assertEqual(
            [row["candidate_id"] for row in ranked],
            ["close", "near_gate", "over_gate"],
        )

        ranked_rows, diagnostic_rows = exports_module._finalize_analysis_rows(scored)
        self.assertEqual(
            [row["candidate_id"] for row in ranked_rows],
            ["close", "near_gate"],
        )
        self.assertEqual(
            [row["final_rank"] for row in ranked_rows],
            [1, 2],
        )
        self.assertEqual(len(diagnostic_rows), 3)
        self.assertIsNone(by_id["over_gate"]["final_rank"])
        self.assertEqual(by_id["over_gate"]["validator_rank"], 1)
        self.assertEqual(by_id["close"]["validator_rank"], 2)
        self.assertEqual(by_id["near_gate"]["validator_rank"], 3)

    def test_consensus_ranking_uses_iptm_when_ipsae_is_missing(self) -> None:
        scored = exports_module._score_analysis_rows(
            [
                {
                    "candidate_id": "missing_ipsae",
                    "_validator_status": "completed",
                    "validator_passed": True,
                    "esm_iptm": 0.8,
                    "validator_iptm": 0.9,
                    "validator_ipsae": None,
                    "binder_ca_rmsd_after_target_alignment": 1.0,
                }
            ],
            config=AnalysisRankingConfig(),
        )

        self.assertTrue(scored[0]["ranking_eligible"])
        self.assertEqual(
            scored[0]["ranking_metric_basis"],
            "esmfold2_iptm+validator_iptm",
        )
        self.assertAlmostEqual(scored[0]["evaluator_score"], 0.9)

    def test_compact_vhh_ranking_fields_are_user_facing_and_ordered(self) -> None:
        compact = exports_module._compact_ranking_row(
            {
                "final_rank": 1,
                "candidate_id": "target_vhh_seed1",
                "designed_sequence": "EVQL",
                "binder_type": "vhh",
                "framework": "example_vhh",
                "hcdr1": "AAA",
                "hcdr2": "BBB",
                "hcdr3": "CCC",
                "binder_length": 4,
                "final_score": 0.8,
                "selection_rank": 2,
                "esm_iptm": 0.75,
                "validator_rank": 3,
                "validator_iptm": 0.85,
                "validator_ipsae": 0.7,
                "binder_ca_rmsd_after_target_alignment": 1.2,
                "esm_hotspot_distance_angstrom": 2.1,
                "validator_hotspot_distance_angstrom": 2.3,
                "source_structure_path": "esmfold2/example.pdb",
                "validated_structure_path": "validation/example.cif",
            }
        )

        self.assertEqual(
            exports_module._compact_ranking_fields([compact]),
            [
                "rank",
                "design_name",
                "sequence",
                "framework",
                "hcdr1",
                "hcdr2",
                "hcdr3",
                "binder_length",
                "consensus_score",
                "esmfold2_rank",
                "esmfold2_iptm",
                "validator_rank",
                "validator_iptm",
                "validator_ipsae",
                "binder_rmsd_angstrom",
                "esmfold2_hotspot_distance_angstrom",
                "validator_hotspot_distance_angstrom",
                "esmfold2_structure",
                "validator_structure",
            ],
        )

    def test_pareto_fronts_track_esm_and_evaluator_dominance(self) -> None:
        rows = [
            {
                "candidate_id": "esm_extreme",
                "ranking_eligible": True,
                "esm_iptm": 0.9,
                "evaluator_score": 0.8,
            },
            {
                "candidate_id": "evaluator_extreme",
                "ranking_eligible": True,
                "esm_iptm": 0.8,
                "evaluator_score": 0.9,
            },
            {
                "candidate_id": "dominated_once",
                "ranking_eligible": True,
                "esm_iptm": 0.8,
                "evaluator_score": 0.8,
            },
            {
                "candidate_id": "dominated_twice",
                "ranking_eligible": True,
                "esm_iptm": 0.7,
                "evaluator_score": 0.7,
            },
        ]

        exports_module._assign_pareto_fronts(rows)

        fronts = {row["candidate_id"]: row["pareto_front"] for row in rows}
        self.assertEqual(fronts["esm_extreme"], 1)
        self.assertEqual(fronts["evaluator_extreme"], 1)
        self.assertEqual(fronts["dominated_once"], 2)
        self.assertEqual(fronts["dominated_twice"], 3)

    def test_rmsd_colored_plots_use_fixed_complete_miss_color_cap(self) -> None:
        values = [0.0, 5.0, 55.5]

        vmax = exports_module._colorbar_max_for_field(
            "binder_ca_rmsd_after_target_alignment",
            values,
        )

        self.assertEqual(vmax, 20.0)
        self.assertTrue(
            exports_module._colorbar_uses_overflow_label(
                "binder_ca_rmsd_after_target_alignment",
                values,
                vmax,
            )
        )

    def _seed_val_task(
        self,
        campaign_dir: Path,
        store: CampaignStore,
        *,
        candidate_id: str,
        validation_id: str,
        model_name: str,
        cfg_hash: str,
        rel_path: str,
        metrics: dict[str, object],
        structs: list[tuple[str, int, str, str, dict[str, object]]] | None = None,
        rank: int = 1,
    ) -> None:
        (campaign_dir / rel_path).parent.mkdir(parents=True, exist_ok=True)
        (campaign_dir / rel_path).write_text("data_test\n#\n")
        store.create_validation_task(
            validation_id=validation_id,
            candidate_id=candidate_id,
            model_name=model_name,
            validation_config_hash=cfg_hash,
            selection_rank=rank,
        )
        claim = store.claim_next_pending_validation_task(
            worker_id=f"w-{model_name}", model_name=model_name, validation_config_hash=cfg_hash
        )
        assert claim is not None
        for sid, srank, sstatus, spath, smetrics in (
            structs or [("seed101_sample0", 0, "passing", rel_path, metrics)]
        ):
            (campaign_dir / spath).parent.mkdir(parents=True, exist_ok=True)
            (campaign_dir / spath).write_text("data_test\n#\n")
            store.record_validation_structure(
                validation_id=validation_id,
                structure_id=sid,
                candidate_id=candidate_id,
                model_name=model_name,
                seed=101,
                sample_rank=srank,
                status=sstatus,
                structure_path=spath,
                metrics=smetrics,
            )
        store.complete_validation_task(
            validation_id=validation_id,
            attempt_id=claim.attempt_id,
            output_structure_path=rel_path,
            metrics=metrics,
        )

    def test_mol1_validation_report_pose_fields_and_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            cid = run_one_mock_shard(campaign_dir).candidate_id
            conn = connect_database(campaign_dir / "campaign.sqlite")
            try:
                store = CampaignStore(conn)
                ok_m = {
                    "pose_schema": "interface_v1", "pose_status": "ok", "pose_reason": "passed",
                    "ib_rmsd": 1.15, "epitope_rmsd": 1.35, "fnat": 0.78, "global_binder_rmsd": 1.9,
                    "validation_iptm": 0.86, "validation_best_iptm": 0.91, "validation_iptm_source": "logical_expected_tm",
                    "validation_ipSAE": 0.71, "samples_parsed": 2, "sample_pose_pass_fraction": 0.5, "validation_passed": True,
                }
                mm_m = {
                    "pose_schema": "interface_v1", "pose_status": "pose_mismatch", "pose_reason": "ib_rmsd 3.40 > 2.50",
                    "ib_rmsd": 3.4, "epitope_rmsd": 2.9, "fnat": 0.25, "validation_iptm": 0.72, "validation_passed": False,
                }
                clash_m = {
                    "pose_schema": "interface_v1", "pose_status": "clash", "fail_reason": "steric clash detected",
                    "ib_rmsd": 1.2, "epitope_rmsd": 1.3, "fnat": 0.8, "validation_iptm": 0.9,
                    "validation_iptm_source": "chain_pair_iptm", "samples_parsed": 1, "sample_pose_pass_fraction": 0.0, "validation_passed": False,
                }
                self._seed_val_task(
                    campaign_dir, store, candidate_id=cid, validation_id="val_pass", model_name="mol-1",
                    cfg_hash="cfg_pass", rel_path="validation/mol_1/structures/passing/s0.cif", metrics=ok_m,
                    structs=[
                        ("seed101_sample0", 0, "passing", "validation/mol_1/structures/passing/s0.cif", ok_m),
                        ("seed101_sample1", 1, "rejected", "validation/mol_1/structures/rejected/s1.cif", mm_m),
                    ],
                )
                self._seed_val_task(
                    campaign_dir, store, candidate_id=cid, validation_id="val_clash", model_name="mol-1",
                    cfg_hash="cfg_clash", rel_path="validation/mol_1/structures/rejected/s2.cif", metrics=clash_m,
                    structs=[("seed101_sample0", 0, "rejected", "validation/mol_1/structures/rejected/s2.cif", clash_m)],
                    rank=2,
                )
            finally:
                conn.close()

            report = report_validation(campaign_dir, model_name="mol-1")
            self.assertEqual((report.validated_dir, report.task_rows, report.structure_rows), (campaign_dir / "validation" / "mol_1", 2, 3))
            with report.manifest_csv.open() as fh:
                tasks = {r["validation_id"]: r for r in csv.DictReader(fh)}
            self.assertEqual((tasks["val_pass"]["pose_status"], tasks["val_pass"]["rejection_reason"], tasks["val_pass"]["ib_rmsd"]), ("ok", "", "1.15"))
            self.assertEqual((tasks["val_clash"]["pose_status"], tasks["val_clash"]["rejection_reason"], tasks["val_clash"]["validator_passed"]), ("clash", "steric clash detected", "false"))
            with report.structures_manifest_csv.open() as fh:
                samples = {(r["validation_id"], r["structure_id"]): r for r in csv.DictReader(fh)}
            self.assertEqual(samples[("val_pass", "seed101_sample0")]["rejection_reason"], "")
            self.assertEqual(samples[("val_pass", "seed101_sample1")]["rejection_reason"], "ib_rmsd 3.40 > 2.50")
            summary = json.loads(report.summary_json.read_text())
            self.assertEqual(summary["validation"]["pose_status_counts"], {"clash": 1, "ok": 1})
            self.assertAlmostEqual(summary["validation"]["pose_pass_rate"], 0.5)

    def test_dual_evaluator_coexistence_and_pose_rejection_override(self) -> None:
        # Case A: Mol-1 pass + Protenix pass -> consensus_v2 ranks with Mol-1 primary & Protenix secondary.
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            cid = run_one_mock_shard(campaign_dir).candidate_id
            conn = connect_database(campaign_dir / "campaign.sqlite")
            try:
                store = CampaignStore(conn)
                self._seed_val_task(
                    campaign_dir, store, candidate_id=cid, validation_id="val_ptx", model_name="protenix-v2",
                    cfg_hash="cfg_ptx", rel_path="validation/protenix_v2/structures/passing/p2.cif",
                    metrics={"validation_iptm": 0.92, "validation_ipSAE": 0.81, "validation_passed": True},
                )
                self._seed_val_task(
                    campaign_dir, store, candidate_id=cid, validation_id="val_mol1", model_name="mol-1",
                    cfg_hash="cfg_m1", rel_path="validation/mol_1/structures/passing/m1.cif",
                    metrics={
                        "pose_schema": "interface_v1", "pose_status": "ok", "ib_rmsd": 1.1, "epitope_rmsd": 1.2, "fnat": 0.85,
                        "global_binder_rmsd": 3.4, "validation_iptm": 0.84, "validation_ipSAE": 0.72, "validation_passed": True,
                    },
                )
            finally:
                conn.close()

            report = report_validation(campaign_dir)
            self.assertEqual([r.model_name for r in report.model_reports], ["mol-1", "protenix-v2"])
            self.assertEqual(len(report_validation(campaign_dir, model_name="protenix-v2").model_reports), 1)
            with patch.object(exports_module, "_pose_agreement_metrics", return_value={"binder_ca_rmsd_after_target_alignment": 3.4}):
                analysis = analyze_campaign(campaign_dir, top_k=5)
            self.assertEqual((analysis.ranked_count, analysis.diagnostic_count), (1, 1))
            with analysis.combined_ranking_csv.open() as fh:
                ranked = list(csv.DictReader(fh))
            self.assertEqual((ranked[0]["validator_iptm"], ranked[0]["secondary_validator_model"], ranked[0]["secondary_validator_passed"]), ("0.84", "protenix-v2", "true"))
            summary = json.loads(analysis.summary_json.read_text())
            self.assertEqual((summary["ranking"]["mode"], summary["ranking"]["secondary_validator_models"]), ("consensus_v2", {"protenix-v2": 1}))
            status = inspect_campaign(campaign_dir)
            self.assertEqual(status.validation_status_by_model, {"mol-1": {"completed": 1}, "protenix-v2": {"completed": 1}})
            self.assertEqual(status.validation_pose_status_counts, {"ok": 1})

        # Case B: Mol-1 pose_mismatch overrides stale validation_passed=True even when Protenix passes.
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            cid = run_one_mock_shard(campaign_dir).candidate_id
            conn = connect_database(campaign_dir / "campaign.sqlite")
            try:
                store = CampaignStore(conn)
                self._seed_val_task(
                    campaign_dir, store, candidate_id=cid, validation_id="val_bad", model_name="mol-1",
                    cfg_hash="cfg_m1", rel_path="validation/mol_1/structures/passing/stale.cif",
                    metrics={
                        "pose_schema": "interface_v1", "pose_status": "pose_mismatch", "pose_reason": "ib_rmsd 4.20 > 2.50",
                        "ib_rmsd": 4.2, "epitope_rmsd": 3.5, "fnat": 0.1, "validation_iptm": 0.95, "validation_ipSAE": 0.88,
                        "validation_passed": True,
                    },
                )
                self._seed_val_task(
                    campaign_dir, store, candidate_id=cid, validation_id="val_ptx", model_name="protenix-v2",
                    cfg_hash="cfg_ptx", rel_path="validation/protenix_v2/structures/passing/p2.cif",
                    metrics={"validation_iptm": 0.91, "validation_ipSAE": 0.8, "validation_passed": True},
                )
            finally:
                conn.close()

            self.assertEqual(json.loads(report_validation(campaign_dir, model_name="mol-1").summary_json.read_text())["validation"]["completed_task_pass_count"], 0)
            analysis = analyze_campaign(campaign_dir, top_k=5)
            self.assertEqual(analysis.ranked_count, 0)
            with analysis.diagnostics_csv.open() as fh:
                diag = list(csv.DictReader(fh))[0]
            self.assertEqual((diag["validator_model"], diag["validator_passed"], diag["ranking_eligible"]), ("mol-1", "false", "false"))
            self.assertIn("pose_mismatch", diag["ranking_exclusion_reason"])
            self.assertEqual((diag["secondary_validator_model"], diag["secondary_validator_passed"]), ("protenix-v2", "true"))

    def test_consensus_v2_scoring_and_clash_rejection(self) -> None:
        base = {"validator_model": "mol-1", "_validator_status": "completed", "validator_passed": True, "pose_schema": "interface_v1", "esm_iptm": 0.8, "validator_iptm": 0.85, "validator_ipsae": 0.8}
        scored = exports_module._score_analysis_rows(
            [
                {**base, "candidate_id": "good", "pose_status": "ok", "ib_rmsd": 1.0, "epitope_rmsd": 1.1, "fnat": 0.9, "binder_ca_rmsd_after_target_alignment": 3.2},
                {**base, "candidate_id": "weak", "pose_status": "ok", "ib_rmsd": 1.0, "epitope_rmsd": 1.1, "fnat": 0.55, "binder_ca_rmsd_after_target_alignment": 1.0},
                {**base, "candidate_id": "clash", "pose_status": "clash", "rejection_reason": "steric clash", "ib_rmsd": 0.5, "epitope_rmsd": 0.5, "fnat": 1.0, "esm_iptm": 0.95},
            ],
            config=AnalysisRankingConfig(),
        )
        by_id = {r["candidate_id"]: r for r in scored}
        self.assertEqual((by_id["good"]["ranking_mode"], by_id["good"]["ranking_eligible"], by_id["good"]["rmsd_pass"]), ("consensus_v2", True, True))
        self.assertGreater(by_id["good"]["final_score"], by_id["weak"]["final_score"])
        self.assertFalse(by_id["clash"]["ranking_eligible"])
        self.assertIn("clash", by_id["clash"]["ranking_exclusion_reason"])

    def test_legacy_v5_db_and_latest_revalidation_hash_scoping(self) -> None:
        # Legacy v5 DB without pose_status/rejection_reason columns works cleanly in inspect/report.
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            run_one_mock_shard(campaign_dir)
            plan_validation_tasks(campaign_dir, config=ValidationPlanConfig(model_name="protenix-v2"))
            run_mock_validation(campaign_dir)
            with sqlite3.connect(campaign_dir / "campaign.sqlite") as conn:
                conn.execute("PRAGMA foreign_keys = OFF")
                for table in ("validation_tasks", "validation_structures"):
                    cols = [r[1] for r in conn.execute(f"PRAGMA table_info({table})") if r[1] not in {"pose_status", "rejection_reason"}]
                    conn.execute(f"CREATE TABLE {table}_v5 AS SELECT {', '.join(cols)} FROM {table}")
                    conn.execute(f"DROP TABLE {table}")
                    conn.execute(f"ALTER TABLE {table}_v5 RENAME TO {table}")
                conn.execute("PRAGMA user_version = 5")
                conn.commit()
            self.assertEqual(inspect_campaign(campaign_dir).validation_pose_status_counts, {})
            summary = json.loads(report_validation(campaign_dir).summary_json.read_text())
            self.assertEqual(summary["validation"]["pose_status_counts"], {})
            self.assertIsNone(summary["validation"]["pose_pass_rate"])

        # Latest revalidation overrides older pass; active_validation_config_hashes scopes report & analysis.
        with tempfile.TemporaryDirectory() as tmpdir:
            campaign_dir = Path(tmpdir)
            plan_one_mock_shard(campaign_dir)
            cid = run_one_mock_shard(campaign_dir).candidate_id
            conn = connect_database(campaign_dir / "campaign.sqlite")
            try:
                store = CampaignStore(conn)
                self._seed_val_task(
                    campaign_dir, store, candidate_id=cid, validation_id="val_old", model_name="mol-1",
                    cfg_hash="hash_v1", rel_path="validation/mol_1/structures/passing/old.cif",
                    metrics={"validation_passed": True, "validation_iptm": 0.92, "validation_ipSAE": 0.88, "pose_status": "ok", "ib_rmsd": 1.0, "epitope_rmsd": 1.1, "fnat": 0.9},
                )
                self._seed_val_task(
                    campaign_dir, store, candidate_id=cid, validation_id="val_new", model_name="mol-1",
                    cfg_hash="hash_v2", rel_path="validation/mol_1/structures/rejected/new.cif",
                    metrics={"validation_passed": False, "validation_iptm": 0.91, "validation_ipSAE": 0.84, "pose_status": "pose_mismatch", "pose_reason": "ib_rmsd exceeded", "ib_rmsd": 8.5, "epitope_rmsd": 7.2, "fnat": 0.05},
                    structs=[("s0", 0, "rejected", "validation/mol_1/structures/rejected/new.cif", {"validation_passed": False, "pose_status": "pose_mismatch"})],
                )
                conn.execute("UPDATE validation_tasks SET created_at='2026-01-01T00:00:00Z', completed_at='2026-01-01T00:05:00Z' WHERE validation_id='val_old'")
                conn.execute("UPDATE validation_tasks SET created_at='2026-01-02T00:00:00Z', completed_at='2026-01-02T00:05:00Z' WHERE validation_id='val_new'")
                conn.commit()
            finally:
                conn.close()

            with patch.object(exports_module, "_pose_agreement_metrics", return_value={"binder_ca_rmsd_after_target_alignment": 1.2, "pose_agreement_error": None}):
                latest = analyze_campaign(campaign_dir, top_k=5)
                scoped_v1 = analyze_campaign(campaign_dir, top_k=5, active_validation_config_hashes={"mol-1": "hash_v1"})
                scoped_v2 = analyze_campaign(campaign_dir, top_k=5, active_validation_config_hashes=["hash_v2"])
            self.assertEqual((latest.ranked_count, scoped_v1.ranked_count, scoped_v2.ranked_count), (0, 1, 0))
            with latest.diagnostics_csv.open() as fh:
                d = list(csv.DictReader(fh))[0]
            self.assertEqual((d["validation_id"], d["validator_config_hash"], d["pose_status"], d["ranking_eligible"]), ("val_new", "hash_v2", "pose_mismatch", "false"))
            scoped_rep = report_validation(campaign_dir, active_validation_config_hashes={"mol-1": "hash_v2"})
            self.assertEqual((scoped_rep.task_rows, scoped_rep.structure_rows), (1, 1))


if __name__ == "__main__":
    unittest.main()
