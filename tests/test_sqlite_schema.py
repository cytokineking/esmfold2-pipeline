from __future__ import annotations

import sqlite3
import tempfile
import threading
import unittest
from pathlib import Path

from esmfold2_pipeline.db import (
    CampaignStore,
    ValidationLeaseLostError,
    initialize_database,
)
from esmfold2_pipeline.db.store import SCHEMA_VERSION


class CampaignSchemaTest(unittest.TestCase):
    def test_initialize_database_creates_minimal_ledger(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "campaign.sqlite"
            conn = initialize_database(
                db_path,
                config_hash="test-config",
                resolved_config={"campaign": {"num_designs": 1}},
                software_versions={"esmfold2_pipeline": "0.1.0"},
            )

            tables = {
                row["name"]
                for row in conn.execute(
                    """
                    SELECT name
                    FROM sqlite_master
                    WHERE type = 'table'
                    """
                )
            }
            self.assertTrue(
                {
                    "campaign",
                    "shards",
                    "candidates",
                    "critic_metrics",
                    "validation_tasks",
                    "validation_structures",
                    "validation_msa_jobs",
                    "validation_msa_job_candidates",
                    "msa_rate_limits",
                    "attempts",
                }.issubset(tables)
            )

            campaign = conn.execute("SELECT * FROM campaign WHERE id = 1").fetchone()
            self.assertEqual(campaign["schema_version"], SCHEMA_VERSION)
            self.assertEqual(SCHEMA_VERSION, 6)
            self.assertEqual(campaign["config_hash"], "test-config")
            self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 6)
            self.assertEqual(conn.execute("PRAGMA foreign_keys").fetchone()[0], 1)
            dep_columns = {
                row["name"]
                for row in conn.execute(
                    "PRAGMA table_info(validation_msa_job_candidates)"
                )
            }
            self.assertIn("validation_config_hash", dep_columns)
            candidate_columns = {
                row["name"] for row in conn.execute("PRAGMA table_info(candidates)")
            }
            self.assertTrue(
                {
                    "trajectory_id",
                    "parent_candidate_id",
                    "harvest_source",
                    "harvest_step",
                }.issubset(candidate_columns)
            )
            task_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(validation_tasks)")
            }
            self.assertTrue(
                {"pose_status", "rejection_reason"}.issubset(task_columns)
            )
            struct_columns = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(validation_structures)")
            }
            self.assertTrue(
                {"pose_status", "rejection_reason"}.issubset(struct_columns)
            )

    def test_core_relationships_and_constraints(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            conn = initialize_database(Path(tmpdir) / "campaign.sqlite")

            conn.execute(
                """
                INSERT INTO shards (
                    shard_id,
                    seed,
                    batch_index,
                    target_key,
                    binder_key,
                    critic_set_json
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "shard_000000",
                    0,
                    0,
                    "target:sequence",
                    "binder:miniprotein:length=65-150",
                    '["ESMFold2-Experimental-Fast"]',
                ),
            )
            conn.execute(
                """
                INSERT INTO candidates (
                    candidate_id,
                    shard_id,
                    candidate_index,
                    designed_sequence,
                    binder_chain_id,
                    sequence_path
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "cand_00000000",
                    "shard_000000",
                    0,
                    "ACDEFGHIK",
                    "B",
                    "shards/shard_000000/candidates/cand_00000000/sequence.fasta",
                ),
            )
            candidate = conn.execute(
                "SELECT binder_chain_id FROM candidates WHERE candidate_id = ?",
                ("cand_00000000",),
            ).fetchone()
            self.assertEqual(candidate["binder_chain_id"], "B")
            conn.execute(
                """
                INSERT INTO critic_metrics (
                    candidate_id,
                    critic_name,
                    status,
                    structure_path,
                    iptm,
                    distogram_iptm_proxy
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    "cand_00000000",
                    "ESMFold2-Experimental-Fast",
                    "completed",
                    (
                        "shards/shard_000000/candidates/cand_00000000/"
                        "critics/ESMFold2-Experimental-Fast/complex.pdb"
                    ),
                    0.72,
                    0.68,
                ),
            )
            conn.execute(
                """
                INSERT INTO validation_tasks (
                    validation_id,
                    candidate_id,
                    model_name,
                    validation_config_hash,
                    selection_rank
                )
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    "val_cand_00000000_test",
                    "cand_00000000",
                    "protenix-v2",
                    "hash",
                    1,
                ),
            )
            conn.execute(
                """
                INSERT INTO validation_structures (
                    validation_id,
                    structure_id,
                    candidate_id,
                    model_name,
                    seed,
                    sample_rank,
                    status,
                    structure_path,
                    scoped_iptm,
                    scoped_ipsae
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "val_cand_00000000_test",
                    "seed101_sample0",
                    "cand_00000000",
                    "protenix-v2",
                    101,
                    0,
                    "passing",
                    "validation/protenix_v2/structures/passing/cand_00000000.cif",
                    0.81,
                    0.62,
                ),
            )
            conn.execute(
                """
                INSERT INTO attempts (
                    shard_id,
                    candidate_id,
                    critic_name,
                    stage,
                    status,
                    worker_id,
                    hostname,
                    pid,
                    gpu_id
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    "shard_000000",
                    "cand_00000000",
                    "ESMFold2-Experimental-Fast",
                    "critic",
                    "completed",
                    "worker-1",
                    "localhost",
                    1234,
                    "0",
                ),
            )
            conn.commit()

            critic = conn.execute(
                """
                SELECT *
                FROM critic_metrics
                WHERE candidate_id = ? AND critic_name = ?
                """,
                ("cand_00000000", "ESMFold2-Experimental-Fast"),
            ).fetchone()
            self.assertEqual(critic["status"], "completed")
            self.assertEqual(critic["iptm"], 0.72)

            validation = conn.execute(
                """
                SELECT *
                FROM validation_structures
                WHERE validation_id = ? AND structure_id = ?
                """,
                ("val_cand_00000000_test", "seed101_sample0"),
            ).fetchone()
            self.assertEqual(validation["status"], "passing")
            self.assertEqual(validation["scoped_iptm"], 0.81)

            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO candidates (
                        candidate_id,
                        shard_id,
                        candidate_index,
                        designed_sequence
                    )
                    VALUES (?, ?, ?, ?)
                    """,
                    ("cand_missing_parent", "missing_shard", 0, "ACD"),
                )

            with self.assertRaises(sqlite3.IntegrityError):
                conn.execute(
                    """
                    INSERT INTO shards (shard_id, seed, batch_index, status)
                    VALUES (?, ?, ?, ?)
                    """,
                    ("shard_bad_status", 1, 0, "unknown"),
                )

    def test_initialize_database_migrates_unscoped_msa_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "campaign.sqlite"
            conn = initialize_database(db_path)
            conn.execute(
                """
                INSERT INTO shards (
                    shard_id,
                    seed,
                    batch_index,
                    target_key,
                    binder_key,
                    critic_set_json
                )
                VALUES ('shard_000000', 0, 0, 'target', 'binder', '[]')
                """
            )
            conn.execute(
                """
                INSERT INTO candidates (
                    candidate_id,
                    shard_id,
                    candidate_index,
                    designed_sequence
                )
                VALUES ('cand_000000', 'shard_000000', 0, 'ACD')
                """
            )
            conn.execute(
                """
                INSERT INTO validation_msa_jobs (
                    msa_job_id,
                    scope,
                    cache_key,
                    msa_context_hash
                )
                VALUES ('msa_old', 'target', 'target:old', 'ctx')
                """
            )
            conn.execute("PRAGMA foreign_keys = OFF")
            conn.execute("DROP TABLE validation_msa_job_candidates")
            conn.execute(
                """
                CREATE TABLE validation_msa_job_candidates (
                    candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id) ON DELETE CASCADE,
                    msa_job_id TEXT NOT NULL REFERENCES validation_msa_jobs(msa_job_id) ON DELETE CASCADE,
                    reason TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
                    PRIMARY KEY(candidate_id, msa_job_id)
                )
                """
            )
            conn.execute(
                """
                INSERT INTO validation_msa_job_candidates (
                    candidate_id,
                    msa_job_id,
                    reason
                )
                VALUES ('cand_000000', 'msa_old', 'target:A')
                """
            )
            conn.commit()
            conn.close()

            migrated = initialize_database(db_path)
            try:
                columns = {
                    row["name"]
                    for row in migrated.execute(
                        "PRAGMA table_info(validation_msa_job_candidates)"
                    )
                }
                self.assertIn("validation_config_hash", columns)
                dep = migrated.execute(
                    """
                    SELECT validation_config_hash, reason
                    FROM validation_msa_job_candidates
                    WHERE candidate_id = 'cand_000000'
                      AND msa_job_id = 'msa_old'
                    """
                ).fetchone()
                self.assertEqual(dep["validation_config_hash"], "")
                self.assertEqual(dep["reason"], "target:A")
            finally:
                migrated.close()

    def _seed_v5_database(self, db_path: Path) -> None:
        raw = sqlite3.connect(db_path)
        raw.executescript(
            """
            PRAGMA user_version = 5;
            PRAGMA foreign_keys = ON;
            CREATE TABLE campaign (
                id INTEGER PRIMARY KEY CHECK (id = 1), schema_version INTEGER NOT NULL,
                config_hash TEXT NOT NULL, resolved_config_json TEXT NOT NULL DEFAULT '{}',
                software_versions_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
                updated_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z'
            );
            CREATE TABLE shards (
                shard_id TEXT PRIMARY KEY, campaign_id INTEGER NOT NULL DEFAULT 1 REFERENCES campaign(id),
                seed INTEGER NOT NULL, batch_index INTEGER NOT NULL,
                target_key TEXT NOT NULL DEFAULT '', binder_key TEXT NOT NULL DEFAULT '',
                critic_set_json TEXT NOT NULL DEFAULT '[]', status TEXT NOT NULL DEFAULT 'pending',
                claim_worker_id TEXT, claim_hostname TEXT, claim_pid INTEGER, claim_gpu_id TEXT,
                claimed_at TEXT, heartbeat_at TEXT, attempt_count INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3, created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
                started_at TEXT, completed_at TEXT, error_message TEXT
            );
            CREATE TABLE candidates (
                candidate_id TEXT PRIMARY KEY, shard_id TEXT NOT NULL REFERENCES shards(shard_id),
                candidate_index INTEGER NOT NULL, designed_sequence TEXT NOT NULL, binder_chain_id TEXT,
                status TEXT NOT NULL DEFAULT 'pending', sequence_path TEXT,
                design_metrics_json TEXT NOT NULL DEFAULT '{}',
                created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z', started_at TEXT, completed_at TEXT, error_message TEXT
            );
            CREATE TABLE critic_metrics (
                candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id), critic_name TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending', structure_path TEXT, metrics_json TEXT NOT NULL DEFAULT '{}',
                iptm REAL, ptm REAL, plddt REAL, distogram_iptm_proxy REAL, hotspot_satisfaction REAL,
                runtime_seconds REAL, attempt_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z', started_at TEXT, completed_at TEXT, error_message TEXT,
                PRIMARY KEY (candidate_id, critic_name)
            );
            CREATE TABLE validation_tasks (
                validation_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id),
                model_name TEXT NOT NULL, validation_config_hash TEXT NOT NULL, selection_rank INTEGER,
                status TEXT NOT NULL DEFAULT 'pending', claim_worker_id TEXT, claim_hostname TEXT,
                claim_pid INTEGER, claim_gpu_id TEXT, claimed_at TEXT, heartbeat_at TEXT,
                attempt_count INTEGER NOT NULL DEFAULT 0, max_attempts INTEGER NOT NULL DEFAULT 3,
                created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z', started_at TEXT, completed_at TEXT,
                output_structure_path TEXT, metrics_json TEXT NOT NULL DEFAULT '{}',
                iptm REAL, ipsae REAL, ptm REAL, ranking_score REAL, hotspot_satisfaction REAL,
                runtime_seconds REAL, error_message TEXT, UNIQUE(candidate_id, model_name, validation_config_hash)
            );
            CREATE TABLE validation_structures (
                validation_id TEXT NOT NULL REFERENCES validation_tasks(validation_id), structure_id TEXT NOT NULL,
                candidate_id TEXT NOT NULL REFERENCES candidates(candidate_id), model_name TEXT NOT NULL,
                seed INTEGER NOT NULL, sample_rank INTEGER NOT NULL, status TEXT NOT NULL, structure_path TEXT NOT NULL,
                metrics_json TEXT NOT NULL DEFAULT '{}', scoped_iptm REAL, scoped_ipsae REAL, ptm REAL,
                ranking_score REAL, hotspot_satisfaction REAL, created_at TEXT NOT NULL DEFAULT '2026-01-01T00:00:00Z',
                PRIMARY KEY (validation_id, structure_id)
            );
            INSERT INTO campaign (id, schema_version, config_hash) VALUES (1, 5, 'v5-cfg');
            INSERT INTO shards (shard_id, seed, batch_index, target_key, binder_key) VALUES ('s_v5', 7, 0, 't', 'b');
            INSERT INTO candidates (candidate_id, shard_id, candidate_index, designed_sequence, status) VALUES ('c_v5', 's_v5', 0, 'ACDEFGHIK', 'completed');
            INSERT INTO validation_tasks (validation_id, candidate_id, model_name, validation_config_hash, selection_rank, status, output_structure_path, iptm)
            VALUES ('v_v5', 'c_v5', 'protenix-v2', 'oldhash', 1, 'completed', 'validation/protenix_v2/structures/passing/old.cif', 0.84);
            INSERT INTO validation_structures (validation_id, structure_id, candidate_id, model_name, seed, sample_rank, status, structure_path, scoped_iptm)
            VALUES ('v_v5', 'seed7_sample0', 'c_v5', 'protenix-v2', 7, 0, 'passing', 'validation/protenix_v2/structures/passing/old.cif', 0.84);
            """
        )
        raw.commit()
        raw.close()

    def test_concurrent_v5_to_v6_migration_preserves_rows_and_is_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "campaign.sqlite"
            self._seed_v5_database(db_path)

            barrier = threading.Barrier(2)
            errors: list[BaseException] = []

            def _upgrade() -> None:
                conn = None
                try:
                    barrier.wait()
                    conn = initialize_database(db_path)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    if conn is not None:
                        conn.close()

            threads = [threading.Thread(target=_upgrade) for _ in range(2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            self.assertEqual(errors, [])

            # Re-initializing is idempotent and preserves v5 rows + adds all v6 columns.
            conn = initialize_database(db_path)
            try:
                self.assertEqual(conn.execute("PRAGMA user_version").fetchone()[0], 6)
                camp = conn.execute("SELECT schema_version, config_hash FROM campaign WHERE id = 1").fetchone()
                self.assertEqual((camp["schema_version"], camp["config_hash"]), (6, "v5-cfg"))
                cand = conn.execute("SELECT designed_sequence, trajectory_id FROM candidates WHERE candidate_id='c_v5'").fetchone()
                self.assertEqual((cand["designed_sequence"], cand["trajectory_id"]), ("ACDEFGHIK", None))
                task = conn.execute("SELECT iptm, pose_status, rejection_reason FROM validation_tasks WHERE validation_id='v_v5'").fetchone()
                self.assertAlmostEqual(task["iptm"], 0.84)
                self.assertEqual((task["pose_status"], task["rejection_reason"]), (None, None))
                for table, required in (
                    ("candidates", {"trajectory_id", "parent_candidate_id", "harvest_source", "harvest_step"}),
                    ("critic_metrics", {"pose_status", "rejection_reason"}),
                    ("validation_tasks", {"pose_status", "rejection_reason"}),
                    ("validation_structures", {"pose_status", "rejection_reason"}),
                ):
                    cols = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
                    self.assertTrue(required.issubset(cols))
            finally:
                conn.close()

    def test_validation_lease_fencing_model_coexistence_and_rejection_reason(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            conn = initialize_database(Path(tmpdir) / "campaign.sqlite")
            store = CampaignStore(conn)
            try:
                store.create_shard(shard_id="s0", seed=0, batch_index=0, target_key="t", binder_key="b", critic_set=["c"])
                store.record_completed_candidate(
                    candidate_id="cand_0", shard_id="s0", candidate_index=0, designed_sequence="ACDEFGHIK",
                    sequence_path=None, trajectory_id="traj_1", parent_candidate_id="seed_0", harvest_source="anneal", harvest_step=42,
                )
                # Subsequent upsert without lineage preserves existing lineage columns.
                store.record_completed_candidate(candidate_id="cand_0", shard_id="s0", candidate_index=0, designed_sequence="ACDEFGHIK", sequence_path=None)
                cand = conn.execute("SELECT trajectory_id, parent_candidate_id, harvest_source, harvest_step FROM candidates WHERE candidate_id='cand_0'").fetchone()
                self.assertEqual(tuple(cand), ("traj_1", "seed_0", "anneal", 42))

                store.create_validation_task(validation_id="val_m1", candidate_id="cand_0", model_name="mol-1", validation_config_hash="h_m1", selection_rank=1)
                store.create_validation_task(validation_id="val_px", candidate_id="cand_0", model_name="protenix-v2", validation_config_hash="h_px", selection_rank=1)

                px_claim = store.claim_next_pending_validation_task(worker_id="w-px", model_name="protenix-v2")
                m1_stale = store.claim_next_pending_validation_task(worker_id="w-m1-stale", model_name="mol-1")
                assert px_claim is not None and m1_stale is not None
                self.assertEqual((px_claim.validation_id, m1_stale.validation_id), ("val_px", "val_m1"))
                self.assertIsNone(store.claim_next_pending_validation_task(worker_id="any", model_name=None))

                self.assertEqual(store.recover_stale_validation_tasks(stale_before="9999-01-01T00:00:00.000Z"), 2)
                m1_active = store.claim_next_pending_validation_task(worker_id="w-m1-active", model_name="mol-1")
                assert m1_active is not None and m1_active.attempt_count == 2

                p_rej = "validation/mol_1/structures/rejected/cand_0.cif"
                pose_m = {"validation_iptm": 0.71, "pose_status": "pose_mismatch", "pose_reason": "ib_rmsd 4.20 > 2.50", "fail_reason": "pose_mismatch"}
                # Stale worker fails fence checks on complete/fail/skip without mutating active lease.
                for fn in (
                    lambda: store.complete_validation_task(validation_id="val_m1", attempt_id=m1_stale.attempt_id, output_structure_path=p_rej, metrics=pose_m, worker_id="w-m1-stale", expected_attempt_count=1),
                    lambda: store.fail_validation_task(validation_id="val_m1", attempt_id=m1_stale.attempt_id, error_message="stale", worker_id="w-m1-stale", expected_attempt_count=1),
                    lambda: store.skip_validation_task(validation_id="val_m1", attempt_id=m1_stale.attempt_id, error_message="stale", worker_id="w-m1-stale", expected_attempt_count=1),
                ):
                    with self.assertRaises(ValidationLeaseLostError):
                        fn()
                self.assertEqual(conn.execute("SELECT status, claim_worker_id FROM validation_tasks WHERE validation_id='val_m1'").fetchone()[:], ("running", "w-m1-active"))

                # Active worker persists pose_reason fallback; passing pose does NOT leak pose_reason; confidence fail falls back to fail_reason.
                store.record_validation_structure(validation_id="val_m1", structure_id="s0", candidate_id="cand_0", model_name="mol-1", seed=101, sample_rank=0, status="rejected", structure_path=p_rej, metrics=pose_m)
                store.complete_validation_task(validation_id="val_m1", attempt_id=m1_active.attempt_id, output_structure_path=p_rej, metrics=pose_m, worker_id="w-m1-active", expected_attempt_count=2)
                self.assertEqual(conn.execute("SELECT pose_status, rejection_reason FROM validation_tasks WHERE validation_id='val_m1'").fetchone()[:], ("pose_mismatch", "ib_rmsd 4.20 > 2.50"))

                store.record_completed_validation(validation_id="val_m1", output_structure_path=p_rej, metrics={"validation_iptm": 0.88, "pose_status": "ok", "pose_reason": "passed", "validation_passed": True})
                self.assertEqual(conn.execute("SELECT pose_status, rejection_reason FROM validation_tasks WHERE validation_id='val_m1'").fetchone()[:], ("ok", None))

                store.record_completed_validation(validation_id="val_m1", output_structure_path=p_rej, metrics={"validation_iptm": 0.35, "pose_status": "ok", "pose_reason": "passed", "fail_reason": "iptm below 0.60", "validation_passed": False})
                self.assertEqual(conn.execute("SELECT rejection_reason FROM validation_tasks WHERE validation_id='val_m1'").fetchone()[0], "iptm below 0.60")
            finally:
                conn.close()

    def test_claim_batch_pins_validation_config_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            conn = initialize_database(Path(tmpdir) / "campaign.sqlite")
            store = CampaignStore(conn)
            try:
                store.create_shard(shard_id="s_h", seed=0, batch_index=0, target_key="t", binder_key="b", critic_set=["c"])
                for idx, (vid, cfg_hash) in enumerate((("v_a1", "h_1s"), ("v_b1", "h_4s"), ("v_a2", "h_1s"))):
                    store.record_completed_candidate(candidate_id=f"c_{idx}", shard_id="s_h", candidate_index=idx, designed_sequence=f"ACDEF{idx}", sequence_path=None)
                    store.create_validation_task(validation_id=vid, candidate_id=f"c_{idx}", model_name="mol-1", validation_config_hash=cfg_hash, selection_rank=idx + 1)

                unpinned = store.claim_next_pending_validation_tasks(worker_id="w1", batch_size=2, model_name="mol-1")
                self.assertEqual([c.validation_id for c in unpinned], ["v_a1", "v_a2"])
                explicit = store.claim_next_pending_validation_tasks(worker_id="w2", batch_size=2, model_name="mol-1", validation_config_hash="h_4s")
                self.assertEqual([c.validation_id for c in explicit], ["v_b1"])
            finally:
                conn.close()


if __name__ == "__main__":
    unittest.main()
