"""Offline unit tests for telemetry, early exit, candidate lineage, and batching."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import pytest

from esmfold2_pipeline.design.batching import (
    DesignLaneSpec,
    lane_seed,
    padded_bucket_length,
    partition_design_buckets,
)
from esmfold2_pipeline.design.early_exit import (
    DEFAULT_EARLY_EXIT_CHECKPOINTS,
    EARLY_EXIT_POLICY_VERSION,
    PROVISIONAL_BALANCED_POLICY,
    PROVISIONAL_SAFE_POLICY,
    EarlyExitContext,
    EarlyExitEvaluator,
    EarlyExitGate,
    EarlyExitPolicy,
)
from esmfold2_pipeline.design.lineage import (
    HarvestedCandidate,
    TrajectoryCandidateHarvester,
    compute_sequence_sha256,
)
from esmfold2_pipeline.design.telemetry import (
    DEFAULT_SHADOW_LOG_FILENAME,
    DEFAULT_TELEMETRY_LOG_FILENAME,
    StepTelemetryRecord,
    TrajectoryTelemetryWriter,
)


def _ctx(**overrides) -> EarlyExitContext:
    base = dict(
        modality="miniprotein",
        binder_length=80,
        steps=150,
        hotspot_enabled=False,
        target_geometry_drift_enabled=False,
        min_iptm_threshold=0.70,
        custom_loss_weights=False,
        is_calibrated_modality=True,
    )
    base.update(overrides)
    return EarlyExitContext(**base)


def _lane(
    shard_id: str,
    seed: int,
    *,
    target_key: str = "target_a",
    binder_length: int = 80,
    is_antibody: bool | None = False,
) -> DesignLaneSpec:
    return DesignLaneSpec(
        shard_id=shard_id,
        candidate_id=f"cand_{shard_id}",
        seed=seed,
        batch_index=0,
        target_key=target_key,
        binder_sequence="#" * binder_length,
        binder_length=binder_length,
        is_antibody=is_antibody,
    )


def test_telemetry_sanitizes_non_finite_and_appends_strict_jsonl(tmp_path: Path) -> None:
    writer = TrajectoryTelemetryWriter.for_trajectory_log(
        tmp_path / "nested", default_metadata={"campaign_id": "camp_1"}
    )
    assert writer.path.name == DEFAULT_TELEMETRY_LOG_FILENAME

    writer.append_record(StepTelemetryRecord(step=0, temperature=1.0, distogram_iptm_proxy=0.05))
    ino1, bytes1 = writer.path.stat().st_ino, writer.path.read_bytes()

    bad = StepTelemetryRecord(
        step=1,
        temperature=0.82,
        plm_loss=float("nan"),
        total_loss=float("inf"),
        distogram_iptm_proxy=float("nan"),
        structure_grad_norm=float("-inf"),
    )
    assert bad.non_finite_fields() == ("plm_loss", "total_loss", "distogram_iptm_proxy", "structure_grad_norm")
    writer.append_record(bad)

    assert writer.path.stat().st_ino == ino1
    assert writer.path.read_bytes().startswith(bytes1)
    assert writer.records_written == 2
    first, second = (json.loads(line) for line in writer.path.read_text(encoding="utf-8").splitlines())
    assert first["campaign_id"] == "camp_1" and "non_finite_fields" not in first
    assert second["distogram_iptm_proxy"] is None
    assert set(second["non_finite_fields"]) == set(bad.non_finite_fields())
    assert "NaN" not in json.dumps(second, allow_nan=False)


def test_early_exit_modes_shadow_logging_and_thresholds(tmp_path: Path) -> None:
    for step in DEFAULT_EARLY_EXIT_CHECKPOINTS:
        assert PROVISIONAL_SAFE_POLICY.gate_for_step(step).min_distogram_iptm_proxy < (  # type: ignore[union-attr]
            PROVISIONAL_BALANCED_POLICY.gate_for_step(step).min_distogram_iptm_proxy  # type: ignore[union-attr]
        )
    with pytest.raises(ValueError, match="invalid early_exit mode"):
        EarlyExitEvaluator(mode="aggressive", context=_ctx())

    # off: never stops or logs
    off_writer = TrajectoryTelemetryWriter.for_shadow_log(tmp_path / "off")
    off_dec = EarlyExitEvaluator(mode="off", context=_ctx(), telemetry_writer=off_writer).evaluate(
        StepTelemetryRecord(step=40, temperature=0.82, distogram_iptm_proxy=0.01)
    )
    assert not off_dec.should_stop and not off_dec.would_stop and not off_writer.path.exists()

    # shadow: logs checkpoint decisions (safe/balanced + NaN bypass) without stopping
    shadow_writer = TrajectoryTelemetryWriter.for_shadow_log(tmp_path / "shadow")
    assert shadow_writer.path.name == DEFAULT_SHADOW_LOG_FILENAME
    shadow = EarlyExitEvaluator(mode="shadow", context=_ctx(), telemetry_writer=shadow_writer)
    assert not shadow.evaluate(StepTelemetryRecord(step=12, temperature=0.95, distogram_iptm_proxy=0.01)).would_stop
    assert shadow_writer.records_written == 0

    low = shadow.evaluate(StepTelemetryRecord(step=40, temperature=0.82, distogram_iptm_proxy=0.05))
    mid = shadow.evaluate(StepTelemetryRecord(step=75, temperature=0.50, distogram_iptm_proxy=0.18))
    nan_d = shadow.evaluate(StepTelemetryRecord(step=100, temperature=0.25, distogram_iptm_proxy=float("nan")))
    assert low.should_stop is False and low.would_stop is True and low.policy_version == EARLY_EXIT_POLICY_VERSION
    assert mid.should_stop is False and mid.would_stop is False
    assert nan_d.bypassed is True and "non_finite_features" in (nan_d.bypass_reason or "")

    rows = [json.loads(line) for line in shadow_writer.path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert rows[0]["shadow_comparison"]["safe_would_stop"] is True and rows[0]["shadow_comparison"]["balanced_would_stop"] is True
    assert rows[1]["shadow_comparison"]["safe_would_stop"] is False and rows[1]["shadow_comparison"]["balanced_would_stop"] is True
    assert rows[2]["bypassed"] is True and rows[2]["features"]["distogram_iptm_proxy"] is None

    # safe vs balanced stopping behavior
    safe_eval = EarlyExitEvaluator(mode="safe", context=_ctx())
    bal_eval = EarlyExitEvaluator(mode="balanced", context=_ctx())
    borderline = StepTelemetryRecord(step=40, temperature=0.82, distogram_iptm_proxy=0.10)
    assert safe_eval.evaluate(borderline).should_stop is False
    assert bal_eval.evaluate(borderline).should_stop is True
    collapsed = StepTelemetryRecord(step=125, temperature=0.07, distogram_iptm_proxy=0.20)
    assert safe_eval.evaluate(collapsed).should_stop is True
    assert bal_eval.evaluate(collapsed).should_stop is True


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"steps": 100}, "steps_mismatch"),
        ({"min_iptm_threshold": 0.50}, "relaxed_min_iptm_threshold"),
        ({"min_iptm_threshold": math.nan}, "invalid_min_iptm_threshold"),
        ({"is_calibrated_modality": False}, "uncalibrated_modality"),
        ({"custom_loss_weights": True}, "custom_loss_weights"),
        ({"binder_length": 0}, "invalid_binder_length"),
    ],
)
def test_early_exit_context_and_feature_bypass_guardrails(overrides: dict, expected: str) -> None:
    dec = EarlyExitEvaluator(mode="safe", context=_ctx(**overrides)).evaluate(
        StepTelemetryRecord(step=40, temperature=0.82, distogram_iptm_proxy=0.01)
    )
    assert dec.bypassed is True and dec.should_stop is False and expected in (dec.bypass_reason or "")


@pytest.mark.parametrize(
    ("record", "expected"),
    [
        (StepTelemetryRecord(step=40, temperature=0.82, distogram_iptm_proxy=None), "missing_feature:distogram_iptm_proxy"),
        (StepTelemetryRecord(step=40, temperature=0.82, distogram_iptm_proxy=float("nan")), "non_finite_features:distogram_iptm_proxy"),
        (StepTelemetryRecord(step=40, temperature=0.82, distogram_iptm_proxy=0.01, total_loss=float("inf")), "non_finite_features:total_loss"),
    ],
)
def test_early_exit_missing_or_non_finite_bypasses(record: StepTelemetryRecord, expected: str) -> None:
    dec = EarlyExitEvaluator(mode="balanced", context=_ctx()).evaluate(record)
    assert dec.bypassed is True and dec.should_stop is False and dec.bypass_reason == expected


def test_early_exit_custom_policy_hotspot_and_drift_overrides() -> None:
    policy = EarlyExitPolicy(
        mode="safe",
        policy_version="custom_test",
        provisional=False,
        gates=(
            EarlyExitGate(
                checkpoint_step=40,
                min_distogram_iptm_proxy=0.25,
                min_hotspot_contact_prob=0.10,
                max_target_drift_rmse=3.0,
            ),
        ),
    )
    ev = EarlyExitEvaluator(
        mode="safe",
        context=_ctx(hotspot_enabled=True, target_geometry_drift_enabled=True),
        policy=policy,
    )
    assert ev.evaluate(StepTelemetryRecord(step=40, temperature=0.8, distogram_iptm_proxy=0.10, hotspot_contact_prob=0.45, target_drift_rmse=1.0)).should_stop is False
    both_low = ev.evaluate(StepTelemetryRecord(step=40, temperature=0.8, distogram_iptm_proxy=0.10, hotspot_contact_prob=0.05, target_drift_rmse=1.0))
    assert both_low.should_stop is True and "hotspot_contact_prob" in (both_low.reason or "")
    high_drift = ev.evaluate(StepTelemetryRecord(step=40, temperature=0.8, distogram_iptm_proxy=0.80, hotspot_contact_prob=0.90, target_drift_rmse=4.5))
    assert high_drift.should_stop is True and "target_drift_rmse" in (high_drift.reason or "")
    missing_hs = ev.evaluate(StepTelemetryRecord(step=40, temperature=0.8, distogram_iptm_proxy=0.10, hotspot_contact_prob=None, target_drift_rmse=1.0))
    assert missing_hs.bypassed is True and missing_hs.bypass_reason == "missing_feature:hotspot_contact_prob"


def test_harvester_dedup_ranking_and_explicit_best_override() -> None:
    assert TrajectoryCandidateHarvester(max_candidates_per_trajectory=4).harvest() == []
    with pytest.raises(ValueError, match="without '\\|'"):
        HarvestedCandidate.create(sequence="TARGET|ACDE", origin="trajectory_best")

    obs = [
        dict(step=120, sequence="BESTSEQ", design_iptm=0.90, distogram_iptm_proxy=0.80, total_loss=0.20),
        dict(step=130, sequence="BESTSEQ", design_iptm=0.88, distogram_iptm_proxy=0.79, total_loss=0.25),
        dict(step=131, sequence="SIBLINGA", design_iptm=0.75, distogram_iptm_proxy=0.70, total_loss=0.40),
        dict(step=135, sequence="SIBLINGA", design_iptm=0.84, distogram_iptm_proxy=0.72, total_loss=0.35),
        dict(step=136, sequence="SIBLINGB", design_iptm=0.80, distogram_iptm_proxy=0.75, total_loss=0.30),
        dict(step=140, sequence="SIBLINGC", design_iptm=0.80, distogram_iptm_proxy=0.75, total_loss=0.25),
        dict(step=145, sequence="SIBLINGD", design_iptm=float("nan"), distogram_iptm_proxy=0.60, total_loss=0.50),
    ]
    legacy = TrajectoryCandidateHarvester(max_candidates_per_trajectory=1, target_sequence="TARGET")
    reuse = TrajectoryCandidateHarvester(max_candidates_per_trajectory=4, target_sequence="TARGET")
    for item in obs:
        legacy.observe(**item)
        reuse.observe(**item)

    leg_out = legacy.harvest()
    assert len(leg_out) == 1 and leg_out[0].complex_sequence == "TARGET|BESTSEQ"
    assert leg_out[0].sequence_sha256 == compute_sequence_sha256("BESTSEQ")

    reuse_out = reuse.harvest()
    assert [c.sequence for c in reuse_out] == ["BESTSEQ", "SIBLINGA", "SIBLINGC", "SIBLINGB"]
    assert reuse_out[0].origin == "trajectory_best" and reuse_out[1].origin_step == 135
    assert all(c.origin == "trajectory_checkpoint" for c in reuse_out[1:])

    override = HarvestedCandidate.create(
        sequence="SIBLINGB", complex_sequence="TARGET|SIBLINGB", origin="trajectory_checkpoint", origin_step=136
    )
    over_out = reuse.harvest(trajectory_best=override)
    assert over_out[0].sequence == "SIBLINGB" and over_out[0].origin == "trajectory_best"


def test_design_bucketing_padding_and_order_invariant_lane_seed() -> None:
    lanes = [
        _lane("s4", 30), _lane("s2", 10), _lane("s3", 20), _lane("s1", 10),
        _lane("s5", 15, is_antibody=True), _lane("s6", 15, is_antibody=None),
        _lane("s7", 5, binder_length=90), _lane("s8", 5, target_key="target_b"),
    ]
    buckets = partition_design_buckets(lanes, max_batch_size=2)
    assert [(b.target_key, b.binder_length, b.is_antibody, [l.shard_id for l in b.lanes]) for b in buckets] == [
        ("target_a", 80, False, ["s1", "s2"]),
        ("target_a", 80, False, ["s3", "s4"]),
        ("target_a", 80, None, ["s6"]),
        ("target_a", 80, True, ["s5"]),
        ("target_a", 90, False, ["s7"]),
        ("target_b", 80, False, ["s8"]),
    ]
    shuffled = list(lanes)
    random.Random(42).shuffle(shuffled)
    assert partition_design_buckets(shuffled, max_batch_size=2) == buckets

    # Padded bucketing rounds miniproteins only (antibodies keep exact length)
    assert padded_bucket_length(65, multiple=16) == 80
    assert padded_bucket_length(97, multiple=16, max_length=100) == 100
    pad_buckets = partition_design_buckets(
        [
            _lane("m1", 1, binder_length=65),
            _lane("m2", 2, binder_length=78),
            _lane("ab1", 3, binder_length=115, is_antibody=True),
            _lane("ab2", 4, binder_length=118, is_antibody=True),
        ],
        max_batch_size=4,
        pad_multiple=16,
    )
    assert [(b.binder_length, [l.shard_id for l in b.lanes]) for b in pad_buckets] == [
        (80, ["m1", "m2"]), (115, ["ab1"]), (118, ["ab2"])
    ]

    # lane_seed does not touch global RNG and is invariant across lane retirement
    random.seed(999)
    rng_before = random.getstate()
    assert lane_seed(100, 1) == lane_seed(100, 1) != lane_seed(101, 0)
    assert random.getstate() == rng_before
    with pytest.raises(ValueError, match="non-negative"):
        lane_seed(10, -1)
