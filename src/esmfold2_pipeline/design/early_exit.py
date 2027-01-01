"""Conservative provisional early-exit policy and shadow evaluator for ESMFold2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any

from esmfold2_pipeline.design.telemetry import StepTelemetryRecord, TrajectoryTelemetryWriter

EARLY_EXIT_MODES: tuple[str, ...] = ("off", "shadow", "safe", "balanced")
DEFAULT_EARLY_EXIT_MODE = "shadow"
DEFAULT_EARLY_EXIT_CHECKPOINTS: tuple[int, ...] = (40, 75, 100, 125)
EARLY_EXIT_POLICY_VERSION = "esmfold2_v1_provisional"
CALIBRATED_STEPS = 150
CALIBRATED_IPTM_FLOOR = 0.60
MIN_CALIBRATION_POSITIVES = 300


def _check_unit_prob(value: float, name: str) -> None:
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite within [0, 1]")


@dataclass(frozen=True)
class EarlyExitGate:
    checkpoint_step: int
    min_distogram_iptm_proxy: float
    min_hotspot_contact_prob: float | None = None
    max_target_drift_rmse: float | None = None

    def __post_init__(self) -> None:
        if self.checkpoint_step < 0:
            raise ValueError("checkpoint_step must be non-negative")
        _check_unit_prob(self.min_distogram_iptm_proxy, "min_distogram_iptm_proxy")
        if self.min_hotspot_contact_prob is not None:
            _check_unit_prob(self.min_hotspot_contact_prob, "min_hotspot_contact_prob")
        if self.max_target_drift_rmse is not None and (
            not math.isfinite(self.max_target_drift_rmse) or self.max_target_drift_rmse < 0.0
        ):
            raise ValueError("max_target_drift_rmse must be finite and non-negative")


@dataclass(frozen=True)
class EarlyExitPolicy:
    mode: str
    gates: tuple[EarlyExitGate, ...]
    policy_version: str = EARLY_EXIT_POLICY_VERSION
    provisional: bool = True
    expected_steps: int = CALIBRATED_STEPS
    min_iptm_floor: float = CALIBRATED_IPTM_FLOOR
    min_calibration_positives: int = MIN_CALIBRATION_POSITIVES

    def __post_init__(self) -> None:
        if self.mode not in ("safe", "balanced"):
            raise ValueError(f"policy mode must be 'safe' or 'balanced', got {self.mode!r}")
        if self.expected_steps <= 0 or not math.isfinite(self.min_iptm_floor):
            raise ValueError("expected_steps must be positive and min_iptm_floor finite")
        steps = [g.checkpoint_step for g in self.gates]
        if len(steps) != len(set(steps)):
            raise ValueError("duplicate checkpoint_step in gates")

    @property
    def checkpoints(self) -> tuple[int, ...]:
        return tuple(sorted(g.checkpoint_step for g in self.gates))

    def gate_for_step(self, step: int) -> EarlyExitGate | None:
        return next((g for g in self.gates if g.checkpoint_step == step), None)


PROVISIONAL_SAFE_POLICY = EarlyExitPolicy(
    mode="safe",
    gates=(
        EarlyExitGate(40, 0.08),
        EarlyExitGate(75, 0.15),
        EarlyExitGate(100, 0.22),
        EarlyExitGate(125, 0.30),
    ),
)

PROVISIONAL_BALANCED_POLICY = EarlyExitPolicy(
    mode="balanced",
    gates=(
        EarlyExitGate(40, 0.12),
        EarlyExitGate(75, 0.22),
        EarlyExitGate(100, 0.32),
        EarlyExitGate(125, 0.42),
    ),
)


def default_policy_for_mode(mode: str) -> EarlyExitPolicy:
    if mode == "balanced":
        return PROVISIONAL_BALANCED_POLICY
    if mode in ("safe", "shadow"):
        return PROVISIONAL_SAFE_POLICY
    raise ValueError(f"no early-exit policy exists for mode {mode!r}")


@dataclass(frozen=True)
class EarlyExitContext:
    modality: str
    binder_length: int
    steps: int
    hotspot_enabled: bool = False
    target_geometry_drift_enabled: bool = False
    min_iptm_threshold: float = CALIBRATED_IPTM_FLOOR
    custom_loss_weights: bool = False
    is_calibrated_modality: bool = True


@dataclass(frozen=True)
class EarlyExitDecision:
    mode: str
    checkpoint_step: int
    should_stop: bool
    would_stop: bool
    bypassed: bool
    bypass_reason: str | None
    policy_version: str
    reason: str | None
    features: dict[str, float | bool | None]

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["features"] = dict(self.features)
        return out


def check_context_bypass_reason(context: EarlyExitContext, policy: EarlyExitPolicy) -> str | None:
    if not context.modality or not context.modality.strip():
        return "empty_modality"
    if not context.is_calibrated_modality:
        return f"uncalibrated_modality:{context.modality}"
    if context.custom_loss_weights:
        return "custom_loss_weights"
    if context.binder_length <= 0:
        return f"invalid_binder_length:{context.binder_length}"
    if context.steps != policy.expected_steps:
        return f"steps_mismatch:{context.steps}!={policy.expected_steps}"
    raw = context.min_iptm_threshold
    if raw is None or isinstance(raw, bool) or not math.isfinite(float(raw)):
        return f"invalid_min_iptm_threshold:{raw!r}"
    if float(raw) < policy.min_iptm_floor:
        return f"relaxed_min_iptm_threshold:{float(raw):.3f}<{policy.min_iptm_floor:.3f}"
    return None


def _extract_features(record: StepTelemetryRecord) -> dict[str, float | bool | None]:
    return {k: v for k, v in asdict(record).items() if k != "step"}


def _read_finite_feature(record: StepTelemetryRecord, name: str) -> tuple[float | None, str | None]:
    val = getattr(record, name)
    if val is None or isinstance(val, bool):
        return None, f"missing_feature:{name}"
    fval = float(val)
    return (fval, None) if math.isfinite(fval) else (None, f"non_finite_features:{name}")


def _evaluate_gate(
    gate: EarlyExitGate,
    record: StepTelemetryRecord,
    context: EarlyExitContext,
) -> tuple[bool, str | None, str | None]:
    non_finite = record.non_finite_fields()
    if non_finite:
        return False, f"non_finite_features:{','.join(non_finite)}", None
    proxy, err = _read_finite_feature(record, "distogram_iptm_proxy")
    if err is not None or proxy is None:
        return False, err, None

    if context.target_geometry_drift_enabled and gate.max_target_drift_rmse is not None:
        drift, err = _read_finite_feature(record, "target_drift_rmse")
        if err is not None or drift is None:
            return False, err, None
        if drift > gate.max_target_drift_rmse:
            return True, None, f"step={gate.checkpoint_step} target_drift_rmse={drift:.4f}>{gate.max_target_drift_rmse:.4f}"

    if context.hotspot_enabled and gate.min_hotspot_contact_prob is not None:
        hotspot, err = _read_finite_feature(record, "hotspot_contact_prob")
        if err is not None or hotspot is None:
            return False, err, None
        if proxy < gate.min_distogram_iptm_proxy and hotspot < gate.min_hotspot_contact_prob:
            return (
                True,
                None,
                f"step={gate.checkpoint_step} distogram_iptm_proxy={proxy:.4f}<{gate.min_distogram_iptm_proxy:.4f} "
                f"& hotspot_contact_prob={hotspot:.4f}<{gate.min_hotspot_contact_prob:.4f}",
            )
        return False, None, None

    if proxy < gate.min_distogram_iptm_proxy:
        return True, None, f"step={gate.checkpoint_step} distogram_iptm_proxy={proxy:.4f}<{gate.min_distogram_iptm_proxy:.4f}"
    return False, None, None


class EarlyExitEvaluator:
    """Evaluates causal early-exit checkpoints with strict safety guardrails."""

    def __init__(
        self,
        *,
        mode: str = DEFAULT_EARLY_EXIT_MODE,
        context: EarlyExitContext,
        policy: EarlyExitPolicy | None = None,
        shadow_balanced_policy: EarlyExitPolicy | None = None,
        telemetry_writer: TrajectoryTelemetryWriter | None = None,
        checkpoints: tuple[int, ...] | None = None,
    ) -> None:
        if mode not in EARLY_EXIT_MODES:
            raise ValueError(f"invalid early_exit mode {mode!r}; expected one of {EARLY_EXIT_MODES}")
        self.mode = mode
        self.context = context
        self.policy = policy or default_policy_for_mode("safe" if mode == "off" else mode)
        self.shadow_balanced_policy = (
            shadow_balanced_policy
            if shadow_balanced_policy is not None
            else (PROVISIONAL_BALANCED_POLICY if (mode == "shadow" and policy is None) else None)
        )
        self.telemetry_writer = telemetry_writer
        self.checkpoints = tuple(sorted(checkpoints)) if checkpoints is not None else self.policy.checkpoints
        self._context_bypass_reason = None if mode == "off" else check_context_bypass_reason(context, self.policy)

    @property
    def context_bypass_reason(self) -> str | None:
        return self._context_bypass_reason

    def _decision(
        self,
        step: int,
        features: dict[str, float | bool | None],
        *,
        should_stop: bool = False,
        would_stop: bool = False,
        bypassed: bool = False,
        bypass_reason: str | None = None,
        reason: str | None = None,
    ) -> EarlyExitDecision:
        return EarlyExitDecision(
            mode=self.mode,
            checkpoint_step=step,
            should_stop=should_stop,
            would_stop=would_stop,
            bypassed=bypassed,
            bypass_reason=bypass_reason,
            policy_version=self.policy.policy_version,
            reason=reason,
            features=features,
        )

    def evaluate(self, record: StepTelemetryRecord) -> EarlyExitDecision:
        features, step = _extract_features(record), record.step
        if self.mode == "off":
            return self._decision(step, features, reason="early_exit_off")
        if step not in self.checkpoints:
            return self._decision(
                step,
                features,
                bypassed=self._context_bypass_reason is not None,
                bypass_reason=self._context_bypass_reason,
                reason="non_checkpoint_step",
            )
        if self._context_bypass_reason is not None:
            decision = self._decision(step, features, bypassed=True, bypass_reason=self._context_bypass_reason)
            self._log_decision(decision)
            return decision
        gate = self.policy.gate_for_step(step)
        if gate is None:
            decision = self._decision(step, features, bypassed=True, bypass_reason=f"no_gate_configured_for_step:{step}")
            self._log_decision(decision)
            return decision

        would_stop, gate_bypass, trigger_reason = _evaluate_gate(gate, record, self.context)
        if gate_bypass is not None:
            decision = self._decision(step, features, bypassed=True, bypass_reason=gate_bypass)
            self._log_decision(decision)
            return decision

        decision = self._decision(
            step,
            features,
            should_stop=False if self.mode == "shadow" else would_stop,
            would_stop=would_stop,
            reason=trigger_reason,
        )
        shadow_comparison: dict[str, Any] | None = None
        if self.mode == "shadow" and self.shadow_balanced_policy is not None:
            bal_gate = self.shadow_balanced_policy.gate_for_step(step)
            if bal_gate is not None:
                bal_stop, bal_bypass, bal_reason = _evaluate_gate(bal_gate, record, self.context)
                shadow_comparison = {
                    "safe_would_stop": would_stop,
                    "safe_reason": trigger_reason,
                    "balanced_would_stop": bal_stop,
                    "balanced_bypass_reason": bal_bypass,
                    "balanced_reason": bal_reason,
                }
        self._log_decision(decision, shadow_comparison=shadow_comparison)
        return decision

    def _log_decision(self, decision: EarlyExitDecision, *, shadow_comparison: dict[str, Any] | None = None) -> None:
        if self.telemetry_writer is None:
            return
        payload: dict[str, Any] = {
            "event": "early_exit_decision",
            "provisional": self.policy.provisional,
            "min_calibration_positives": self.policy.min_calibration_positives,
            **asdict(self.context),
            **decision.to_dict(),
        }
        if shadow_comparison is not None:
            payload["shadow_comparison"] = shadow_comparison
        self.telemetry_writer.append_mapping(payload)
