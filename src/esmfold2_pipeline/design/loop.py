from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import inspect
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Callable

from esmfold2_pipeline.design.spec import DesignRunResult
from esmfold2_pipeline.design.telemetry import (
    StepTelemetryRecord,
    TrajectoryTelemetryWriter,
)


MUTABLE_TOKEN = "#"
PROTEIN_1TO3 = {
    "A": "ALA",
    "R": "ARG",
    "N": "ASN",
    "D": "ASP",
    "C": "CYS",
    "Q": "GLN",
    "E": "GLU",
    "G": "GLY",
    "H": "HIS",
    "I": "ILE",
    "L": "LEU",
    "K": "LYS",
    "M": "MET",
    "F": "PHE",
    "P": "PRO",
    "S": "SER",
    "T": "THR",
    "W": "TRP",
    "Y": "TYR",
    "V": "VAL",
    "X": "UNK",
}
TOKENS = (
    "<pad>",
    "-",
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "UNK",
    "A",
    "G",
    "C",
    "U",
    "N",
    "DA",
    "DG",
    "DC",
    "DT",
    "DN",
)
TOKEN_IDS = {token: index for index, token in enumerate(TOKENS)}
AA_DIMS = 20
CYS_IDX = TOKEN_IDS[PROTEIN_1TO3["C"]] - 2
LEARNING_RATE = 0.1
TEMPERATURE_MIN = 1e-2
ESMC_MASK_FRACTION = 0.15


@dataclass(frozen=True)
class StepResult:
    sequences: list[str]
    iptm: list[float | None] | None
    losses: dict[str, Any]
    metrics: dict[str, Any] | None = None


RunStep = Callable[[int, float, bool], StepResult]
ScoreSequence = Callable[[int, str, dict[int, dict[str, Any]]], list[dict[str, Any]]]


def plm_gradient_weight(is_antibody: bool | None) -> float:
    return 0.05 if is_antibody else 0.15


def design_fold_sampling_steps(*, calculate_confidence: bool) -> int:
    return 50 if calculate_confidence else 1


def select_inversion_model(
    inversion_models: dict[str, Any],
    *,
    seed: int,
    step: int,
) -> Any:
    if not inversion_models:
        raise ValueError("inversion_models cannot be empty")
    random.seed(seed + step)
    replicate_choice = random.randint(0, len(inversion_models) - 1)
    return list(inversion_models.values())[replicate_choice]


def build_initial_soft_sequence_logits(
    sequence: str,
    batch_size: int,
    *,
    torch_module: Any | None = None,
):
    torch = torch_module or _torch()
    if all(aa == MUTABLE_TOKEN for aa in sequence):
        logits = 0.01 * torch.randn([batch_size, len(sequence), AA_DIMS])
        logits[:, :, CYS_IDX] = -1e6
    else:
        logits = torch.zeros([batch_size, len(sequence), AA_DIMS])
        for index, aa in enumerate(sequence):
            if aa == MUTABLE_TOKEN:
                logits[:, index, :] = 0.01 * torch.randn(batch_size, AA_DIMS)
                logits[:, index, CYS_IDX] = -1e6
            else:
                if aa not in PROTEIN_1TO3:
                    raise AssertionError(aa)
                token_id = TOKEN_IDS[PROTEIN_1TO3[aa]]
                logits[:, index, token_id - 2] = 10.0

    if hasattr(logits, "requires_grad_"):
        return logits.requires_grad_(True)
    return logits


def build_gradient_mask(
    sequence: str,
    batch_size: int,
    *,
    torch_module: Any | None = None,
):
    torch = torch_module or _torch()
    mask = torch.ones([batch_size, len(sequence), AA_DIMS])
    fixed_positions = [
        index for index, aa in enumerate(sequence) if aa != MUTABLE_TOKEN
    ]
    mask[:, fixed_positions, :] = 0.0
    mask[:, :, CYS_IDX] = 0.0
    return mask


def sequence_to_one_hot_indices(sequence: str) -> list[int]:
    return [TOKEN_IDS[PROTEIN_1TO3[letter]] for letter in sequence]


def sequence_to_one_hot(
    sequence: str,
    *,
    device: str = "cuda",
    torch_module: Any | None = None,
    functional: Any | None = None,
):
    torch = torch_module or _torch()
    functional = functional or _torch_functional()
    one_hot = functional.one_hot(
        torch.tensor(sequence_to_one_hot_indices(sequence)),
        num_classes=len(TOKENS),
    )
    return one_hot.to(device).unsqueeze(0).float()


def normalized_gradient_tensor(
    grad,
    gradient_mask,
    *,
    torch_module: Any | None = None,
):
    torch = torch_module or _torch()
    masked_grad = grad * gradient_mask
    index_has_nonzero_grad = torch.square(masked_grad).sum(-1) > 0
    eff_l = index_has_nonzero_grad.sum(-1)
    grad_norm = torch.linalg.norm(masked_grad, axis=(-1, -2))
    normalized_grad = (masked_grad / (grad_norm[:, None, None] + 1e-7)) * torch.sqrt(
        eff_l[:, None, None]
    )
    return normalized_grad * gradient_mask


def run_gradient_design_loop(
    *,
    target_sequence: str,
    binder_sequence: str,
    is_antibody: bool | None,
    seed: int,
    steps: int,
    batch_size: int,
    inversion_models: dict[str, Any],
    critic_models: dict[str, Any],
    esmc_model: Any,
    fold_complex: Callable[..., dict[str, Any]],
    compute_structure_losses: Callable[[Any, int], dict[str, Any]],
    compute_plm_loss: Callable[..., Any],
    build_complex: Callable[..., Any],
    compute_distogram_iptm_proxy: Callable[[Any, int, str, bool | None], dict[str, Any]],
    torch_module: Any | None = None,
    functional: Any | None = None,
    optim_module: Any | None = None,
    seed_context: Callable[[int], Any] | None = None,
    device: str = "cuda",
    checkpoint_path: str | Path | None = None,
    checkpoint_fingerprint: str | None = None,
    early_exit_evaluator: Any | None = None,
    telemetry_writer: TrajectoryTelemetryWriter | None = None,
    step_callback: Callable[..., None] | None = None,
    cdr_indices: tuple[int, ...] | None = None,
    compute_distogram_iptm_proxy_batch: Callable[..., list[dict[str, Any]]] | None = None,
) -> DesignRunResult:
    if steps <= 0:
        raise ValueError("steps must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if "|" in binder_sequence:
        raise AssertionError("binder_sequence must be a single chain")

    torch = torch_module or _torch()
    functional = functional or _torch_functional()
    optim = optim_module or _torch_optim()
    seed_context = seed_context or (lambda _seed: nullcontext())
    target_one_hot = sequence_to_one_hot(
        target_sequence,
        device=device,
        torch_module=torch,
        functional=functional,
    )
    target_length = len(target_sequence.replace("|", ""))
    binder_length = len(binder_sequence)

    with seed_context(seed), torch.device(device):
        logits = build_initial_soft_sequence_logits(
            binder_sequence,
            batch_size=batch_size,
            torch_module=torch,
        )
        gradient_mask = build_gradient_mask(
            binder_sequence,
            batch_size=batch_size,
            torch_module=torch,
        )

    optimizer = optim.SGD([logits], lr=LEARNING_RATE)
    last_design_fold: dict[str, Any] | None = None
    last_confidence_fold: dict[str, Any] | None = None
    prev_sequences: list[str] | None = None
    checkpoint = Path(checkpoint_path) if checkpoint_path is not None else None
    checkpoint_telemetry_path = (
        checkpoint.with_name(checkpoint.name + ".telemetry.jsonl")
        if checkpoint is not None
        else None
    )
    checkpoint_telemetry_writer = (
        TrajectoryTelemetryWriter(checkpoint_telemetry_path)
        if checkpoint_telemetry_path is not None
        else None
    )
    checkpoint_id = {
        "version": 1,
        "fingerprint": checkpoint_fingerprint,
        "target_sequence": target_sequence,
        "binder_sequence": binder_sequence,
        "seed": seed,
        "steps": steps,
        "batch_size": batch_size,
        "inversion_models": sorted(inversion_models),
        "critic_models": sorted(critic_models),
        "device": device,
    }
    resume_state = None
    if checkpoint is not None and checkpoint.exists():
        resume_state = _load_design_checkpoint(
            checkpoint,
            checkpoint_id=checkpoint_id,
            logits=logits,
            optimizer=optimizer,
            torch=torch,
            device=device,
            telemetry_path=checkpoint_telemetry_path,
        )
        print(
            f"[esmfold2-pipeline] resumed design after step {resume_state['next_step']}",
            flush=True,
        )

    def _compute_step_proxy_scores(distogram_logits: Any, sequences: list[str]) -> list[dict[str, Any]] | None:
        ndim, shape = getattr(distogram_logits, "ndim", None), getattr(distogram_logits, "shape", None)
        if ndim not in (3, 4) or shape is None or len(shape) < 3 or shape[-3] != shape[-2]:
            return None
        binder_seqs = [seq.split("|")[-1] for seq in sequences]
        if int(shape[-2]) != target_length + len(binder_seqs[0]):
            return None
        try:
            if compute_distogram_iptm_proxy_batch is not None:
                return list(compute_distogram_iptm_proxy_batch(distogram_logits, target_length, binder_seqs, is_antibody))
            if batch_size > 1 and ndim == 4:
                from esmfold2_pipeline.design.metrics import compute_distogram_iptm_proxy_batch as _batch_proxy

                return _batch_proxy(distogram_logits, target_length, binder_seqs, is_antibody, cdr_indices=cdr_indices, torch_module=torch)
            return [dict(compute_distogram_iptm_proxy(distogram_logits, target_length, binder_seqs[0], is_antibody))]
        except Exception:
            return None

    def run_step(
        step: int,
        temperature: float,
        calculate_confidence: bool,
    ) -> StepResult:
        nonlocal logits, last_design_fold, last_confidence_fold, prev_sequences
        step_start = time.monotonic()
        optimizer.zero_grad()

        inversion_model = select_inversion_model(
            inversion_models,
            seed=seed,
            step=step,
        )
        design = functional.softmax(logits / temperature, dim=-1)
        fold_result = fold_complex(
            inversion_model,
            target_sequence,
            target_one_hot,
            design,
            num_loops=1,
            num_sampling_steps=design_fold_sampling_steps(
                calculate_confidence=calculate_confidence,
            ),
            calculate_confidence=calculate_confidence,
            seed=seed + step,
        )
        last_design_fold = fold_result
        sequences = list(fold_result["seq_list"])
        if calculate_confidence:
            last_confidence_fold = fold_result

        losses = compute_structure_losses(
            fold_result["distogram_logits"],
            binder_length,
        )
        structure_loss = losses["total_loss"]
        structure_grad = torch.autograd.grad(structure_loss.mean(), logits)[0]

        design = functional.softmax(logits / temperature, dim=-1)
        score_mask = gradient_mask.sum(dim=-1) > 0
        with seed_context(seed + step):
            plm_loss = compute_plm_loss(
                esmc_model=esmc_model,
                binder_design=design,
                score_mask=score_mask,
                batch_size=4,
                n_passes=4,
            )
        plm_grad = torch.autograd.grad(plm_loss.mean(), logits)[0]

        logits.grad = normalized_gradient_tensor(
            structure_grad,
            gradient_mask,
            torch_module=torch,
        ) + plm_gradient_weight(is_antibody) * normalized_gradient_tensor(
            plm_grad,
            gradient_mask,
            torch_module=torch,
        )

        for group in optimizer.param_groups:
            group["lr"] = LEARNING_RATE * temperature
        optimizer.step()

        step_losses = {key: value.detach().cpu() for key, value in losses.items()}
        step_losses["plm_loss"] = plm_loss.detach().cpu()
        step_losses["total_loss"] = (structure_loss + plm_loss).detach().cpu()

        proxy_results = _compute_step_proxy_scores(fold_result["distogram_logits"], sequences)
        lane_proxies = [_finite_float_or_none(item.get("distogram_iptm_proxy")) for item in proxy_results] if proxy_results is not None else None
        lane_cdr_proxies = [_finite_float_or_none(item.get("cdr_distogram_iptm_proxy")) for item in proxy_results] if proxy_results is not None else None
        seq_changed = None if prev_sequences is None else (sequences != prev_sequences)
        prev_sequences = list(sequences)
        step_metrics: dict[str, Any] = {
            "structure_loss": _finite_float_or_none(_loss_item(structure_loss.detach().cpu(), 0)),
            "plm_loss": _finite_float_or_none(_loss_item(step_losses["plm_loss"], 0)),
            "total_loss": _finite_float_or_none(_loss_item(step_losses["total_loss"], 0)),
            "distogram_iptm_proxy": lane_proxies[0] if lane_proxies else None,
            "distogram_iptm_proxy_by_lane": lane_proxies,
            "cdr_contact_prob": lane_cdr_proxies[0] if lane_cdr_proxies else None,
            "target_drift_rmse": _finite_float_or_none(_loss_item(step_losses.get("target_geometry_drift_rmse"), 0)),
            "structure_grad_norm": _tensor_norm_float(structure_grad),
            "plm_grad_norm": _tensor_norm_float(plm_grad),
            "sequence_changed": seq_changed,
            "elapsed_seconds": float(time.monotonic() - step_start),
        }
        return StepResult(
            sequences=sequences,
            iptm=fold_result.get("iptm", None),
            losses=step_losses,
            metrics=step_metrics,
        )

    def score_sequence(
        batch_index: int,
        best_sequence: str,
        trajectory: dict[int, dict[str, Any]],
    ) -> list[dict[str, Any]]:
        nonlocal last_confidence_fold
        binder_seq = best_sequence.split("|")[-1]
        binder_design = sequence_to_one_hot(
            binder_seq,
            device=device,
            torch_module=torch,
            functional=functional,
        )[..., 2:22]
        last_step = max(trajectory) if trajectory else None
        final_loss_tensor = (
            trajectory[last_step].get("total_loss")
            if last_step is not None
            else None
        )
        results: list[dict[str, Any]] = []
        for critic_name, critic_model in critic_models.items():
            is_scaling_critic = "ESMFold2-Experimental-Fast-base" in critic_name
            if is_scaling_critic and str(device).startswith("cuda"):
                critic_model.cuda()
            final_fold = fold_complex(
                critic_model,
                target_sequence,
                target_one_hot,
                binder_design,
                num_loops=3,
                num_sampling_steps=200,
                calculate_confidence=True,
                seed=seed,
            )
            last_confidence_fold = final_fold
            if is_scaling_critic and str(device).startswith("cuda"):
                critic_model.cpu()
            if _accepts_kwarg(build_complex, "batch_index"):
                complex_obj = build_complex(
                    final_fold["inputs"],
                    final_fold["output"],
                    batch_index=0,
                )
            else:
                complex_obj = build_complex(final_fold["inputs"], final_fold["output"])
            iptm_proxy_scores = compute_distogram_iptm_proxy(
                final_fold["distogram_logits"],
                target_length,
                binder_seq,
                is_antibody,
            )
            iptm_value = final_fold.get("iptm")
            iptm = iptm_value.item() if iptm_value is not None else None
            results.append(
                {
                    "is_antibody": is_antibody,
                    "critic_name": critic_name,
                    "batch_idx": batch_index,
                    "designed_sequence": best_sequence,
                    "complex": complex_obj,
                    "final_loss": _loss_item(final_loss_tensor, batch_index),
                    "iptm": iptm,
                    "iptm_scope": final_fold.get("iptm_scope"),
                    "iptm_aggregation": final_fold.get("iptm_aggregation"),
                    "complex_iptm": _loss_item(
                        final_fold.get("complex_iptm"),
                        0,
                    ),
                    "confidence_fold": final_fold,
                    "logits": logits[batch_index].detach().cpu(),
                    **iptm_proxy_scores,
                }
            )
        return results

    loop_options: dict[str, Any] = {
        "early_exit_evaluator": early_exit_evaluator,
        "telemetry_writer": telemetry_writer,
        "step_callback": step_callback,
    }
    if checkpoint is not None:
        if checkpoint_fingerprint is None:
            raise ValueError("checkpoint_fingerprint is required when checkpointing")
        if resume_state is not None:
            loop_options.update(
                start_step=resume_state["next_step"],
                initial_trajectory=resume_state.get("trajectory"),
                initial_best_iptm=resume_state["best_iptm"],
                initial_best_sequences=resume_state["best_sequences"],
                initial_best_fallback_proxy=resume_state.get("best_fallback_proxy"),
                initial_best_fallback_sequences=resume_state.get(
                    "best_fallback_sequences"
                ),
                initial_early_exit_state=resume_state.get("early_exit_state"),
                allow_sparse_trajectory=bool(resume_state.get("sparse_trajectory")),
            )

        def save_checkpoint(
            next_step,
            trajectory,
            best_iptm,
            best_sequences,
            early_exit_state=None,
            *,
            best_fallback_proxy=None,
            best_fallback_sequences=None,
        ):
            # Retain the penultimate checkpoint until the critic and artifact
            # writes finish; a retry then recomputes the last design fold.
            if next_step >= steps:
                return
            completed_step = next_step - 1
            last_losses = trajectory.get(completed_step)
            if checkpoint_telemetry_writer is not None and last_losses is not None:
                checkpoint_telemetry_writer.append_mapping(
                    {
                        "event": "checkpoint_step",
                        "step": completed_step,
                        "losses": _losses_to_jsonable(last_losses),
                    }
                )
            _write_design_checkpoint(
                checkpoint,
                checkpoint_id=checkpoint_id,
                next_step=next_step,
                last_losses=last_losses,
                best_iptm=best_iptm,
                best_sequences=best_sequences,
                best_fallback_proxy=best_fallback_proxy,
                best_fallback_sequences=best_fallback_sequences,
                logits=logits,
                optimizer=optimizer,
                torch=torch,
                device=device,
                early_exit_state=early_exit_state,
            )

        loop_options["on_step_completed"] = save_checkpoint

    result = run_design_loop(
        steps=steps,
        batch_size=batch_size,
        run_step=run_step,
        score_sequence=score_sequence,
        **loop_options,
    )
    return DesignRunResult(
        best_sequences=result.best_sequences,
        trajectory=result.trajectory,
        critic_results=result.critic_results,
        last_design_fold=last_design_fold,
        last_confidence_fold=last_confidence_fold,
    )


def temperature_for_step(step: int, steps: int) -> float:
    if steps <= 0:
        raise ValueError("steps must be positive")
    if step < 0 or step >= steps:
        raise ValueError(f"step {step} is outside [0, {steps})")
    t = (step + 1) / steps
    remaining = 0.5 * (1 + math.cos(math.pi * t))
    return TEMPERATURE_MIN + (1 - TEMPERATURE_MIN) * remaining


def calculate_confidence_for_temperature(temperature: float) -> bool:
    return temperature < 0.05


def run_design_loop(
    *,
    steps: int,
    batch_size: int,
    run_step: RunStep,
    score_sequence: ScoreSequence,
    start_step: int = 0,
    initial_trajectory: dict[int, dict[str, Any]] | None = None,
    initial_best_iptm: list[float] | None = None,
    initial_best_sequences: list[str] | None = None,
    initial_best_fallback_proxy: list[float | None] | None = None,
    initial_best_fallback_sequences: list[str] | None = None,
    initial_early_exit_state: dict[str, Any] | None = None,
    allow_sparse_trajectory: bool = False,
    on_step_completed: Callable[..., None] | None = None,
    early_exit_evaluator: Any | None = None,
    telemetry_writer: TrajectoryTelemetryWriter | None = None,
    step_callback: Callable[..., None] | None = None,
) -> DesignRunResult:
    if steps <= 0:
        raise ValueError("steps must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    early_exit_state: dict[str, Any] = dict(initial_early_exit_state or {})
    early_exit_stopped = bool(early_exit_state.get("stopped"))
    if start_step < 0 or (start_step > steps if early_exit_stopped else start_step >= steps):
        raise ValueError("start_step must be in the design step range")
    trajectory = dict(initial_trajectory or {})
    best_iptm = (
        list(initial_best_iptm)
        if initial_best_iptm is not None
        else [-1.0] * batch_size
    )
    best_sequences = (
        list(initial_best_sequences)
        if initial_best_sequences is not None
        else [""] * batch_size
    )
    if len(best_iptm) != batch_size or len(best_sequences) != batch_size:
        raise ValueError("checkpoint best-sequence state does not match batch_size")
    if not allow_sparse_trajectory and set(trajectory) != set(range(start_step)):
        raise ValueError("checkpoint trajectory does not match start_step")

    if initial_best_fallback_proxy is not None:
        if len(initial_best_fallback_proxy) != batch_size:
            raise ValueError("checkpoint fallback proxy state does not match batch_size")
        best_proxy = [float(v) if (v is not None and math.isfinite(float(v))) else -math.inf for v in initial_best_fallback_proxy]
    else:
        best_proxy = [-math.inf] * batch_size
    if initial_best_fallback_sequences is not None:
        if len(initial_best_fallback_sequences) != batch_size:
            raise ValueError("checkpoint fallback sequence state does not match batch_size")
        best_fallback_sequences = [str(seq) for seq in initial_best_fallback_sequences]
    else:
        best_fallback_sequences = list(best_sequences)
    last_sequences = list(best_sequences)
    prev_sequences: list[str] | None = None
    last_early_exit_decision: Any | None = None
    checkpoints = tuple(getattr(early_exit_evaluator, "checkpoints", ()) or ())
    on_step_accepts_ee = on_step_completed is not None and _accepts_positional_args(on_step_completed, 5)
    on_step_accepts_fp = on_step_completed is not None and _accepts_kwarg(on_step_completed, "best_fallback_proxy")
    on_step_accepts_fs = on_step_completed is not None and _accepts_kwarg(on_step_completed, "best_fallback_sequences")

    def _emit_checkpoint(next_step_value: int) -> None:
        if on_step_completed is None:
            return
        kw: dict[str, Any] = {}
        if on_step_accepts_fp:
            kw["best_fallback_proxy"] = [_finite_float_or_none(v) for v in best_proxy]
        if on_step_accepts_fs:
            kw["best_fallback_sequences"] = list(best_fallback_sequences)
        args = (next_step_value, trajectory, best_iptm, best_sequences)
        if on_step_accepts_ee:
            on_step_completed(*args, early_exit_state, **kw)
        else:
            on_step_completed(*args, **kw)

    if early_exit_stopped:
        for i in range(batch_size):
            if best_sequences[i] == "":
                best_sequences[i] = best_fallback_sequences[i] or last_sequences[i]

    for step in ([] if early_exit_stopped else range(start_step, steps)):
        temperature = temperature_for_step(step, steps)
        step_result = run_step(
            step,
            temperature,
            calculate_confidence_for_temperature(temperature),
        )
        if len(step_result.sequences) != batch_size:
            raise ValueError(
                f"step {step} returned {len(step_result.sequences)} sequence(s), "
                f"expected batch_size={batch_size}"
            )
        trajectory[step] = step_result.losses
        last_sequences = list(step_result.sequences)
        step_metrics = step_result.metrics or {}
        lane_proxies = step_metrics.get("distogram_iptm_proxy_by_lane")
        if step_result.iptm is not None:
            if len(step_result.iptm) != batch_size:
                raise ValueError(
                    f"step {step} returned {len(step_result.iptm)} iPTM value(s), "
                    f"expected batch_size={batch_size}"
                )
            for batch_index, value in enumerate(step_result.iptm):
                if value is not None and value > best_iptm[batch_index]:
                    best_iptm[batch_index] = float(value)
                    best_sequences[batch_index] = step_result.sequences[batch_index]
        for batch_index, seq in enumerate(step_result.sequences):
            proxy_val = (
                _finite_float_or_none(lane_proxies[batch_index])
                if isinstance(lane_proxies, list) and batch_index < len(lane_proxies)
                else (
                    _finite_float_or_none(step_metrics.get("distogram_iptm_proxy"))
                    if batch_index == 0
                    else None
                )
            )
            if proxy_val is not None and proxy_val > best_proxy[batch_index]:
                best_proxy[batch_index] = proxy_val
                best_fallback_sequences[batch_index] = seq
            elif best_fallback_sequences[batch_index] == "":
                best_fallback_sequences[batch_index] = seq

        seq_changed = step_metrics.get("sequence_changed")
        if seq_changed is None and prev_sequences is not None:
            seq_changed = step_result.sequences != prev_sequences
        prev_sequences = list(step_result.sequences)

        primary_iptm = None
        if step_result.iptm is not None and len(step_result.iptm) > 0:
            primary_iptm = _finite_float_or_none(step_result.iptm[0])
        telemetry_record = StepTelemetryRecord(
            step=step,
            temperature=float(temperature),
            structure_loss=_finite_float_or_none(step_metrics.get("structure_loss")),
            plm_loss=_finite_float_or_none(step_metrics["plm_loss"] if "plm_loss" in step_metrics else _loss_item(step_result.losses.get("plm_loss"), 0)),
            total_loss=_finite_float_or_none(step_metrics["total_loss"] if "total_loss" in step_metrics else _loss_item(step_result.losses.get("total_loss"), 0)),
            distogram_iptm_proxy=_finite_float_or_none(step_metrics.get("distogram_iptm_proxy")),
            hotspot_contact_prob=_finite_float_or_none(step_metrics.get("hotspot_contact_prob")),
            cdr_contact_prob=_finite_float_or_none(step_metrics.get("cdr_contact_prob")),
            target_drift_rmse=_finite_float_or_none(step_metrics.get("target_drift_rmse")),
            mutable_entropy=_finite_float_or_none(step_metrics.get("mutable_entropy")),
            structure_grad_norm=_finite_float_or_none(step_metrics.get("structure_grad_norm")),
            plm_grad_norm=_finite_float_or_none(step_metrics.get("plm_grad_norm")),
            sequence_changed=seq_changed,
            iptm=primary_iptm,
            elapsed_seconds=_finite_float_or_none(step_metrics.get("elapsed_seconds")),
        )
        if telemetry_writer is not None:
            telemetry_writer.append_record(telemetry_record, extra={"event": "step_telemetry"})
        if step_callback is not None:
            if _accepts_kwarg(step_callback, "metrics"):
                step_callback(step, step_result.sequences, step_result.iptm, step_result.losses, metrics=step_metrics)
            else:
                step_callback(step, step_result.sequences, step_result.iptm, step_result.losses)

        if early_exit_evaluator is not None:
            decision = early_exit_evaluator.evaluate(telemetry_record)
            if step in checkpoints or last_early_exit_decision is None:
                if step in checkpoints:
                    last_early_exit_decision = decision
                    early_exit_state = {
                        "last_decision": decision.to_dict(),
                        "stopped": bool(decision.should_stop),
                    }
            if decision.should_stop:
                early_exit_stopped = True
                for batch_index in range(batch_size):
                    if best_sequences[batch_index] == "":
                        best_sequences[batch_index] = (
                            best_fallback_sequences[batch_index]
                            or last_sequences[batch_index]
                        )
                _emit_checkpoint(step + 1)
                break

        _emit_checkpoint(step + 1)

    if early_exit_stopped:
        last_step = max(trajectory) if trajectory else None
        final_losses = trajectory[last_step].get("total_loss") if last_step is not None else None
        decision_dict = (
            last_early_exit_decision.to_dict()
            if last_early_exit_decision is not None
            else early_exit_state.get("last_decision")
        )
        critic_results = [
            {
                "is_antibody": None,
                "batch_idx": batch_index,
                "designed_sequence": best_sequences[batch_index],
                "final_loss": _loss_item(final_losses, batch_index),
                "early_exit_stopped": True,
                "early_exit_decision": decision_dict,
            }
            for batch_index in range(batch_size)
        ]
        return DesignRunResult(
            best_sequences=best_sequences,
            trajectory=trajectory,
            critic_results=critic_results,
        )

    if not all(sequence != "" for sequence in best_sequences):
        raise AssertionError("design loop did not select a best sequence for every batch")

    critic_results = []
    for batch_index, best_sequence in enumerate(best_sequences):
        critic_results.extend(score_sequence(batch_index, best_sequence, trajectory))

    if not critic_results:
        last_step = max(trajectory) if trajectory else None
        final_losses = trajectory[last_step].get("total_loss") if last_step is not None else None
        for batch_index, best_sequence in enumerate(best_sequences):
            critic_results.append(
                {
                    "is_antibody": None,
                    "batch_idx": batch_index,
                    "designed_sequence": best_sequence,
                    "final_loss": _loss_item(final_losses, batch_index),
                }
            )

    if last_early_exit_decision is not None:
        decision_dict = last_early_exit_decision.to_dict()
        for entry in critic_results:
            entry.setdefault("early_exit_decision", decision_dict)

    return DesignRunResult(
        best_sequences=best_sequences,
        trajectory=trajectory,
        critic_results=critic_results,
    )


def _write_design_checkpoint(
    path,
    *,
    checkpoint_id,
    next_step,
    last_losses=None,
    trajectory=None,
    best_iptm,
    best_sequences,
    best_fallback_proxy=None,
    best_fallback_sequences=None,
    logits,
    optimizer,
    torch,
    device,
    early_exit_state=None,
) -> None:
    """Write a lean O(1) resume checkpoint without embedding growing trajectory history."""
    import numpy as np

    del trajectory
    np_state = np.random.get_state()
    cuda_mod = getattr(torch, "cuda", None) if str(device).startswith("cuda") else None
    cuda_rng = cuda_mod.get_rng_state_all() if (cuda_mod is not None and bool(cuda_mod.is_available())) else None
    mps_mod = getattr(torch, "mps", None) if device == "mps" else None
    payload = {
        "checkpoint_format": "lean_v2",
        "id": checkpoint_id,
        "next_step": next_step,
        "last_losses": last_losses,
        "best_iptm": best_iptm,
        "best_sequences": best_sequences,
        "best_fallback_proxy": [_finite_float_or_none(v) for v in best_fallback_proxy] if best_fallback_proxy is not None else None,
        "best_fallback_sequences": list(best_fallback_sequences) if best_fallback_sequences is not None else None,
        "logits": logits.detach().cpu(),
        "optimizer": optimizer.state_dict(),
        "python_rng": random.getstate(),
        "numpy_rng": (np_state[0], torch.from_numpy(np_state[1].copy()), *np_state[2:]),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": cuda_rng,
        "mps_rng": mps_mod.get_rng_state() if mps_mod is not None else None,
        "early_exit_state": early_exit_state,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_design_checkpoint(
    path,
    *,
    checkpoint_id,
    logits,
    optimizer,
    torch,
    device,
    telemetry_path: Path | None = None,
):
    import numpy as np

    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("id") != checkpoint_id:
        raise ValueError(f"design checkpoint does not match this run: {path}")
    next_step = payload.get("next_step")
    if not isinstance(next_step, int) or not 0 < next_step < checkpoint_id["steps"]:
        raise ValueError(f"design checkpoint has invalid step: {path}")
    with torch.no_grad():
        logits.copy_(payload["logits"].to(device))
    optimizer.load_state_dict(payload["optimizer"])
    random.setstate(payload["python_rng"])
    np_state = payload["numpy_rng"]
    np.random.set_state((np_state[0], np_state[1].numpy(), *np_state[2:]))
    torch.set_rng_state(payload["torch_rng"])
    cuda_rng = payload.get("cuda_rng")
    if cuda_rng is not None and str(device).startswith("cuda"):
        cuda_mod = getattr(torch, "cuda", None)
        if cuda_mod is not None and bool(cuda_mod.is_available()):
            cuda_mod.set_rng_state_all(cuda_rng)
    if device == "mps" and payload.get("mps_rng") is not None:
        torch.mps.set_rng_state(payload["mps_rng"])

    if "trajectory" in payload and isinstance(payload["trajectory"], dict):
        # Legacy checkpoint format with embedded trajectory dict.
        payload["sparse_trajectory"] = False
    else:
        reconstructed = _reconstruct_trajectory_from_telemetry(
            telemetry_path,
            max_step_exclusive=next_step,
        )
        if set(reconstructed) == set(range(next_step)):
            payload["trajectory"] = reconstructed
            payload["sparse_trajectory"] = False
        else:
            if not reconstructed and payload.get("last_losses") is not None:
                reconstructed[next_step - 1] = payload["last_losses"]
            payload["trajectory"] = reconstructed
            payload["sparse_trajectory"] = True
    return payload


def _reconstruct_trajectory_from_telemetry(telemetry_path: Path | None, *, max_step_exclusive: int) -> dict[int, dict[str, Any]]:
    if telemetry_path is None or not telemetry_path.exists():
        return {}
    reconstructed: dict[int, dict[str, Any]] = {}
    try:
        with telemetry_path.open("r", encoding="utf-8") as handle:
            for raw_line in handle:
                if not raw_line.strip():
                    continue
                entry = json.loads(raw_line)
                step, losses = entry.get("step"), entry.get("losses")
                if entry.get("event") == "checkpoint_step" and isinstance(step, int) and 0 <= step < max_step_exclusive and isinstance(losses, dict):
                    reconstructed[step] = losses
    except (OSError, ValueError, TypeError):
        return {}
    return reconstructed


def _losses_to_jsonable(losses: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in losses.items():
        if hasattr(v, "detach"):
            v = v.detach()
        if hasattr(v, "cpu"):
            v = v.cpu()
        out[k] = v.tolist() if hasattr(v, "tolist") else v
    return out


def _finite_float_or_none(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if hasattr(value, "item"):
        try:
            value = value.item()
        except Exception:
            return None
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    return fval if math.isfinite(fval) else None


def _tensor_norm_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        v = value.detach() if hasattr(value, "detach") else value
        v = v.float() if hasattr(v, "float") else v
        return _finite_float_or_none(v.norm()) if hasattr(v, "norm") else None
    except Exception:
        return None


def _accepts_kwarg(fn: Callable[..., Any], name: str) -> bool:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        p.kind is inspect.Parameter.VAR_KEYWORD
        or (p.name == name and p.kind in (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY))
        for p in params
    )


def _accepts_positional_args(fn: Callable[..., Any], count: int) -> bool:
    try:
        params = list(inspect.signature(fn).parameters.values())
    except (TypeError, ValueError):
        return False
    return any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params) or (
        sum(p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD) for p in params) >= count
    )


def _loss_item(value: Any, batch_index: int) -> Any:
    if value is None:
        return None
    try:
        value = value[batch_index]
    except (IndexError, KeyError, TypeError):
        pass
    if hasattr(value, "item"):
        return value.item()
    return value


def _torch():
    import torch

    return torch


def _torch_functional():
    import torch.nn.functional as functional

    return functional


def _torch_optim():
    import torch.optim as optim

    return optim
