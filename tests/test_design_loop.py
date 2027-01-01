from __future__ import annotations

from contextlib import nullcontext
import json
import math
from pathlib import Path
import random
import tempfile
import types
import unittest

import numpy as np

from esmfold2_pipeline.design.early_exit import (
    EarlyExitContext,
    EarlyExitEvaluator,
    EarlyExitGate,
    EarlyExitPolicy,
)
from esmfold2_pipeline.design.telemetry import TrajectoryTelemetryWriter
from esmfold2_pipeline.design.loop import (
    AA_DIMS,
    CYS_IDX,
    LEARNING_RATE,
    StepResult,
    _load_design_checkpoint,
    _write_design_checkpoint,
    build_gradient_mask,
    build_initial_soft_sequence_logits,
    calculate_confidence_for_temperature,
    design_fold_sampling_steps,
    normalized_gradient_tensor,
    plm_gradient_weight,
    run_design_loop,
    run_gradient_design_loop,
    sequence_to_one_hot_indices,
    select_inversion_model,
    temperature_for_step,
)


class _FakeTensor(np.ndarray):
    __array_priority__ = 1000

    def __array_finalize__(self, _obj):
        pass

    def requires_grad_(self, _requires_grad: bool = True):
        return self

    def detach(self):
        return self

    def cpu(self):
        return self

    def to(self, *_args, **_kwargs):
        return self

    def unsqueeze(self, axis: int):
        return _fake_tensor(np.expand_dims(self, axis=axis))

    def float(self):
        return _fake_tensor(self.astype(np.float32))

    def sum(self, axis=None, dtype=None, out=None, keepdims=False, *, dim=None):
        if dim is not None:
            axis = dim
        return _fake_tensor(
            np.asarray(self).sum(
                axis=axis,
                dtype=dtype,
                out=out,
                keepdims=keepdims,
            )
        )

    def mean(self, axis=None, dtype=None, out=None, keepdims=False, *, dim=None):
        if dim is not None:
            axis = dim
        return _fake_tensor(
            np.asarray(self).mean(
                axis=axis,
                dtype=dtype,
                out=out,
                keepdims=keepdims,
            )
        )


def _fake_tensor(values):
    return np.asarray(values, dtype=np.float32).view(_FakeTensor)


class _FakeTorch:
    square = staticmethod(np.square)
    sqrt = staticmethod(np.sqrt)
    linalg = np.linalg
    autograd = types.SimpleNamespace(
        grad=lambda _loss, logits: [_fake_tensor(np.ones_like(logits))]
    )

    @staticmethod
    def zeros(shape):
        return _fake_tensor(np.zeros(shape, dtype=np.float32))

    @staticmethod
    def ones(shape):
        return _fake_tensor(np.ones(shape, dtype=np.float32))

    @staticmethod
    def randn(*shape):
        if len(shape) == 1 and isinstance(shape[0], (list, tuple)):
            shape = tuple(shape[0])
        return _fake_tensor(np.ones(shape, dtype=np.float32))

    @staticmethod
    def tensor(values):
        return _fake_tensor(values)

    @staticmethod
    def device(_name):
        return nullcontext()


class _FakeFunctional:
    @staticmethod
    def one_hot(indices, *, num_classes: int):
        values = np.asarray(indices, dtype=int)
        result = np.zeros(values.shape + (num_classes,), dtype=np.float32)
        for index in np.ndindex(values.shape):
            result[index + (values[index],)] = 1.0
        return _fake_tensor(result)

    @staticmethod
    def softmax(values, *, dim: int):
        shifted = values - np.max(values, axis=dim, keepdims=True)
        exp = np.exp(shifted)
        return _fake_tensor(exp / exp.sum(axis=dim, keepdims=True))


class _FakeSGD:
    instances: list["_FakeSGD"] = []

    def __init__(self, _params, *, lr: float):
        self.param_groups = [{"lr": lr}]
        self.step_lrs: list[float] = []
        _FakeSGD.instances.append(self)

    def zero_grad(self) -> None:
        pass

    def step(self) -> None:
        self.step_lrs.append(float(self.param_groups[0]["lr"]))


class _FakeOptim:
    SGD = _FakeSGD


class DesignLoopTest(unittest.TestCase):
    def test_initial_logits_match_tutorial_fixed_mutable_and_cys_policy(self) -> None:
        logits = build_initial_soft_sequence_logits(
            "A#C",
            batch_size=1,
            torch_module=_FakeTorch,
        )

        self.assertEqual(logits.shape, (1, 3, AA_DIMS))
        self.assertEqual(float(logits[0, 0, 0]), 10.0)
        self.assertEqual(float(logits[0, 1, CYS_IDX]), -1e6)
        self.assertEqual(float(logits[0, 2, CYS_IDX]), 10.0)

    def test_gradient_mask_matches_tutorial_mutable_non_cys_policy(self) -> None:
        mask = build_gradient_mask("A#C", batch_size=1, torch_module=_FakeTorch)

        self.assertTrue(np.all(mask[0, 0, :] == 0.0))
        self.assertTrue(np.all(mask[0, 2, :] == 0.0))
        self.assertEqual(float(mask[0, 1, CYS_IDX]), 0.0)
        self.assertEqual(float(mask[0, 1, 0]), 1.0)

    def test_sequence_to_one_hot_indices_use_esmfold2_token_order(self) -> None:
        self.assertEqual(sequence_to_one_hot_indices("ACV"), [2, 6, 21])

    def test_loop_policy_helpers_match_tutorial_constants(self) -> None:
        self.assertEqual(plm_gradient_weight(False), 0.15)
        self.assertEqual(plm_gradient_weight(None), 0.15)
        self.assertEqual(plm_gradient_weight(True), 0.05)
        self.assertEqual(design_fold_sampling_steps(calculate_confidence=False), 1)
        self.assertEqual(design_fold_sampling_steps(calculate_confidence=True), 50)
        self.assertIs(
            select_inversion_model({"a": "A", "b": "B"}, seed=1, step=0),
            "A",
        )

    def test_normalized_gradient_tensor_matches_tutorial_formula(self) -> None:
        grad = _fake_tensor([[[1.0, 1.0], [3.0, 4.0]]])
        mask = _fake_tensor([[[1.0, 1.0], [0.0, 0.0]]])

        result = normalized_gradient_tensor(
            grad,
            mask,
            torch_module=_FakeTorch,
        )

        expected = np.array([[[1 / np.sqrt(2), 1 / np.sqrt(2)], [0.0, 0.0]]])
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-6)

    def test_gradient_design_loop_owns_tutorial_step_and_critic_settings(self) -> None:
        _FakeSGD.instances.clear()
        fold_calls: list[dict[str, object]] = []
        plm_calls: list[dict[str, object]] = []
        seed_context_calls: list[int] = []

        class FakeComplex:
            pass

        def seed_context(seed: int):
            seed_context_calls.append(seed)
            return nullcontext()

        def fold_complex(
            model,
            target_sequence,
            _target_one_hot,
            _design,
            *,
            num_loops,
            num_sampling_steps,
            calculate_confidence,
            seed,
        ):
            fold_calls.append(
                {
                    "model": model,
                    "target_sequence": target_sequence,
                    "num_loops": num_loops,
                    "num_sampling_steps": num_sampling_steps,
                    "calculate_confidence": calculate_confidence,
                    "seed": seed,
                }
            )
            if num_loops == 1:
                design_step = sum(
                    1 for call in fold_calls if call["num_loops"] == 1
                )
                binder_seq = "AA" if design_step == 1 else "VV"
                return {
                    "seq_list": [f"{target_sequence}|{binder_seq}"],
                    "distogram_logits": _fake_tensor([0.0]),
                    "iptm": [0.7] if calculate_confidence else None,
                    "inputs": {},
                    "output": {},
                }
            return {
                "seq_list": [f"{target_sequence}|VV"],
                "distogram_logits": _fake_tensor([0.0]),
                "iptm": _fake_tensor(0.9),
                "inputs": {"fold": "inputs"},
                "output": {"fold": "output"},
            }

        def compute_structure_losses(_distogram_logits, binder_length):
            self.assertEqual(binder_length, 2)
            return {"total_loss": _fake_tensor([1.0])}

        def compute_plm_loss(**kwargs):
            plm_calls.append(kwargs)
            self.assertEqual(kwargs["batch_size"], 4)
            self.assertEqual(kwargs["n_passes"], 4)
            return _fake_tensor([0.2])

        result = run_gradient_design_loop(
            target_sequence="TAR",
            binder_sequence="##",
            is_antibody=False,
            seed=7,
            steps=2,
            batch_size=1,
            inversion_models={"first": "inv0", "second": "inv1"},
            critic_models={"critic": "critic_model"},
            esmc_model="esmc",
            fold_complex=fold_complex,
            compute_structure_losses=compute_structure_losses,
            compute_plm_loss=compute_plm_loss,
            build_complex=lambda inputs, output: FakeComplex(),
            compute_distogram_iptm_proxy=lambda *_args: {
                "distogram_iptm_proxy": 0.5
            },
            torch_module=_FakeTorch,
            functional=_FakeFunctional,
            optim_module=_FakeOptim,
            seed_context=seed_context,
            device="fake",
        )

        self.assertEqual(result.best_sequences, ["TAR|VV"])
        self.assertIsInstance(result.critic_results[0]["complex"], FakeComplex)
        self.assertAlmostEqual(result.critic_results[0]["final_loss"], 1.2)
        self.assertAlmostEqual(result.critic_results[0]["iptm"], 0.9)
        self.assertEqual(result.critic_results[0]["distogram_iptm_proxy"], 0.5)
        self.assertEqual([call["num_loops"] for call in fold_calls], [1, 1, 3])
        self.assertEqual([call["num_sampling_steps"] for call in fold_calls], [1, 50, 200])
        self.assertEqual(
            [call["calculate_confidence"] for call in fold_calls],
            [False, True, True],
        )
        self.assertEqual([call["seed"] for call in fold_calls], [7, 8, 7])
        self.assertEqual(len(plm_calls), 2)
        self.assertEqual(seed_context_calls, [7, 7, 8])
        expected_lrs = [
            LEARNING_RATE * temperature_for_step(0, 2),
            LEARNING_RATE * temperature_for_step(1, 2),
        ]
        np.testing.assert_allclose(_FakeSGD.instances[0].step_lrs, expected_lrs)

    def test_temperature_schedule_matches_tutorial_cosine_schedule(self) -> None:
        self.assertAlmostEqual(temperature_for_step(0, 4), 0.855017856687341)
        self.assertAlmostEqual(temperature_for_step(3, 4), 0.01)
        self.assertFalse(calculate_confidence_for_temperature(0.05))
        self.assertTrue(calculate_confidence_for_temperature(0.049999))

    def test_run_design_loop_selects_best_sequence_by_iptm(self) -> None:
        calls: list[tuple[int, float, bool]] = []

        def run_step(step: int, temperature: float, calculate_confidence: bool):
            calls.append((step, temperature, calculate_confidence))
            if step == 0:
                return StepResult(
                    sequences=["TARGET|AAA"],
                    iptm=None,
                    losses={"total_loss": [10.0]},
                )
            if step == 1:
                return StepResult(
                    sequences=["TARGET|BBB"],
                    iptm=[0.4],
                    losses={"total_loss": [8.0]},
                )
            return StepResult(
                sequences=["TARGET|CCC"],
                iptm=[0.3],
                losses={"total_loss": [7.0]},
            )

        scored: list[tuple[int, str]] = []

        def score_sequence(batch_index, best_sequence, _trajectory):
            scored.append((batch_index, best_sequence))
            return [
                {
                    "batch_idx": batch_index,
                    "designed_sequence": best_sequence,
                    "critic_name": "critic",
                }
            ]

        result = run_design_loop(
            steps=3,
            batch_size=1,
            run_step=run_step,
            score_sequence=score_sequence,
        )

        self.assertEqual(result.best_sequences, ["TARGET|BBB"])
        self.assertEqual(scored, [(0, "TARGET|BBB")])
        self.assertEqual([call[0] for call in calls], [0, 1, 2])
        self.assertEqual(result.critic_results[0]["designed_sequence"], "TARGET|BBB")

    def test_run_design_loop_fallback_result_preserves_final_loss(self) -> None:
        def run_step(step: int, _temperature: float, _calculate_confidence: bool):
            return StepResult(
                sequences=[f"TARGET|B{step}"],
                iptm=[float(step)],
                losses={"total_loss": [10.0 - step]},
            )

        result = run_design_loop(
            steps=2,
            batch_size=1,
            run_step=run_step,
            score_sequence=lambda _batch_index, _best_sequence, _trajectory: [],
        )

        self.assertEqual(result.best_sequences, ["TARGET|B1"])
        self.assertEqual(result.critic_results[0]["designed_sequence"], "TARGET|B1")
        self.assertEqual(result.critic_results[0]["final_loss"], 9.0)

    def test_lean_checkpoint_o1_legacy_terminal_and_fallback_resume(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            ckpt_id = {"version": 1, "steps": 200}
            logits = torch.zeros((1, 4, AA_DIMS))
            opt = torch.optim.SGD([logits], lr=0.1)

            # 1. Lean v2 checkpoint stays O(1) regardless of trajectory length and omits trajectory.
            small_t = {i: {"total_loss": torch.tensor([float(i)]), "pad": torch.zeros(1024)} for i in range(2)}
            large_t = {i: {"total_loss": torch.tensor([float(i)]), "pad": torch.zeros(1024)} for i in range(150)}
            for name, step, traj in (("small.pt", 2, small_t), ("large.pt", 150, large_t)):
                _write_design_checkpoint(
                    root / name, checkpoint_id=ckpt_id, next_step=step, last_losses=traj[step - 1],
                    trajectory=traj, best_iptm=[-1.0], best_sequences=[""], logits=logits, optimizer=opt, torch=torch, device="cpu",
                )
            p_small = torch.load(root / "small.pt", map_location="cpu", weights_only=True)
            self.assertNotIn("trajectory", p_small)
            self.assertEqual(p_small["checkpoint_format"], "lean_v2")
            self.assertLess(abs((root / "large.pt").stat().st_size - (root / "small.pt").stat().st_size), 2048)

            # 2. Legacy embedded-trajectory checkpoint still resumes cleanly.
            np_state = np.random.get_state()
            torch.save(
                {
                    "id": ckpt_id, "next_step": 2, "trajectory": small_t, "best_iptm": [0.5], "best_sequences": ["TAR|AAAA"],
                    "logits": logits.clone(), "optimizer": opt.state_dict(), "python_rng": random.getstate(),
                    "numpy_rng": (np_state[0], torch.from_numpy(np_state[1].copy()), *np_state[2:]),
                    "torch_rng": torch.get_rng_state(), "mps_rng": None,
                },
                root / "legacy.pt",
            )
            leg = _load_design_checkpoint(root / "legacy.pt", checkpoint_id=ckpt_id, logits=torch.ones_like(logits), optimizer=torch.optim.SGD([logits], lr=0.1), torch=torch, device="cpu")
            self.assertEqual((set(leg["trajectory"]), leg["sparse_trajectory"]), ({0, 1}, False))

            # 3. Resuming an early-stopped lean checkpoint is terminal (zero steps / critics).
            logits2 = torch.zeros((1, 2, AA_DIMS))
            opt2 = torch.optim.SGD([logits2], lr=0.1)
            stop_id = {
                "version": 1, "fingerprint": "fp", "target_sequence": "TAR", "binder_sequence": "##",
                "seed": 11, "steps": 150, "batch_size": 1, "inversion_models": ["m"], "critic_models": ["c"], "device": "cpu",
            }
            _write_design_checkpoint(
                root / "stopped.pt", checkpoint_id=stop_id, next_step=41,
                last_losses={"total_loss": torch.tensor([3.5])}, best_iptm=[-1.0], best_sequences=[""],
                best_fallback_proxy=[0.42], best_fallback_sequences=["TAR|FB"], logits=logits2, optimizer=opt2,
                torch=torch, device="cpu", early_exit_state={"stopped": True, "last_decision": {"checkpoint_step": 40, "should_stop": True}},
            )
            boom = lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("must not run"))
            term = run_gradient_design_loop(
                target_sequence="TAR", binder_sequence="##", is_antibody=False, seed=11, steps=150, batch_size=1,
                inversion_models={"m": "inv"}, critic_models={"c": "crit"}, esmc_model="esmc",
                fold_complex=boom, compute_structure_losses=boom, compute_plm_loss=boom, build_complex=boom,
                compute_distogram_iptm_proxy=boom, torch_module=torch, functional=torch.nn.functional,
                optim_module=torch.optim, device="cpu", checkpoint_path=root / "stopped.pt", checkpoint_fingerprint="fp",
            )
            self.assertEqual((term.best_sequences, term.critic_results[0]["early_exit_stopped"]), (["TAR|FB"], True))
            self.assertAlmostEqual(term.critic_results[0]["final_loss"], 3.5)

            # 4. Ordinary crash + resume preserves fallback proxy/sequence and serializes -inf safely as None.
            saved: list[dict[str, object]] = []
            with self.assertRaisesRegex(RuntimeError, "crash"):
                run_design_loop(
                    steps=4, batch_size=1,
                    run_step=lambda s, _t, _c: (_ for _ in ()).throw(RuntimeError("crash")) if s == 2 else StepResult(
                        sequences=["TAR|BEST0" if s == 0 else "TAR|WORSE1"], iptm=None,
                        losses={"total_loss": [1.0]}, metrics={"distogram_iptm_proxy": 0.55 if s == 0 else 0.10},
                    ),
                    score_sequence=lambda i, seq, _tr: [{"batch_idx": i, "designed_sequence": seq}],
                    on_step_completed=lambda ns, _tr, bi, bs, ee=None, *, best_fallback_proxy=None, best_fallback_sequences=None: saved.append(
                        {"bi": list(bi), "bs": list(bs), "ee": dict(ee or {}), "fp": list(best_fallback_proxy or []), "fs": list(best_fallback_sequences or [])}
                    ),
                )
            snap = saved[-1]
            self.assertEqual((snap["fp"], snap["fs"]), ([0.55], ["TAR|BEST0"]))
            _write_design_checkpoint(
                root / "ord.pt", checkpoint_id={"version": 1, "steps": 4}, next_step=2,
                last_losses={"total_loss": torch.tensor([1.0])}, best_iptm=snap["bi"], best_sequences=snap["bs"],
                best_fallback_proxy=[0.55], best_fallback_sequences=snap["fs"], logits=logits2, optimizer=opt2,
                torch=torch, device="cpu", early_exit_state=snap["ee"],
            )
            loaded = _load_design_checkpoint(root / "ord.pt", checkpoint_id={"version": 1, "steps": 4}, logits=torch.ones_like(logits2), optimizer=torch.optim.SGD([logits2], lr=0.1), torch=torch, device="cpu")
            self.assertEqual((loaded["best_fallback_proxy"], loaded["best_fallback_sequences"]), ([0.55], ["TAR|BEST0"]))

            _write_design_checkpoint(
                root / "inf.pt", checkpoint_id={"version": 1, "steps": 4}, next_step=2, best_iptm=[-1.0], best_sequences=[""],
                best_fallback_proxy=[-math.inf], best_fallback_sequences=[""], logits=logits2, optimizer=opt2, torch=torch, device="cpu",
            )
            self.assertEqual(_load_design_checkpoint(root / "inf.pt", checkpoint_id={"version": 1, "steps": 4}, logits=torch.ones_like(logits2), optimizer=torch.optim.SGD([logits2], lr=0.1), torch=torch, device="cpu")["best_fallback_proxy"], [None])

            ctx = EarlyExitContext(modality="miniprotein", binder_length=2, steps=4, is_calibrated_modality=True)
            pol = EarlyExitPolicy(mode="safe", expected_steps=4, gates=(EarlyExitGate(checkpoint_step=2, min_distogram_iptm_proxy=0.5),))
            resumed = run_design_loop(
                steps=4, batch_size=1, start_step=2, initial_trajectory={0: {"total_loss": [1.0]}, 1: {"total_loss": [1.0]}},
                initial_best_iptm=loaded["best_iptm"], initial_best_sequences=loaded["best_sequences"],
                initial_best_fallback_proxy=loaded["best_fallback_proxy"], initial_best_fallback_sequences=loaded["best_fallback_sequences"],
                initial_early_exit_state=loaded["early_exit_state"],
                run_step=lambda _s, _t, _c: StepResult(sequences=["TAR|STEP2"], iptm=None, losses={"total_loss": [1.0]}, metrics={"distogram_iptm_proxy": 0.12}),
                score_sequence=boom, early_exit_evaluator=EarlyExitEvaluator(mode="safe", context=ctx, policy=pol),
            )
            self.assertEqual((resumed.best_sequences, resumed.critic_results[0]["early_exit_stopped"]), (["TAR|BEST0"], True))

    def test_early_exit_shadow_vs_safe_and_batched_per_lane_confidence_isolation(self) -> None:
        ctx = EarlyExitContext(modality="miniprotein", binder_length=2, steps=4, is_calibrated_modality=True)
        pol = EarlyExitPolicy(mode="safe", expected_steps=4, gates=(EarlyExitGate(checkpoint_step=1, min_distogram_iptm_proxy=0.5),))
        with tempfile.TemporaryDirectory() as tmpdir:
            shadow_log, safe_log = Path(tmpdir) / "shadow.jsonl", Path(tmpdir) / "safe.jsonl"
            sw = TrajectoryTelemetryWriter(shadow_log)
            sh_calls = [0]
            sh_res = run_design_loop(
                steps=4, batch_size=1,
                run_step=lambda s, _t, _c: StepResult(sequences=[f"TAR|S{s}"], iptm=[0.5] if s == 3 else None, losses={"total_loss": [1.0]}, metrics={"distogram_iptm_proxy": 0.1}),
                score_sequence=lambda i, seq, _tr: (sh_calls.__setitem__(0, sh_calls[0] + 1) or [{"batch_idx": i, "designed_sequence": seq}]),
                early_exit_evaluator=EarlyExitEvaluator(mode="shadow", context=ctx, policy=pol, telemetry_writer=sw),
                telemetry_writer=sw,
            )
            self.assertEqual((len(sh_res.trajectory), sh_calls[0]), (4, 1))
            self.assertTrue(sh_res.critic_results[0]["early_exit_decision"]["would_stop"] and not sh_res.critic_results[0]["early_exit_decision"]["should_stop"])
            ee = [e for e in (json.loads(l) for l in shadow_log.read_text().splitlines()) if e.get("event") == "early_exit_decision"]
            self.assertEqual(len(ee), 1)

            sfw = TrajectoryTelemetryWriter(safe_log)
            sf_res = run_design_loop(
                steps=4, batch_size=1,
                run_step=lambda s, _t, _c: StepResult(sequences=[f"TAR|S{s}"], iptm=None, losses={"total_loss": [2.0 - s]}, metrics={"distogram_iptm_proxy": 0.2 if s == 0 else 0.1}),
                score_sequence=lambda *_a: (_ for _ in ()).throw(AssertionError("no critic on early exit")),
                early_exit_evaluator=EarlyExitEvaluator(mode="safe", context=ctx, policy=pol, telemetry_writer=sfw),
                telemetry_writer=sfw,
            )
            self.assertEqual((set(sf_res.trajectory), sf_res.best_sequences), ({0, 1}, ["TAR|S0"]))
            self.assertTrue(sf_res.critic_results[0]["early_exit_stopped"])

        # B > 1 batched distogram proxy + per-lane confidence fold isolation
        batch_proxy_calls: list[list[str]] = []
        fold_by_lane: dict[int, dict[str, object]] = {}
        captured_metrics: list[dict[str, object]] = []

        def _fold(_m, target_seq, _toh, design, *, num_loops, num_sampling_steps, calculate_confidence, seed):
            if num_loops == 1:
                return {"seq_list": [f"{target_seq}|AA", f"{target_seq}|VV"], "distogram_logits": _fake_tensor(np.zeros((2, 5, 5, 4))), "iptm": [0.4, 0.8] if calculate_confidence else None, "inputs": {}, "output": {}}
            lane = 0 if float(design[0, 0, 0]) > 0.5 else 1
            val = 0.88 if lane == 0 else 0.33
            fold = {"seq_list": [f"{target_seq}|{'AA' if lane == 0 else 'VV'}"], "distogram_logits": _fake_tensor(np.zeros((1, 5, 5, 4))), "iptm": _fake_tensor([val]), "complex_iptm": _fake_tensor([val - 0.01]), "ptm": _fake_tensor([val - 0.03]), "plddt": _fake_tensor([[val] * 5]), "inputs": {"lane": lane}, "output": {"lane": lane}}
            fold_by_lane[lane] = fold
            return fold

        res = run_gradient_design_loop(
            target_sequence="TAR", binder_sequence="##", is_antibody=False, seed=5, steps=1, batch_size=2,
            inversion_models={"m": "inv"}, critic_models={"critic": "crit"}, esmc_model="esmc",
            fold_complex=_fold, compute_structure_losses=lambda _d, _n: {"total_loss": _fake_tensor([1.0, 2.0])},
            compute_plm_loss=lambda **_kw: _fake_tensor([0.1, 0.2]), build_complex=lambda inputs, _o: inputs,
            compute_distogram_iptm_proxy=lambda *_a: {"distogram_iptm_proxy": 0.0},
            compute_distogram_iptm_proxy_batch=lambda _d, _tl, seqs, _ab: (batch_proxy_calls.append(list(seqs)) or [{"distogram_iptm_proxy": 0.25}, {"distogram_iptm_proxy": 0.75}]),
            step_callback=lambda _s, _seqs, _ip, _l, metrics=None: captured_metrics.append(dict(metrics or {})),
            torch_module=_FakeTorch, functional=_FakeFunctional, optim_module=_FakeOptim, device="fake",
        )
        self.assertEqual((batch_proxy_calls, captured_metrics[0]["distogram_iptm_proxy_by_lane"]), ([["AA", "VV"]], [0.25, 0.75]))
        self.assertIs(res.critic_results[0]["confidence_fold"], fold_by_lane[0])
        self.assertIs(res.critic_results[1]["confidence_fold"], fold_by_lane[1])
        self.assertAlmostEqual(res.critic_results[0]["iptm"], 0.88)
        self.assertAlmostEqual(res.critic_results[1]["iptm"], 0.33)
        self.assertEqual((res.critic_results[0]["complex"], res.critic_results[1]["complex"]), ({"lane": 0}, {"lane": 1}))


if __name__ == "__main__":
    unittest.main()
