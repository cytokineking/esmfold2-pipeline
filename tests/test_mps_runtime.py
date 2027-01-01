from __future__ import annotations

from contextlib import contextmanager
import os
import random
import tempfile
from pathlib import Path
import types
import unittest
from unittest.mock import patch

from esmfold2_pipeline.esm_adapter.binder_design import _local_model_load_specs
from esmfold2_pipeline.esm_adapter.folding_runtime import ESMFoldingRuntime
from esmfold2_pipeline.esm_adapter.mps import mps_seed_context, optimize_mps_trunk


class MPSRuntimeTests(unittest.TestCase):
    def test_device_selection_preserves_cuda_default(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            specs = _local_model_load_specs(inversion_model_name="a", critic_name="b")
        self.assertEqual([spec.device for spec in specs], ["cuda", "cuda"])
        with patch.dict("os.environ", {"ESMFOLD2_PIPELINE_DEVICE": "mps"}):
            specs = _local_model_load_specs(inversion_model_name="a", critic_name="b")
        self.assertEqual([spec.device for spec in specs], ["mps", "mps"])

    def test_mps_random_state_is_restored_on_error(self) -> None:
        states = []
        torch = types.SimpleNamespace(mps=types.SimpleNamespace(
            get_rng_state=lambda: "saved-state", set_rng_state=states.append,
        ))

        @contextmanager
        def upstream(seed):
            states.append(seed)
            yield

        with self.assertRaisesRegex(RuntimeError, "stop"):
            with mps_seed_context(torch, upstream, 42):
                raise RuntimeError("stop")
        self.assertEqual(states, [42, "saved-state"])

    def test_interrupted_design_resumes_with_identical_logits(self) -> None:
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("requires torch and numpy")
        from esmfold2_pipeline.design.loop import run_gradient_design_loop
        device = os.environ.get("ESMFOLD2_TEST_DEVICE", "cpu")
        if device == "mps" and not torch.backends.mps.is_available():
            self.skipTest("MPS unavailable")

        @contextmanager
        def seeded(seed):
            with torch.random.fork_rng():
                torch.manual_seed(seed)
                yield

        def device_seeded(seed):
            if device == "mps":
                return mps_seed_context(torch, seeded, seed)
            return seeded(seed)

        def run(path, fail_once):
            def fold(_model, target, _target_one_hot, design, *, num_loops,
                     num_sampling_steps, calculate_confidence, seed):
                del num_sampling_steps
                if num_loops == 1 and seed == 44 and fail_once[0]:
                    fail_once[0] = False
                    raise RuntimeError("interrupted")
                factor = 1 + torch.rand((), device=device).item() + float(np.random.random())
                weights = torch.arange(20, dtype=design.dtype, device=design.device)
                result = {"seq_list": [target + "|AAAAA"],
                          "distogram_logits": (design * weights).sum(-1) * factor,
                          "inputs": {}, "output": {}}
                if calculate_confidence:
                    result["iptm"] = torch.tensor([0.8], device=device)
                return result

            return run_gradient_design_loop(
                target_sequence="A", binder_sequence="A###A", is_antibody=True,
                seed=42, steps=4, batch_size=1, inversion_models={"toy": object()},
                critic_models={"toy": object()}, esmc_model=object(), fold_complex=fold,
                compute_structure_losses=lambda x, _n: {"total_loss": x.square().mean(-1)},
                compute_plm_loss=lambda **kw: (kw["binder_design"] * torch.arange(20, device=device)).sum((-1, -2)),
                build_complex=lambda *_: object(),
                compute_distogram_iptm_proxy=lambda *_: {},
                seed_context=device_seeded, device=device, checkpoint_path=path,
                checkpoint_fingerprint="test-config" if path else None,
            )

        def reset():
            random.seed(7)
            np.random.seed(7)
            torch.manual_seed(7)

        reset()
        expected = run(None, [False])
        with tempfile.TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "progress.pt"
            reset()
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                run(path, [True])
            self.assertTrue(path.exists())
            random.seed(1234)
            np.random.seed(1234)
            torch.manual_seed(1234)
            resumed = run(path, [False])
            self.assertEqual(resumed.best_sequences, expected.best_sequences)
            self.assertEqual(set(resumed.trajectory), set(range(4)))
            torch.testing.assert_close(
                resumed.critic_results[0]["logits"], expected.critic_results[0]["logits"],
                rtol=0, atol=0,
            )

    def test_optimize_mps_trunk_skips_afm_and_build_complex_supports_batch_index(self) -> None:
        import importlib.util
        import numpy as np

        if importlib.util.find_spec("torch"):
            import sys, torch

            class _Tri(torch.nn.Module):
                def __init__(self, accel: bool) -> None:
                    super().__init__()
                    self.latent_channels, self.proj_bundle, self._afm_accelerated = 2, torch.nn.Linear(4, 6, bias=False), accel
                def forward(self, pair_grid, visibility=None):
                    return pair_grid

            class _Model(torch.nn.Module):
                def __init__(self) -> None:
                    super().__init__()
                    self.accel, self.fallback, self.chunk_sizes = _Tri(True), _Tri(False), []
                def set_chunk_size(self, s):
                    self.chunk_sizes.append(s)

            fake_common = types.ModuleType("transformers.models.esmfold2.modeling_esmfold2_common")
            fake_common.TriangleMultiplicativeBlock, fake_common.Transition = _Tri, type("T", (torch.nn.Module,), {})  # type: ignore[attr-defined]
            model = _Model()
            orig_a, orig_f = model.accel.forward, model.fallback.forward
            with patch.dict(sys.modules, {"transformers": types.ModuleType("transformers"), "transformers.models": types.ModuleType("transformers.models"), "transformers.models.esmfold2": types.ModuleType("transformers.models.esmfold2"), "transformers.models.esmfold2.modeling_esmfold2_common": fake_common}):
                optimize_mps_trunk(model)
            self.assertIs(model.accel.forward.__func__, orig_a.__func__)
            self.assertFalse(hasattr(model.accel, "_mps_signal_weight"))
            self.assertIsNot(model.fallback.forward.__func__, orig_f.__func__)
            self.assertTrue(hasattr(model.fallback, "_mps_signal_weight") and model.chunk_sizes == [None])

        captured: list[list[dict[str, object]]] = []
        fake_bio = types.SimpleNamespace(Atom=lambda **kw: kw, array=lambda a: (captured.append(a) or a), chain_iter=lambda a: [a])
        rt = ESMFoldingRuntime(
            torch=None, F=None, optim=None, seed_context=None, ESMCTokenizer=None, ESMCModel=None, ESMCForMaskedLM=None,
            ESMFold2ExperimentalModel=None, CUE_AVAILABLE=False, TOKENS=["<pad>", "-", "ALA", "VAL"], ELEMENTS=["<pad>", "C"],
            PROTEIN_3TO1={"ALA": "A", "VAL": "V"}, ProteinInput=None, StructurePredictionInput=None, load_ccd=lambda: None,
            prepare_esmfold2_input=None, ProteinChain=types.SimpleNamespace(from_atomarray=lambda a: a),
            ProteinComplex=types.SimpleNamespace(from_chains=lambda c: c), biotite_structure=fake_bio, MOL_TYPE_NONPOLYMER=2, TARGET_SEQUENCES={},
        )
        inp = {
            "atom_to_token": np.array([[0], [0]]), "res_type": np.array([[2], [3]]), "token_index": np.array([[0], [0]]),
            "asym_id": np.array([[0], [0]]), "mol_type": np.array([[0], [0]]),
            "ref_atom_name_chars": np.array([[[35, 33, 0, 0]], [[35, 34, 0, 0]]]),
            "ref_element": np.array([[1], [1]]), "atom_attention_mask": np.array([[1], [1]]),
        }
        out = {"sample_atom_coords": np.array([[[1.0, 2.0, 3.0]], [[9.0, 8.0, 7.0]]], dtype=np.float32)}
        rt.build_complex(inp, out, batch_index=1)
        self.assertEqual((captured[-1][0]["res_name"], captured[-1][0]["atom_name"]), ("VAL", "CB"))
        np.testing.assert_allclose(captured[-1][0]["coord"], [9.0, 8.0, 7.0])
        unb = {k: v[0] for k, v in inp.items()}
        rt.build_complex(unb, {"sample_atom_coords": out["sample_atom_coords"][0]})
        self.assertEqual(captured[-1][0]["res_name"], "ALA")
        with self.assertRaises(IndexError):
            rt.build_complex(unb, {"sample_atom_coords": out["sample_atom_coords"][0]}, batch_index=1)
