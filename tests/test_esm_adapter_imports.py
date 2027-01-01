from __future__ import annotations

import subprocess
import sys
import types
import unittest
from unittest.mock import patch

import esmfold2_pipeline
from esmfold2_pipeline.esm_adapter.imports import check_environment


class ESMAdapterImportsTest(unittest.TestCase):
    def test_local_mps_environment_requires_visible_metal(self) -> None:
        def check(available: bool):
            fake_torch = types.SimpleNamespace(
                __version__="fake",
                cuda=types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0),
                backends=types.SimpleNamespace(
                    mps=types.SimpleNamespace(is_available=lambda: available)
                ),
            )
            modules = {"torch": fake_torch, "esm": types.SimpleNamespace(__file__=None)}
            with patch.dict("os.environ", {"ESMFOLD2_PIPELINE_DEVICE": "mps"}), patch(
                "esmfold2_pipeline.esm_adapter.imports._check_local_runtime_apis"
            ), patch(
                "esmfold2_pipeline.esm_adapter.imports.importlib.import_module",
                side_effect=lambda name: modules[name],
            ):
                return check_environment(require_tutorial=False, require_local_runtime=True)

        visible = check(True)
        self.assertTrue(visible.ok, visible.errors)
        self.assertTrue(visible.checks["torch"]["mps_available"])
        hidden = check(False)
        self.assertFalse(hidden.ok)
        self.assertIn("MPS is not available to torch", hidden.errors)

    def test_local_runtime_check_does_not_require_tutorial_script(self) -> None:
        class FakeProteinChain:
            from_atomarray = object()

        class FakeProteinComplex:
            from_chains = object()

        def import_module(name: str):
            if name == "torch":
                return types.SimpleNamespace(
                    __version__="fake",
                    cuda=types.SimpleNamespace(
                        is_available=lambda: False,
                        device_count=lambda: 0,
                    ),
                )
            if name == "esm":
                return types.SimpleNamespace(__file__=None, __version__="fake")
            if name == "transformers.models.esmfold2.modeling_esmfold2_experimental":
                return types.SimpleNamespace(ESMFold2ExperimentalModel=object)
            if name == "transformers.models.esmc.modeling_esmc":
                return types.SimpleNamespace(ESMCForMaskedLM=object)
            if name == "transformers.models.esmc.tokenization_esmc":
                return types.SimpleNamespace(ESMCTokenizer=object)
            if name == "transformers.models.esmfold2.modeling_esmfold2_common":
                return types.SimpleNamespace(
                    _seed_context=object,
                    CUE_AVAILABLE=False,
                )
            if name == "esm.models.esmfold2":
                return types.SimpleNamespace(
                    ELEMENT_NUMBER_TO_SYMBOL={1: "H"},
                    ProteinInput=object,
                    StructurePredictionInput=object,
                    load_ccd=object,
                    prepare_esmfold2_input=object,
                )
            if name == "esm.models.esmfold2.constants":
                return types.SimpleNamespace(
                    PROTEIN_3TO1={},
                    RES_TYPE_TO_CCD={},
                    MOL_TYPE_NONPOLYMER=2,
                )
            if name == "esm.utils.structure.protein_chain":
                return types.SimpleNamespace(ProteinChain=FakeProteinChain)
            if name == "esm.utils.structure.protein_complex":
                return types.SimpleNamespace(ProteinComplex=FakeProteinComplex)
            if name == "biotite.structure":
                return types.SimpleNamespace(
                    Atom=object,
                    array=object,
                    chain_iter=object,
                )
            raise AssertionError(f"unexpected import: {name}")

        with patch(
            "esmfold2_pipeline.esm_adapter.imports.importlib.import_module",
            side_effect=import_module,
        ):
            result = check_environment(
                require_cuda=False,
                require_tutorial=False,
                require_local_runtime=True,
            )

        self.assertTrue(result.ok, result.errors)
        self.assertIsNone(result.checks["binder_design_py"])
        self.assertTrue(all(result.checks["local_runtime"].values()))

    def test_explicit_api_markers_and_zero_eager_heavy_imports(self) -> None:
        self.assertEqual(esmfold2_pipeline.__ariax_formers_explicit_api__, 1)
        targets = esmfold2_pipeline.__ariax_formers_explicit_api_targets__
        # Every ariax-formers sitecustomize.py ESM/ESMFold2/ESMC trigger must match root_name or fullname.
        for fullname in (
            "esm.layers.transformer_stack",
            "esm.models.esmfold2",
            "esm.models.esmfold2.layers",
            "esmfold2.model.trunk",
            "transformers.models.esm.modeling_esm",
            "transformers.models.esm.modeling_esmfold",
            "transformers.models.esmc.modeling_esmc",
            "transformers.models.esmfold2.generation_esmfold2",
            "transformers.models.esmfold2.modeling_esmfold2",
            "transformers.models.esmfold2.modeling_esmfold2_common",
            "transformers.models.esmfold2.modeling_esmfold2_experimental",
        ):
            root_name = fullname.split(".", 1)[0]
            self.assertTrue(root_name in targets or fullname in targets, msg=f"unmatched trigger: {fullname}")
        self.assertNotIn("transformers", targets)  # do not suppress unrelated HF models
        script = (
            "import sys, esmfold2_pipeline, esmfold2_pipeline.esm_adapter as ea, "
            "esmfold2_pipeline.runtime, esmfold2_pipeline.validation, esmfold2_pipeline.validation.mol1_tpu; "
            "assert ea.FoldOutputMode.DISTOGRAM.value == 'distogram' and callable(ea.forward_experimental_model); "
            "heavy = [m for m in ('torch', 'jax', 'transformers', 'ariax_formers') if m in sys.modules]; "
            "assert not heavy, f'unexpected eager import: {heavy}'"
        )
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_shared_model_cache_key_ignores_lm_dropout_and_shares_esmc(self) -> None:
        from esmfold2_pipeline.esm_adapter import binder_design as bd

        with patch.dict("os.environ", {"ESMFOLD2_PIPELINE_DEVICE": "cpu"}):
            inv_spec, crit_spec = bd._local_model_load_specs(inversion_model_name="same-model", critic_name="same-model")
        self.assertEqual(inv_spec, crit_spec)
        self.assertNotIn("lm_dropout", inv_spec.__dataclass_fields__)

        fold_calls, mlm_calls = [], []

        class _FakeMLM:
            esmc = object()
            cuda = eval = lambda self: self
            to = requires_grad_ = lambda self, _x: self

        class _FakeFold:
            def __init__(self) -> None:
                self._esmc, self.device = None, "cpu"
            @classmethod
            def from_pretrained(cls, repo_id, *, load_esmc=False):
                fold_calls.append(repo_id)
                return cls()
            configure_lm_dropout = set_kernel_backend = eval = requires_grad_ = lambda self, *a, **kw: self
            to = lambda self, *, device: self

        fake_rt = types.SimpleNamespace(
            ESMFold2ExperimentalModel=_FakeFold,
            ESMCForMaskedLM=types.SimpleNamespace(from_pretrained=lambda rid, *, torch_dtype, output_loading_info: (mlm_calls.append((rid, torch_dtype)) or (_FakeMLM(), {"missing_keys": [], "unexpected_keys": [], "mismatched_keys": [], "error_msgs": []}))),
            ESMCModel=types.SimpleNamespace(from_pretrained=lambda *a, **kw: (_ for _ in ()).throw(AssertionError("duplicate ESMC"))),
            torch=types.SimpleNamespace(float32="fp32", bfloat16="bf16"),
            CUE_AVAILABLE=False, COMPILE=False,
        )
        old = (bd._LOCAL_ESMC_CACHE, bd._LOCAL_ESMC_CACHE_DEVICE)
        bd._LOCAL_ESMC_CACHE = bd._LOCAL_ESMC_CACHE_DEVICE = None
        try:
            with patch.dict("os.environ", {"ESMFOLD2_PIPELINE_DEVICE": "cpu"}), patch("esmfold2_pipeline.esm_adapter.binder_design._resolve_esmc_snapshot", return_value="/fake/esmc"):
                models = bd._load_local_runtime_models(fake_rt, inversion_model_name="same-model", critic_name="same-model", kernel_backend="stock")
        finally:
            bd._LOCAL_ESMC_CACHE, bd._LOCAL_ESMC_CACHE_DEVICE = old

        self.assertEqual((fold_calls, mlm_calls, models.helpers["afm_backend"]), (["biohub/same-model"], [("/fake/esmc", "fp32")], "stock"))
        self.assertIs(models.inversion_models["same-model"], models.critic_models["same-model"])
        self.assertIs(models.inversion_models["same-model"]._esmc, models.esmc_model.esmc)

    def test_sequence_fold_uses_safe_max_atoms_and_preserves_homodimer_chains(self) -> None:
        try:
            import torch
        except ImportError:
            self.skipTest("requires torch")
        from contextlib import nullcontext
        from esmfold2_pipeline.esm_adapter import binder_design as bd

        seen: list[object] = []
        fake_esm = types.ModuleType("esm.models.esmfold2")
        fake_esm.ProteinInput = lambda *, id, sequence, msa=None: types.SimpleNamespace(id=id, sequence=sequence, msa=msa)  # type: ignore[attr-defined]
        fake_esm.StructurePredictionInput = lambda *, sequences: types.SimpleNamespace(sequences=sequences)  # type: ignore[attr-defined]

        def fake_prepare(inp, *, max_atoms=None):
            seen.append((inp, max_atoms))
            n = 100 if inp.sequences[-1].sequence == "WW" else 90
            return {"atom_to_token": torch.zeros(n, dtype=torch.long), "ref_pos": torch.zeros((n, 3))}

        atom_count = [0]
        fake_rt = types.SimpleNamespace(
            torch=torch, F=torch.nn.functional, TOKENS=["<pad>", "-", "ALA", "TRP"],
            PROTEIN_3TO1={"ALA": "A", "TRP": "W"}, seed_context=lambda _s: nullcontext(), prepare_esmfold2_tensors=fake_prepare,
        )
        design = torch.zeros((2, 2, 2))
        design[0, :, 0] = 10.0; design[1, :, 1] = 10.0
        with patch.dict(sys.modules, {"esm": types.ModuleType("esm"), "esm.models": types.ModuleType("esm.models"), "esm.models.esmfold2": fake_esm}):
            bd._fold_and_get_distogram_for_sequence_target(
                fake_rt, lambda **kw: (atom_count.__setitem__(0, kw["atom_to_token"].shape[1]) or {"distogram_logits": torch.zeros((2, 6, 6, 4))}),
                "AA|AA", torch.zeros((1, 4, 15)), design, num_loops=1, num_sampling_steps=1, calculate_confidence=False, seed=1,
            )
        inp0, ma0 = seen[0]
        self.assertIsNone(ma0)
        self.assertEqual(([s.sequence for s in inp0.sequences], [s.id for s in inp0.sequences], atom_count[0]), (["AA", "AA", "AA"], [["0"], ["1"], ["2"]], 128))


if __name__ == "__main__":
    unittest.main()
