from __future__ import annotations

import importlib.util
import types
import unittest
from unittest.mock import patch

import numpy as np

from esmfold2_pipeline.design import losses
from esmfold2_pipeline.esm_adapter.binder_design import (
    _framework_penalty_hotspot_indices,
)


class DesignLossTest(unittest.TestCase):
    def test_mosaic_framework_penalty_scope_selects_target_mask(self) -> None:
        self.assertEqual(
            _framework_penalty_hotspot_indices(
                hotspot_indices=(2, 5),
                scope="auto",
            ),
            (2, 5),
        )
        self.assertEqual(
            _framework_penalty_hotspot_indices(
                hotspot_indices=(),
                scope="auto",
            ),
            (),
        )
        self.assertEqual(
            _framework_penalty_hotspot_indices(
                hotspot_indices=(2, 5),
                scope="hotspot",
            ),
            (2, 5),
        )
        self.assertEqual(
            _framework_penalty_hotspot_indices(
                hotspot_indices=(2, 5),
                scope="target_all",
            ),
            (),
        )
        with self.assertRaisesRegex(ValueError, "requires target.hotspots"):
            _framework_penalty_hotspot_indices(
                hotspot_indices=(),
                scope="hotspot",
            )

    def test_target_geometry_drift_hinge_works_with_torch_like_object(self) -> None:
        fake_torch = types.SimpleNamespace(
            relu=lambda value: np.maximum(value, np.float32(0.0)),
        )

        loss = losses.compute_target_geometry_drift_hinge_loss(
            fake_torch,
            np.array([0.9], dtype=np.float32),
            tolerance_angstrom=0.5,
            stiffness_angstrom=0.1,
        )
        below_tolerance = losses.compute_target_geometry_drift_hinge_loss(
            fake_torch,
            np.array([0.25], dtype=np.float32),
            tolerance_angstrom=0.5,
            stiffness_angstrom=0.1,
        )

        self.assertAlmostEqual(float(loss[0]), 4.0, places=6)
        self.assertAlmostEqual(float(below_tolerance[0]), 0.0, places=6)

    def test_design_structure_loss_composes_drift_then_hotspot(self) -> None:
        with patch.object(
            losses,
            "compute_structure_losses",
            return_value={"total_loss": 1.0},
        ) as base_losses, patch.object(
            losses,
            "compute_target_geometry_drift_loss",
            return_value=(2.0, 3.0),
        ) as drift_loss, patch.object(
            losses,
            "compute_hotspot_contact_loss",
            return_value=4.0,
        ) as hotspot_loss:
            result = losses.compute_design_structure_losses(
                "distogram-logits",
                5,
                torch_module="torch-runtime",
                bin_distance="bin-midpoints",
                target_geometry_reference_distances=np.zeros((2, 2)),
                target_geometry_pair_mask=np.array(
                    [[False, True], [False, False]],
                ),
                target_geometry_weight=0.5,
                target_geometry_tolerance_angstrom=1.0,
                target_geometry_stiffness_angstrom=2.0,
                hotspot_indices=(0,),
                hotspot_contact_weight=0.25,
                hotspot_contact_cutoff_angstrom=20.0,
                hotspot_num_contacts=2,
                hotspot_contact_probability_target=0.6,
                hotspot_loss_mode="probability_hinge",
                binder_contact_indices=(1,),
            )

        self.assertEqual(result["total_loss"], 3.0)
        self.assertEqual(result["target_geometry_drift_loss"], 2.0)
        self.assertEqual(result["target_geometry_drift_rmse"], 3.0)
        self.assertEqual(result["hotspot_contact_loss"], 4.0)
        base_losses.assert_called_once_with(
            "distogram-logits",
            5,
            torch_module="torch-runtime",
            bin_distance="bin-midpoints",
            include_inter_contact=True,
        )
        drift_loss.assert_called_once()
        self.assertEqual(drift_loss.call_args.args, (
            "torch-runtime",
            "distogram-logits",
            5,
        ))
        np.testing.assert_array_equal(
            drift_loss.call_args.kwargs["reference_distances"],
            np.zeros((2, 2)),
        )
        np.testing.assert_array_equal(
            drift_loss.call_args.kwargs["pair_mask"],
            np.array([[False, True], [False, False]]),
        )
        self.assertEqual(drift_loss.call_args.kwargs["tolerance_angstrom"], 1.0)
        self.assertEqual(drift_loss.call_args.kwargs["stiffness_angstrom"], 2.0)
        self.assertEqual(drift_loss.call_args.kwargs["bin_distances"], "bin-midpoints")
        hotspot_loss.assert_called_once_with(
            "torch-runtime",
            "distogram-logits",
            5,
            hotspot_indices=(0,),
            contact_cutoff_angstrom=20.0,
            hotspot_num_contacts=2,
            contact_probability_target=0.6,
            hotspot_loss_mode="probability_hinge",
            binder_contact_indices=(1,),
            bin_distances="bin-midpoints",
        )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_base_structure_loss_total_uses_original_weights(self) -> None:
        import torch

        distogram_logits = torch.zeros((1, 5, 5, 128), dtype=torch.float32)

        result = losses.compute_structure_losses(
            distogram_logits,
            binder_length=2,
            torch_module=torch,
        )

        expected_total = (
            0.5 * result["intra_contact_loss"]
            + 0.5 * result["inter_contact_loss"]
            + 0.2 * result["glob_loss"]
        )
        self.assertTrue(torch.allclose(result["total_loss"], expected_total))
        self.assertEqual(set(result), {
            "glob_loss",
            "inter_contact_loss",
            "intra_contact_loss",
            "total_loss",
        })

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_structure_losses_can_disable_legacy_inter_contact(self) -> None:
        import torch

        distogram_logits = torch.zeros((1, 5, 5, 128), dtype=torch.float32)

        result = losses.compute_structure_losses(
            distogram_logits,
            binder_length=2,
            torch_module=torch,
            include_inter_contact=False,
        )

        expected_total = (
            0.5 * result["intra_contact_loss"]
            + 0.2 * result["glob_loss"]
        )
        self.assertTrue(torch.allclose(result["total_loss"], expected_total))
        self.assertNotIn("inter_contact_loss", result)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_mosaic_cdr_loss_scores_target_hotspots_or_any_target(self) -> None:
        import torch

        target_length = 3
        binder_length = 4
        distogram_logits = torch.zeros(
            (1, target_length + binder_length, target_length + binder_length, 2),
            dtype=torch.float32,
        )
        bin_distances = torch.tensor([1.0, 10.0], dtype=torch.float32)
        cdr_indices = (1, 3)
        cdr_row = target_length + 1
        distogram_logits[0, cdr_row, 0, 0] = 10.0

        any_target_scores = losses.mosaic_cdr_contact_probability_scores(
            torch,
            distogram_logits,
            binder_length,
            cdr_indices=cdr_indices,
            contact_cutoff_angstrom=5.0,
            num_target_contacts=1,
            hotspot_indices=(),
            bin_distances=bin_distances,
        )
        hotspot_scores = losses.mosaic_cdr_contact_probability_scores(
            torch,
            distogram_logits,
            binder_length,
            cdr_indices=cdr_indices,
            contact_cutoff_angstrom=5.0,
            num_target_contacts=1,
            hotspot_indices=(2,),
            bin_distances=bin_distances,
        )

        self.assertGreater(float(any_target_scores[0, 0]), 0.99)
        self.assertLess(float(hotspot_scores[0, 0]), 0.51)

        any_target_loss = losses.compute_mosaic_cdr_contact_loss(
            torch,
            distogram_logits,
            binder_length,
            cdr_indices=cdr_indices,
            contact_cutoff_angstrom=5.0,
            num_target_contacts=1,
            hotspot_indices=(),
            bin_distances=bin_distances,
        )
        missed_hotspot_loss = losses.compute_mosaic_cdr_contact_loss(
            torch,
            distogram_logits,
            binder_length,
            cdr_indices=cdr_indices,
            contact_cutoff_angstrom=5.0,
            num_target_contacts=1,
            hotspot_indices=(2,),
            bin_distances=bin_distances,
        )
        self.assertLess(float(any_target_loss[0]), float(missed_hotspot_loss[0]))

        distogram_logits[0, cdr_row, 2, 0] = 10.0
        hotspot_loss = losses.compute_mosaic_cdr_contact_loss(
            torch,
            distogram_logits,
            binder_length,
            cdr_indices=cdr_indices,
            contact_cutoff_angstrom=5.0,
            num_target_contacts=1,
            hotspot_indices=(2,),
            bin_distances=bin_distances,
        )

        self.assertLess(float(hotspot_loss[0]), float(missed_hotspot_loss[0]))
        self.assertLess(float(hotspot_loss[0]), 0.4)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_framework_contact_penalty_ignores_cdr_contacts(self) -> None:
        import torch

        target_length = 2
        binder_length = 4
        distogram_logits = torch.zeros(
            (1, target_length + binder_length, target_length + binder_length, 2),
            dtype=torch.float32,
        )
        bin_distances = torch.tensor([1.0, 10.0], dtype=torch.float32)
        cdr_indices = (1,)
        cdr_row = target_length + 1
        framework_row = target_length + 0
        distogram_logits[0, cdr_row, 0, 0] = 10.0

        cdr_only_penalty = losses.compute_framework_contact_penalty_loss(
            torch,
            distogram_logits,
            binder_length,
            cdr_indices=cdr_indices,
            contact_cutoff_angstrom=5.0,
            num_target_contacts=1,
            contact_probability_threshold=0.8,
            hotspot_indices=(),
            bin_distances=bin_distances,
        )

        self.assertAlmostEqual(float(cdr_only_penalty[0]), 0.0, places=6)

        distogram_logits[0, framework_row, 0, 0] = 10.0
        framework_penalty = losses.compute_framework_contact_penalty_loss(
            torch,
            distogram_logits,
            binder_length,
            cdr_indices=cdr_indices,
            contact_cutoff_angstrom=5.0,
            num_target_contacts=1,
            contact_probability_threshold=0.8,
            hotspot_indices=(),
            bin_distances=bin_distances,
        )

        self.assertGreater(float(framework_penalty[0]), 0.0)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_framework_contact_penalty_rejects_zero_threshold(self) -> None:
        import torch

        distogram_logits = torch.zeros((1, 5, 5, 2), dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "greater than 0"):
            losses.compute_framework_contact_penalty_loss(
                torch,
                distogram_logits,
                binder_length=2,
                cdr_indices=(0,),
                contact_cutoff_angstrom=5.0,
                num_target_contacts=1,
                contact_probability_threshold=0.0,
                bin_distances=torch.tensor([1.0, 10.0], dtype=torch.float32),
            )

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_structure_losses_accept_cpu_bin_distances_for_cuda_logits(self) -> None:
        import torch

        if not torch.cuda.is_available():
            self.skipTest("CUDA is not available")

        distogram_logits = torch.zeros((1, 5, 5, 128), dtype=torch.float32, device="cuda")
        bin_distance = losses.get_mid_points(torch)

        result = losses.compute_structure_losses(
            distogram_logits,
            binder_length=2,
            bin_distance=bin_distance,
            torch_module=torch,
        )

        self.assertEqual(result["total_loss"].device.type, "cuda")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_binder_contact_mask_can_restrict_to_cdr_indices(self) -> None:
        import torch

        mask = losses.binder_contact_mask(
            torch,
            full_len=7,
            target_length=4,
            binder_length=3,
            binder_contact_indices=(1,),
            device=torch.device("cpu"),
        )

        self.assertEqual(mask.tolist(), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_masked_min_k_parity_ties_nan_and_cache(self) -> None:
        import torch

        def legacy(x, mask, k: int):
            y = torch.sort(torch.where(mask.bool(), x, float("nan")))[0]
            km = (torch.arange(y.shape[-1], device=y.device) < k) & (~torch.isnan(y))
            return torch.where(km, y, 0).sum(-1) / (km.sum(-1) + 1e-8)

        base_x = torch.tensor([[3.0, 1.5, 0.2, 4.0, 2.5, 0.7, 5.0], [9.0, 1.2, 8.0, 2.4, 7.0, 6.0, 5.0], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]])
        mask = torch.tensor([[True, False, True, True, False, True, True], [False, True, False, True, False, False, False], [False] * 7])
        for k in (0, 1, 2, 4, 10):
            xn, xo = base_x.clone().requires_grad_(True), base_x.clone().requires_grad_(True)
            on, oo = losses.masked_min_k(xn, mask, k=k, torch_module=torch), legacy(xo, mask, k=k)
            on.sum().backward(); oo.sum().backward()
            self.assertTrue(torch.allclose(on, oo, atol=1e-6) and torch.allclose(xn.grad, xo.grad, atol=1e-6))
            self.assertTrue(torch.equal(xn.grad[~mask], torch.zeros_like(xn.grad[~mask])))

        # Ties + unmasked NaN ignored cleanly without corrupting grads.
        tx = torch.tensor([1.0, 2.0, 1.0, 1.0, 0.1], requires_grad=True)
        tm = torch.tensor([True, True, True, True, False])
        to = losses.masked_min_k(tx, tm, k=2, torch_module=torch)
        to.backward()
        self.assertTrue(torch.isfinite(tx.grad).all() and float(tx.grad[1]) == 0.0 and float(tx.grad[4]) == 0.0)
        self.assertAlmostEqual(float(tx.grad.sum()), 1.0, places=6)

        nx = torch.tensor([[float("nan"), 2.0, 1.0, 4.0]], requires_grad=True)
        nm = torch.tensor([[True, True, True, False]])
        no = losses.masked_min_k(nx, nm, k=2, torch_module=torch)
        no.sum().backward()
        self.assertAlmostEqual(float(no[0].detach()), 1.5, places=6)
        self.assertTrue(torch.isfinite(nx.grad).all() and float(nx.grad[0, 0]) == 0.0)

        mp_a = losses.get_mid_points(torch, device="cpu", dtype=torch.float32)
        mp_b = losses.get_mid_points(torch, device=torch.device("cpu"), dtype=torch.float32)
        mp_bf16 = losses.get_mid_points(torch, device="cpu", dtype=torch.bfloat16)
        self.assertIs(mp_a, mp_b); self.assertIsNot(mp_a, mp_bf16)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_padded_bucket_structure_hotspot_and_mosaic_losses_zero_pad_grads(self) -> None:
        import torch

        torch.manual_seed(5)
        target_len, padded_len, full_len = 4, 16, 20
        logits = torch.randn((2, full_len, full_len, 128), dtype=torch.float32)

        def _assert_pad_zero_grad(grad):
            self.assertTrue(torch.equal(grad[0, 16:, :, :], torch.zeros_like(grad[0, 16:, :, :])))
            self.assertTrue(torch.equal(grad[0, :, 16:, :], torch.zeros_like(grad[0, :, 16:, :])))

        # Structure losses: binder_lengths == explicit binder_mask == per-lane unpadded, with zero pad grads.
        var_out = losses.compute_structure_losses(logits, binder_length=padded_len, binder_lengths=(12, 16), torch_module=torch)
        l0 = losses.compute_structure_losses(logits[0:1, :16, :16, :], binder_length=12, torch_module=torch)
        l1 = losses.compute_structure_losses(logits[1:2, :20, :20, :], binder_length=16, torch_module=torch)
        for k in var_out:
            self.assertAlmostEqual(float(var_out[k][0]), float(l0[k][0]), places=5)
            self.assertAlmostEqual(float(var_out[k][1]), float(l1[k][0]), places=5)

        bmask = torch.zeros((2, full_len), dtype=torch.bool)
        bmask[0, target_len:16] = True; bmask[1, target_len:20] = True
        bm_in = logits.detach().clone().requires_grad_(True)
        bm_out = losses.compute_structure_losses(bm_in, binder_length=padded_len, binder_mask=bmask, torch_module=torch)
        for k in var_out:
            self.assertTrue(torch.allclose(bm_out[k], var_out[k], atol=1e-6))
        bm_out["total_loss"].sum().backward()
        _assert_pad_zero_grad(bm_in.grad)

        # chain_mask intersects both role masks and zeroes invalid target residue grads.
        valid = torch.ones((2, full_len), dtype=torch.bool)
        valid[0, 2] = False; valid[0, 16:] = False
        cm_in = logits.detach().clone().requires_grad_(True)
        cm_out = losses.compute_structure_losses(cm_in, binder_length=padded_len, binder_mask=bmask, chain_mask=valid, torch_module=torch)
        keep = torch.tensor([0, 1, 3, *range(4, 16)])
        l0_no2 = losses.compute_structure_losses(logits[0:1].index_select(1, keep).index_select(2, keep), binder_length=12, torch_module=torch)
        self.assertAlmostEqual(float(cm_out["total_loss"][0].detach()), float(l0_no2["total_loss"][0]), places=5)
        cm_out["total_loss"].sum().backward()
        _assert_pad_zero_grad(cm_in.grad)
        self.assertTrue(torch.equal(cm_in.grad[0, 2, :, :], torch.zeros_like(cm_in.grad[0, 2, :, :])))

        with self.assertRaisesRegex(ValueError, "outside valid range"):
            losses.compute_structure_losses(logits[:, :16, :16, :], binder_length=12, binder_lengths=(11, 13), torch_module=torch)

        # Hotspot (both modes), mosaic CDR, framework penalty, and hotspot scores mask padded binder residues.
        for mode in ("probability_hinge", "entropy_hotspot"):
            hl = logits.detach().clone().requires_grad_(True)
            b_hs = losses.compute_design_structure_losses(
                hl, padded_len, torch_module=torch, hotspot_indices=(0, 3), hotspot_contact_weight=1.0,
                hotspot_contact_cutoff_angstrom=20.0, hotspot_num_contacts=2, hotspot_contact_probability_target=0.8,
                hotspot_loss_mode=mode, binder_lengths=(12, 16),
            )
            s_hs = losses.compute_design_structure_losses(
                logits[0:1, :16, :16, :], 12, torch_module=torch, hotspot_indices=(0, 3), hotspot_contact_weight=1.0,
                hotspot_contact_cutoff_angstrom=20.0, hotspot_num_contacts=2, hotspot_contact_probability_target=0.8, hotspot_loss_mode=mode,
            )
            self.assertAlmostEqual(float(b_hs["hotspot_contact_loss"][0].detach()), float(s_hs["hotspot_contact_loss"][0]), places=5)
            b_hs["hotspot_contact_loss"].sum().backward()
            _assert_pad_zero_grad(hl.grad)

        for fn, extra in (
            (losses.compute_mosaic_cdr_contact_loss, dict(cdr_indices=(1, 10, 14), num_target_contacts=1)),
            (losses.compute_framework_contact_penalty_loss, dict(cdr_indices=(1, 10, 14), num_target_contacts=1, contact_probability_threshold=0.05)),
            (losses.hotspot_contact_probability_scores, dict(binder_contact_indices=(1, 10, 14), hotspot_num_contacts=2)),
        ):
            ml = logits.detach().clone().requires_grad_(True)
            b_val = fn(torch, ml, padded_len, hotspot_indices=(1, 2), contact_cutoff_angstrom=20.0, binder_lengths=(12, 16), **extra)
            single_extra = {k: ((1, 10) if isinstance(v, tuple) else v) for k, v in extra.items()}
            s_val = fn(torch, logits[0:1, :16, :16, :], 12, hotspot_indices=(1, 2), contact_cutoff_angstrom=20.0, **single_extra)
            self.assertTrue(torch.allclose(b_val[0], s_val[0], atol=1e-5))
            b_val.sum().backward()
            _assert_pad_zero_grad(ml.grad)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_cached_loss_tensors_warmed_in_inference_mode_support_backward(self) -> None:
        import torch

        losses.clear_loss_caches()
        warm = torch.randn((1, 20, 20, 128), dtype=torch.float32)
        with torch.inference_mode():
            mp = losses.get_mid_points(torch, device="cpu", dtype=torch.float32)
            losses.compute_design_structure_losses(
                warm, 16, torch_module=torch, hotspot_indices=(0, 2), hotspot_contact_weight=0.5,
                hotspot_contact_cutoff_angstrom=20.0, hotspot_num_contacts=1, hotspot_contact_probability_target=0.6,
                hotspot_loss_mode="entropy_hotspot",
            )
            losses.compute_mosaic_cdr_contact_loss(
                torch, warm, 16, cdr_indices=(1, 3), contact_cutoff_angstrom=20.0, num_target_contacts=1, hotspot_indices=(0, 2),
            )
        self.assertFalse(mp.is_inference())
        for _tm, val in losses._TENSOR_CACHE.values():
            tensors = val if isinstance(val, tuple) else (val,)
            for t in tensors:
                self.assertFalse(t.is_inference())

        grad_in = warm.detach().clone().requires_grad_(True)
        out = losses.compute_design_structure_losses(
            grad_in, 16, torch_module=torch, hotspot_indices=(0, 2), hotspot_contact_weight=0.5,
            hotspot_contact_cutoff_angstrom=20.0, hotspot_num_contacts=1, hotspot_contact_probability_target=0.6,
            hotspot_loss_mode="entropy_hotspot",
        )
        mosaic = losses.compute_mosaic_cdr_contact_loss(
            torch, grad_in, 16, cdr_indices=(1, 3), contact_cutoff_angstrom=20.0, num_target_contacts=1, hotspot_indices=(0, 2),
        )
        (out["total_loss"] + mosaic).sum().backward()
        self.assertTrue(grad_in.grad is not None and torch.isfinite(grad_in.grad).all() and float(grad_in.grad.abs().sum()) > 0.0)


if __name__ == "__main__":
    unittest.main()
