from __future__ import annotations

import importlib.util
import math
import unittest
from unittest.mock import patch

import numpy as np

from esmfold2_pipeline.design import metrics


class _FakeTorch:
    @staticmethod
    def sort(values):
        return np.sort(np.asarray(values)), None


class DesignMetricsTest(unittest.TestCase):
    def test_entropy_to_confidence_matches_tutorial_mapping(self) -> None:
        self.assertEqual(metrics.entropy_to_confidence(0.0), 1.0)
        self.assertEqual(metrics.entropy_to_confidence(math.log(51)), 0.0)
        self.assertEqual(metrics.entropy_to_confidence(10.0), 0.0)

    def test_distogram_iptm_proxy_uses_lowest_pair_entropies_and_cdr_indices(self) -> None:
        distogram_logits = np.zeros((1, 5, 5, 128), dtype=np.float32)

        with patch.object(
            metrics,
            "binding_confidence_entropy",
            side_effect=[
                np.array([0.3, 0.1, 0.2, 0.7], dtype=np.float32),
                np.array([0.6, 0.2, 0.4], dtype=np.float32),
            ],
        ) as entropy:
            result = metrics.compute_distogram_iptm_proxy(
                distogram_logits,
                target_length=2,
                binder_sequence="ACD",
                is_antibody=True,
                cdr_indices=(1, 2),
                bin_distance="bin-midpoints",
                torch_module=_FakeTorch,
            )

        expected_complex = 1.0 - 0.2 / math.log(51)
        expected_cdr = 1.0 - 0.3 / math.log(51)
        self.assertAlmostEqual(result["distogram_iptm_proxy"], expected_complex)
        self.assertAlmostEqual(result["cdr_distogram_iptm_proxy"], expected_cdr)
        self.assertEqual(entropy.call_count, 2)
        self.assertEqual(entropy.call_args_list[0].args[0].shape, (3, 2, 128))
        self.assertEqual(entropy.call_args_list[1].args[0].shape, (2, 2, 128))
        self.assertEqual(entropy.call_args_list[0].args[1], "bin-midpoints")
        self.assertEqual(entropy.call_args_list[0].kwargs["cutoff"], 22.0)

    def test_distogram_iptm_proxy_returns_nan_cdr_score_for_non_antibody(self) -> None:
        distogram_logits = np.zeros((5, 5, 128), dtype=np.float32)

        with patch.object(
            metrics,
            "binding_confidence_entropy",
            return_value=np.array([0.2, 0.1, 0.3], dtype=np.float32),
        ):
            result = metrics.compute_distogram_iptm_proxy(
                distogram_logits,
                target_length=2,
                binder_sequence="ACD",
                is_antibody=False,
                bin_distance="bin-midpoints",
                torch_module=_FakeTorch,
            )

        self.assertTrue(math.isnan(result["cdr_distogram_iptm_proxy"]))

    def test_distogram_iptm_proxy_batch_index_and_batched_padded_parity(self) -> None:
        arr = np.arange(3 * 5 * 5 * 128, dtype=np.float32).reshape(3, 5, 5, 128)
        with patch.object(metrics, "binding_confidence_entropy", return_value=np.array([0.2, 0.1, 0.3], dtype=np.float32)) as ent:
            metrics.compute_distogram_iptm_proxy(arr, target_length=2, binder_sequence="ACD", is_antibody=False, bin_distance="bin-midpoints", batch_index=2, torch_module=_FakeTorch)
        np.testing.assert_array_equal(ent.call_args.args[0], arr[2, 2:, :2, :])
        with self.assertRaises(IndexError):
            metrics.compute_distogram_iptm_proxy(arr, target_length=2, binder_sequence="ACD", is_antibody=False, bin_distance="bin-midpoints", batch_index=3, torch_module=_FakeTorch)

        if not importlib.util.find_spec("torch"):
            return
        import torch

        torch.manual_seed(42)
        d_eq = torch.randn((3, 9, 9, 128))
        seqs = ["ACDEF", "GHIKL", "MNPQR"]
        cdrs = [(0, 2), (1, 3), (2, 4)]
        b_ab = metrics.compute_distogram_iptm_proxy_batch(d_eq, 4, seqs, is_antibody=True, cdr_indices=cdrs, torch_module=torch)
        b_shared = metrics.compute_distogram_iptm_proxy_batch(d_eq, 4, seqs, is_antibody=True, cdr_indices=(1, 3), torch_module=torch)
        for i, seq in enumerate(seqs):
            s = metrics.compute_distogram_iptm_proxy(d_eq[i : i + 1], 4, seq, is_antibody=True, cdr_indices=cdrs[i], torch_module=torch)
            self.assertAlmostEqual(b_ab[i]["distogram_iptm_proxy"], s["distogram_iptm_proxy"], places=6)
            self.assertAlmostEqual(b_ab[i]["cdr_distogram_iptm_proxy"], s["cdr_distogram_iptm_proxy"], places=6)
        self.assertAlmostEqual(b_shared[1]["cdr_distogram_iptm_proxy"], b_ab[1]["cdr_distogram_iptm_proxy"], places=6)

        # Padded variable-length lanes with NaN-poisoned padding slice both axes cleanly.
        d_pad = torch.randn((2, 20, 20, 128))
        d_pad[0, 16:, :, :] = float("nan"); d_pad[0, :, 16:, :] = float("nan")
        pad_seqs, pad_cdrs = ["ACDEFGHIKLMN", "ACDEFGHIKLMNPQRS"], [(1, 5, 10), (2, 7, 15)]
        b_pad = metrics.compute_distogram_iptm_proxy_batch(d_pad, 4, pad_seqs, is_antibody=True, cdr_indices=pad_cdrs, torch_module=torch)
        for i, seq in enumerate(pad_seqs):
            v = 4 + len(seq)
            s = metrics.compute_distogram_iptm_proxy(d_pad[i : i + 1, :v, :v, :], 4, seq, is_antibody=True, cdr_indices=pad_cdrs[i], torch_module=torch)
            self.assertAlmostEqual(b_pad[i]["distogram_iptm_proxy"], s["distogram_iptm_proxy"], places=6)
            self.assertAlmostEqual(b_pad[i]["cdr_distogram_iptm_proxy"], s["cdr_distogram_iptm_proxy"], places=6)
        with self.assertRaises(ValueError):
            metrics.compute_distogram_iptm_proxy_batch(d_eq, 4, seqs[:2], is_antibody=False, torch_module=torch)
        with self.assertRaises(AssertionError):
            metrics.compute_distogram_iptm_proxy_batch(torch.zeros((2, 20, 19, 128)), 4, pad_seqs, is_antibody=False, torch_module=torch)


if __name__ == "__main__":
    unittest.main()
