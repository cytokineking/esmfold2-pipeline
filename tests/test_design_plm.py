from __future__ import annotations

import importlib.util
import types
import unittest

import numpy as np

from esmfold2_pipeline.design import plm


class _FakeTensor(np.ndarray):
    __array_priority__ = 1000

    def __array_finalize__(self, _obj):
        pass

    def to(self, *args, **kwargs):
        if args and args[0] == np.float32:
            return _fake_tensor(self.astype(np.float32))
        dtype = kwargs.get("dtype")
        if dtype is not None:
            return _fake_tensor(self.astype(dtype))
        return self

    def detach(self):
        return self

    def argmax(self, *, dim: int):
        return _fake_tensor(np.argmax(self, axis=dim))

    def size(self, dim: int | None = None):
        return self.shape if dim is None else self.shape[dim]


def _fake_tensor(values):
    return np.asarray(values).view(_FakeTensor)


class _FakeTorch:
    @staticmethod
    def zeros(*shape, **_kwargs):
        if len(shape) == 1 and isinstance(shape[0], tuple):
            shape = shape[0]
        return _fake_tensor(np.zeros(shape, dtype=np.float32))


class _FakeFunctional:
    @staticmethod
    def one_hot(indices, *, num_classes: int):
        values = np.asarray(indices, dtype=int)
        result = np.zeros(values.shape + (num_classes,), dtype=np.float32)
        for index in np.ndindex(values.shape):
            result[index + (values[index],)] = 1.0
        return _fake_tensor(result)


class _FakeTokenizer:
    cls_token_id = 0
    eos_token_id = 1
    vocab = {
        "<cls>": 0,
        "<eos>": 1,
        "<pad>": 2,
        "<mask>": 3,
        "A": 4,
        "R": 5,
        "N": 6,
        "D": 7,
        "C": 8,
        "Q": 9,
        "E": 10,
        "G": 11,
        "H": 12,
        "I": 13,
        "L": 14,
        "K": 15,
        "M": 16,
        "F": 17,
        "P": 18,
        "S": 19,
        "T": 20,
        "W": 21,
        "Y": 22,
        "V": 23,
    }


class DesignPlmTest(unittest.TestCase):
    def test_folding_trunk_to_lm_vocab_matrix_matches_token_order(self) -> None:
        matrix = plm.folding_trunk_to_lm_aa_vocab_matrix(
            device="cpu",
            torch_module=_FakeTorch,
            tokenizer_factory=_FakeTokenizer,
        )

        self.assertEqual(matrix.shape, (20, 20))
        self.assertEqual(float(matrix[0, 0]), 1.0)  # ALA -> A
        self.assertEqual(float(matrix[4, 4]), 1.0)  # CYS -> C
        self.assertEqual(float(matrix[19, 19]), 1.0)  # VAL -> V
        self.assertEqual(float(matrix.sum()), 20.0)

    def test_one_hot_and_straight_through_helpers(self) -> None:
        probs = _fake_tensor([[[0.1, 0.9], [0.8, 0.2]]])

        one_hot = plm.one_hot_from_probs(probs, functional=_FakeFunctional)
        straight = plm.straight_through(one_hot, probs)

        np.testing.assert_array_equal(
            one_hot,
            np.array([[[0.0, 1.0], [1.0, 0.0]]], dtype=np.float32),
        )
        np.testing.assert_array_equal(straight, one_hot)

    def test_plm_static_context_cache_reuses_and_isolates_factories(self) -> None:
        plm.clear_plm_static_context_cache()
        calls = {"a": 0, "b": 0}
        class _AltTok(_FakeTokenizer):
            cls_token_id, eos_token_id = 24, 25
        fa = lambda: (calls.__setitem__("a", calls["a"] + 1) or _FakeTokenizer())
        fb = lambda: (calls.__setitem__("b", calls["b"] + 1) or _AltTok())
        a1 = plm.get_plm_static_context(tokenizer_factory=fa, device="cpu", model_dtype=np.float32, lm_vocab_size=32, mask_token_id=3, torch_module=_FakeTorch)
        a2 = plm.get_plm_static_context(tokenizer_factory=fa, device="cpu", model_dtype=np.float32, lm_vocab_size=32, mask_token_id=3, torch_module=_FakeTorch)
        b1 = plm.get_plm_static_context(tokenizer_factory=fb, device="cpu", model_dtype=np.float32, lm_vocab_size=32, mask_token_id=3, torch_module=_FakeTorch)
        self.assertIs(a1, a2)
        self.assertIsNot(a1, b1)
        self.assertEqual((calls["a"], calls["b"], a1.cls_token_id, b1.cls_token_id), (1, 1, 0, 24))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
    def test_batched_pseudoperplexity_parity_bf16_and_inference_mode_safety(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        def _make_model(dtype=torch.float32, head_3d_only: bool = False):
            torch.manual_seed(123)
            embed = nn.Embedding(32, 16).to(dtype=dtype)
            p1, p2 = nn.Linear(16, 16).to(dtype=dtype), nn.Linear(16, 16).to(dtype=dtype)
            base_head = nn.Linear(16, 32).to(dtype=dtype)
            log: dict[str, list[tuple[int, ...]]] = {"t": [], "h": []}

            class _Tr(nn.Module):
                def forward(self, x, sequence_id=None, layers_to_collect=(), output_attentions=False):
                    log["t"].append(tuple(x.shape))
                    h = torch.tanh(p1(x))
                    return (h + 0.5 * torch.relu(p2(torch.roll(h, 1, dims=1))),)

            class _Head(nn.Module):
                def forward(self, h):
                    if head_3d_only and h.ndim != 3:
                        raise ValueError("3D required")
                    log["h"].append(tuple(h.shape))
                    return base_head(h)

            return types.SimpleNamespace(esmc=types.SimpleNamespace(embed=embed, transformer=_Tr()), lm_head=_Head(), config=types.SimpleNamespace(vocab_size=32, mask_token_id=3)), log

        plm.clear_plm_static_context_cache()
        model, log = _make_model()
        torch.manual_seed(7)
        raw = torch.randn((3, 8, 20))
        smask = torch.tensor([[True] * 5 + [False] * 3, [True, False] + [True] * 5 + [False], [True] * 8])
        scores = [torch.rand((4, int(smask[i].sum()))) for i in range(3)]

        b_in = torch.softmax(raw, dim=-1).detach().clone().requires_grad_(True)
        b_loss = plm.compute_esmc_pseudoperplexity_nll(
            esmc_model=model, binder_design=b_in, score_mask=smask, batch_size=4, n_passes=4,
            torch_module=torch, functional=F, tokenizer_factory=_FakeTokenizer, mask_random_scores=scores, flatten_batch=True,
        )
        b_loss.sum().backward()
        self.assertEqual((log["t"], len(log["h"]), len(log["h"][0])), ([(12, 10, 16)], 1, 2))

        s_losses, s_grads = [], []
        for i in range(3):
            si = torch.softmax(raw[i : i + 1], dim=-1).detach().clone().requires_grad_(True)
            li = plm.compute_esmc_pseudoperplexity_nll(
                esmc_model=model, binder_design=si, score_mask=smask[i : i + 1], batch_size=4, n_passes=4,
                torch_module=torch, functional=F, tokenizer_factory=_FakeTokenizer, mask_random_scores=[scores[i]],
            )
            li.sum().backward()
            s_losses.append(li[0]); s_grads.append(si.grad[0])
        exp_l, exp_g = torch.stack(s_losses), torch.stack(s_grads)
        self.assertTrue(torch.allclose(b_loss, exp_l, atol=1e-6) and torch.allclose(b_in.grad, exp_g, atol=1e-6))

        # 3D-only lm_head fallback + RNG draw parity
        m3d, log3d = _make_model(head_3d_only=True)
        b3 = torch.softmax(raw, dim=-1).detach().clone().requires_grad_(True)
        l3 = plm.compute_esmc_pseudoperplexity_nll(
            esmc_model=m3d, binder_design=b3, score_mask=smask, batch_size=4, n_passes=4,
            torch_module=torch, functional=F, tokenizer_factory=_FakeTokenizer, mask_random_scores=scores, flatten_batch=True,
        )
        l3.sum().backward()
        self.assertEqual(log3d["h"], [(12, 10, 16)])
        self.assertTrue(torch.allclose(l3, exp_l, atol=1e-6) and torch.allclose(b3.grad, exp_g, atol=1e-6))

        torch.manual_seed(99)
        l_flat = plm.compute_esmc_pseudoperplexity_nll(esmc_model=model, binder_design=torch.softmax(raw, dim=-1), score_mask=smask, batch_size=4, n_passes=4, torch_module=torch, functional=F, tokenizer_factory=_FakeTokenizer, flatten_batch=True)
        torch.manual_seed(99)
        l_seq = plm.compute_esmc_pseudoperplexity_nll(esmc_model=model, binder_design=torch.softmax(raw, dim=-1), score_mask=smask, batch_size=4, n_passes=4, torch_module=torch, functional=F, tokenizer_factory=_FakeTokenizer, flatten_batch=False)
        self.assertTrue(torch.allclose(l_flat, l_seq, atol=1e-6))

        # BF16 weights warmed inside inference_mode produce non-inference cache & finite FP32 grads.
        plm.clear_plm_static_context_cache()
        bf_model, _ = _make_model(dtype=torch.bfloat16)
        bf_raw, bf_mask = torch.randn((2, 6, 20)), torch.ones((2, 6), dtype=torch.bool)
        with torch.inference_mode():
            ctx = plm.get_plm_static_context(tokenizer_factory=_FakeTokenizer, device=torch.device("cpu"), model_dtype=torch.bfloat16, lm_vocab_size=32, mask_token_id=3, torch_module=torch)
            plm.compute_esmc_pseudoperplexity_nll(esmc_model=bf_model, binder_design=torch.softmax(bf_raw, dim=-1), score_mask=bf_mask, batch_size=4, n_passes=2, torch_module=torch, functional=F, tokenizer_factory=_FakeTokenizer)
        self.assertFalse(ctx.vocab_matrix.is_inference() or ctx.mask_token.is_inference())
        bf_in = torch.softmax(bf_raw, dim=-1).detach().clone().requires_grad_(True)
        bf_loss = plm.compute_esmc_pseudoperplexity_nll(esmc_model=bf_model, binder_design=bf_in, score_mask=bf_mask, batch_size=4, n_passes=2, torch_module=torch, functional=F, tokenizer_factory=_FakeTokenizer)
        bf_loss.mean().backward()
        self.assertEqual((bf_loss.dtype, bf_in.grad.dtype), (torch.float32, torch.float32))
        self.assertTrue(torch.isfinite(bf_loss).all() and torch.isfinite(bf_in.grad).all() and float(bf_in.grad.abs().sum()) > 0.0)


if __name__ == "__main__":
    unittest.main()
