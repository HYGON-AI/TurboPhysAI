# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause
"""CPU numerical tests against the StarVLA Transformers baseline."""

from importlib.metadata import PackageNotFoundError, version
from types import SimpleNamespace as NS
import unittest

try:
    import torch
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "requires CPU Torch and Transformers 4.57.0")
class VisionNumerics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            transformers_version = version("transformers")
        except PackageNotFoundError:
            raise unittest.SkipTest("requires Transformers 4.57.0") from None
        if transformers_version != "4.57.0":
            raise unittest.SkipTest(f"requires Transformers 4.57.0, found {transformers_version}")

        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel
        from turbo_physai.optimizations.common.starvla import vision

        cls.original = Qwen3VLVisionModel
        cls.impl = vision

    def model(self, dtype=torch.float32 if torch else None):
        model = torch.nn.Module()
        model.pos_embed = torch.nn.Embedding(16, 8, dtype=dtype)
        model.num_grid_per_side = 4
        model.spatial_merge_size = 2
        model.config = NS(spatial_merge_size=2)
        model.rotary_pos_emb = lambda n: torch.arange(n * 4, dtype=torch.float32).reshape(n, 4)
        return model

    def test_rotpos_matches_upstream(self):
        model = self.model()
        for rows in ([[1, 4, 6]], [[2, 4, 6], [1, 4, 6], [1, 2, 8]]):
            grid = torch.tensor(rows)
            torch.testing.assert_close(self.impl.rot_pos_emb(model, grid),
                                       self.original.rot_pos_emb(model, grid), rtol=0, atol=0)

    def test_cache_miss_hit_gradients_and_weight_updates(self):
        for dtype in (torch.float32, torch.bfloat16):
            model = self.model(dtype)
            grid = torch.tensor([[2, 4, 6], [1, 2, 4]])
            for iteration in range(3):
                expected = self.original.fast_pos_embed_interpolate(model, grid)
                expected_grad, = torch.autograd.grad(expected.float().square().sum(), model.pos_embed.weight)
                actual = self.impl.cached_fast_pos_embed_interpolate(model, grid)
                actual_grad, = torch.autograd.grad(actual.float().square().sum(), model.pos_embed.weight)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)
                self.assertEqual(len(model._turbo_physai_pos_interp_cache), 1)
                with torch.no_grad():
                    model.pos_embed.weight.add_(0.125)
            self.assertEqual(list(model.state_dict()), ["pos_embed.weight"])

    def test_cache_populated_during_inference_supports_backward(self):
        model = self.model()
        grid = torch.tensor([[1, 2, 2]])
        with torch.inference_mode():
            self.impl.cached_fast_pos_embed_interpolate(model, grid)

        expected = self.original.fast_pos_embed_interpolate(model, grid)
        actual = self.impl.cached_fast_pos_embed_interpolate(model, grid)
        expected_grad, = torch.autograd.grad(expected.sum(), model.pos_embed.weight)
        actual_grad, = torch.autograd.grad(actual.sum(), model.pos_embed.weight)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual_grad, expected_grad, rtol=0, atol=0)

    def test_cache_lru_capacity_dtype_and_instance_isolation(self):
        model = self.model()
        grid = torch.tensor([[1, 2, 2]])
        self.impl.cached_fast_pos_embed_interpolate(model, grid)
        first_key = next(iter(model._turbo_physai_pos_interp_cache))
        entry = model._turbo_physai_pos_interp_cache[first_key]
        self.impl.cached_fast_pos_embed_interpolate(model, grid)
        self.assertIs(model._turbo_physai_pos_interp_cache[first_key], entry)
        other = self.model()
        self.impl.cached_fast_pos_embed_interpolate(other, grid)
        self.assertIsNot(other._turbo_physai_pos_interp_cache, model._turbo_physai_pos_interp_cache)
        model.to(dtype=torch.bfloat16)
        self.impl.cached_fast_pos_embed_interpolate(model, grid)
        self.assertEqual(len(model._turbo_physai_pos_interp_cache), 2)
        for i in range(1, 66):
            self.impl.cached_fast_pos_embed_interpolate(model, torch.tensor([[1, 2, i * 2]]))
        self.assertEqual(len(model._turbo_physai_pos_interp_cache), 64)
        self.assertNotIn(first_key, model._turbo_physai_pos_interp_cache)


if __name__ == "__main__":
    unittest.main()
