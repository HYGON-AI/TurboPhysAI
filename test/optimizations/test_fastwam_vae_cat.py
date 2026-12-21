# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Index bounds for the FastWAM temporal concatenation kernel."""

from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from turbo_physai.optimizations.models.fastwam import vae_cat


def _input(batch, frames, device="meta"):
    return torch.empty(
        (batch, 160, frames, 112, 224),
        dtype=torch.bfloat16, device=device, memory_format=torch.channels_last_3d,
    )


@pytest.mark.parametrize("frames", [1, 2])
@pytest.mark.parametrize(
    "batch,expected", [(1, True), (16, True), (64, True), (65, False), (90, False), (107, False)]
)
def test_temporal_cat_index_bounds(batch, frames, expected):
    assert vae_cat._can_use_cat_kernel(_input(batch, frames), _input(batch, 4)) is expected


def test_temporal_cat_output_size_guard():
    # A direct custom-op call may bypass the fixed shape checks.
    x = torch.empty((1, 1, 1, 1, 2**30), device="meta")
    assert not vae_cat._can_use_cat_kernel(x, x)


@pytest.mark.parametrize("index", [0, 1])
def test_temporal_cat_strided_view_bounds(index):
    inputs = [_input(2, 2), _input(2, 4)]
    x = inputs[index]
    # With two batches the last offset is batch_stride + sample_size - 1.
    for extra in (0, 1):
        stride = (2**31 - x[0].numel() + extra, *x.stride()[1:])
        inputs[index] = torch.empty_strided(x.shape, stride, device="meta", dtype=x.dtype)
        assert vae_cat._can_use_cat_kernel(*inputs) is (extra == 0)


@pytest.mark.hcu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton device")
@pytest.mark.parametrize("frames", [1, 2])
def test_temporal_cat_kernel_and_fallback(frames):
    a = _input(2, frames, "cuda").normal_()
    b = _input(2, 4, "cuda").normal_()
    expected = torch.cat([a, b], dim=2)
    with patch.object(torch, "cat", wraps=torch.cat) as cat:
        actual = vae_cat.temporal_cat(a, b)
        cat.assert_not_called()
        with patch.object(vae_cat, "_can_use_cat_kernel", return_value=False):
            fallback = vae_cat.temporal_cat(a, b)
        cat.assert_called_once()
    for output in (actual, fallback):
        assert output.is_contiguous(memory_format=torch.channels_last_3d)
        assert torch.equal(output, expected)
