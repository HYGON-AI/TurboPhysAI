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


@pytest.mark.parametrize("device", ["meta", pytest.param("cuda", marks=[
    pytest.mark.hcu, pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton device"),
])])
@pytest.mark.parametrize("axis", [0, 1, 3, 4, None])
def test_direct_temporal_cat_rejects_invalid_geometry(device, axis):
    a = torch.empty((2, 4, 1, 3, 5), device=device, dtype=torch.bfloat16)
    shape = [2, 4, 2, 3, 5]
    if axis is None:
        shape.pop()
    else:
        shape[axis] -= 1
    b = torch.empty(shape, device=device, dtype=a.dtype)
    with patch.object(vae_cat, "_cat_channels_last") as kernel:
        with pytest.raises(ValueError, match="5D tensors" if axis is None else "matching N, C, H and W"):
            torch.ops.turbo_fastwam.vae_temporal_cat(a, b)
        kernel.__getitem__.assert_not_called()


def test_direct_temporal_cat_fake_output():
    a, b = _input(2, 1), _input(2, 4)
    out = torch.ops.turbo_fastwam.vae_temporal_cat(a, b)
    assert out.shape == (2, 160, 5, 112, 224)
    assert out.dtype == a.dtype
    assert out.is_contiguous(memory_format=torch.channels_last_3d)


@pytest.mark.parametrize(
    "dtype_a,dtype_b,expected_kernel",
    [
        (torch.bfloat16, torch.float32, True),
        (torch.float64, torch.float32, False),
        (torch.int64, torch.int32, False),
    ],
)
def test_temporal_cat_dtype_guard(dtype_a, dtype_b, expected_kernel):
    a = torch.empty((1, 4, 1, 2, 2), dtype=dtype_a, device="meta")
    b = torch.empty((1, 4, 2, 2, 2), dtype=dtype_b, device="meta")
    assert vae_cat._can_use_cat_kernel(a, b) is expected_kernel


@pytest.mark.hcu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a Triton device")
def test_direct_temporal_cat_wide_mixed_dtypes_preserve_precision():
    a_f64 = torch.full((1, 4, 1, 2, 2), 1.0 + 1e-12, dtype=torch.float64, device="cuda")
    b_f32 = torch.full((1, 4, 2, 2, 2), 2.0, dtype=torch.float32, device="cuda")
    out_f = torch.ops.turbo_fastwam.vae_temporal_cat(a_f64, b_f32)
    assert out_f.dtype == torch.float64
    assert torch.equal(out_f, torch.cat([a_f64, b_f32], dim=2))

    a_i64 = torch.full((1, 4, 1, 2, 2), (1 << 40) + 7, dtype=torch.int64, device="cuda")
    b_i32 = torch.full((1, 4, 2, 2, 2), 3, dtype=torch.int32, device="cuda")
    out_i = torch.ops.turbo_fastwam.vae_temporal_cat(a_i64, b_i32)
    assert out_i.dtype == torch.int64
    assert torch.equal(out_i, torch.cat([a_i64, b_i32], dim=2))


def test_temporal_cat_rejects_negative_strides_and_empty_dim_overflow():
    from types import SimpleNamespace

    neg = SimpleNamespace(shape=(1, 4, 2, 2, 2), stride=lambda: (32, 1, 16, -8, 4))
    assert not vae_cat._fits_int32_offsets(neg)
    empty_large_stride = SimpleNamespace(shape=(2, 4, 0, 2, 2), stride=lambda: (2**31, 1, 2**31, 8, 4))
    assert not vae_cat._fits_int32_offsets(empty_large_stride)
