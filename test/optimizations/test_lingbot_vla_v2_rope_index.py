# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Regression tests for the Qwen3-VL mRoPE index rewrite.

The host-side port tracks the running maximum position id in ``cur_max``
instead of upstream's ``llm_pos_ids_list[-1].max()``.  A leading vision
token (the first vision segment has ``text_len == 0``) leaves ``cur_max``
unset, which used to raise ``TypeError`` inside ``max(None, int)``.
"""

import pytest

torch = pytest.importorskip("torch")

from turbo_physai.optimizations.models.lingbot_vla_v2.qwen3vl_rope_index_cpu import (  # noqa: E402
    get_rope_index,
)


class _VisionConfig:
    spatial_merge_size = 2


class _Config:
    vision_config = _VisionConfig()
    image_token_id = 100
    video_token_id = 200
    vision_start_token_id = 90


class _Model:
    config = _Config()


def _run(ids, grid):
    input_ids = torch.tensor([ids])
    return get_rope_index(
        _Model(),
        input_ids=input_ids,
        image_grid_thw=torch.tensor([grid]),
        attention_mask=torch.ones_like(input_ids),
    )


def test_leading_vision_token_without_text():
    # 第一个 token 就是 image pad，第一个视觉段 text_len == 0。
    pos, delta = _run([100, 90, 100, 5, 6, 7, 8], [1, 4, 4])
    assert pos.shape == (3, 1, 7)
    assert delta.flatten().tolist() == [-2]


def test_normal_vision_start_prefix():
    pos, delta = _run([90, 100, 100, 100, 100, 5, 6], [1, 4, 4])
    assert pos.shape == (3, 1, 7)
    assert delta.flatten().tolist() == [-2]


def test_matches_upstream_transformers():
    upstream_mod = pytest.importorskip(
        "transformers.models.qwen3_vl.modeling_qwen3_vl"
    )
    upstream = upstream_mod.Qwen3VLModel.get_rope_index

    ids = torch.tensor([[100, 90, 100, 5, 6, 7, 8]])
    grid = torch.tensor([[1, 4, 4]])
    mask = torch.ones_like(ids)

    ref_pos, ref_delta = upstream(
        _Model(), input_ids=ids, image_grid_thw=grid, attention_mask=mask
    )
    pos, delta = get_rope_index(
        _Model(), input_ids=ids, image_grid_thw=grid, attention_mask=mask
    )
    assert torch.equal(ref_pos, pos)
    assert torch.equal(ref_delta, delta)
