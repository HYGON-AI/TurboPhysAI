# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

from types import SimpleNamespace
import pytest
import torch
from turbo_physai.optimizations.models.alpamayo2 import catalog, channels_last
from turbo_physai.engine.execution.replacements.base import prepare_runtime_condition


@pytest.mark.parametrize("find_mode, nhwc", [(None, None), ("3", "0"), ("1", "1")])
def test_vision_projection_uses_channels_last_without_env_guards(monkeypatch, find_mode, nhwc):
    from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionPatchEmbed

    for name, value in (("MIOPEN_FIND_MODE", find_mode), ("PYTORCH_MIOPEN_SUGGEST_NHWC", nhwc)):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    config = Qwen3VLVisionConfig(hidden_size=8, patch_size=2, temporal_patch_size=2, in_channels=3)
    module = Qwen3VLVisionPatchEmbed.__new__(Qwen3VLVisionPatchEmbed)
    channels_last.patch_embed_init_wrapper(Qwen3VLVisionPatchEmbed.__init__, {})(module, config)
    assert module.proj._alpamayo_channels_last_3d is True
    x = torch.randn(2, 3, 2, 2, 2)
    convert = channels_last.conv3d_forward_wrapper(lambda _module, value: value, {})
    assert convert(module.proj, x).is_contiguous(memory_format=torch.channels_last_3d)


def test_only_marked_conv_receives_channels_last_and_gradients():
    x = torch.randn(5, 3, 2, 16, 16, requires_grad=True)
    original = lambda obj, input: input
    conv, _ = prepare_runtime_condition(catalog.CHANNELS_LAST_VISION.replacements[1], original,
        channels_last.conv3d_forward_wrapper(original, {}))
    assert conv(SimpleNamespace(), x) is x
    assert conv(SimpleNamespace(), input=x) is x
    output = conv(SimpleNamespace(_alpamayo_channels_last_3d=True), x)
    assert output.is_contiguous(memory_format=torch.channels_last_3d)
    torch.testing.assert_close(output, x, rtol=0, atol=0)
    output.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x), rtol=0, atol=0)
