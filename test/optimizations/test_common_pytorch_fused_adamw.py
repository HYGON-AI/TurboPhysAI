# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Unit tests for the shared PyTorch fused AdamW optimization."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from turbo_physai.engine.config.loader import OptimizationConfigCatalog  # noqa: E402
from turbo_physai.optimizations.common.pytorch import optim  # noqa: E402
from turbo_physai.optimizations.common.pytorch.catalog import FUSED_ADAMW  # noqa: E402


def test_adamw_eligibility_and_fallbacks(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    factory = optim.adamw_fused_wrapper(lambda *a, **kw: (a, kw), {})

    # CPU parameters fall back without fused=True while preserving iterator contents.
    cpu_iter = iter([torch.ones(1)])
    args, kw = factory(cpu_iter, lr=1e-4)
    assert kw == {"lr": 1e-4}
    assert len(args[0]) == 1

    # Simulated GPU floating-point parameters enable fused=True across flat/named/grouped inputs.
    gpu_p = torch.ones(2)
    int_p = torch.ones(2, dtype=torch.int64)
    monkeypatch.setattr(
        optim,
        "_is_gpu_float_param",
        lambda p: isinstance(p[1] if isinstance(p, tuple) else p, torch.Tensor)
        and torch.is_floating_point(p[1] if isinstance(p, tuple) else p)
        and (p[1] if isinstance(p, tuple) else p) is gpu_p,
    )
    _, kw_flat = factory(iter([gpu_p]), lr=1e-4)
    assert kw_flat == {"lr": 1e-4, "fused": True}
    _, kw_named = factory(params=iter([("w", gpu_p)]))
    assert kw_named["fused"] is True and len(kw_named["params"]) == 1
    _, kw_grouped = factory([{"params": iter([gpu_p]), "lr": 1e-3}])
    assert kw_grouped == {"fused": True}

    # Mixed integer, empty, or per-group overrides fall back cleanly.
    assert "fused" not in factory([gpu_p, int_p])[1]
    assert "fused" not in factory([])[1]
    for bad_group in (
        {"params": [gpu_p], "foreach": True},
        {"params": [gpu_p], "fused": False},
        {"params": [gpu_p], "differentiable": True},
        {"params": {gpu_p}},
    ):
        assert "fused" not in factory([bad_group])[1]

    # Explicit constructor kwargs and disabled option are always respected.
    for explicit in (
        {"fused": False},
        {"foreach": True},
        {"foreach": False},
        {"differentiable": True},
    ):
        assert factory([gpu_p], **explicit)[1] == explicit

    disabled = optim.adamw_fused_wrapper(lambda *a, **kw: (a, kw), {"fused": False})
    assert disabled([gpu_p])[1] == {}

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert factory([gpu_p])[1] == {}


def test_convert_adamw_to_fused_validates_and_strips_decoupled_weight_decay():
    p = torch.nn.Parameter(torch.randn(4))
    sgd = torch.optim.SGD([p], lr=1e-3)
    with pytest.raises(TypeError, match="native torch.optim.AdamW"):
        optim.convert_adamw_to_fused(sgd)

    adamw = torch.optim.AdamW([p], lr=1e-3)
    adamw.defaults["decoupled_weight_decay"] = True
    fused = optim.convert_adamw_to_fused(adamw)
    assert type(fused) is torch.optim.AdamW
    assert fused.defaults["fused"] is True
    assert fused.defaults["foreach"] is False
    assert fused.param_groups[0]["fused"] is True
    assert fused.param_groups[0]["foreach"] is False

    # Reject already-initialized optimizer state and differentiable param groups.
    adamw.state[p] = {"step": torch.tensor(1.0)}
    with pytest.raises(ValueError, match="before optimizer state"):
        optim.convert_adamw_to_fused(adamw)

    diff_adamw = torch.optim.AdamW([p], lr=1e-3, differentiable=True)
    with pytest.raises(ValueError, match="differentiable"):
        optim.convert_adamw_to_fused(diff_adamw)


def test_fused_adamw_catalog_and_config():
    assert FUSED_ADAMW.group_id == "pytorch.fused_adamw"
    spec = FUSED_ADAMW.specs[0]
    assert spec.target == "torch.optim.AdamW"
    assert spec.replacement == f"{optim.__name__}.adamw_fused_wrapper"

    cfg = OptimizationConfigCatalog.from_builtin_files().get("framework.pytorch.hcu")
    assert [g.id for g in cfg.optimization_groups] == ["pytorch.fused_adamw"]
