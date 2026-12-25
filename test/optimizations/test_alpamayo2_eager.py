# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1 recomputation and fused RoPE can be toggled separately in eager mode."""

import pytest

from turbo_physai.engine import _apply_group_overrides
from turbo_physai.engine.config import load_optimization_config, resolve_optimization_config_path
from turbo_physai.engine.definitions.registry import default_registry


@pytest.mark.parametrize("reduce_recompute", [False, True])
@pytest.mark.parametrize("fused_rope", [False, True])
def test_stage1_groups_without_compile(reduce_recompute, fused_rope):
    config = load_optimization_config(resolve_optimization_config_path(model="alpamayo2"))
    requested = {
        "alpamayo2.reduce_recompute": reduce_recompute,
        "alpamayo2.fused_rope": fused_rope,
    }
    disabled = ["alpamayo2.zero3_module_compile"]
    disabled.extend(name for name, enabled in requested.items() if not enabled)

    effective, _, _ = _apply_group_overrides(config, default_registry, (), disabled)
    enabled = {group.id for group in effective.optimization_groups if group.enabled}
    assert "alpamayo2.zero3_module_compile" not in enabled
    assert {name: name in enabled for name in requested} == requested
