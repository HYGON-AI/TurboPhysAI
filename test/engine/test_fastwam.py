# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

import os
import subprocess
import sys
from unittest.mock import patch

from turbo_physai.optimizations.models.fastwam import catalog
from turbo_physai.optimizations.models.fastwam.compile import compile_hotpath


def test_catalog_is_lazy():
    subprocess.run(
        [sys.executable, "-c", "import sys; import turbo_physai.optimizations.models.fastwam.catalog; "
         "assert 'torch' not in sys.modules; assert 'fastwam' not in sys.modules"],
        check=True,
    )
    assert catalog.MODEL.definition.depends_on == ("fastwam.vae",)


def test_compile_is_lazy_cached_and_disableable():
    import torch

    calls = []

    def compiler(original, **options):
        calls.append(options)
        return lambda x: original(x) + 10

    with patch.object(torch, "compile", compiler), patch.dict(os.environ, {}, clear=False):
        os.environ.pop("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", None)
        os.environ.pop("TURBO_PHYSAI_FASTWAM_COMPILE_MODE", None)
        fn = compile_hotpath(lambda x: x + 1)
        assert calls == []
        assert fn(1) == 12
        assert fn(2) == 13
        assert calls == [{}]
        os.environ["TURBO_PHYSAI_DISABLE_TORCH_COMPILE"] = "1"
        assert fn(1) == 2


def test_compile_failure_is_propagated():
    import torch

    with patch.dict(os.environ, {"TURBO_PHYSAI_DISABLE_TORCH_COMPILE": "0"}), patch.object(
        torch, "compile", side_effect=RuntimeError("backend failure")
    ):
        import pytest

        with pytest.raises(RuntimeError, match="backend failure"):
            compile_hotpath(lambda: None)()


def test_inference_compile_scope_is_restored_after_error(monkeypatch):
    import pytest
    import torch
    from turbo_physai.optimizations.models.fastwam.compile import inference_compile

    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0")
    hotpath = compile_hotpath(lambda: 1)

    @inference_compile
    def infer(compile_action_infer=False):
        assert hotpath() == 1
        raise ValueError("invalid inference input")

    with patch.object(torch, "compile", side_effect=lambda fn, **kw: lambda: 2) as compiler:
        with pytest.raises(ValueError, match="invalid inference input"):
            infer()
        compiler.assert_not_called()
        assert hotpath() == 2
        compiler.assert_called_once()


def test_compile_regions_are_lazy_and_cached(monkeypatch):
    import torch
    from types import SimpleNamespace

    calls = []

    def compiler(fn, *, isolate_recompiles=False, **kwargs):
        calls.append((isolate_recompiles, kwargs))
        return fn

    monkeypatch.setattr(torch, "compile", compiler)
    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0")
    monkeypatch.setenv("TURBO_PHYSAI_FASTWAM_COMPILE_MODE", "default")
    fn = compile_hotpath(lambda model: model.training, by_path=True)
    for _ in range(2):
        assert fn(SimpleNamespace(training=True))
        assert not fn(SimpleNamespace(training=False))
        assert not fn(SimpleNamespace(training=False), _kv_cache=True)
    assert calls == [(True, {"mode": "default"})] * 3


def test_kv_cache_scope_isolates_region_and_restores_on_error(monkeypatch):
    import pytest
    import torch
    from types import SimpleNamespace
    from turbo_physai.optimizations.models.fastwam.compile import kv_cache_scope

    calls = []

    def compiler(fn, *, isolate_recompiles=False, **kwargs):
        calls.append(isolate_recompiles)
        return fn

    monkeypatch.setattr(torch, "compile", compiler)
    monkeypatch.setenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0")
    fn = compile_hotpath(lambda model: model.training, by_path=True)

    @kv_cache_scope
    def run_cached(should_fail=False):
        res = fn(SimpleNamespace(training=False))
        if should_fail:
            raise RuntimeError("boom")
        return res

    assert not fn(SimpleNamespace(training=False))
    assert not run_cached()
    with pytest.raises(RuntimeError, match="boom"):
        run_cached(should_fail=True)
    assert not fn(SimpleNamespace(training=False))
    assert calls == [True, True]
