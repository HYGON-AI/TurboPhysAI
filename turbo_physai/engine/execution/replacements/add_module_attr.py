# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import warnings
from types import ModuleType
from typing import Any, Mapping, Tuple

from ...contracts import Mechanism, ReplacementSpec
from .base import HandlerError, PreparedReplacement, resolve_replacement
from .module_attr import ModuleAttrHandler, resolve_module


_KEEP_EXISTING = object()


def _has_module_attr(module: ModuleType, name: str) -> bool:
    # Deprecated exports such as NumPy 1.x aliases can live behind __getattr__.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        return hasattr(module, name)


def _target(
    spec: ReplacementSpec, *, import_missing: bool = True
) -> Tuple[ModuleType, str]:
    module_name, _, name = spec.target.rpartition(".")
    return resolve_module(module_name, import_missing=import_missing), name


class AddModuleAttrHandler(ModuleAttrHandler):
    mechanism = Mechanism.ADD_MODULE_ATTR

    def should_inspect_replacement(self, spec: ReplacementSpec) -> bool:
        # Inspecting an unused fallback would import a potentially absent dependency.
        return not _has_module_attr(*_target(spec))

    def prepare(
        self,
        spec: ReplacementSpec,
        options: Mapping[str, Any],
        *,
        import_missing: bool = True,
    ) -> PreparedReplacement:
        module, name = _target(spec, import_missing=import_missing)
        value = _KEEP_EXISTING
        if not _has_module_attr(module, name):
            value = resolve_replacement(spec.replacement, import_missing=import_missing)
        return PreparedReplacement(spec, (), (module, name, value))

    def apply(self, prepared: PreparedReplacement) -> Tuple[str, ...]:
        module, name, value = prepared.replacement
        # Preparing other members may have populated the attribute.
        if _has_module_attr(module, name):
            return ()
        if value is _KEEP_EXISTING:
            raise HandlerError(
                f"attribute disappeared after preparation: {prepared.spec.target}"
            )
        return super().apply(prepared)
