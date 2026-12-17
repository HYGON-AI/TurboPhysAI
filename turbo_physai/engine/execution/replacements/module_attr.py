# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Shared transaction for a single module binding."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from types import ModuleType
from typing import Any, Tuple

from ...contracts import RestoreResult, RestoreStatus
from .base import HandlerError, MechanismHandler, PreparedReplacement


_MISSING = object()


def resolve_module(name: str, *, import_missing: bool) -> ModuleType:
    module = importlib.import_module(name) if import_missing else sys.modules.get(name)
    if not isinstance(module, ModuleType):
        raise HandlerError(f"target module cannot be resolved: {name}")
    return module


@dataclass(frozen=True)
class _Snapshot:
    module: ModuleType
    name: str
    original: Any


class ModuleAttrHandler(MechanismHandler):
    def snapshot(self, prepared: PreparedReplacement) -> _Snapshot:
        module, name, _ = prepared.replacement
        # A dynamic __getattr__ result must not become a local binding on restore.
        return _Snapshot(module, name, vars(module).get(name, _MISSING))

    def apply(self, prepared: PreparedReplacement) -> Tuple[str, ...]:
        module, name, value = prepared.replacement
        setattr(module, name, value)
        if vars(module).get(name, _MISSING) is not value:
            raise HandlerError(
                f"module attribute was not installed: {prepared.spec.target}"
            )
        return (prepared.spec.target,)

    def restore(self, snapshot: _Snapshot) -> Tuple[RestoreResult, ...]:
        module, name, original = snapshot.module, snapshot.name, snapshot.original
        path = f"{module.__name__}.{name}"
        try:
            if vars(module).get(name, _MISSING) is not original:
                if original is _MISSING:
                    delattr(module, name)
                else:
                    setattr(module, name, original)
            if vars(module).get(name, _MISSING) is not original:
                raise HandlerError(f"module attribute was not restored: {path}")
            return (RestoreResult(path, RestoreStatus.RESTORED),)
        except Exception as exc:
            return (RestoreResult(path, RestoreStatus.FAILED, str(exc)),)
