# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

from typing import Any, Mapping, Tuple

from ...contracts import Mechanism, ReplacementSpec
from .base import HandlerError, PreparedReplacement
from .module_attr import ModuleAttrHandler, resolve_module


class ImportAliasHandler(ModuleAttrHandler):
    mechanism = Mechanism.IMPORT_ALIAS

    def prepare(
        self,
        spec: ReplacementSpec,
        options: Mapping[str, Any],
        *,
        import_missing: bool = True,
    ) -> PreparedReplacement:
        del options
        module_name, _, alias = spec.target.rpartition(".")
        source_module, _, source = spec.replacement.rpartition(".")
        if not module_name or module_name != source_module:
            raise HandlerError(
                f"import alias source and alias must belong to one module: "
                f"{spec.replacement_id}"
            )
        module = resolve_module(module_name, import_missing=import_missing)
        try:
            source_value = getattr(module, source)
        except AttributeError as exc:
            raise HandlerError(
                f"import alias source does not exist: {spec.replacement}"
            ) from exc
        if alias != source and getattr(module, alias, source_value) is not source_value:
            raise HandlerError(
                f"import alias already exists with another value: {spec.target}"
            )
        return PreparedReplacement(spec, (), (module, alias, source_value))

    def apply(self, prepared: PreparedReplacement) -> Tuple[str, ...]:
        module, alias, source_value = prepared.replacement
        if getattr(module, alias, source_value) is not source_value:
            raise HandlerError(
                f"import alias changed after preparation: {prepared.spec.target}"
            )
        return super().apply(prepared)
