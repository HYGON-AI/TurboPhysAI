# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from turbo_physai import apply
from turbo_physai.engine.config.loader import OptimizationConfigCatalog


class NumpyCompatibilityTest(unittest.TestCase):
    def test_legacy_aliases_are_independently_selectable(self):
        aliases = {"bool": bool, "int": int, "long": int}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "optimization.yaml"
            for name, value in aliases.items():
                module = ModuleType("numpy")
                path.write_text(
                    "schema_version: turbophysai/optimization-config/v1\n"
                    "kind: OptimizationConfig\n"
                    'metadata: {id: example, version: "1"}\n'
                    f"optimization_groups: [{{id: numpy.legacy_{name}}}]\n"
                )
                with self.subTest(name=name), patch.dict(sys.modules, numpy=module):
                    with patch("turbo_physai.engine._apply_called", False):
                        report = apply(optimization_config_path=path)
                    self.assertEqual(vars(module).keys() & aliases.keys(), {name})
                    self.assertIs(getattr(module, name), value)
                    member, = report.execution[0].members
                    self.assertEqual(member.changed_targets, (f"numpy.{name}",))

    def test_common_base_does_not_enable_numpy_aliases(self):
        catalog = OptimizationConfigCatalog.from_builtin_files()
        base = catalog.get("common.hcu.base")
        self.assertFalse(any(
            entry.enabled and entry.id.startswith("numpy.legacy_")
            for entry in base.optimization_groups
        ))
