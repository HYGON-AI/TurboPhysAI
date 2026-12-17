# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

import sys
import tempfile
import unittest
import warnings
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from turbo_physai import (
    OptimizationConfigError,
    OptimizationRollbackError,
    apply,
    group,
    replace,
)
from turbo_physai.compatibility import add_module_attr, import_alias
from turbo_physai.engine.config import generator
from turbo_physai.engine.config.loader import load_optimization_config
from turbo_physai.engine.contracts import Decision, ExecutionStatus, RestoreStatus
from turbo_physai.engine.definitions.registry import Registry
from turbo_physai.engine.execution.replacements import HandlerError, default_handlers


class AddModuleAttrTest(unittest.TestCase):
    def setUp(self):
        self.registry = Registry()
        self.module = ModuleType("example_vendor")
        modules = patch.dict(sys.modules, {self.module.__name__: self.module})
        modules.start()
        self.addCleanup(modules.stop)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "optimization.yaml"
        self.path.write_text(
            "schema_version: turbophysai/optimization-config/v1\n"
            "kind: OptimizationConfig\n"
            'metadata: {id: example, version: "1"}\n'
            "optimization_groups: [{id: example.compat}]\n"
        )

    def run_group(self, *members):
        group("example.compat", *members, registry=self.registry)
        with patch("turbo_physai.engine._apply_called", False):
            return apply(optimization_config_path=self.path, registry=self.registry)

    def test_only_missing_bindings_are_resolved_and_written(self):
        self.module.present = None
        self.module.source = object()
        report = self.run_group(
            add_module_attr("example_vendor", "present", "unused.missing"),
            add_module_attr("example_vendor", "alias", "example_vendor.source"),
            add_module_attr("example_vendor", "bool", "builtins.bool"),
        )
        self.assertIsNone(self.module.present)
        self.assertIs(self.module.alias, self.module.source)
        self.assertIs(self.module.bool, bool)
        result = report.execution[0]
        self.assertEqual(result.status, ExecutionStatus.APPLIED)
        self.assertEqual(
            [m.changed_targets for m in result.members],
            [(), ("example_vendor.alias",), ("example_vendor.bool",)],
        )

    def test_dynamic_attribute_is_not_materialized(self):
        def lookup(name):
            if name == "long":
                warnings.warn("deprecated alias", DeprecationWarning)
                return int
            warnings.warn("future alias", FutureWarning)
            raise AttributeError(name)

        self.module.__getattr__ = lookup
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            report = self.run_group(
                add_module_attr("example_vendor", "long", "builtins.missing"),
                add_module_attr("example_vendor", "bool", "builtins.bool"),
            )
        self.assertNotIn("long", vars(self.module))
        self.assertIs(self.module.bool, bool)
        self.assertEqual(report.execution[0].members[0].changed_targets, ())

    def test_bad_fallback_blocks_before_first_write(self):
        report = self.run_group(
            add_module_attr("example_vendor", "first", "builtins.bool"),
            add_module_attr("example_vendor", "second", "builtins.missing"),
        )
        self.assertEqual(report.prepared_execution.groups[0].decision, Decision.BLOCK)
        self.assertEqual(report.execution, ())
        self.assertNotIn("first", vars(self.module))

    def test_missing_module_blocks(self):
        report = self.run_group(
            add_module_attr("_no_vendor_here.child", "x", "builtins.int")
        )
        self.assertEqual(report.summary["blocked"], 1)
        self.assertEqual(report.execution, ())

    def test_existing_alias_still_requires_identity(self):
        self.module.source, self.module.alias = int, bool
        report = self.run_group(import_alias("example_vendor", "source", "alias"))
        self.assertEqual(report.summary["blocked"], 1)
        self.assertIs(self.module.alias, bool)

    def test_generation_restores_without_collecting_hashes(self):
        group(
            "example.compat",
            add_module_attr("example_vendor", "bool", "builtins.bool"),
            registry=self.registry,
        )
        config = load_optimization_config(self.path)
        with patch.object(generator, "default_registry", self.registry):
            with generator._temporary_import_compatibility(config):
                self.assertIs(self.module.bool, bool)
            self.assertNotIn("bool", vars(self.module))
            evidence = generator._collect_group_evidence(config, self.path.parent)
        self.assertEqual(
            evidence["example.compat"], {"source_hashes": {}, "ast_hashes": {}}
        )
        self.assertNotIn("bool", vars(self.module))

    def test_generation_does_not_import_unused_fallback(self):
        self.module.present = int
        (self.path.parent / "unused_vendor.py").write_text(
            'raise RuntimeError("unused fallback imported")'
        )
        group("common", replace("vendor.f", "common_impl.f"), registry=self.registry)
        group(
            "example.compat",
            add_module_attr("example_vendor", "present", "unused_vendor.value"),
            registry=self.registry,
        )
        config = load_optimization_config(self.path)
        with patch.object(generator, "default_registry", self.registry):
            generator._validate_public_replacement_references(
                config, ("common",), self.path.parent
            )
            generator._collect_group_evidence(config, self.path.parent)
        self.assertIs(self.module.present, int)

    def test_generation_reports_required_fallback_import_error(self):
        (self.path.parent / "broken_vendor.py").write_text(
            'raise RuntimeError("missing dependency")'
        )
        group("common", replace("vendor.f", "common_impl.f"), registry=self.registry)
        group(
            "example.compat",
            add_module_attr("example_vendor", "new", "broken_vendor.value"),
            registry=self.registry,
        )
        config = load_optimization_config(self.path)
        with patch.object(generator, "default_registry", self.registry):
            with self.assertRaisesRegex(
                OptimizationConfigError,
                "example_vendor.new.*broken_vendor.value.*missing dependency",
            ):
                generator._validate_public_replacement_references(
                    config, ("common",), self.path.parent
                )

    def test_conflict_with_alias_and_invalid_paths(self):
        with self.assertRaisesRegex(ValueError, "conflict"):
            group(
                "example.compat",
                import_alias("example_vendor", "source", "bool"),
                add_module_attr("example_vendor", "bool", "builtins.bool"),
                registry=self.registry,
            )
        for args in [
            ("", "x", "a.b"),
            ("a", "x.y", "a.b"),
            ("a", "x", "bool"),
            ("a", "x", "f()"),
            ("a", "x", True),
        ]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                add_module_attr(*args)

    def test_changes_between_prepare_and_apply(self):
        self.module.old = int
        new, old = group(
            "example.compat",
            add_module_attr("example_vendor", "new", "builtins.bool"),
            add_module_attr("example_vendor", "old", "unused.missing"),
            registry=self.registry,
        ).specs
        handler = default_handlers()[new.mechanism]
        with patch("importlib.import_module", side_effect=AssertionError):
            new_item = handler.prepare(new, {}, import_missing=False)
            old_item = handler.prepare(old, {}, import_missing=False)
            self.module.new = int
            del self.module.old
            self.assertEqual(handler.apply(new_item), ())
            self.assertIs(self.module.new, int)
            with self.assertRaisesRegex(HandlerError, "disappeared"):
                handler.apply(old_item)
            del sys.modules["example_vendor"]
            with self.assertRaises(HandlerError):
                handler.prepare(new, {}, import_missing=False)

    def test_write_failure_restores_whole_group(self):
        class Vendor(ModuleType):
            def __setattr__(self, name, value):
                if name == "readonly":
                    self.new = int
                    return
                super().__setattr__(name, value)

        vendor = sys.modules["example_vendor"] = Vendor("example_vendor")
        vendor.source = int
        result = self.run_group(
            import_alias("example_vendor", "source", "alias"),
            add_module_attr("example_vendor", "new", "builtins.bool"),
            add_module_attr("example_vendor", "readonly", "builtins.bool"),
        ).execution[0]
        self.assertEqual(result.status, ExecutionStatus.ROLLED_BACK)
        self.assertNotIn("alias", vars(vendor))
        self.assertNotIn("new", vars(vendor))
        self.assertIs(vendor.source, int)

    def test_silent_restore_failure_is_terminal(self):
        class Vendor(ModuleType):
            def __setattr__(self, name, value):
                if name == "readonly":
                    raise RuntimeError("write refused")
                super().__setattr__(name, value)

            def __delattr__(self, name):
                pass

        sys.modules["example_vendor"] = Vendor("example_vendor")
        with self.assertRaises(OptimizationRollbackError) as caught:
            self.run_group(
                add_module_attr("example_vendor", "sticky", "builtins.int"),
                add_module_attr("example_vendor", "readonly", "builtins.int"),
            )
        result = caught.exception.report.execution[0]
        self.assertEqual(result.status, ExecutionStatus.FAILED)
        self.assertEqual(result.rollback_results[-1].status, RestoreStatus.FAILED)
