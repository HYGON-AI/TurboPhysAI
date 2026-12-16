# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in compatibility for legacy NumPy scalar aliases."""

from ....compatibility import add_module_attr
from ....engine.definitions import group


LEGACY_BOOL = group("numpy.legacy_bool", add_module_attr("numpy", "bool", "builtins.bool"))
LEGACY_INT = group("numpy.legacy_int", add_module_attr("numpy", "int", "builtins.int"))
LEGACY_LONG = group("numpy.legacy_long", add_module_attr("numpy", "long", "builtins.int"))
