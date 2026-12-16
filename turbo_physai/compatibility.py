# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Restricted import-compatibility declarations for optimization catalogs."""

from .engine.definitions import (
    import_alias,
    add_module_attr,
    optional_import,
    registry_override,
)


__all__ = ["import_alias", "add_module_attr", "optional_import", "registry_override"]
