# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Validated numeric options supplied by Turbo Groups."""

from .settings import value


def integer(name, default, minimum=0):
    raw = value(name, default)
    if raw is None:
        raw = default
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < minimum:
        raise ValueError(
            f"OpenWAM option {name} must be an integer >= {minimum}; got {raw!r}"
        )
    return raw
