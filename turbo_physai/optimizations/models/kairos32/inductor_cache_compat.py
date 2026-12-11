# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Compatibility module replacing ``kairos.commons.inductor_atomic_autotune_cache``.

PyTorch 2.7/2.13 removed ``torch._inductor.runtime.autotune_cache._LocalAutotuneCacheBackend``
because ``LocalCacheBackend._put`` already writes atomically. Guard the lookup so
importing ``multi_dit_wrapper`` succeeds on modern PyTorch/HCU stacks while preserving
the atomic-write patch on PyTorch 2.6.
"""

from __future__ import annotations

import os
import uuid


def install() -> None:
    from torch._inductor.runtime import autotune_cache as ac

    backend = getattr(ac, "_LocalAutotuneCacheBackend", None)
    if backend is None:
        return
    if getattr(backend, "_kairos_atomic_put", False):
        return

    def _put(self, key, data):
        os.makedirs(os.path.dirname(key), exist_ok=True)
        tmp = f"{key}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        with open(tmp, "wb") as fd:
            fd.write(data)
        os.replace(tmp, key)

    backend._put = _put
    backend._kairos_atomic_put = True
