# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Bound outstanding text-layer work on the stream consuming ZeRO-3 parameters."""

from collections import deque
from functools import wraps

import torch


def kv_projection(a, b):
    return b.shape == (5120, 1024) and b.stride(0) == 1


def layout_wrapper(original, options):
    queues = {}

    @wraps(original)
    def wrapped(a, b):
        # K and V run once each per layer, including checkpoint recomputation.
        stream = torch.cuda.current_stream(a.device)
        pending = queues.setdefault(stream, deque())
        if len(pending) == 2:
            pending.popleft().synchronize()
        pending.append(stream.record_event())
        return original(a, b)

    return wrapped
