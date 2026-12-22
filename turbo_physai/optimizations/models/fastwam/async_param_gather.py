# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

"""Overlap ZeRO-1 parameter synchronization with the next frozen VAE encode.

The optimizer still updates the same FP32 master weights and communicates the
same BF16/FP16 tensors. Only the launch/wait locations move. In particular, we
launch AFTER the trainer's metric collectives, so outstanding async operations
from the ZeRO group do not cross those of the default process group.
"""

import ast
import inspect
import logging
import textwrap
from types import FunctionType, MethodType

logger = logging.getLogger(__name__)


class _UnsupportedGather(Exception):
    pass


class AsyncParameterGather:
    @classmethod
    def try_create(cls, engine, model):
        # All compatibility checks run before changing the optimizer or model.
        try:
            controller = cls(engine, model)
        except (_UnsupportedGather, AttributeError, KeyError, OSError, TypeError, SyntaxError) as exc:
            logger.warning("Keeping synchronous ZeRO parameter gather: %s", exc)
            return None

        # Installation errors must propagate. A partially installed step must
        # never be mistaken for a successful fallback to synchronous gather.
        engine.optimizer.step = controller._step
        model._parameter_sync_waiter = controller.wait
        logger.info(
            "Enabled async ZeRO-1 parameter allgather: launch after metrics, wait after frozen VAE "
            "(DeepSpeed's OPTIMIZER_ALLGATHER_TIMER only reflects deferral overhead in async mode)."
        )
        return controller

    def __init__(self, engine, model):
        import deepspeed

        if deepspeed.__version__ != "0.18.5":
            raise _UnsupportedGather("Unverified DeepSpeed version")
        from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer

        optimizer = engine.optimizer
        if not isinstance(optimizer, DeepSpeedZeroOptimizer):
            raise _UnsupportedGather(
                "Async parameter gather requires the inspected DeepSpeed 0.18.5 ZeRO optimizer"
            )
        if optimizer.partition_gradients or optimizer.cpu_offload:
            raise _UnsupportedGather("Async parameter gather currently supports ZeRO-1 without CPU offload")
        if not hasattr(model, "_wait_for_parameter_sync"):
            raise _UnsupportedGather("The model must wait for parameter sync after its frozen VAE encode")
        if any(p.requires_grad for p in model.vae.parameters()):
            raise _UnsupportedGather("VAE must be frozen before enabling async parameter gather")
        if len({id(group) for group in optimizer.real_dp_process_group}) != 1:
            raise _UnsupportedGather("Async parameter gather requires a single ZeRO data-parallel process group")

        original = optimizer.step.__func__
        tree = ast.parse(textwrap.dedent(inspect.getsource(original)))
        calls = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id == "all_gather_dp_groups"
        ]
        if len(calls) != 1 or tree.body[0].decorator_list:
            raise _UnsupportedGather("Unknown ZeRO optimizer step implementation; refusing to defer parameter sync")
        body = tree.body[0].body
        positions = [
            i
            for i, statement in enumerate(body)
            if isinstance(statement, ast.Expr) and statement.value is calls[0]
        ]
        expected_tail = ast.parse("""
def tail(self):
    self.timers(OPTIMIZER_ALLGATHER_TIMER).stop()
    for i in range(len(self.bit16_groups)):
        self._update_model_bit16_weights(i)
    self.timers.log(OPTIMIZER_TIMERS)
    see_memory_usage('After zero_optimizer step')
    return
""").body[0].body
        if len(positions) != 1 or [ast.dump(n) for n in body[positions[0] + 1 :]] != [
            ast.dump(n) for n in expected_tail
        ]:
            raise _UnsupportedGather(
                "ZeRO reads updated parameters after allgather; cannot safely defer this implementation"
            )
        gather = original.__globals__["all_gather_dp_groups"]
        self._dist = gather.__globals__["dist"]
        if not self._dist.has_all_gather_into_tensor():
            raise _UnsupportedGather("Async parameter gather requires all_gather_into_tensor support")

        self._queued = None
        self._inflight = []
        # Reuse the original code object: gradient, clipping and optimizer math
        # are untouched. The override is private to this optimizer instance.
        namespace = dict(original.__globals__)
        namespace["all_gather_dp_groups"] = self._defer
        step = FunctionType(
            original.__code__, namespace, original.__name__, original.__defaults__, original.__closure__
        )
        step.__kwdefaults__ = original.__kwdefaults__
        self._step = MethodType(step, optimizer)

    def _defer(
        self,
        groups_flat,
        partitioned_param_groups,
        dp_process_group,
        start_alignment_factor,
        allgather_bucket_size,
    ):
        if self._queued is not None or self._inflight:
            raise RuntimeError("Previous parameter sync was not consumed before the next optimizer update")
        # Own the references until wait(). No copies, reordering or dtype casts.
        # Actual collective time overlaps with the next frozen VAE encode rather than
        # DeepSpeed's synchronous OPTIMIZER_ALLGATHER_TIMER window.
        self._queued = (groups_flat, partitioned_param_groups, dp_process_group)

    def start(self):
        """Launch only after all default-group metric gathers have completed."""
        if self._queued is None:
            return
        if self._inflight:
            raise RuntimeError("Parameter allgather is already in flight")
        groups_flat, partitions, process_groups = self._queued
        self._queued = None
        for i, (output, group_partitions) in enumerate(zip(groups_flat, partitions)):
            group = process_groups[i]
            if self._dist.get_world_size(group=group) == 1:
                continue
            rank = self._dist.get_rank(group=group)
            local = group_partitions[rank]
            work = self._dist.all_gather_into_tensor(output, local, group=group, async_op=True)
            self._inflight.append((work, output, local))

    def wait(self):
        """Order the current compute stream after all parameter writes.

        Work.wait() inserts a dependency on the consuming GPU stream. Persistent
        optimizer buffers own both tensors, so releasing these extra references
        cannot free or reuse their storage while the collective is in flight.
        """
        self.start()
        for work, output, local in self._inflight:
            work.wait()
        self._inflight.clear()
