# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Strict Stage-2 regions: frozen VLM inference and native expert training."""

import copy
import os
import re
from functools import wraps


def disabled():
    return os.environ.get("TURBO_PHYSAI_DISABLE_TORCH_COMPILE") == "1"


def reduction_codegen_condition(*args, **kwargs):
    if disabled():
        return False
    import torch
    from torch._inductor.virtualized import V

    if not torch.version.hip:
        return False
    device = V.graph.get_current_device_or_throw()
    return device.type == "cuda"


def reduction_codegen_wrapper(original, options):
    if disabled():
        return original

    @wraps(original)
    def wrapped(kernel, *args, **kwargs):
        source = original(kernel, *args, **kwargs)
        return re.sub(r"(?m)^([ \t]*for \w+ in tl\.range\([^\n]*, num_stages = )2(\):)$",
                      r"\g<1>1\2", source)

    return wrapped


class _Audit:
    def __init__(self, engine):
        self.engine = engine
        self.trainable = {p.ds_id for p in engine.module.parameters() if p.requires_grad}
        self.frozen_vlm = {p.ds_id for p in engine.module.vlm.model.parameters()}
        self.parameters = {}
        self.reductions = {}
        self.labels = {}
        self.executed = set()
        self.coverage_checked = False
        self.schedule_started = False

    def backend(self, name, native_backend):
        def compile_graph(gm, inputs):
            import torch

            graph_id = id(gm.graph)
            parameters = {p.ds_id for p in inputs if hasattr(p, "ds_id")}
            self.parameters[graph_id] = parameters
            self.reductions[graph_id] = set()
            self.labels[graph_id] = name
            with torch._inductor.config.patch(emulate_precision_casts=True,
                                               **{"triton.cudagraphs": False}):
                result = native_backend(gm, inputs)

            @wraps(result)
            def execute(*args, **kwargs):
                if not self.coverage_checked:
                    self.executed.add(graph_id)
                return result(*args, **kwargs)

            return execute

        return compile_graph

    def z3_pass(self, gm, graph_id, graph_order, profiling_results,
                create_inputs_fn, mem_budget, param_manager, bwd):
        from deepspeed.compile.passes.zero3_compile import add_z3_gather_release

        result = add_z3_gather_release(gm, graph_id, graph_order, profiling_results,
                                       create_inputs_fn, mem_budget, param_manager, bwd)
        graph = (gm if result is None else result).graph
        nodes = [n for n in graph.nodes if n.op == "call_function"]
        if bwd:
            self.reductions.setdefault(graph_id, set()).update(
                int(n.args[-1]) for n in nodes if str(n.target).startswith("dc.reduce_grad"))
        elif not any(str(n.target).startswith("dc.allgather_param") for n in nodes):
            raise RuntimeError(f"Stage2 {self.labels.get(graph_id)} has no native parameter gather")
        return result

    def check_before_step(self):
        captured = set().union(*(self.parameters[g] for g in self.executed))
        reduced = set().union(*(self.reductions[g] for g in self.executed))
        labels = {self.labels[g] for g in self.executed}
        missing = ((self.trainable | self.frozen_vlm) - captured) | (self.trainable - reduced)
        regions = {"vision", "embedding", "vlm_text", "action_in", "expert", "action_out"}
        if missing or not regions <= labels:
            names = [name for name, p in self.engine.module.named_parameters()
                     if getattr(p, "ds_id", None) in missing]
            raise RuntimeError(f"Stage2 compile coverage incomplete: parameters={names[:10]}, "
                               f"missing_count={len(missing)}, regions={regions-labels}")
        self.executed.clear()
        self.coverage_checked = True


def config_wrapper(original, options):
    if disabled():
        return original

    @wraps(original)
    def wrapped(obj, config, *args, **kwargs):
        config = copy.deepcopy(config)
        config.setdefault("compile", {}).update(deepcompile=True, passes=["z3"])
        return original(obj, config, *args, **kwargs)

    return wrapped


def static_parameter_wrapper(original, options):
    if disabled():
        return original

    @wraps(original)
    def wrapped(compile_kwargs):
        import torch

        previous_limit = torch._dynamo.config.fail_on_recompile_limit_hit
        restore = original(compile_kwargs)
        torch._dynamo.config.force_parameter_static_shapes = True
        torch._dynamo.config.force_nn_module_property_static_shapes = True
        torch._dynamo.config.fail_on_recompile_limit_hit = True

        def release():
            torch._dynamo.config.fail_on_recompile_limit_hit = previous_limit
            restore()

        return release

    return wrapped


def root_compile_wrapper(original, options):
    if disabled():
        return original

    @wraps(original)
    def wrapped(model, *args, backend=None, **kwargs):
        import torch
        from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
        from .compile_prepare import (vision_region, text_region, expert_text_region,
                                      embedding_region, linear_region)

        state = model._turbo_stage2_compile
        lazy_import_flash_attention("flash_attention_2")
        visual, text = model.vlm.model.visual, model.vlm.model.language_model
        visual._turbo_stage2_region_dtype = next(visual.parameters()).dtype
        visual._turbo_stage2_vision_region = torch.compile(
            vision_region, backend=state.backend("vision", backend), fullgraph=True, dynamic=True)
        text._turbo_stage2_text_region = torch.compile(
            text_region, backend=state.backend("vlm_text", backend), fullgraph=True, dynamic=True)
        model.expert.expert._turbo_stage2_text_region = torch.compile(
            expert_text_region, backend=state.backend("expert", backend), fullgraph=True, dynamic=True)
        text.embed_tokens._turbo_stage2_parameter_region = torch.compile(
            embedding_region, backend=state.backend("embedding", backend), fullgraph=True, dynamic=True)
        model.expert.action_out_proj._turbo_stage2_parameter_region = torch.compile(
            linear_region, backend=state.backend("action_out", backend), fullgraph=True, dynamic=True)
        model.expert.action_in_proj.compile(
            backend=state.backend("action_in", backend), fullgraph=True, dynamic=True)

    return wrapped


def prepare_wrapper(original, options):
    if disabled():
        return original

    @wraps(original)
    def wrapped(accelerator, *args, **kwargs):
        import torch
        from deepspeed.runtime.engine import DeepSpeedEngine
        from deepspeed.compile.passes.zero3_compile import CONTRACT

        result = original(accelerator, *args, **kwargs)
        for engine in result if isinstance(result, (tuple, list)) else (result,):
            if not isinstance(engine, DeepSpeedEngine):
                continue
            if hasattr(engine.module, "_turbo_stage2_compile"):
                continue
            if engine.zero_optimization_stage() != 3 or engine.module.training_stage != "expert":
                raise ValueError("Stage2 compile requires ZeRO-3 expert training")
            if torch._dynamo.config.suppress_errors:
                raise ValueError("Stage2 compile requires compiler errors to propagate")
            engine.module._turbo_stage2_compile = state = _Audit(engine)
            engine.register_compile_pass("alpamayo2_stage2_z3", state.z3_pass, CONTRACT)
            engine.compile(backend="inductor", compile_kwargs={"fullgraph": True, "dynamic": True},
                           schedule=[(0, ["alpamayo2_stage2_z3", "prefetch"])])
            if not engine.is_deepcompile_active() or not engine._deepcompile_native_initialized:
                raise RuntimeError("Native DeepCompile did not activate")
        return result

    return wrapped


def engine_condition(*args, **kwargs):
    if disabled():
        return False
    engine = args[0] if args else kwargs["self"]
    return hasattr(engine.module, "_turbo_stage2_compile")


def step_wrapper(original, options):
    if disabled():
        return original

    @wraps(original)
    def wrapped(engine, *args, **kwargs):
        state = engine.module._turbo_stage2_compile
        if not state.coverage_checked:
            state.check_before_step()
        return original(engine, *args, **kwargs)

    return wrapped


def forward_wrapper(original, options):
    if disabled():
        return original

    @wraps(original)
    def wrapped(engine, *args, **kwargs):
        state = engine.module._turbo_stage2_compile
        if not state.schedule_started:
            from deepspeed.compile.backend import init_schedule
            from deepspeed.compile.passes.prefetch import schedule_prefetch

            # HF restores global_steps after Accelerator.prepare.
            init_schedule([(engine.global_steps, [state.z3_pass, schedule_prefetch])])
            state.schedule_started = True
        return original(engine, *args, **kwargs)

    return wrapped
