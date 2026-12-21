# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Strict Stage-2 regions: frozen VLM inference and native expert training."""

import os
import re
from functools import wraps
from weakref import WeakSet


_active_configs = WeakSet()
_previous_limit = None


def disabled():
    return os.environ.get("TURBO_PHYSAI_DISABLE_TORCH_COMPILE") == "1"


def active():
    return bool(_active_configs) and not disabled()


def enabled_only(factory):
    """The compile switch is fixed at installation of this optimization group."""
    @wraps(factory)
    def install(original, options):
        return original if disabled() else factory(original, options)
    return install


def reduction_codegen_condition(*args, **kwargs):
    import torch
    from torch._inductor.virtualized import V

    return not disabled() and bool(torch.version.hip) and V.graph.get_current_device_or_throw().type == "cuda"


@enabled_only
def reduction_codegen_wrapper(original, options):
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
        self.regions = None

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


@enabled_only
def config_wrapper(original, options):
    @wraps(original)
    def wrapped(self, param_dict):
        # DeepSpeed has parsed the input, but nested options may still belong to the caller.
        compile_config = {**param_dict.get("compile", {}), "deepcompile": True, "passes": ["z3"]}
        return original(self, {**param_dict, "compile": compile_config})

    return wrapped


@enabled_only
def static_parameter_wrapper(original, options):
    @wraps(original)
    def wrapped(compile_kwargs):
        import torch

        global _previous_limit
        restore = original(compile_kwargs)
        if restore is None:
            raise RuntimeError("DeepCompile did not acquire the ZeRO-3 Dynamo configuration")
        config = torch._dynamo.config
        if not _active_configs:
            _previous_limit = config.fail_on_recompile_limit_hit
        _active_configs.add(restore)
        config.force_parameter_static_shapes = True
        config.force_nn_module_property_static_shapes = True
        config.fail_on_recompile_limit_hit = True

        def release():
            if restore not in _active_configs:
                return
            _active_configs.remove(restore)
            if not _active_configs:
                config.fail_on_recompile_limit_hit = _previous_limit
            restore()

        return release

    return wrapped


@enabled_only
def root_compile_wrapper(original, options):
    @wraps(original)
    def wrapped(model, *args, backend=None, **kwargs):
        import torch
        from transformers.modeling_flash_attention_utils import lazy_import_flash_attention
        from .compile_prepare import vision_region

        state = getattr(model, "_turbo_stage2_pending", None)
        if state is None or not callable(backend) or not state.engine.is_deepcompile_active():
            raise RuntimeError("Stage 2 regions require native DeepCompile initialization")
        lazy_import_flash_attention("flash_attention_2")
        visual, text = model.vlm.model.visual, model.vlm.model.language_model
        expert = model.expert
        expert_forward = type(expert.expert).forward.__wrapped__

        # Use a distinct Dynamo frame for the expert and its cached prefix.
        def expert_region(module, *args, **kwargs):
            return expert_forward(module, *args, **kwargs)

        def compile_region(name, fn):
            return torch.compile(fn, backend=state.backend(name, backend), fullgraph=True, dynamic=True)

        # Keep the region bindings private until DeepSpeed accepts the model.
        state.regions = (
            (visual, "_turbo_stage2_region_dtype", next(visual.parameters()).dtype),
            (visual, "_turbo_stage2_vision_region", compile_region("vision", vision_region)),
            (text, "_turbo_stage2_text_region", compile_region("vlm_text", type(text).forward.__wrapped__)),
            (expert.expert, "_turbo_stage2_text_region", compile_region("expert", expert_region)),
            (text.embed_tokens, "_turbo_stage2_parameter_region",
             compile_region("embedding", torch.nn.Embedding.forward.__wrapped__)),
            (expert.action_out_proj, "_turbo_stage2_parameter_region",
             compile_region("action_out", torch.nn.Linear.forward.__wrapped__)),
        )
        # Module.compile updates this binding in place, unlike torch.compile.
        state.previous_action_in = expert.action_in_proj._compiled_call_impl
        expert.action_in_proj.compile(
            backend=state.backend("action_in", backend), fullgraph=True, dynamic=True)
    return wrapped


@enabled_only
def prepare_wrapper(original, options):
    @wraps(original)
    def wrapped(accelerator, *args, **kwargs):
        import torch
        from deepspeed.runtime.engine import DeepSpeedEngine
        from deepspeed.compile.passes.zero3_compile import CONTRACT

        result = original(accelerator, *args, **kwargs)
        for engine in result if isinstance(result, (tuple, list)) else (result,):
            if not isinstance(engine, DeepSpeedEngine):
                continue
            model = engine.module
            existing = getattr(model, "_turbo_stage2_compile", None)
            if existing is not None:
                if existing.engine is engine and engine.is_deepcompile_active() and engine._deepcompile_native_initialized:
                    continue
                raise RuntimeError("Stage 2 model belongs to a different or inactive DeepCompile engine")
            if engine.zero_optimization_stage() != 3 or model.training_stage != "expert":
                raise ValueError("Stage2 compile requires ZeRO-3 expert training")
            if torch._dynamo.config.suppress_errors:
                raise ValueError("Stage2 compile requires compiler errors to propagate")
            state = _Audit(engine)
            engine.register_compile_pass("alpamayo2_stage2_z3", state.z3_pass, CONTRACT)
            model._turbo_stage2_pending = state
            try:
                engine.compile(backend="inductor", compile_kwargs={"fullgraph": True, "dynamic": True},
                               schedule=[(0, ["alpamayo2_stage2_z3", "prefetch"])])
                if not engine.is_deepcompile_active() or not engine._deepcompile_native_initialized or not state.regions:
                    raise RuntimeError("Stage 2 DeepCompile did not initialize all six regions")
            except BaseException:
                if state.regions is not None:
                    model.expert.action_in_proj._compiled_call_impl = state.previous_action_in
                    state.regions = None
                raise
            finally:
                del model._turbo_stage2_pending
            for module, attr, value in state.regions:
                setattr(module, attr, value)
            state.regions = None
            del state.previous_action_in
            model._turbo_stage2_compile = state
        return result

    return wrapped


def engine_condition(*args, **kwargs):
    engine = args[0] if args else kwargs["self"]
    state = getattr(engine.module, "_turbo_stage2_compile", None)
    return not disabled() and state is not None and state.engine is engine


@enabled_only
def step_wrapper(original, options):
    @wraps(original)
    def wrapped(engine, *args, **kwargs):
        state = engine.module._turbo_stage2_compile
        if not state.coverage_checked:
            state.check_before_step()
        return original(engine, *args, **kwargs)

    return wrapped


@enabled_only
def forward_wrapper(original, options):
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
