# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""DeepCompile region ownership and native ZeRO-3 scheduling for VLM and expert training."""

import copy
import os
import re
from functools import wraps

from . import IS_STAGE1, PASS_NAME, STAGE, TRAINING_STAGE, stage1_condition


def disabled():
    return os.environ.get("TURBO_PHYSAI_DISABLE_TORCH_COMPILE") == "1"


def enabled_only(factory):
    """The compile switch is fixed at installation of this optimization group."""
    @wraps(factory)
    def install(original, options):
        return original if disabled() else factory(original, options)
    return install


if IS_STAGE1:
    def _codegen_active():
        from .compile_compat import active
        return active()
else:
    def _codegen_active():
        return not disabled()


def reduction_codegen_condition(*args, **kwargs):
    import torch
    from torch._inductor.virtualized import V

    return _codegen_active() and bool(torch.version.hip) and V.graph.get_current_device_or_throw().type == "cuda"


_REDUCTION_LOOP = re.compile(
    r"(?m)^([ \t]*for r(?:\d+_)?offset in tl\.range\([^\n]*,\s*num_stages\s*=\s*)2(\):)$"
)


_STAGE2_LOOP = re.compile(
    r"(?m)^([ \t]*for \w+ in tl\.range\([^\n]*, num_stages = )2(\):)$"
)


def reduction_codegen_wrapper(original, options):
    loop = _REDUCTION_LOOP if IS_STAGE1 else _STAGE2_LOOP

    @wraps(original)
    def wrapped(kernel, *args, **kwargs):
        source = original(kernel, *args, **kwargs)
        return loop.sub(r"\g<1>1\2", source)
    return wrapped


def validate_engine(engine):
    import torch
    model = engine.module
    if model.training_stage != TRAINING_STAGE or engine.zero_optimization_stage() != 3:
        raise ValueError(f"Stage {STAGE} requires ZeRO-3 and training_stage={TRAINING_STAGE}")
    if not IS_STAGE1:
        if torch._dynamo.config.suppress_errors:
            raise ValueError("Stage 2 compile requires compiler errors to propagate")
        return
    if getattr(engine.zero_offload_param(), "device", None) not in ("none", None):
        raise ValueError("parameter shards must stay on the HCU")
    if engine.is_compiled or not engine.is_deepcompile_enabled() or torch._dynamo.config.suppress_errors:
        raise RuntimeError("expected native DeepCompile without prior compile or error suppression")
    visual, text = model.vlm.model.visual, model.vlm.model.language_model
    if any(m.config._attn_implementation != "flash_attention_2" for m in (visual, text)):
        raise ValueError("Stage 1 requires FA2")
    for block in (*visual.blocks, *text.layers):
        if not block.gradient_checkpointing:
            continue
        opts = block._gradient_checkpointing_func.keywords
        if opts.get("use_reentrant") is not False or opts.get("preserve_rng_state", True) is not True:
            raise ValueError("expected non-reentrant checkpointing with RNG preservation")


@stage1_condition
def cpu_offload_condition(*args, **kwargs):
    # DeepSpeed resolves the offload config before creating gradient partitions.
    optimizer = args[0] if args else kwargs["self"]
    return not disabled() and optimizer.offload_optimizer


def offload_setup_wrapper(original, options):
    @wraps(original)
    def wrapped(optimizer):
        if optimizer.swap_optimizer or optimizer.partial_offload != 1.0:
            raise ValueError("Stage 1 compiled optimizer offload requires CPU with ratio=1")
        original(optimizer)
        import torch
        from deepspeed.accelerator import get_accelerator
        accelerator = get_accelerator()
        old_pool = optimizer.grad_partitions_flat_buffer
        # Native ReduceScatter writes into this buffer; CPU Adam receives its
        # subgroup's FP32 copy only after native backward has completed.
        pool = torch.zeros_like(old_pool, device=accelerator.current_device_name())
        optimizer.grad_partitions_flat_buffer = pool
        partitions = optimizer._DeepSpeedZeroOptimizer_Stage3__param_id_to_grad_partition
        partitions.clear()
        offset = 0
        for group in optimizer.fp16_groups:
            for param in group:
                size = param.partition_numel()
                partitions[param.ds_id] = pool.narrow(0, offset, size)
                offset += size
        if optimizer.offload_optimizer_pin_memory:
            accelerator.unpin_memory(old_pool)
    return wrapped


def offload_norm_groups_wrapper(original, options):
    @wraps(original)
    def wrapped(optimizer):
        return [optimizer.get_grad_norm_direct(optimizer.averaged_gradients[i], group)
                for i, group in enumerate(optimizer.fp16_groups)]
    return wrapped


def offload_prepare_sub_group_wrapper(original, options):
    @wraps(original)
    def wrapped(optimizer, sub_group_id, timer_names):
        master = optimizer.fp32_partitioned_groups_flat[sub_group_id]
        # Keep DeepSpeed's pinned CPU gradient buffer. The blocking copy
        # also ensures CPU Adam cannot read an incomplete device transfer.
        master.grad.copy_(optimizer.flatten(optimizer.averaged_gradients[sub_group_id]))
        optimizer.zero_grad(set_to_none=True)
        optimizer.averaged_gradients[sub_group_id] = None
    return wrapped


def offload_unscale_clip_wrapper(original, options):
    @wraps(original)
    def wrapped(optimizer, sub_group_id, total_norm):
        return original(optimizer, sub_group_id, total_norm.cpu())
    return wrapped


def _region_cache_tag(name):
    from torch.compiler import config

    if name not in ("qwen", "lm_head"):
        return config.cache_key_tag
    # AOTAutograd can load a graph before DeepSpeed runs its FX rewrites.
    from deepspeed.compile import inductor

    hooks = (inductor._patch_deepcompile_aot_kwargs,)
    if name == "qwen":
        hooks += (inductor.patch_compiler,)
    rewrites = tuple(getattr(fn, "__turbo_physai_runtime_condition__", None) for fn in hooks)
    return f"{config.cache_key_tag}|alpamayo2:{name}:{rewrites}"


class CompileState:
    """Audit only executed graph segments before the first update."""
    def __init__(self, engine):
        self.engine = engine
        self.expected = {p.ds_id for p in engine.module.parameters() if p.requires_grad}
        self.frozen = set()
        self.inductor_settings = {"emulate_precision_casts": True}
        if not IS_STAGE1:
            self.frozen = {p.ds_id for p in engine.module.vlm.model.parameters()}
            self.inductor_settings["triton.cudagraphs"] = False
        self.graph_labels = {}
        self.executed = set()
        self.regions = {}
        self.coverage_checked = self.schedule_started = False

    def backend(self, name, native_backend):
        def audited(gm, inputs):
            import torch
            key = id(gm.graph)
            if IS_STAGE1:
                params = {p.ds_id for p in inputs if hasattr(p, "ds_id") and p.requires_grad}
            else:
                params = {p.ds_id for p in inputs if hasattr(p, "ds_id")}
            blocks = sum("tag_activation_checkpoint" in str(n.target) for n in gm.graph.nodes)
            self.graph_labels[key] = name, params, blocks, set()
            with (torch._inductor.config.patch(**self.inductor_settings),
                  torch.compiler.config.patch(cache_key_tag=_region_cache_tag(name))):
                compiled = native_backend(gm, inputs)
            if self.coverage_checked:
                return compiled

            @wraps(compiled)
            def run(*args, **kwargs):
                if not self.coverage_checked:
                    self.executed.add(key)
                return compiled(*args, **kwargs)
            return run
        return audited

    def zero3_pass(self, gm, graph_id, graph_order, profiling_results,
                   create_inputs_fn, mem_budget, param_manager, bwd):
        from deepspeed.compile.passes.zero3_compile import add_z3_gather_release
        result = add_z3_gather_release(gm, graph_id, graph_order, profiling_results,
                                      create_inputs_fn, mem_budget, param_manager, bwd)
        name, params, _, reduced = self.graph_labels[graph_id]
        nodes = (gm if result is None else result).graph.nodes
        if bwd:
            reduced.update(int(n.args[-1]) for n in nodes if str(n.target).startswith("dc.reduce_grad"))
        elif (params or not IS_STAGE1) and not any(str(n.target).startswith("dc.allgather_param") for n in nodes):
            raise RuntimeError(f"{name} has no native parameter gather")
        return result

    def check_before_step(self):
        regions = set()
        captured, reduced_params = set(), set()
        blocks = {"encoder": 0, "qwen": 0}
        for graph_id in self.executed:
            name, params, count, reduced = self.graph_labels[graph_id]
            regions.add(name)
            captured.update(params)
            reduced_params.update(params & reduced if IS_STAGE1 else reduced)
            if name in blocks:
                blocks[name] += count
        if IS_STAGE1:
            model = self.engine.module.vlm.model
            expected_blocks = {
                "encoder": sum(bool(block.gradient_checkpointing) for block in model.visual.blocks),
                "qwen": sum(bool(block.gradient_checkpointing) for block in model.language_model.layers),
            }
            if blocks != expected_blocks:
                raise RuntimeError(f"checkpoint coverage incomplete: {blocks}")
            expected_regions = {"embedding", "encoder", "qwen", "lm_head"}
        else:
            expected_regions = {"vision", "embedding", "vlm_text", "action_in", "expert", "action_out"}
        missing = ((self.expected | self.frozen) - captured) | (self.expected - reduced_params)
        if missing or regions != expected_regions:
            raise RuntimeError(f"missing captured or reduced parameters: {sorted(missing)[:10]}, regions={regions}")
        self.coverage_checked = True


@enabled_only
def deepspeed_config_wrapper(original, options):
    @wraps(original)
    def wrapped(obj, config, *args, **kwargs):
        if not isinstance(config, dict):
            raise ValueError("module compile expects the Trainer-provided DeepSpeed config dictionary")
        config = copy.deepcopy(config)
        compile_config = config.setdefault("compile", {})
        for key in ("offload_activation", "offload_parameters", "offload_opt_states", "free_activation", "symmetric_memory"):
            if compile_config.get(key):
                raise ValueError(f"Alpamayo 2 compile does not support compile.{key}")
        if compile_config.get("passes") not in (None, ["z3"]):
            raise ValueError("module compile requires only the native z3 pass")
        compile_config.update(deepcompile=True, passes=["z3"])
        return original(obj, config, *args, **kwargs)
    return wrapped


def embedding_region(model, input):
    import torch
    return torch.nn.functional.embedding(input, model.weight, model.padding_idx, model.max_norm,
                                         model.norm_type, model.scale_grad_by_freq, model.sparse)


@enabled_only
def root_compile_wrapper(original, options):
    @wraps(original)
    def wrapped(model, *args, backend=None, **kwargs):
        state = getattr(model, "_alpamayo_pending_compile", None)
        if state is None or not callable(backend) or not state.engine.is_deepcompile_active():
            raise RuntimeError("module regions must be initialized by native DeepCompile engine.compile()")
        import torch
        from .compile_prepare import bind_stage2_text, vision_region
        from transformers.modeling_flash_attention_utils import lazy_import_flash_attention

        lazy_import_flash_attention("flash_attention_2")

        visual, text = model.vlm.model.visual, model.vlm.model.language_model
        if IS_STAGE1:
            regions = [
                ("encoder", visual, vision_region),
                ("qwen", text, type(text).forward.__wrapped__),
                ("embedding", text.embed_tokens, embedding_region),
                ("lm_head", model.vlm.lm_head, torch.nn.Linear.forward.__wrapped__),
            ]
            # The embedding belongs to its own graph, not the text graph.
            owners = [p.ds_id for name, module, _ in regions for key, p in module.named_parameters()
                      if p.requires_grad and not (name == "qwen" and key.startswith("embed_tokens."))]
            if set(owners) != state.expected or len(owners) != len(state.expected):
                raise ValueError("each trainable parameter must have exactly one region")
        else:
            expert = model.expert
            expert_forward = type(expert.expert).forward.__wrapped__

            # Give the SDPA expert a separate Dynamo frame from the frozen VLM.
            def expert_region(module, *args, **kwargs):
                return expert_forward(module, *args, **kwargs)

            regions = [
                ("vision", visual, vision_region),
                ("vlm_text", text, type(text).forward.__wrapped__),
                ("expert", expert.expert, expert_region),
                ("embedding", text.embed_tokens, torch.nn.Embedding.forward.__wrapped__),
                ("action_out", expert.action_out_proj, torch.nn.Linear.forward.__wrapped__),
            ]
        state.regions = {
            name: (module, torch.compile(fn, backend=state.backend(name, backend),
                                         fullgraph=True, dynamic=kwargs["dynamic"]))
            for name, module, fn in regions
        }
        if not IS_STAGE1:
            # Bind FA2 and SDPA input handling before publishing the two text regions.
            for name in ("vlm_text", "expert"):
                module, compiled = state.regions[name]
                state.regions[name] = (module, bind_stage2_text(module, compiled, options))
            # Module.compile updates the binding in place.
            expert.action_in_proj.compile(backend=state.backend("action_in", backend),
                                          fullgraph=True, dynamic=kwargs["dynamic"])
    return wrapped


def _prepare_engine(engine, dynamic):
    from deepspeed.compile.passes.zero3_compile import CONTRACT

    model = engine.module
    existing = getattr(model, "_alpamayo_compile_state", None)
    if existing is not None:
        if existing.engine is engine and engine.is_deepcompile_active() and engine._deepcompile_native_initialized:
            return
        raise RuntimeError("model already belongs to a different or inactive DeepCompile engine")
    validate_engine(engine)
    state = CompileState(engine)
    engine.register_compile_pass(PASS_NAME, state.zero3_pass, CONTRACT)
    if not IS_STAGE1:
        action_in = model.expert.action_in_proj
        previous = action_in._compiled_call_impl
    model._alpamayo_pending_compile = state
    try:
        engine.compile(backend="inductor", compile_kwargs={"fullgraph": True, "dynamic": dynamic},
                       schedule=[(0, [PASS_NAME, "prefetch"])])
        if not engine.is_deepcompile_active() or not getattr(engine, "_deepcompile_native_initialized", False):
            raise RuntimeError("native DeepCompile initialization fell back to ordinary torch.compile")
        if not state.regions:
            raise RuntimeError(f"DeepCompile did not build the Stage {STAGE} regions")
    except BaseException:
        if not IS_STAGE1:
            action_in._compiled_call_impl = previous
        raise
    finally:
        del model._alpamayo_pending_compile
    visual = model.vlm.model.visual
    visual._alpamayo_region_dtype = next(visual.parameters()).dtype
    for name, (module, compiled) in state.regions.items():
        if name in ("encoder", "qwen", "vision", "vlm_text", "expert"):
            module._alpamayo_compiled_region = compiled
        else:
            module._alpamayo_compiled_parameter_region = compiled
    state.regions.clear()
    model._alpamayo_compile_state = state


@enabled_only
def accelerator_prepare_wrapper(original, options):
    dynamic = options.get("dynamic", True)
    if not isinstance(dynamic, bool):
        raise ValueError("module compile dynamic must be boolean")

    @wraps(original)
    def wrapped(accelerator, *args, **kwargs):
        result = original(accelerator, *args, **kwargs)
        candidates = result if isinstance(result, (tuple, list)) else (result,)
        engines = [obj for obj in candidates if hasattr(obj, "zero_optimization_stage") and hasattr(obj, "module")]
        # Accelerate also prepares stand-alone dataloaders without an engine.
        for obj in args:
            if getattr(obj, "training_stage", None) == TRAINING_STAGE and not any(e.module is obj for e in engines):
                raise RuntimeError("Accelerate did not return a DeepSpeed engine for the Alpamayo 2 model")
        for engine in engines:
            _prepare_engine(engine, dynamic)
        return result
    return wrapped


def engine_condition(*args, **kwargs):
    engine = args[0] if args else kwargs["self"]
    state = getattr(engine.module, "_alpamayo_compile_state", None)
    return not disabled() and state is not None and state.engine is engine


def engine_forward_wrapper(original, options):
    @wraps(original)
    def wrapped(engine, *args, **kwargs):
        state = engine.module._alpamayo_compile_state
        if not state.schedule_started:
            from deepspeed.compile.backend import init_schedule
            from deepspeed.compile.passes.prefetch import schedule_prefetch
            # Checkpoint loading restores global_steps after Accelerator.prepare.
            init_schedule([(engine.global_steps, [state.zero3_pass, schedule_prefetch])])
            state.schedule_started = True
        return original(engine, *args, **kwargs)
    return wrapped


def engine_step_wrapper(original, options):
    @wraps(original)
    def wrapped(engine, *args, **kwargs):
        state = engine.module._alpamayo_compile_state
        if not state.coverage_checked:
            state.check_before_step()
        return original(engine, *args, **kwargs)
    return wrapped
