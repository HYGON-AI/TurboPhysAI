# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Stage 1 DeepCompile with HCU parameter shards and optional CPU Adam offload."""

import copy
import os
import re
from functools import wraps


def disabled():
    return os.environ.get("TURBO_PHYSAI_DISABLE_TORCH_COMPILE") == "1"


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


def validate_engine(engine):
    import torch
    model = engine.module
    if model.training_stage != "vlm" or engine.zero_optimization_stage() != 3:
        raise ValueError("Stage 1 VLM training requires ZeRO-3")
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


def cpu_offload_condition(*args, **kwargs):
    # DeepSpeed resolves the offload config before creating gradient partitions.
    optimizer = args[0] if args else kwargs["self"]
    return not disabled() and optimizer.offload_optimizer


@enabled_only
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


@enabled_only
def offload_norm_groups_wrapper(original, options):
    @wraps(original)
    def wrapped(optimizer):
        return [optimizer.get_grad_norm_direct(optimizer.averaged_gradients[i], group)
                for i, group in enumerate(optimizer.fp16_groups)]
    return wrapped


@enabled_only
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


@enabled_only
def offload_unscale_clip_wrapper(original, options):
    @wraps(original)
    def wrapped(optimizer, sub_group_id, total_norm):
        return original(optimizer, sub_group_id, total_norm.cpu())
    return wrapped


class CompileState:
    """Audit only executed graph segments before the first update."""
    def __init__(self, engine):
        self.engine = engine
        self.expected = {p.ds_id for p in engine.module.parameters() if p.requires_grad}
        self.graph_labels = {}
        self.executed = set()
        self.coverage_checked = self.schedule_started = False

    def backend(self, name, native_backend):
        def audited(gm, inputs):
            import torch
            key = id(gm.graph)
            params = {p.ds_id for p in inputs if hasattr(p, "ds_id") and p.requires_grad}
            blocks = sum("tag_activation_checkpoint" in str(n.target) for n in gm.graph.nodes)
            self.graph_labels[key] = name, params, blocks, set()
            with torch._inductor.config.patch(emulate_precision_casts=True):
                compiled = native_backend(gm, inputs)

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
        elif params and not any(str(n.target).startswith("dc.allgather_param") for n in nodes):
            raise RuntimeError(f"{name} has no native parameter gather")
        return result

    def check_before_step(self):
        regions = set()
        covered = set()
        blocks = {"encoder": 0, "qwen": 0}
        for graph_id in self.executed:
            name, params, count, reduced = self.graph_labels[graph_id]
            regions.add(name)
            covered.update(params & reduced)
            if name in blocks:
                blocks[name] += count
        model = self.engine.module.vlm.model
        expected_blocks = {
            "encoder": sum(bool(block.gradient_checkpointing) for block in model.visual.blocks),
            "qwen": sum(bool(block.gradient_checkpointing) for block in model.language_model.layers),
        }
        if blocks != expected_blocks:
            raise RuntimeError(f"checkpoint coverage incomplete: {blocks}")
        missing = self.expected - covered
        if missing or regions != {"embedding", "encoder", "qwen", "lm_head"}:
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
                raise ValueError(f"Stage1 compile does not support compile.{key}")
        if compile_config.get("passes") not in (None, ["z3"]):
            raise ValueError("module compile requires only the native z3 pass")
        compile_config.update(deepcompile=True, passes=["z3"])
        return original(obj, config, *args, **kwargs)
    return wrapped


@enabled_only
def static_parameter_policy_wrapper(original, options):
    @wraps(original)
    def wrapped(compile_kwargs):
        release = original(compile_kwargs)
        import torch
        # Keep logical parameter shapes static; tensor inputs remain dynamic.
        torch._dynamo.config.force_parameter_static_shapes = True
        torch._dynamo.config.force_nn_module_property_static_shapes = True
        return release
    return wrapped


def embedding_region(model, input):
    import torch
    return torch.nn.functional.embedding(input, model.weight, model.padding_idx, model.max_norm,
                                         model.norm_type, model.scale_grad_by_freq, model.sparse)


@enabled_only
def root_compile_wrapper(original, options):
    @wraps(original)
    def wrapped(model, *args, backend=None, **kwargs):
        state = getattr(model, "_alpamayo_compile_state", None)
        if state is None or not callable(backend) or not state.engine.is_deepcompile_active():
            raise RuntimeError("module regions must be initialized by native DeepCompile engine.compile()")
        import torch
        from .compile_prepare import vision_region
        from transformers.modeling_flash_attention_utils import lazy_import_flash_attention

        lazy_import_flash_attention("flash_attention_2")

        visual, text = model.vlm.model.visual, model.vlm.model.language_model
        embedding, head = text.embed_tokens, model.vlm.lm_head
        regions = [
            ("encoder", visual, vision_region), ("qwen", text, type(text).forward.__wrapped__),
            ("embedding", embedding, embedding_region),
            ("lm_head", head, torch.nn.Linear.forward.__wrapped__),
        ]
        # Exclude the separately compiled embedding from the text owner.
        owners = [p.ds_id for name, module, _ in regions for key, p in module.named_parameters()
                  if p.requires_grad and not (name == "qwen" and key.startswith("embed_tokens."))]
        if set(owners) != state.expected or len(owners) != len(state.expected):
            raise ValueError("each trainable parameter must have exactly one region")
        dynamic = options.get("dynamic", True)
        if not isinstance(dynamic, bool):
            raise ValueError("module compile dynamic must be boolean")
        for name, module, fn in regions:
            compiled = torch.compile(fn, backend=state.backend(name, backend), fullgraph=True, dynamic=dynamic)
            if name in ("encoder", "qwen"):
                module._alpamayo_compiled_region = compiled
                module._alpamayo_region_dtype = next(module.parameters()).dtype
            else:
                module._alpamayo_compiled_parameter_region = compiled
    return wrapped


@enabled_only
def accelerator_prepare_wrapper(original, options):
    @wraps(original)
    def wrapped(accelerator, *args, **kwargs):
        result = original(accelerator, *args, **kwargs)
        candidates = result if isinstance(result, (tuple, list)) else (result,)
        for engine in candidates:
            if not hasattr(engine, "zero_optimization_stage") or not hasattr(engine, "module"):
                continue
            if getattr(engine.module, "_alpamayo_compile_state", None) is not None:
                continue
            validate_engine(engine)
            from deepspeed.compile.passes.zero3_compile import CONTRACT
            state = CompileState(engine)
            engine.module._alpamayo_compile_state = state
            engine.register_compile_pass("alpamayo2_stage1_z3", state.zero3_pass, CONTRACT)
            engine.compile(backend="inductor", compile_kwargs={"fullgraph": True, "dynamic": options.get("dynamic", True)},
                schedule=[(0, ["alpamayo2_stage1_z3", "prefetch"])])
            if not engine.is_deepcompile_active() or not getattr(engine, "_deepcompile_native_initialized", False):
                raise RuntimeError("native DeepCompile initialization fell back to ordinary torch.compile")
        return result
    return wrapped


def engine_condition(*args, **kwargs):
    engine = args[0] if args else kwargs["self"]
    return not disabled() and hasattr(engine.module, "_alpamayo_compile_state")


@enabled_only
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


@enabled_only
def engine_step_wrapper(original, options):
    @wraps(original)
    def wrapped(engine, *args, **kwargs):
        state = engine.module._alpamayo_compile_state
        if not state.coverage_checked:
            state.check_before_step()
        return original(engine, *args, **kwargs)
    return wrapped
