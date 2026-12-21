# Copyright (c) Microsoft Corporation.
# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
# Modified by Hygon.

"""Opt-in per-stage schedule cache. Never deserialize tensors or executable code."""

import hashlib
import json
import os
from functools import lru_cache, wraps
from pathlib import Path
from tempfile import NamedTemporaryFile
from weakref import WeakKeyDictionary

from . import PASS_NAME, STAGE

ROOT = "ALPAMAYO2_GRAPH_CACHE_DIR"


# DeepSpeed owns the registered callable. Do not retain the engine or its model.
_settings = WeakKeyDictionary()


def registration_condition(self, pass_name, pass_fn, contract=None):
    return pass_name == PASS_NAME and bool(os.getenv(ROOT))


def registration_wrapper(original, options):
    @wraps(original)
    def wrapped(self, pass_name, pass_fn, contract=None):
        result = original(self, pass_name, pass_fn, contract)
        _settings[pass_fn] = (str(self.zero_offload_optimizer()), str(self.communication_data_type))
        return result
    return wrapped


def pass_condition(*args, **kwargs):
    from deepspeed.compile.passes.prefetch import schedule_prefetch
    passes = kwargs.get("opt_passes")
    return (bool(os.getenv(ROOT)) and bool(passes) and len(passes) == 2
            and passes[1] is schedule_prefetch and passes[0] in _settings)


class _Profiles(dict):
    """Call-local bridge between the original pass ID and the native executor ID."""

    def __init__(self, key, profile, replay):
        super().__init__({key: profile})
        self.key = key
        self.replay = replay


def gather_condition(gm, graph_id, graph_order, profiling_results, *args, **kwargs):
    return isinstance(profiling_results, _Profiles)


def gather_wrapper(original, options):
    @wraps(original)
    def wrapped(gm, graph_id, graph_order, profiling_results, *args, **kwargs):
        # The enclosing ZeRO-3 pass audits both restored and freshly scheduled graphs.
        if profiling_results.replay:
            return gm
        return original(gm, profiling_results.key, graph_order, profiling_results, *args, **kwargs)
    return wrapped


def _digest(data):
    return hashlib.sha256(json.dumps(data, separators=(",", ":"), default=str).encode()).hexdigest()


@lru_cache(None)
def _versions():
    from importlib.metadata import version
    from deepspeed.compile import backend, fx, list_schedule
    from deepspeed.compile.passes import prefetch, zero3_compile
    files = (backend, fx, list_schedule, prefetch, zero3_compile)
    return [version("torch"), version("deepspeed"), *(
        hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in files)]


def _meta(x):
    import torch
    if isinstance(x, torch.Tensor):
        return (x.dtype, x.device, x.size(), x.stride(), x.storage_offset(), x.requires_grad)
    return (type(x).__name__, str(x))


def _plan(graph):
    import torch
    order, prefetch = [], []
    for i, n in enumerate(graph.nodes):
        if n.target == torch.ops.dc.prefetch_params_fused.default:
            prefetch.append([i, [p.name for p in n.args[1]], list(n.args[2])])
        elif n.target != torch.ops.dc.end_backward.default:
            order.append(n.name)
    return [order, prefetch]


def _replay(graph, key, manager, indices, bwd, release, plan):
    import torch
    from deepspeed.compile.list_schedule import make_graph_from_schedule
    from deepspeed.compile.passes import zero3_compile as z3
    # Copy nodes (not tensor storage) so a rejected plan leaves the input graph intact.
    graph = make_graph_from_schedule(list(graph.nodes))
    if bwd:
        graph = z3.add_gather_and_reduce(key, graph, manager, *manager.get_bwd_mapping(graph))
    else:
        graph = z3.add_gather_and_release(key, graph, manager, z3.get_param_nodes(graph, indices))
        for n in graph.nodes:
            if n.name in manager.ds_ids and "val" in n.meta:
                v = n.meta["val"]
                n.meta["val"] = torch.empty([0], device=v.device, dtype=v.dtype)

    order, prefetch = plan
    nodes = {n.name: n for n in graph.nodes}
    if len(order) != len(nodes) or set(order) != nodes.keys():
        raise ValueError("ZeRO-3 node set changed")
    graph = make_graph_from_schedule([nodes[name] for name in order])
    if bwd:
        z3.add_end_backward(graph, key, release)
        z3.replace_reduce_outputs_with_none(graph)

    nodes = {n.name: n for n in graph.nodes}
    seq = list(nodes.values())
    for index, names, ids in prefetch:
        if not names or [manager.ds_ids[name] for name in names] != ids:
            raise ValueError("prefetch parameter binding changed")
        with graph.inserting_before(seq[index]):
            n = graph.call_function(torch.ops.dc.prefetch_params_fused.default,
                                    (key, [nodes[name] for name in names], ids))
        seq.insert(index, n)
    graph.lint()
    return graph


def _agree(token, group, device):
    import torch
    import torch.distributed as dist
    from torch._subclasses.fake_tensor import unset_fake_temporarily
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return bool(token)
    with unset_fake_temporarily():
        pair = torch.tensor([token, -token], device=device, dtype=torch.int64)
        dist.all_reduce(pair, op=dist.ReduceOp.MIN, group=group)
        low, neg_high = pair.tolist()
        return low > 0 and low == -neg_high


def _load(path, signature, available):
    try:
        entry = json.loads(path.read_text())
        body = entry["body"]
        if _digest([signature, body]) != entry["digest"]:
            return None
        if body["required"] <= available:
            return body
    except FileNotFoundError:
        return None
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Stage{STAGE} cache unreadable {path}: {exc}", flush=True)
        return None


def _save(path, signature, body):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            json.dump(dict(body=body, digest=_digest([signature, body])), f)
        os.replace(f.name, path)
    except OSError as exc:
        print(f"Stage{STAGE} cache write failed {path}: {exc}", flush=True)


def pass_wrapper(original, options):
    @wraps(original)
    def wrapped(**kw):
        import torch
        import torch.distributed as dist
        from deepspeed.compile.passes import zero3_compile as z3
        first, prefetch = kw["opt_passes"]
        gid, gm, bwd = kw["graph_id"], kw["gm"], kw["bwd"]
        profile, manager = kw["profiling_results"][gid], kw["param_manager"][gid]
        group = kw.get("process_group")
        rank = dist.get_rank(group) if dist.is_initialized() else 0
        world = dist.get_world_size(group) if dist.is_initialized() else 1
        config = _settings[first]
        phase = "bwd" if bwd else "fwd"
        release = bwd and z3.should_release_reduce_buckets(kw["graph_order"], gid)
        indices = profile.param_indices
        # Parameter bindings identify a region without knowing the model's module names.
        # Count only matching frames so changes in other regions do not shift this ID.
        region = _digest(indices)[:16]
        if not bwd:
            slot = sum(p.param_indices == indices for p in kw["profiling_results"].values())
            profile.turbo_id = (1 << 62) | int(_digest([region, slot, indices])[:15], 16)
        key = profile.turbo_id
        inputs = kw["create_inputs_fn"]()
        device = next((v.device for v in inputs if isinstance(v, torch.Tensor) and v.is_cuda),
                      torch.device("cpu"))
        hardware, available, allocated = "cpu", 2**62, 0
        if device.type == "cuda":
            prop = torch.cuda.get_device_properties(device)
            free, total = torch.cuda.mem_get_info(device)
            allocated = torch.cuda.memory_allocated(device)
            available = free + torch.cuda.memory_reserved(device) - allocated - total // 10
            hardware = (prop.name, getattr(prop, "gcnArchName", None), total, torch.version.hip)
        signature = _digest([1, _versions(), key, region, phase, indices, release, rank, world,
                             config, hardware, kw["mem_budget"], [_meta(v) for v in inputs],
                             gm.graph.python_code("self").src])
        path = Path(os.environ[ROOT]) / region / phase / f"{signature}.json"
        entry = _load(path, signature, available)
        token = 0
        if entry:
            try:
                graph = _replay(gm.graph, key, manager, indices, bwd, release, entry["plan"])
                if _digest(graph.python_code("self").src) == entry["result"]:
                    token = int(_digest([key, phase, release, entry["plan"]])[:15], 16)
            except (KeyError, IndexError, ValueError, TypeError, RuntimeError) as exc:
                print(f"Stage{STAGE} cache rejected {region}/{phase}: {exc}", flush=True)
        hit = _agree(token, group, device)
        if rank == 0:
            print(f"Stage{STAGE} schedule {region}/{phase} {'HIT' if hit else 'MISS'}", flush=True)
        profiles = _Profiles(key, profile, hit)
        managers = {key: manager}
        order = [(key if g == gid else g, need) for g, need in kw["graph_order"]]

        def audited_pass(gm, native_id, *args):
            # Preserve the ID under which the original pass tracks gradient coverage.
            return first(gm, gid, *args)

        if hit:
            if not bwd:
                z3.get_deepcompile_handle().register_graph_z3(key, [v[1] for v in indices])
            gm.graph = graph
            first(gm, gid, order, profiles, kw["create_inputs_fn"], kw["mem_budget"], managers, bwd)
            gm.recompile()
            setattr(profile, phase + "_graph", graph)
            setattr(profile, phase + "_mem_complete", False)
            return
        kw.update(graph_id=key, profiling_results=profiles, param_manager=managers,
                  graph_order=order, opt_passes=[audited_pass, prefetch])
        original(**kw)
        if getattr(profile, phase + "_mem_complete") and not z3.is_profile_incomplete(gm.graph):
            mem = getattr(profile, phase + "_mem")
            if mem:
                peak = max(m[3] for m in mem)
                _save(path, signature, dict(plan=_plan(gm.graph), required=max(0, peak - allocated),
                                            result=_digest(gm.graph.python_code("self").src)))
    return wrapped
