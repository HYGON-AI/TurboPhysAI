# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: BSD-3-Clause

"""Match the DeepSpeed methods used by each ZeRO-1 patch to tested implementations."""

import hashlib
import inspect
import textwrap

from turbo_physai import CompatibilityResult

# Columns identify the reference implementations, independently of package metadata.
REFERENCE_RELEASES = ("0.18.4", "0.19.2")
_METHOD_HASHES = {
    "average_tensor": ("5f318f8e84d55a24", "5f318f8e84d55a24"),
    "reduce_independent_p_g_buckets_and_remove_grads": ("97c4bf2cacb33844", "b80eac0169efcd92"),
    "independent_gradient_partition_epilogue": ("f4b2457a79f6af46", "177bf3c28362c2ea"),
    "reduce_ipg_grads": ("58fdaae0722d0569", "c5f6908919419cd1"),
    "setup_buckets": ("095880e3f6e183f7", "095880e3f6e183f7"),
    "IPGBucket.clear": ("b45d74a34ac40128", "1940432b8d4ef787"),
    "allreduce_and_scatter": ("76e1b43be7e044c1", "76e1b43be7e044c1"),
    "allreduce_bucket": ("3dea2a7c0219d9af", "3dea2a7c0219d9af"),
    "allreduce_and_copy_with_multiple_ranks": ("93fb3d24574335cb", "c2c29c0d6167925d"),
    "step": ("14379a2a89593912", "41bf62b65cb9e80d"),
    "all_gather_dp_groups": ("87c5e3c4215b8194", "87c5e3c4215b8194"),
    "_update_model_bit16_weights": ("40953e57030e0ab0", "40953e57030e0ab0"),
    "__init__": ("41c8a700baa35fee", "f2a6a3803add60e9"),
    "gradient_reduction_w_predivide": ("60dade97a7e8419f", "60dade97a7e8419f"),
    "has_overflow": ("53a5fc9ff81a8853", "53a5fc9ff81a8853"),
    "state_dict": ("0d4dd9a87ac19a6c", "ad1a336a89f3926e"),
    "load_state_dict": ("251b84273661dd6d", "251b84273661dd6d"),
    "DeepSpeedEngine.save_checkpoint": ("c9424ebd77d2fb55", "c9424ebd77d2fb55"),
    "DeepSpeedEngine.load_checkpoint": ("0a9187de6c45579d", "0a9187de6c45579d"),
}

_GROUP_METHODS = {
    "loopwam.zero1_grad_overlap": (
        "average_tensor",
        "reduce_independent_p_g_buckets_and_remove_grads",
        "independent_gradient_partition_epilogue",
        "reduce_ipg_grads",
        "setup_buckets",
        "IPGBucket.clear",
    ),
    "loopwam.zero1_grad_pack": (
        "allreduce_and_scatter",
        "allreduce_bucket",
        "allreduce_and_copy_with_multiple_ranks",
    ),
    "loopwam.zero1_deferred_gather": (
        "step",
        "all_gather_dp_groups",
        "_update_model_bit16_weights",
        "__init__",
    ),
    "loopwam.zero1_node_sharding": (
        "__init__",
        "average_tensor",
        "allreduce_and_copy_with_multiple_ranks",
        "gradient_reduction_w_predivide",
        "has_overflow",
        "state_dict",
        "load_state_dict",
        "DeepSpeedEngine.save_checkpoint",
        "DeepSpeedEngine.load_checkpoint",
    ),
}


def _method(cls, name):
    if name == "all_gather_dp_groups":
        return cls.step.__globals__[name]
    if name == "IPGBucket.clear":
        return inspect.getmodule(cls).IPGBucket.clear
    if name.startswith("DeepSpeedEngine."):
        from deepspeed.runtime.engine import DeepSpeedEngine
        return getattr(DeepSpeedEngine, name.split(".")[1])
    return getattr(cls, name)


def match_source_profile(group_id, cls):
    names = _GROUP_METHODS[group_id]
    if group_id == "loopwam.zero1_grad_pack":
        # Packing is installed inside overlap's average_tensor replacement.
        names = _GROUP_METHODS["loopwam.zero1_grad_overlap"] + names
    candidates = list(range(len(REFERENCE_RELEASES)))
    for name in names:
        method = _method(cls, name)
        source = textwrap.dedent(inspect.getsource(method))
        digest = hashlib.sha256(source.encode()).hexdigest()[:16]
        candidates = [i for i in candidates if digest == _METHOD_HASHES[name][i]]
        if not candidates:
            raise ValueError(f"No matching source profile for {group_id} at {name} ({digest})")
    return REFERENCE_RELEASES[candidates[0]]


def check_deepspeed_sources(context):
    actual = {"package_version": context.package_version("deepspeed")}
    try:
        from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer
        actual["source_profile"] = match_source_profile(context.group_id, DeepSpeedZeroOptimizer)
    except (ImportError, AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        return CompatibilityResult(False, expected=REFERENCE_RELEASES, actual=actual, reason=str(error))
    return CompatibilityResult(True, expected=REFERENCE_RELEASES, actual=actual,
                               reason="DeepSpeed method sources match a tested implementation")
