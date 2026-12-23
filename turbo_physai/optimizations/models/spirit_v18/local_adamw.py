"""Run fused AdamW on the aligned local shards of FSDP2 parameters."""

import torch
from torch.distributed.tensor import DTensor, Shard


class LocalShardAdamW(torch.optim.AdamW):
    """Keep DTensor parameters and state, unwrapping only Adam's per-step lists."""

    def _init_group(
        self, group, params_with_grad, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps
    ):
        has_complex = super()._init_group(
            group, params_with_grad, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs, state_steps
        )
        if not params_with_grad or not group["fused"] or has_complex:
            return has_complex

        # FSDP2 here uses a single data-parallel mesh and shards along dim 0.
        # Leave the whole group to DTensor dispatch if redistribution may be needed.
        first = params_with_grad[0]
        if not isinstance(first, DTensor):
            return has_complex
        mesh = first.device_mesh
        layout = (Shard(0),)
        lists = [params_with_grad, grads, exp_avgs, exp_avg_sqs]
        if group["amsgrad"]:
            lists.append(max_exp_avg_sqs)

        # Adam.step runs under no_grad. to_local() shares storage, so the fused
        # in-place update also updates the original parameters and moments.
        local_lists = []
        for tensors in lists:
            local = []
            for i, tensor in enumerate(tensors):
                if (
                    not isinstance(tensor, DTensor)
                    or tensor.device_mesh is not mesh
                    or tensor.placements != layout
                    or tensor.shape != params_with_grad[i].shape
                ):
                    return has_complex
                shard = tensor.to_local()
                # Defer async collectives and other tensor subclasses to PyTorch.
                if type(shard) is not torch.Tensor:
                    return has_complex
                if local_lists and shard.shape != local_lists[0][i].shape:
                    return has_complex
                local.append(shard)
            local_lists.append(local)

        # Step counters are already ordinary scalar tensors. Never cache gradients
        # across steps: zero_grad(set_to_none=True) replaces them on each backward.
        for tensors, local in zip(lists, local_lists, strict=True):
            tensors[:] = local
        return has_complex


def use_fsdp2(policy, args, *, fsdp2):
    return fsdp2


def make_optimizer(policy, args, *, fsdp2):
    """Build Spirit's FSDP2 optimizer and learning rate scheduler."""
    rates = {"expert": args.lr, "backbone": args.lr_backbone, "other": args.lr_other or args.lr}
    groups = {name: [] for name in rates}
    for name, parameter in policy.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("vlm."):
            group = "backbone"
        elif name.startswith("expert."):
            group = "expert"
        else:
            group = "other"
        groups[group].append(parameter)
    optimizer = LocalShardAdamW(
        [{"params": params, "lr": rates[name]} for name, params in groups.items() if params],
        betas=tuple(args.optimizer_betas),
        eps=args.optimizer_eps,
        weight_decay=args.weight_decay,
        fused=True,
    )
    steps = args.schedule_steps if args.schedule_steps is not None else args.steps
    decay = max(1, int(steps * args.decay_phase_ratio))

    def schedule(step):
        if step < args.warmup_steps:
            return step / args.warmup_steps
        progress = max(0, min(1, (step - (steps - decay)) / decay))
        return 1 / (1 + progress * (1 / args.lr_min_ratio - 1))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
