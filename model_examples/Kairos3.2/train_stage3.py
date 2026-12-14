# SPDX-License-Identifier: Apache-2.0
"""Kairos Stage 3 example adapted from kairos-agi/kairos32 tools/train.py @76533f0.

Changes: accumulate loss on device, check all ranks at update boundaries,
resume in microbatches, and make the final checkpoint optional.
"""

from __future__ import annotations

import os
import time
from collections import deque
from copy import deepcopy
from datetime import datetime

import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from megatron.core import parallel_state
from mmengine.config import Config
from mmengine.dist import get_dist_info, init_dist
from torch.utils.data import DataLoader, DistributedSampler

from tools.train import (
    collate_samples,
    latest_state_step,
    parse_args,
    save_gpu_ema,
    warmup_lr_fn,
)
from kairos.commons.trainers.gpu_sharded_ema import GpuShardedEMA
from kairos.commons.trainers.metric_logger import TensorboardMetricLogger
from kairos.commons.trainers.samplers.distributed_weighted_sampler import (
    DistributedWeightedSampler,
)
from kairos.datasets import build_dataset
from kairos.pipelines import build_model_pipeline
from kairos.pipelines.diffsynth._impl.trainers.utils import (
    ModelLogger,
    init_ema_state_dict_from_model,
    load_ema_state_dict,
    update_ema_state_dict_from_model_params,
)


def build_loader(cfg, acc, rank, world_size):
    dataset = build_dataset(cfg.data.train)
    acc.print(f"dataset: {type(dataset).__name__}, {len(dataset)} windows")
    dl_cfg = deepcopy(cfg.data_loader.train)
    dl_cfg.pop("type", None)
    dl_cfg.pop("collate_fn", None)
    sampler_cfg = dict(dl_cfg.pop("sampler", None) or dict(type="DistributedSampler", shuffle=True))
    sampler_type = sampler_cfg.pop("type")
    samplers = dict(
        DistributedSampler=DistributedSampler,
        DistributedWeightedSampler=DistributedWeightedSampler,
    )
    if sampler_type not in samplers:
        raise ValueError(f"unsupported sampler {sampler_type}; use one of {sorted(samplers)}")
    sampler = samplers[sampler_type](
        dataset=dataset, num_replicas=world_size, rank=rank, **sampler_cfg
    )
    return sampler, DataLoader(dataset, sampler=sampler, collate_fn=collate_samples, **dl_cfg)


def setup_ema(tcfg, acc, model, logger, work_dir, resume_step, ema_check):
    ema_impl = tcfg.get("ema_impl", "gpu_sharded")
    if ema_impl not in ("gpu_sharded", "cpu"):
        raise ValueError(f"trainer_cfg.ema_impl must be 'gpu_sharded' or 'cpu', got {ema_impl!r}")
    gpu_ema = None
    path = (
        os.path.join(work_dir, f"step-{resume_step}-ema.safetensors")
        if resume_step is not None
        else None
    )
    if ema_impl == "gpu_sharded":
        gpu_ema = GpuShardedEMA(acc, model, logger.remove_prefix_in_ckpt, logger.ema_decay)
        info = gpu_ema.setup(path if path and os.path.isfile(path) else None)
        acc.print(
            f'EMA: decay {logger.ema_decay}, every {logger.ema_update_step} steps, FP32 sharded over '
            f'{info["ranks"]} GPUs ({info["shard_bytes"] / 2 ** 30:.2f} GiB each), '
            f'resumed from {info["resumed_from"]}'
        )
    if ema_impl == "cpu" or ema_check:
        if acc.is_main_process:
            ema = load_ema_state_dict(path) if path else None
            if ema is None:
                ema = init_ema_state_dict_from_model(acc, model, logger)
            logger.ema_state_dict = ema
            print(
                f"EMA: decay {logger.ema_decay}, every {logger.ema_update_step} steps, {len(ema)} tensors (CPU)"
            )
        dist.barrier()

    return gpu_ema


def main():
    args = parse_args()
    init_dist(launcher="pytorch", timeout=1800)
    rank, world_size = get_dist_info()
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))
    from transformers import set_seed

    set_seed(42)

    cfg = Config.fromfile(args.config, lazy_import=False)
    work_dir = args.work_dir
    os.makedirs(work_dir, exist_ok=True)
    tcfg = cfg.trainer_cfg
    parallel_state.initialize_model_parallel(context_parallel_size=1)

    acc = Accelerator(
        project_dir=work_dir,
        gradient_accumulation_steps=tcfg.get("gradient_accumulation_steps", 1),
        kwargs_handlers=[
            DistributedDataParallelKwargs(
                find_unused_parameters=tcfg.get("find_unused_parameters", False)
            )
        ],
    )
    metrics = TensorboardMetricLogger(output_dir=work_dir, enabled=acc.is_main_process)

    sampler, dataloader = build_loader(cfg, acc, rank, world_size)

    pipeline = build_model_pipeline(cfg.pipeline)
    model = pipeline.model
    optim_cfg = dict(tcfg.optimizer)
    if optim_cfg.pop("type", "AdamW") != "AdamW":
        raise ValueError("only AdamW is supported")
    optimizer = torch.optim.AdamW(model.trainable_modules(), **optim_cfg)
    # A scheduler prepared by accelerate advances num_processes times per optimizer step,
    # so the warm-up length (given in optimizer steps) is scaled the same way.
    warmup = int(dict(tcfg.scheduler).get("warmup_optimizer_steps", 0)) * acc.num_processes
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda s: warmup_lr_fn(s, warmup)
    )

    micro = tcfg.get("overide_train_micro_batch_size_per_gpu", 0)
    if micro and acc.state.deepspeed_plugin is not None:
        acc.state.deepspeed_plugin.deepspeed_config["train_micro_batch_size_per_gpu"] = micro
    if model.zero3_training:
        raise ValueError("Kairos supports only ZeRO-1 and ZeRO-2")
    model, optimizer, scheduler = acc.prepare(model, optimizer, scheduler)

    use_ema = tcfg.get("use_ema", True)
    ema_decay = tcfg.get("ema_decay", 0.999)
    ema_update_step = tcfg.get("ema_update_step", 5)
    logger = ModelLogger(
        output_path=work_dir,
        use_ema=use_ema,
        ema_decay=ema_decay,
        ema_update_step=ema_update_step,
        **tcfg.get("model_logger", {}),
    )
    save_steps = tcfg.save_steps
    save_steps_opt = tcfg.get("save_steps_opt", save_steps)
    if save_steps_opt % save_steps:
        raise ValueError("save_steps_opt must be a multiple of save_steps")
    max_steps = tcfg.max_steps

    grad_accum = acc.gradient_accumulation_steps
    defer = grad_accum > 1 and os.getenv("KAIROS_DEFER_FINITE_CHECK", "0") == "1"
    start_epoch, skip_batches = 0, 0
    resume_step = latest_state_step(work_dir)
    if resume_step is not None:
        acc.print(f"resuming from {work_dir}/step-{resume_step}")
        acc.load_state(os.path.join(work_dir, f"step-{resume_step}"))
        logger.num_steps = resume_step
        start_epoch, skip_batches = divmod(resume_step * grad_accum, len(dataloader))
    ema_check = os.getenv("KAIROS_EMA_CHECK") == "1"
    gpu_ema = None
    if use_ema:
        gpu_ema = setup_ema(tcfg, acc, model, logger, work_dir, resume_step, ema_check)

    acc.print(f"start training (grad_accum={grad_accum}, defer_finite_check={defer})")
    micro_losses = []
    step_finite = None
    step_data_time = 0.0
    t0 = time.time()
    losses = deque(maxlen=1000)
    for epoch in range(start_epoch, 10**9):
        if logger.num_steps >= max_steps:
            break
        sampler.set_epoch(epoch)
        loader = dataloader
        if epoch == start_epoch and skip_batches:
            loader = acc.skip_first_batches(dataloader, num_batches=skip_batches)
        t_data = time.time()
        for data in loader:
            step_data_time += time.time() - t_data
            with acc.accumulate(model):
                _, loss = model(data)
                detached = loss.detach()
                finite = torch.isfinite(detached).all()
                step_finite = finite if step_finite is None else step_finite & finite
                if not defer or acc.sync_gradients:
                    valid = step_finite.to(torch.int32)
                    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
                    if not valid.item():
                        # ZeRO-2 may already hold invalid partitioned gradients.
                        # Stop every rank before the boundary backward updates weights.
                        raise FloatingPointError("non-finite loss on at least one rank")
                acc.backward(loss)
                micro_losses.append(detached)
                if not acc.sync_gradients:
                    t_data = time.time()
                    continue
                grad_norm = acc.clip_grad_norm_(model.parameters(), max_norm=float("inf"))
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if use_ema and ema_update_step > 0 and logger.num_steps % ema_update_step == 0:
                    if gpu_ema is not None:
                        gpu_ema.update()
                    if acc.is_main_process and logger.ema_state_dict is not None:
                        update_ema_state_dict_from_model_params(
                            acc, model, logger, logger.ema_state_dict, decay=ema_decay
                        )
                logger.on_step_end(acc, model, save_steps, save_steps_opt)
                if gpu_ema is not None and logger.num_steps % save_steps == 0:
                    save_gpu_ema(gpu_ema, acc, work_dir, logger.num_steps, ema_check)
                mean = torch.stack(micro_losses).float().mean()
                dist.all_reduce(mean, op=dist.ReduceOp.SUM)
                loss_mean = mean.item() / world_size
                micro_losses.clear()
                step_finite = None
                losses.append(loss_mean)
                lr = scheduler.get_last_lr()[0]
                scheduler.step()
                if acc.is_main_process:
                    average = sum(losses) / len(losses)
                    print(
                        f"[{datetime.now():%Y-%m-%d %H:%M:%S}] step {logger.num_steps}/{max_steps} "
                        f"loss {loss_mean:.4f} (avg {average:.4f}) lr {lr:.2e} "
                        f"step {time.time() - t0:.2f}s data {step_data_time:.2f}s",
                        flush=True,
                    )
                    metrics.log_scalars(
                        {
                            "train/loss": loss_mean,
                            "train/loss_smooth": float(average),
                            "train/grad_norm": float(grad_norm),
                            "train/lr": lr,
                        },
                        step=logger.num_steps,
                    )
            if logger.num_steps >= max_steps:
                break
            t0 = t_data = time.time()
            step_data_time = 0.0
    if os.getenv("KAIROS_SKIP_END_SAVE", "0") != "1":
        logger.on_training_end(acc, model, save_steps)
        if gpu_ema is not None and logger.num_steps % save_steps != 0:
            save_gpu_ema(gpu_ema, acc, work_dir, logger.num_steps, ema_check)
    metrics.close()


if __name__ == "__main__":
    main()
