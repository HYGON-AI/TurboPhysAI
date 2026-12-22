# Copyright (c) 2026 The FastWAM Authors
# SPDX-License-Identifier: MIT
# Adapted for TurboPhysAI: package imports, lazy compilation and legacy API compatibility.
# See third_party/licenses/FastWAM-MIT.txt and THIRD_PARTY_NOTICES.md.

import os
import time
from collections import deque
from pathlib import Path

import torch
from accelerate import Accelerator
from omegaconf import DictConfig
from torch.utils.data import DataLoader, default_collate
from fastwam.trainer import Wan22Trainer as BaseTrainer
from fastwam.utils.fs import ensure_dir
from fastwam.utils.logging_config import get_logger
from fastwam.utils.pytorch_utils import set_global_seed
from fastwam.utils.samplers import ResumableEpochSampler
from .deepspeed_compat import compile_zero_grad_norm, zero_hook_scope
from .async_param_gather import AsyncParameterGather

logger = get_logger(__name__)


def _collate_training_batch(samples):
    batch = default_collate(samples)
    # Check validity before Accelerate moves the mask to the device.
    mask = batch.get("context_mask") if isinstance(batch, dict) else None
    if isinstance(mask, torch.Tensor) and mask.device.type == "cpu" and mask.dtype == torch.bool:
        batch["context_all_valid"] = bool(mask.all())
    return batch


class Wan22Trainer(BaseTrainer):
    def __init__(self, model, train_dataset, val_dataset=None, *, cfg: DictConfig):
        if torch.version.hip and os.environ.get("TURBO_PHYSAI_ACCURACY_MODE") != "1":
            torch.set_float32_matmul_precision("high")
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.cfg = cfg
        self.output_dir = str(cfg.output_dir)
        self.learning_rate = float(cfg.learning_rate)
        self.weight_decay = float(cfg.weight_decay)
        self.batch_size = int(cfg.batch_size)
        self.num_workers = int(cfg.num_workers)
        self.num_epochs = int(cfg.num_epochs)
        max_steps = cfg.max_steps
        self.max_steps = int(max_steps) if max_steps is not None else None
        self.log_every = int(cfg.log_every)
        self.save_every = int(cfg.save_every)
        self.eval_every = int(cfg.eval_every)
        self.eval_num_inference_steps = int(cfg.eval_num_inference_steps)
        self.gradient_accumulation_steps = int(cfg.gradient_accumulation_steps)
        self.max_grad_norm = float(cfg.max_grad_norm)
        self.seed = int(cfg.seed)

        self.resume = cfg.resume
        self.mixed_precision = str(cfg.mixed_precision).strip().lower()
        if self.mixed_precision not in {"no", "fp16", "bf16"}:
            raise ValueError(
                f"Unsupported mixed_precision: {cfg.mixed_precision}. "
                "Expected one of: ['no', 'fp16', 'bf16']."
            )
        self.wandb_enabled = bool(cfg.wandb.enabled)

        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            step_scheduler_with_optimizer=False,
        )

        plugin = self.accelerator.state.deepspeed_plugin
        stage = int(plugin.deepspeed_config.get("zero_optimization", {}).get("stage", 0)) if plugin else 0

        logger.info(
            "Accelerate training: distributed_type=%s zero_stage=%s world_size=%d process_index=%d cfg_mixed_precision=%s accelerator_mixed_precision=%s grad_accum=%d grad_clip=%.4f",
            self.accelerator.distributed_type,
            stage,
            self.accelerator.num_processes,
            self.accelerator.process_index,
            self.mixed_precision,
            self.accelerator.mixed_precision,
            self.gradient_accumulation_steps,
            self.max_grad_norm,
        )
        logger.info("using accelerator.device=%s", self.accelerator.device)

        vae_encode_batch_size = int(cfg.get("vae_encode_batch_size", 16))
        vae = getattr(self.model, "vae", None)
        if vae is not None and hasattr(vae, "encode"):
            vae.encode_batch_size = max(1, vae_encode_batch_size)
            logger.info("Configured VAE encode mini-batch size: %d", vae.encode_batch_size)

        worker_init_fn = set_global_seed(self.seed, get_worker_init_fn=True)
        self._assert_dataset_length_consistent(self.train_dataset, "train_dataset")
        if self.val_dataset is not None:
            self._assert_dataset_length_consistent(self.val_dataset, "val_dataset")

        # Freeze non-trainable modules before optimizer/deepspeed initialization.
        # This keeps DiT (+ optional proprio encoder) as trainable when ZeRO builds optimizer state.
        self._apply_dit_only_train_mode(self.model)
        trainable_params = list(self.model.dit.parameters())
        proprio_encoder = getattr(self.model, "proprio_encoder", None)
        if proprio_encoder is not None:
            trainable_params.extend(proprio_encoder.parameters())

        optimizer_cls = torch.optim.AdamW
        if self.accelerator.device.type == "cuda":
            try:
                from apex.optimizers import FusedAdam

                optimizer_cls = FusedAdam
            except ImportError:
                logger.warning("Apex unavailable, falling back to AdamW")
        self.optimizer = optimizer_cls(
            trainable_params,
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            betas=(0.9, 0.95),
        )

        self.train_loader = self._build_loader(self.train_dataset, worker_init_fn=worker_init_fn)
        total_train_steps = self._estimate_total_train_steps()
        self.max_steps = total_train_steps
        warmup_steps = int(total_train_steps * 0.05)
        self.scheduler = self._build_scheduler(
            scheduler_type=cfg.lr_scheduler_type,
            total_train_steps=total_train_steps,
            warmup_steps=warmup_steps,
        )
        self.global_step = 0
        self.epoch = 0
        self.batch_in_epoch = 0

        self.checkpoint_root = os.path.join(self.output_dir, "checkpoints")
        self.weights_dir = os.path.join(self.checkpoint_root, "weights")
        self.state_dir = os.path.join(self.checkpoint_root, "state")
        self.eval_dir = os.path.join(self.output_dir, "eval")

        ensure_dir(self.output_dir)
        ensure_dir(self.checkpoint_root)
        ensure_dir(self.weights_dir)
        ensure_dir(self.state_dir)
        ensure_dir(self.eval_dir)

        with zero_hook_scope(stage):
            self.model, self.optimizer, self.train_loader, self.scheduler = self.accelerator.prepare(
                self.model, self.optimizer, self.train_loader, self.scheduler
            )
        self.optimizer.zero_grad(set_to_none=True)
        self.wandb_run = None
        self._init_wandb()
        self._resume_or_load_checkpoint()

        vae = getattr(self.accelerator.unwrap_model(self.model), "vae", None)
        if vae is not None and self.accelerator.device.type == "cuda":
            conv3d_count = 0
            for module in vae.modules():
                if isinstance(module, torch.nn.Conv3d):
                    module.to(memory_format=torch.channels_last_3d)
                    conv3d_count += 1
            logger.info("VAE Conv3d weights in channels_last_3d: %d", conv3d_count)

        ds_opt = getattr(self.model, "optimizer", None)
        if stage in (1, 2):
            compile_zero_grad_norm(ds_opt)
        if (
            ds_opt is not None
            and hasattr(ds_opt, "flatten")
            and not getattr(ds_opt, "zenflow", False)
            and self.accelerator.device.type == "cuda"
            and getattr(torch.version, "hip", None) is not None
        ):
            orig_flatten = ds_opt.flatten

            def _fast_flatten_dense_tensors(tensors):
                if not tensors or not tensors[0].is_cuda:
                    return orig_flatten(tensors)
                if len(tensors) == 1:
                    return tensors[0].reshape(-1).clone()
                dtype = tensors[0].dtype
                device = tensors[0].device
                if any(t.dtype != dtype or t.device != device for t in tensors):
                    return orig_flatten(tensors)
                total = sum(t.numel() for t in tensors)
                out = torch.empty(total, dtype=dtype, device=device)
                offset = 0
                for t in tensors:
                    n = t.numel()
                    if n > 0:
                        out.narrow(0, offset, n).copy_(t.reshape(-1))
                        offset += n
                return out

            ds_opt.flatten = _fast_flatten_dense_tensors

        self._async_parameter_gather = None
        if bool(cfg.get("async_param_allgather", False)) and stage == 1:
            if type(self.train_loader).__name__ == "DataLoaderDispatcher":
                logger.warning("Using synchronous parameter gather with DataLoaderDispatcher")
            else:
                self._async_parameter_gather = AsyncParameterGather.try_create(
                    self.model, self.accelerator.unwrap_model(self.model)
                )

        val_size = len(self.val_dataset) if self.val_dataset is not None else len(self.train_dataset)
        logger.info("Train/val dataset size: %d/%d", len(self.train_dataset), val_size)

    def _wait_for_pending_parameters(self):
        controller = getattr(self, "_async_parameter_gather", None)
        if controller is not None:
            controller.wait()

    def _build_loader(self, dataset, worker_init_fn=None):
        self.train_sampler = ResumableEpochSampler(
            dataset=dataset,
            seed=self.seed,
            batch_size=self.batch_size,
            num_processes=self.accelerator.num_processes,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            sampler=self.train_sampler,
            num_workers=self.num_workers,
            pin_memory=torch.cuda.is_available(),
            worker_init_fn=worker_init_fn,
            collate_fn=_collate_training_batch,
        )

    def _gather_train_metrics(self, loss, loss_dict, grad_norm):
        # All ranks pack scalars in the same order. One transfer per log step.
        keys = sorted(loss_dict)
        values = [loss, grad_norm, *(loss_dict[k] for k in keys)]
        packed = torch.stack(
            [
                torch.as_tensor(value, device=loss.device, dtype=torch.float32).detach().reshape(())
                for value in values
            ]
        )
        means = self.accelerator.gather(packed.unsqueeze(0)).mean(dim=0).tolist()
        return means[0], means[1], dict(zip(keys, means[2:]))

    def _estimate_eta(self):
        # Report only complete 10-step windows after startup warmup.
        if len(self.performance_step_times) < 10:
            return "warming_up", 0.0
        elapsed = max(sum(self.performance_step_times), 1e-6)
        steps_per_sec = len(self.performance_step_times) / elapsed
        remaining_steps = max(self.max_steps - self.global_step, 0)
        eta_seconds = int(remaining_steps / max(steps_per_sec, 1e-9))
        eta_h, eta_rem = divmod(eta_seconds, 3600)
        eta_m, eta_s = divmod(eta_rem, 60)
        return f"{eta_h:02d}:{eta_m:02d}:{eta_s:02d}", steps_per_sec

    def evaluate(self):
        self._wait_for_pending_parameters()
        return super().evaluate()

    def _save_weights_checkpoint(self, step_tag):
        self._wait_for_pending_parameters()
        return super()._save_weights_checkpoint(step_tag)

    def save_checkpoint(self):
        self._wait_for_pending_parameters()
        return super().save_checkpoint()

    def load_training_state(self, state_dir):
        self._wait_for_pending_parameters()
        return super().load_training_state(state_dir)

    def train(self):
        self._profiler = None
        try:
            return self._train()
        finally:
            try:
                self._wait_for_pending_parameters()
            finally:
                if self._profiler is not None:
                    self._profiler.stop()
                    self._profiler = None

    def _train(self):
        self._set_dit_only_train_mode()

        if self.max_steps is None:
            raise ValueError("`max_steps` must be set before entering the while-step training loop.")
        if hasattr(self.train_dataset, "__len__") and len(self.train_dataset) == 0:
            raise ValueError("`train_dataset` is empty; cannot start training.")

        logger.info("Starting training with max_steps=%d", self.max_steps)
        train_model = self.model
        if not hasattr(train_model, "training_loss"):
            train_model = self.accelerator.unwrap_model(train_model)
        data_iter = iter(self.train_loader)
        self.run_start_step = self.global_step
        self.performance_step_times = deque(maxlen=10)
        self.performance_step_start = time.perf_counter()

        active_steps = int(self.cfg.get("profiler_active_steps", 0))
        if active_steps > 0:
            trace_dir = Path(self.output_dir) / "profiler_logs"
            trace_dir.mkdir(parents=True, exist_ok=True)

            def trace_handler(p):
                rank = self.accelerator.process_index
                if rank == 0:
                    print(p.key_averages().table(sort_by="self_cuda_time_total"))
                p.export_chrome_trace(str(trace_dir / f"fastwam_rank{rank}.json"))

            self._profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(
                    wait=80,
                    warmup=5,
                    active=active_steps,
                    repeat=1,
                ),
                on_trace_ready=trace_handler,
                with_stack=False,
            )
            self._profiler.start()

        empty_epochs = 0
        while self.global_step < self.max_steps:
            try:
                sample = next(data_iter)
                empty_epochs = 0
                self.batch_in_epoch += 1
            except StopIteration:
                empty_epochs += 1
                if empty_epochs >= 2:
                    raise ValueError(
                        "`train_loader` yielded no batches across consecutive epochs; "
                        "check `train_dataset` size and `batch_size`."
                    )
                # Iterator creation may synchronize RNG state using the default group.
                self._wait_for_pending_parameters()
                self.epoch += 1
                self.batch_in_epoch = 0
                self.train_sampler.clear_resume_batch_offset()
                data_iter = iter(self.train_loader)
                continue

            with self.accelerator.accumulate(self.model):
                with self.accelerator.autocast():
                    loss, loss_dict = train_model.training_loss(sample)
                self.accelerator.backward(loss)

                if self.accelerator.sync_gradients:
                    grad_norm = self.accelerator.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                    self.optimizer.step()
                    if not self.accelerator.optimizer_step_was_skipped:
                        self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.global_step += 1
                    log_step = self.log_every > 0 and self.global_step % self.log_every == 0
                    if log_step:
                        global_loss, global_grad_norm, global_loss_metrics = self._gather_train_metrics(
                            loss, loss_dict, grad_norm
                        )

                    # Keep PG0 metric collectives before the asynchronous ZeRO PG.
                    if self._async_parameter_gather is not None:
                        self._async_parameter_gather.start()

                    now = time.perf_counter()
                    # Skip the first 10 optimizer steps, including on resume.
                    # performance_step_start is reset at the end of this step (after log/eval/ckpt).
                    if self.global_step - self.run_start_step > 10:
                        self.performance_step_times.append(now - self.performance_step_start)
                    current_lr = float(self.optimizer.param_groups[0]["lr"])

                    if log_step and self.accelerator.is_main_process:
                        eta_str, steps_per_sec = self._estimate_eta()
                        description = "[train] epoch=%d step=%d/%d loss=%.4f " % (
                            self.epoch,
                            self.global_step,
                            self.max_steps,
                            global_loss,
                        )
                        if global_loss_metrics:
                            detail_str = " ".join(
                                [f"{k}={v:.4f}" for k, v in sorted(global_loss_metrics.items())]
                            )
                            description += detail_str + " "
                        samples_per_step = (
                            self.batch_size
                            * self.accelerator.num_processes
                            * self.gradient_accumulation_steps
                        )
                        if steps_per_sec > 0:
                            description += "lr=%.2e speed=%.2f step/s, %.2f samples/s window=10 eta=%s" % (
                                current_lr,
                                steps_per_sec,
                                steps_per_sec * samples_per_step,
                                eta_str,
                            )
                        else:
                            description += "lr=%.2e speed=warming_up eta=warming_up" % current_lr
                        logger.info(description)

                        wandb_payload = {
                            "train/loss": global_loss,
                            "train/grad_norm": global_grad_norm,
                            "train/lr": current_lr,
                        }
                        if steps_per_sec > 0:
                            wandb_payload.update(
                                {
                                    "performance/steps_per_sec": steps_per_sec,
                                    "performance/samples_per_sec": steps_per_sec * samples_per_step,
                                }
                            )
                        for key, value in global_loss_metrics.items():
                            wandb_payload[f"train/{key}"] = value
                        self._wandb_log(wandb_payload)

                    if (
                        self.eval_every > 0
                        and self.val_dataset is not None
                        and self.global_step % self.eval_every == 0
                    ):
                        metrics = self.evaluate()
                        self.accelerator.wait_for_everyone()
                        if metrics is not None and self.accelerator.is_main_process:
                            description = "[eval] step=%d val_loss=%.4f infer_psnr=%.4f infer_ssim=%.4f" % (
                                self.global_step,
                                metrics["val_loss"],
                                metrics["psnr_rd"],
                                metrics["ssim_rd"],
                            )
                            if "action_l2" in metrics:
                                description += " action_l2=%.4f" % metrics["action_l2"]
                            if "action_l1" in metrics:
                                description += " action_l1=%.4f" % metrics["action_l1"]
                            logger.info(description)
                            eval_payload = {
                                "eval/val_loss": float(metrics["val_loss"]),
                                "eval/psnr_rg": float(metrics["psnr_rg"]),
                                "eval/ssim_rg": float(metrics["ssim_rg"]),
                                "eval/psnr_rd": float(metrics["psnr_rd"]),
                                "eval/ssim_rd": float(metrics["ssim_rd"]),
                                "eval/psnr_dg": float(metrics["psnr_dg"]),
                                "eval/ssim_dg": float(metrics["ssim_dg"]),
                            }
                            if "action_l2" in metrics:
                                eval_payload["eval/action_l2"] = float(metrics["action_l2"])
                            if "action_l1" in metrics:
                                eval_payload["eval/action_l1"] = float(metrics["action_l1"])
                            self._wandb_log(eval_payload)

                    if self.save_every > 0 and self.global_step % self.save_every == 0:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[ckpt] step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )

                    if self.global_step >= self.max_steps:
                        ckpt_info = self.save_checkpoint()
                        if self.accelerator.is_main_process:
                            logger.info(
                                "[done] max_steps reached step=%d weights=%s state=%s",
                                self.global_step,
                                ckpt_info["weights_path"],
                                ckpt_info["state_path"],
                            )
                        return
                    # Exclude logging, evaluation and checkpointing from the next step.
                    self.performance_step_start = time.perf_counter()
                if self._profiler is not None:
                    self._profiler.step()
        ckpt_info = self.save_checkpoint()
        if self.accelerator.is_main_process:
            logger.info(
                "[done] training finished step=%d weights=%s state=%s",
                self.global_step,
                ckpt_info["weights_path"],
                ckpt_info["state_path"],
            )
