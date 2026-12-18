# Copyright 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
# Original model code: Copyright 2025 starVLA community, MIT License.
from __future__ import annotations

def train_with_prefetch(self, framework_name, prepare_inputs):
    """Execute training loop."""
    import time
    from concurrent.futures import ThreadPoolExecutor
    from tqdm import tqdm

    self._log_training_config()
    if self.completed_steps >= self.config.trainer.max_train_steps:
        self._finalize_training()
        return
    unwrapped_model = self.accelerator.unwrap_model(self.model)
    if unwrapped_model.config.framework.name != framework_name:
        raise ValueError(
            f"CPU prefetch for {framework_name} received {unwrapped_model.config.framework.name}"
        )
    if self.accelerator.gradient_accumulation_steps != 1:
        raise ValueError("StarVLA CPU prefetch requires gradient_accumulation_steps=1")

    self._create_data_iterators()
    progress_bar = tqdm(
        total=self.config.trainer.max_train_steps,
        initial=self.completed_steps,
        disable=not self.accelerator.is_local_main_process,
    )
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen-input-prefetch")
    try:
        pending_batch = self._get_next_batch()
        pending_inputs = executor.submit(prepare_inputs, unwrapped_model, pending_batch)

        while self.completed_steps < self.config.trainer.max_train_steps:
            t_start_data = time.perf_counter()
            batch_vla = pending_batch
            prepared_qwen_inputs = pending_inputs.result()
            t_end_data = time.perf_counter()

            # Preserve the original sample order around eval.  On an eval
            # boundary we intentionally skip one overlap window so eval can
            # consume the exact next batch through its unchanged code path.
            will_eval = (self.completed_steps + 1) % self.config.trainer.eval_interval == 0
            next_batch = None
            next_inputs = None
            if not will_eval and self.completed_steps + 1 < self.config.trainer.max_train_steps:
                next_batch = self._get_next_batch()
                next_inputs = executor.submit(prepare_inputs, unwrapped_model, next_batch)

            t_start_model = time.perf_counter()
            step_metrics = self._train_step(batch_vla, prepared_qwen_inputs=prepared_qwen_inputs)
            t_end_model = time.perf_counter()

            if self.accelerator.sync_gradients:
                progress_bar.update(1)
                self.completed_steps += 1

            if self.accelerator.is_local_main_process:
                progress_bar.set_postfix(
                    {
                        "data_times": f"{t_end_data - t_start_data:.3f}",
                        "model_times": f"{t_end_model - t_start_model:.3f}",
                    }
                )

            if self.completed_steps % self.config.trainer.eval_interval == 0:
                step_metrics = self.eval_action_model(step_metrics)

            if self.completed_steps < self.config.trainer.max_train_steps:
                if next_batch is None:
                    next_batch = self._get_next_batch()
                    next_inputs = executor.submit(prepare_inputs, unwrapped_model, next_batch)
                pending_batch, pending_inputs = next_batch, next_inputs

            step_metrics["timing/data"] = t_end_data - t_start_data
            step_metrics["timing/model"] = t_end_model - t_start_model
            self._log_metrics(step_metrics)

            if self.completed_steps % self.config.trainer.save_interval == 0 and self.completed_steps > 0:
                self._save_checkpoint()

    finally:
        executor.shutdown(wait=True, cancel_futures=True)
        progress_bar.close()
    self._finalize_training()

def train_step(self, batch_vla, batch_vlm=None, prepared_qwen_inputs=None):
    """Execute single training step."""
    import torch

    with self.accelerator.accumulate(self.model):
        self.optimizer.zero_grad()

        with torch.autocast("cuda", dtype=torch.bfloat16):
            output_dict = self.model.forward(
                batch_vla, prepared_qwen_inputs=prepared_qwen_inputs
            )
            action_loss = output_dict["action_loss"]
            total_loss = action_loss

        self.accelerator.backward(total_loss)

        if self.config.trainer.gradient_clipping is not None:
            self.accelerator.clip_grad_norm_(self.model.parameters(), self.config.trainer.gradient_clipping)

        self.optimizer.step()
        # Only step the LR scheduler when gradients are actually synced
        # (i.e., not mid-accumulation). Without this guard the scheduler
        # runs gradient_accumulation_steps times faster than intended,
        # causing warmup to end too early and cosine decay to bottom out
        # at min_lr well before max_train_steps is reached.
        if self.accelerator.sync_gradients:
            self.lr_scheduler.step()

    return {
        "action_dit_loss": action_loss.item(),
    }
