# Kairos 3.2 应用说明

## 1. 模型简介

[Kairos 3.2](https://github.com/kairos-agi/kairos32) 是面向具身智能的开源世界-动作模型（World-Action Model, WAM），由冻结的 `Qwen3.5-9B` VLM 文本编码器、冻结的 `Wan2.2` 视频 VAE 与可训练的 `Kairos3.2-WAM-14B-Base`（Video DiT 32 层 `SWA/SWA/DSWA/GATED` 与 Action DiT 32 层 `FA` + Dual-FFN）组成，支持结合 CD-LAM 32-D 潜在动作与 256-D OmniUAS 物理动作的联合去噪（Co-denoising）后训练。后训练使用 Accelerate 和 DeepSpeed，示例训练入口 [train.py](train.py) 同时支持 ZeRO-1 与 ZeRO-2（按优化器更新步计数，支持微批级精确续训）。

## 2. 优化接入基线

TurboPhysAI 的 Kairos 3.2 优化基于官方仓库 commit `76533f053ffa0d284df6c231f618b607c5f3b3ab` 接入。优化接入基线的使用建议见[模型支持清单](../../docs/zh/models/support_list.md)。

## 3. 构建训练环境

### 3.1 创建容器并安装 TurboPhysAI

按[安装指南](../../docs/zh/get_started/installation.md)创建容器并安装当前分支的 TurboPhysAI。以下示例将 TurboPhysAI 仓库挂载到 `/workspace/TurboPhysAI`。

### 3.2 训练依赖

在独立容器中保留配套环境的 PyTorch、DeepSpeed 和 Accelerate，安装 [Kairos 训练依赖](requirements.txt)。上游代码依赖 Transformers 5.2.0 中的 `Qwen2_5_VisionRotaryEmbedding`。依赖清单同时固定与该版本兼容的 `kernels`，pip 会按需调整 `tokenizers` 和 `huggingface-hub`。未安装 Decord 时，LIBERO 数据集自动使用环境中的 PyAV 解码视频。

```bash
cd /workspace/TurboPhysAI
python -m pip install -r model_examples/Kairos3.2/requirements.txt
python -m pip check
```

在 BW（`gfx936`）上，如果 Qwen3.5 前向在 `causal_conv1d_cuda.causal_conv1d_fwd` 处报 `hipErrorNoBinaryForGpu`，可在 Kairos 专用容器中卸载该可选扩展并重新启动训练。Transformers 会使用 PyTorch 的深度卷积和 SiLU。扩展可正常运行时无需处理。

```bash
python -m pip uninstall -y causal-conv1d
python -m pip check
```

## 4. 准备模型源码

```bash
mkdir -p /workspace/model
cd /workspace/model
git clone https://github.com/kairos-agi/kairos32.git
cd /workspace/model/kairos32
git checkout --detach 76533f053ffa0d284df6c231f618b607c5f3b3ab
```

## 5. 准备数据与预训练权重

参考官方仓库 [docs/TRAINING_zh.md](https://github.com/kairos-agi/kairos32/blob/76533f053ffa0d284df6c231f618b607c5f3b3ab/docs/TRAINING_zh.md) 完成以下准备：

1. 下载预训练权重（`Kairos3.2-WAM-14B-Base`、`Qwen3.5-9B`、`Wan2.2_VAE.pth` 以及用于数据预处理的 `CD-LAM`）并放置在本地目录。
2. 按官方流程完成 LIBERO / LeRobot v2.x 数据转换、UAS 统计量与 CD-LAM 潜在动作提取（`tools/convert_libero.py`、`tools/compute_uas_stats.py`、`tools/extract_latents.py`、`tools/compute_latent_stats.py`）。
3. 使用随附的 [libero_hcu.py](libero_hcu.py) 加载上游 LIBERO 配置，数据和权重路径通过下方环境变量传入。

## 6. 通过 turbo-physai run 启动训练

`turbo-physai run --model kairos32` 会自动加载随包交付的 [OptimizationConfig](../../docs/zh/user_guide/optimization_config.md) 和 [RuntimeConfig](../../docs/zh/user_guide/runtime_config.md)（含导入前环境变量 `KAIROS_INDUCTOR_ATOMIC_AUTOTUNE_CACHE=0`，避免 PyTorch 2.13 导入 `multi_dit_wrapper` 时访问已移除的 `_LocalAutotuneCacheBackend`），在不修改上游模型源码的前提下，通过 monkey-patch 接入以下 14 个 OptimizationGroup：

- **公共框架优化 Group（通过 `extends` 继承自 `framework.pytorch.hcu` 与 `framework.deepspeed.hcu`）**：
  - `pytorch.fused_adamw`：在全部参数均为可用 GPU/HCU 浮点张量且未显式指定 `fused`/`foreach`/`differentiable` 时，为 `torch.optim.AdamW` 自动启用 `fused=True`，不满足条件时安全回退。
  - `pytorch.fast_flatten_dense_tensors` & `deepspeed.zero.fast_flatten_dense_tensors`：在非 autograd 追踪的同设备同 dtype 多张量路径下，以预分配 `narrow().copy_()` 替代大张量 `torch.cat` 扁平化。
  - `deepspeed.zero.fast_grad_norm`：以批量 `torch._foreach_norm` 加速 DeepSpeed ZeRO-1/2 `get_grad_norm_direct`，自动过滤 `_zero_padding` 填充并保留非有限范数置 `-1` 的处理。
- **Kairos 3.2 HCU 适配 Group**：
  - `kairos32.compat.apex_fused_norm`：兼容 HCU Apex 构建中 `fused_layer_norm_cuda` 反向算子不接收尾部 `memory_efficient` 参数的接口差异。
  - `kairos32.compat.fla_triton_autotune`：在 HCU 后端下过滤 `fla_local` Triton autotune 中超过 16 warps 的配置，并将 `chunk_delta_h` 前向内核限制为 `num_stages=1` 以匹配 64 KiB LDS。
- **Kairos 3.2 训练性能优化 Group**：
  - `kairos32.runtime.sync_and_cache`：跳过 `training_loss` 中的调试级同步与 barrier，并将每层反向 `cacher_hook` 替换为无操作。
  - `kairos32.runtime.step_gc_guard`：在首次前向时调用 `gc.freeze()` 消除长期对象引发的 `gc.collect()` 停顿，并在前向与反向之间抑制逐 step `torch.cuda.empty_cache()`，不影响初始化与存盘等其他阶段的正常回收。
  - `kairos32.encoders.qwen_batch`：冻结 `Qwen3.5-9B` 含图批处理编码、缓存 `(device, dtype)` 搬运、在 CPU 提取有效长度、跳过 LM Head 并对输出长度分桶，并支持通过 `KAIROS_VLM_PROMPT_CACHE=1` 开启无损 CPU LRU 缓存。
  - `kairos32.encoders.vae_batch_and_reuse`：`Wan2.2 VAE` 采用 channels-last 3D 布局并批处理同形状非分块输入张量，并在 `WanVideoUnit_ImageEmbedderFused` 中对首帧图像直接复用 `input_latents[:, :, :1]`。
  - `kairos32.scheduler.gpu_cache`：`FlowMatchScheduler` 在目标设备上缓存时间步/权重张量，同时消除 `_video_loss_weight` 的 CPU 回传同步。
  - `kairos32.dit.real_rope`：使用原生 RMSNorm 和 FP32 实数算术替代 FP64 复数 RoPE，并跳过 `block.modulation.to(...)` 的冗余转换。
  - `kairos32.zero1.fast_ops`：启用 ZeRO-1 非连续梯度通信重叠，并将 Reduce 和 AllGather 桶默认设为 200M 和 5B 个元素。
  - `kairos32.dit.selective_grad_ckpt`（`depends_on: [kairos32.dit.real_rope]`）：通过 `KAIROS_GRAD_CKPT_LAYERS` 指定前几层使用激活重计算，其余层按整层编译；设置 `TURBO_PHYSAI_DISABLE_TORCH_COMPILE=1` 时回退原实现。

### 6.1 单机八卡 LIBERO 后训练

#### ZeRO-1 基线配置

每卡每次处理 2 个样本，累积 4 次梯度，全局 batch 为 64。默认训练 15,000 步。将数据根目录和权重目录替换为容器内路径。

```bash
cd /workspace/model/kairos32
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
export EXAMPLE=/workspace/TurboPhysAI/model_examples/Kairos3.2
DATA=/data/kairos32/data_full
WEIGHTS=/data/kairos32/checkpoints
export KAIROS_DATA="$DATA/libero_spatial_kairos,$DATA/libero_object_kairos,$DATA/libero_goal_kairos,$DATA/libero_10_kairos"
export KAIROS_STATS="$DATA/libero_uas_stats.json"
export KAIROS_LATENT_STATS="$DATA/libero_latent_stats.json"
export KAIROS_PRETRAINED="$WEIGHTS/Kairos3.2-WAM-14B-Base/model.safetensors"
export KAIROS_TEXT_ENCODER="$WEIGHTS/Qwen3.5-9B"
export KAIROS_VAE="$WEIGHTS/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"
export KAIROS_MICRO_BATCH=2 KAIROS_GRAD_ACCUM=4 KAIROS_ZERO_STAGE=1

turbo-physai run --model kairos32 --log-report \
  --set KAIROS_GRAD_CKPT_LAYERS=4 \
  accelerate launch --use_deepspeed --zero_stage "$KAIROS_ZERO_STAGE" --mixed_precision bf16 \
    --gradient_accumulation_steps "$KAIROS_GRAD_ACCUM" --gradient_clipping 1.0 \
    --num_processes 8 --num_machines 1 --main_process_port 29500 \
    "$EXAMPLE/train.py" --config "$EXAMPLE/libero_hcu.py" --work_dir work/libero_zero1
```

短程验证可在启动前设置 `export KAIROS_MAX_STEPS=5`。正式训练前执行 `unset KAIROS_MAX_STEPS`，使用独立输出目录。通过[优化日志](../../docs/zh/get_started/quick_start.md#3-通过日志确认优化状态)确认各组状态。

#### ZeRO-2 推荐配置

沿用上面的工作目录、`PYTHONPATH`、`EXAMPLE` 和数据、权重环境变量，改用以下启动命令。每卡 4 个样本，累积 2 次，全局 batch 仍为 64，DeepSpeed 使用 ZeRO-2。

```bash
export KAIROS_MICRO_BATCH=4 KAIROS_GRAD_ACCUM=2 KAIROS_ZERO_STAGE=2
export KAIROS_DEFER_FINITE_CHECK=1

turbo-physai run --model kairos32 --log-report \
  --set KAIROS_GRAD_CKPT_LAYERS=0 \
  accelerate launch --use_deepspeed --zero_stage "$KAIROS_ZERO_STAGE" --mixed_precision bf16 \
    --gradient_accumulation_steps "$KAIROS_GRAD_ACCUM" --gradient_clipping 1.0 \
    --num_processes 8 --num_machines 1 --main_process_port 29500 \
    "$EXAMPLE/train.py" --config "$EXAMPLE/libero_hcu.py" --work_dir work/libero_zero2
```

- ZeRO-2 通过 `GradientAccumulationPlugin(sync_each_batch=True)` 在每次反向时同步梯度分片，关闭 `kairos32.zero1.fast_ops` 不会触发 `DeepSpeedEngine.no_sync()` 断言。训练入口只在累积边界统计全局平均 loss、更新日志、调度学习率及检查存盘条件，并记录实际消费的微批数供精确续训。
- `KAIROS_DEFER_FINITE_CHECK=1` 将各卡的 loss 有限性检查合并到累积边界。默认每次反向前检查。任一卡发现非有限值时，ZeRO-2 或延迟检查模式会在更新前报错退出，防止沿用已污染的梯度分片。
- 临时短测可设置 `KAIROS_SKIP_END_SAVE=1` 跳过结束存盘，周期存盘仍生效。正式训练前取消该变量和 `KAIROS_MAX_STEPS`。续训应保持并行度、批量、累积次数及采样设置一致，使用相同输出目录。评测时改用该目录下的权重。
- 切回 ZeRO-1 时请执行 `unset KAIROS_DEFER_FINITE_CHECK KAIROS_SKIP_END_SAVE`，并重新设置 `KAIROS_MICRO_BATCH=2 KAIROS_GRAD_ACCUM=4 KAIROS_ZERO_STAGE=1`。

### 6.2 闭环评测

按[上游 LIBERO 说明](https://github.com/kairos-agi/kairos32/blob/76533f053ffa0d284df6c231f618b607c5f3b3ab/docs/EXAMPLES_zh.md#libero)准备仿真环境。沿用上述数据和权重变量，评测四个套件，每个套件 500 个 episode。注意直接运行 `eval_libero.sh` 时不会继承 `turbo-physai run` 子进程的环境变量，在 PyTorch 2.13 环境下需显式设置 `KAIROS_INDUCTOR_ATOMIC_AUTOTUNE_CACHE=0`：

```bash
KAIROS_INDUCTOR_ATOMIC_AUTOTUNE_CACHE=0 \
LIBERO_PYTHON=/opt/libero/bin/python bash tools/eval_libero.sh \
  work/libero_zero2/step-15000-ema.safetensors eval/libero_zero2_ema
```
