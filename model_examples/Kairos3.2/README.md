# Kairos 3.2 应用说明

## 1. 模型简介

[Kairos 3.2](https://github.com/kairos-agi/kairos32) 是面向具身智能的开源世界-动作模型（World-Action Model, WAM），由冻结的 `Qwen3.5-9B` VLM 文本编码器、冻结的 `Wan2.2` 视频 VAE 与可训练的 `Kairos3.2-WAM-14B-Base`（Video DiT 32 层 `SWA/SWA/DSWA/GATED` 与 Action DiT 32 层 `FA` + Dual-FFN）组成，支持结合 CD-LAM 32-D 潜在动作与 256-D OmniUAS 物理动作的联合去噪（Co-denoising）后训练。后训练采用 Accelerate + DeepSpeed ZeRO-1，入口脚本为 `tools/train.py`。

## 2. 优化接入基线

TurboPhysAI 的 Kairos 3.2 优化基于官方仓库 commit `76533f053ffa0d284df6c231f618b607c5f3b3ab` 接入。优化接入基线的使用建议见[模型支持清单](../../docs/zh/models/support_list.md)。

## 3. 构建训练环境

### 3.1 创建容器并安装 TurboPhysAI

按照[安装指南](../../docs/zh/get_started/installation.md#使用配套镜像)，准备支持 PyTorch + DTK 的 HCU 容器环境并安装 TurboPhysAI。下文命令均在容器内执行。

### 3.2 安装 Kairos 3.2 训练依赖

在保留镜像预装的 HCU 版 `torch`、`triton`、`flash-attn`、`deepspeed`、`apex` 与 `transformer-engine` 的前提下，参考官方仓库 `scripts/setup_env.sh` 补齐缺失的上层依赖（例如 `transformers`、`accelerate`、`mmengine`、`einops`、`safetensors`、`diffusers`、`lerobot`、`decord` 等），安装时注意避免覆盖预装 HCU 基础包。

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
3. 准备后训练配置文件（例如基于 `configs/posttrain/examples/libero.py` 配置数据与权重路径）。

## 6. 通过 turbo-physai run 启动训练

`turbo-physai run --model kairos32` 会自动加载随包交付的 [OptimizationConfig](../../docs/zh/user_guide/optimization_config.md) 和 [RuntimeConfig](../../docs/zh/user_guide/runtime_config.md)，在不修改上游模型源码的前提下，通过 monkey-patch 接入以下 12 个 OptimizationGroup：

- **HCU 适配 Group**：
  - `kairos32.compat.inductor_cache`：兼容 PyTorch >= 2.7/2.13 中已移除 `_LocalAutotuneCacheBackend` 的 Inductor 自动调优缓存初始化（配合 RuntimeConfig 中的 `KAIROS_INDUCTOR_ATOMIC_AUTOTUNE_CACHE=0` 避免导入期报错）。
  - `kairos32.compat.apex_fused_norm`：兼容 HCU Apex 构建中 `fused_layer_norm_cuda` 反向算子不接收尾部 `memory_efficient` 参数的接口差异。
  - `kairos32.compat.fla_triton_autotune`：在 HCU 后端下过滤 `fla_local` Triton autotune 中超过 16 warps 的配置，并将 `chunk_delta_h` 前向内核限制为 `num_stages=1` 以匹配 64 KiB LDS。
- **训练性能优化 Group**：
  - `kairos32.runtime.sync_and_cache`：跳过 `training_loss` 中的调试级同步与 barrier，并将每层反向 `cacher_hook` 替换为无操作。
  - `kairos32.runtime.step_gc_guard`：在首次前向时调用 `gc.freeze()` 消除长期对象引发的 `gc.collect()` 停顿，并在前向与反向之间抑制逐 step `torch.cuda.empty_cache()`，不影响初始化与存盘等其他阶段的正常回收。
  - `kairos32.encoders.qwen_batch`：冻结 `Qwen3.5-9B` 含图批处理编码、缓存 `(device, dtype)` 搬运、向量化掩码长度提取，并支持通过 `KAIROS_VLM_PROMPT_CACHE=1` 开启无损 CPU LRU 缓存。
  - `kairos32.encoders.vae_batch_and_reuse`：`Wan2.2 VAE` 自动批处理同形状输入张量，并在 `WanVideoUnit_ImageEmbedderFused` 中对首帧图像直接复用 `input_latents[:, :, :1]`。
  - `kairos32.scheduler.gpu_cache`：`FlowMatchScheduler` 在目标设备上缓存时间步/权重张量，同时消除 `_video_loss_weight` 的 CPU 回传同步。
  - `kairos32.dit.real_rope`：使用 FP32 实数算术替代 FP64 复数 RoPE，并跳过 `block.modulation.to(...)` 的冗余转换。
  - `kairos32.optim.fused_adamw`：在可用 GPU/HCU 设备上为 `torch.optim.AdamW` 默认启用 `fused=True`。
  - `kairos32.zero1.fast_ops`：以预分配 `narrow().copy_()` 替代 DeepSpeed ZeRO-1 的大张量 `torch.cat` 扁平化路径，改用批量 `torch._foreach_norm` 计算梯度范数，并将 ZeRO-1 `reduce_bucket_size` / `allgather_bucket_size` 调优至 `200,000,000`（可通过 Group `options.bucket_size` 调整）。
  - `kairos32.dit.selective_grad_ckpt`：在 `mot_dit_blocks_forward` 中按层控制激活重计算层数（默认通过 RuntimeConfig 设为 `KAIROS_GRAD_CKPT_LAYERS=0`；显存紧张或大 `grad_accum` 长跑场景可通过 `--set KAIROS_GRAD_CKPT_LAYERS=8` 留出安全余量）。

默认 RuntimeConfig 同时配置 `KAIROS_FLEX_COMPILE_MODE=max-autotune-no-cudagraphs`、`GPU_MAX_HW_QUEUES=16`、`TORCHINDUCTOR_COMPILE_THREADS=1` 与 `TORCHINDUCTOR_COORDINATE_DESCENT_TUNING=1`。

### 6.1 单机八卡后训练

```bash
cd /workspace/model/kairos32

turbo-physai run \
  --model kairos32 \
  --log-report \
  accelerate launch \
    --config_file configs/accelerate/zero1.yaml \
    --num_processes 8 \
    --num_machines 1 \
    --main_process_port 29500 \
    tools/train.py \
      --config <后训练配置文件路径> \
      --work_dir <训练输出目录>
```

如需在长程训练中开启前 8 层选择性激活重计算，或按需启用冻结 VLM 提示缓存，可通过 `--set` 覆盖环境变量：

```bash
turbo-physai run \
  --model kairos32 \
  --set KAIROS_GRAD_CKPT_LAYERS=8 \
  --log-report \
  accelerate launch \
    --config_file configs/accelerate/zero1.yaml \
    --num_processes 8 \
    --num_machines 1 \
    --main_process_port 29500 \
    tools/train.py \
      --config <后训练配置文件路径> \
      --work_dir <训练输出目录>
```

优化应用状态的确认方法见[快速开始：通过日志确认优化状态](../../docs/zh/get_started/quick_start.md#3-通过日志确认优化状态)。
