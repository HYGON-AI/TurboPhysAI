# OpenWAM 应用说明

本文说明如何在 HCU 容器环境中，基于 OpenWAM 官方仓库接入 TurboPhysAI 优化并启动训练。

## 1. 模型简介与接入基线

[OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) 为统一世界模型与动作生成框架，本接入面向默认 `dual_system/joint_self_attn` + `separate_action_dit` + `wan22_ti2v_5b` 训练路径。

- 优化接入基线：官方仓库 commit `0c9ed80d80af1d0c5f4148afe65cc7f462ec3995`（见[模型支持清单](../../docs/zh/models/support_list.md)）。

## 2. 构建训练环境

### 2.1 创建容器并安装 TurboPhysAI

请先按照[安装指南](../../docs/zh/get_started/installation.md#使用配套镜像)，使用 VLA 配套镜像创建容器并安装 TurboPhysAI（如需未发布改动，请按[从源码安装](../../docs/zh/get_started/installation.md#从源码安装)构建安装）。下文命令均在容器内执行。

### 2.2 准备模型源码与依赖

```bash
cd /workspace
git clone https://github.com/OpenWAM-Official/OpenWAM.git
cd OpenWAM
git checkout --detach 0c9ed80d80af1d0c5f4148afe65cc7f462ec3995

# 安装 OpenWAM（使用 --no-deps，避免覆盖镜像中的 HCU 版 PyTorch/DeepSpeed/FlashAttention/LightOP）
python3 -m pip install -e . --no-deps
python3 -m pip install -r /path/to/TurboPhysAI/model_examples/OpenWAM/requirements.txt --no-deps
```

将 `/path/to/TurboPhysAI` 替换为容器内 TurboPhysAI 源码路径；若仅使用已安装的 wheel，可自行从仓库获取 `requirements.txt`。

## 3. 数据与模型权重

按上游 [Assets Preparation](https://github.com/OpenWAM-Official/OpenWAM/blob/0c9ed80d80af1d0c5f4148afe65cc7f462ec3995/README.md#assets-preparation) 准备 RoboTwin 2.0 `clean_50` 数据集与 OpenWAM-Alpha 预训练权重，放置于 `OpenWAM` 根目录（或按实际目录调整命令中的路径参数）：

- 数据集根目录：`assets/benchmark_data/robotwin2.0/dataset`
- Foundation checkpoint：`assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model`

## 4. 启动训练

后续命令均在 `OpenWAM` 根目录执行。保留 `training.speed_preset=null`，由 TurboPhysAI 的 RuntimeConfig 统一管理 HCU 运行时环境变量；`--log-report` 用于在 rank 0 输出优化应用报告，确认公共框架 Group（`pytorch.*`、`deepspeed.*`）及 `openwam.*` Group 均为 `applied`。

### 4.1 在线训练（默认模式）

使用随包默认配置 `optimization.yaml` 与 `runtime.yaml`（8× 64 GB HCU 推荐 `training.gradient_checkpointing_layers=18`）：

```bash
HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
turbo-physai run --model openwam --log-report \
  torchrun --nproc_per_node=8 scripts/train.py \
    training.speed_preset=null \
    training.gradient_checkpointing_layers=18 \
    dataloader=robotwin \
    dataloader.dataset_dir=assets/benchmark_data/robotwin2.0/dataset \
    dataloader.variant=clean_50 \
    training.finetune_ckpt_path=assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model \
    training.num_epochs=null training.max_steps=300 training.batch_size=16 \
    training.gradient_accumulation_steps=1 training.save_steps=0 \
    training.output_path=outputs/hcu_openwam_online \
    project.wandb.project=null project.seed=42
```

### 4.2 离线缓存训练（可选）

将冻结的 VAE 与 T5 编码预先落盘后复用于多轮训练。默认缓存目录为 `assets/openwam_latents_clean_50`（T5 缓存位于其 `text` 子目录）；如需自定义目录，在命令前追加 `--set OPENWAM_VAE_LATENT_CACHE_DIR=/path/to/cache`（缓存生成阶段同时指定 `--set OPENWAM_TEXT_CACHE_DIR=/path/to/cache/text`）。

1. 生成离线缓存（使用 `optimization.cache-build.yaml`）：

```bash
OPT_DIR=$(python3 -c "import turbo_physai.optimizations.models.openwam.configs as c; print(c.__path__[0])")

HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
turbo-physai run --model openwam \
  --optimization-config "$OPT_DIR/optimization.cache-build.yaml" \
  torchrun --nproc_per_node=8 --module \
    turbo_physai.optimizations.models.openwam.cache_vae_latents \
    training.speed_preset=null \
    dataloader=robotwin \
    dataloader.dataset_dir=assets/benchmark_data/robotwin2.0/dataset \
    dataloader.variant=clean_50 \
    training.finetune_ckpt_path=assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model \
    training.batch_size=16
```

2. 使用离线缓存训练（使用 `optimization.cached.yaml`，8× 64 GB HCU 推荐 `training.gradient_checkpointing_layers=2`）：

```bash
OPT_DIR=$(python3 -c "import turbo_physai.optimizations.models.openwam.configs as c; print(c.__path__[0])")

HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
turbo-physai run --model openwam --log-report \
  --optimization-config "$OPT_DIR/optimization.cached.yaml" \
  torchrun --nproc_per_node=8 scripts/train.py \
    training.speed_preset=null \
    training.gradient_checkpointing_layers=2 \
    dataloader=robotwin \
    dataloader.dataset_dir=assets/benchmark_data/robotwin2.0/dataset \
    dataloader.variant=clean_50 \
    training.finetune_ckpt_path=assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model \
    training.num_epochs=null training.max_steps=300 training.batch_size=16 \
    training.gradient_accumulation_steps=1 training.save_steps=0 \
    training.output_path=outputs/hcu_openwam_cached \
    project.wandb.project=null project.seed=42
```

### 4.3 快速验证（单任务子集）

只需验证单任务打通时，可在上述训练或缓存命令中追加：

```bash
'+dataloader.tasks=[blocks_ranking_size]' training.max_steps=20
```

调试期间如需临时关闭全部 `torch.compile` 路径，可在 `turbo-physai run` 参数中增加 `--set TURBO_PHYSAI_DISABLE_TORCH_COMPILE=1`。

## 5. 已知约束

- 本接入面向原生 Wan22Ti2v VAE38/T5、ZeRO-2、`gradient_accumulation_steps=1`、`DataLoader num_workers > 0`、开启 gradient checkpointing 且关闭 CPU offload 的训练配置。
- `runtime.yaml` 使用 `PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.8`，在 DTK 26.10 + PyTorch 2.13 环境下请勿额外设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
