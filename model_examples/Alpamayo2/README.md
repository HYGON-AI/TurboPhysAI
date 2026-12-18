# Alpamayo 2 应用说明

## 1. 模型简介

[Alpamayo 2 Super](https://github.com/NVlabs/alpamayo2) 是面向自动驾驶的 34B 多任务模型，由 32B 视觉语言模型（VLM）和 2B 动作专家组成。使用 [NVIDIA PhysicalAI-Autonomous-Vehicles（PAI）](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles) 数据集训练。本接入采用官方两阶段监督微调配方：

- **Stage 1：VLM 全参数微调。** 更新视觉编码器、语言模型和 LM head，冻结动作专家。输入多相机视频和自车历史轨迹，将真实未来轨迹离散成 token，通过自回归交叉熵损失训练 VLM 预测未来轨迹。
- **Stage 2：动作专家全参数微调。** 冻结 VLM，更新动作输入投影、专家网络和动作输出投影。以 VLM 的 KV cache 为条件，以真实未来轨迹为监督，通过扩散训练学习连续轨迹生成。

## 2. 优化接入基线

TurboPhysAI 的优化基于 Alpamayo2 官方训练配方仓库 [alpamayo-recipes](https://github.com/NVlabs/alpamayo-recipes) commit `622f9d23ff9e4961ba8c6aac71367776cdf6b016` 接入，模型源码仓库 [alpamayo2](https://github.com/NVlabs/alpamayo2) 固定为 commit `9596749e33552468f3ae70da8c237bdd0401e59a`。优化接入基线的使用建议见[模型支持清单](../../docs/zh/models/support_list.md)。

## 3. 构建训练环境

### 3.1 创建容器并安装 TurboPhysAI

请先按照[安装指南](../../docs/zh/get_started/installation.md#使用配套镜像)，使用匹配 Python 3.12、DTK 26.10 和海光 PyTorch 2.13 的 VLA 配套镜像创建容器并安装 TurboPhysAI。下文命令均在容器内执行。

### 3.2 获取模型源码

```bash
cd /workspace

git clone https://github.com/NVlabs/alpamayo-recipes.git
git -C /workspace/alpamayo-recipes checkout --detach 622f9d23ff9e4961ba8c6aac71367776cdf6b016

git clone https://github.com/NVlabs/alpamayo2.git
git -C /workspace/alpamayo2 checkout --detach 9596749e33552468f3ae70da8c237bdd0401e59a
```

### 3.3 安装训练依赖

使用容器内的 `/usr/local/bin/python3` 安装依赖。请勿执行 `uv sync`，以免安装 CUDA 版 PyTorch。

```bash
cd /workspace
/usr/local/bin/python3 -m pip install \
  huggingface_hub==0.36.0 transformers==4.57.1 accelerate==1.14.0 \
  av==18.0.0 hydra-core==1.3.4 hydra-colorlog==1.2.0 \
  mediapy==1.2.7 physical-ai-av==0.2.2 torchmetrics==1.8.2 \
  opencv-python==5.0.0.93 rich==15.0.0 wandb==0.28.1 pytest==8.4.2 \
  ninja wheel 'setuptools<81'

source /opt/dtk/env.sh
/usr/local/bin/python3 -m pip install --no-deps hjson msgpack py-cpuinfo
/usr/local/bin/python3 -m pip install --no-deps --only-binary=:all: \
  --index-url https://pypi.sourcefind.cn/nightly/dtk2610/+simple/ \
  'deepspeed==0.19.7+dtk2610.torch2130.2611241241.g0b8d6a'

/usr/local/bin/python3 -m pip install --no-deps -e /workspace/alpamayo2 \
  -e /workspace/alpamayo-recipes/src \
  -e /workspace/alpamayo-recipes/recipes/alpamayo2_sft
```

## 4. 数据集与权重

模型权重和数据集需要 Hugging Face 访问权限。请先在[模型页面](https://huggingface.co/nvidia/Alpamayo2-Super)和[数据集页面](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)阅读并确认许可条款，并按页面要求申请访问权限。

### 4.1 下载模型权重

按照 [NVIDIA 官方说明](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/README.md#model-access)，下载完整模型快照：

```bash
export MODEL_DIR=/workspace/alpamayo2-super
huggingface-cli download nvidia/Alpamayo2-Super --local-dir "$MODEL_DIR"
```

下载目录应包含模型配置、tokenizer、processor 文件和全部权重分片。

### 4.2 下载数据集

参考 [NVIDIA 官方数据准备说明](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/README.md#prepare-pai-chunks-099)，下载 chunk 0–99 的 7 路相机、标定和 egomotion 数据：

```bash
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
cd /workspace/alpamayo-recipes

/usr/local/bin/python3 scripts/download_pai.py \
  --chunk-ids 0-100 \
  --camera \
    camera_cross_left_120fov \
    camera_front_wide_120fov \
    camera_cross_right_120fov \
    camera_rear_left_70fov \
    camera_rear_tele_30fov \
    camera_rear_right_70fov \
    camera_front_tele_30fov \
  --calibration camera_intrinsics sensor_extrinsics \
  --labels egomotion \
  --output-dir "$PAI_DIR"
```

准备与训练涉及的主要一级目录及用途如下：

```text
/workspace/
├── alpamayo2/                                        # Alpamayo2 模型源码
├── alpamayo-recipes/                                 # 官方训练配方、训练入口和数据下载工具
├── alpamayo2-super/                                  # 预训练权重、模型配置及 tokenizer/processor 文件
├── PhysicalAI-Autonomous-Vehicles-stage1-7cam/         # 7 路相机视频、标定、egomotion 标签及数据索引
├── logs/                                            # 训练时生成，保存终端运行日志
└── outputs/                                         # 训练时生成，保存训练配置和运行输出
```

## 5. 单节点八卡 Stage 1 训练

下表对照[官方基础配方](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/configs/sft_base.yaml)与单机八卡启动参数。单机八卡示例将梯度累积设为 1，便于逐步测量吞吐。

跨 epoch 续训时，`alpamayo2.resume_sampler_epoch` 在跳过已训练批次后保留采样器的 epoch。

| 变量 / 参数 | 官方默认值 | 单机八卡 HCU | 说明 |
| --- | --- | --- | --- |
| `MODEL_DIR` | `nvidia/Alpamayo2-Super` | `/workspace/alpamayo2-super` | 初始模型权重目录 |
| `PAI_DIR` | 需指定 | `/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam` | 数据集目录 |
| `NUM_WORKERS` | `4` | `4` | 每个训练进程的 DataLoader worker 数 |
| `trainer.dataloader_pin_memory` | `true` | `false` | 关闭锁页内存，减少对主机锁页内存的需求 |
| `OMP_NUM_THREADS` | 未指定 | `1` | 每个进程的 OpenMP 线程数 |
| `GRADIENT_ACCUMULATION_STEPS` | `16` | `1` | 每卡 1 个样本，每步更新一次，全局 batch size 为 8 |
| `MAX_STEPS` | `100000` | `100000` | 目标总步数，包含续训前已完成的步数 |
| `LOGGING_STEPS` | `5` | `1` | 每个优化器更新步记录一次训练指标 |
| `SAVE_STRATEGY` | `steps` | `steps` | `steps` 按步保存 checkpoint；`no` 不保存 |
| `SAVE_STEPS` | `500` | `500` | checkpoint 保存间隔；`SAVE_STRATEGY=steps` 时生效 |
| `RESUME_CHECKPOINT` | `null` | `null` | 从头训练；续训时填写完整 checkpoint 目录的绝对路径 |
| `data.train_dataset.chunk_ids` | `0-99` | `0-99` | 训练集使用 chunk 0–98 |
| `data.val_dataset.chunk_ids` | `99-100` | `99-100` | 验证集使用 chunk 99 |
| `trainer.deepspeed` | `configs/deepspeed/zero3.json` | `configs/deepspeed/zero3_optimizer_offload.json` | 将优化器状态和更新卸载到 CPU，降低显存占用。关闭时使用官方默认配置 |

单卡显存小于 **96 GiB** 时，请同时启用 CPU offload 并恢复完整重计算。

- 在 `--log-report` 与单独的 `--` 之间添加 `--disable-group alpamayo2.reduce_recompute`。
- 保留默认参数 `trainer.deepspeed=configs/deepspeed/zero3_optimizer_offload.json`。

```bash
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
NUM_WORKERS=4
GRADIENT_ACCUMULATION_STEPS=1
MAX_STEPS=100000
LOGGING_STEPS=1
SAVE_STRATEGY=steps
SAVE_STEPS=500
RESUME_CHECKPOINT=null

source /opt/dtk/env.sh
export OMP_NUM_THREADS=1
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export LD_LIBRARY_PATH="/opt/hyhal/lib:${LD_LIBRARY_PATH:-}"

cd /workspace/alpamayo-recipes/recipes/alpamayo2_sft
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/workspace/outputs/alpamayo2-stage1-${STAMP}"
LOG_FILE="/workspace/logs/alpamayo2-stage1-${STAMP}.log"
mkdir -p /workspace/logs "$OUTPUT_DIR"
set -o pipefail

TURBO_CONFIG_DIR="$(/usr/local/bin/python3 -c 'from pathlib import Path; import turbo_physai; print(Path(turbo_physai.__file__).resolve().parent / "optimizations/models/alpamayo2/stage1/configs")')"

/usr/local/bin/turbo-physai run \
  --optimization-config "$TURBO_CONFIG_DIR/optimization.yaml" \
  --runtime-config "$TURBO_CONFIG_DIR/runtime.yaml" \
  --log-report \
  -- \
  /usr/local/bin/torchrun \
    --standalone --nnodes=1 --nproc_per_node=8 \
    -m alpamayo2_sft.train_hf \
    --config-path pkg://alpamayo2_sft/configs \
    --config-name sft_stage1 \
    model.pretrained_model_name_or_path="$MODEL_DIR" \
    data.train_dataset.local_dir="$PAI_DIR" \
    data.train_dataset.chunk_ids="0-99" \
    data.val_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.chunk_ids="99-100" \
    trainer.deepspeed=configs/deepspeed/zero3_optimizer_offload.json \
    trainer.dataloader_num_workers="$NUM_WORKERS" \
    trainer.dataloader_pin_memory=false \
    trainer.gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
    trainer.max_steps="$MAX_STEPS" \
    trainer.logging_steps="$LOGGING_STEPS" \
    trainer.save_steps="$SAVE_STEPS" \
    +trainer.save_strategy="$SAVE_STRATEGY" \
    trainer.resume_from_checkpoint="$RESUME_CHECKPOINT" \
    paths.output_dir="$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"
```

## 6. 单节点八卡 Stage 2 训练

Stage 2 默认开启 FA2 分段 padding、融合 RoPE 和 K/V 队列控制。融合 RoPE 使用配套镜像中 AITER 预编译的 `module_rope_general_fwd` 和 `module_rope_general_bwd` 扩展。

调度缓存保存在容器内 `/tmp/alpamayo2-compile/stage2/schedules`，TorchInductor 和 Triton 分别复用 `/tmp/alpamayo2-compile/inductor/default` 和 `/tmp/alpamayo2-compile/triton/default`。

下表对照[官方基础配方](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/configs/sft_base.yaml)和 [Stage 2 配方](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/configs/sft_stage2.yaml)与单机八卡启动参数。单机八卡示例将梯度累积设为 1，便于逐步测量吞吐。

| 变量 / 参数 | 官方默认值 | 单机八卡 HCU | 说明 |
| --- | --- | --- | --- |
| `MODEL_DIR` | `nvidia/Alpamayo2-Super` | `/workspace/alpamayo2-super` | 初始模型权重目录 |
| `STAGE1_VLM_CHECKPOINT` | `null` | `null` | 默认使用发布模型的 VLM。接续 Stage 1 时，填写包含 `model.safetensors` 或其分片索引的 checkpoint 目录 |
| `PAI_DIR` | 需指定 | `/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam` | 数据集目录 |
| `NUM_WORKERS` | `4` | `4` | 每个训练进程的 DataLoader worker 数 |
| `trainer.dataloader_pin_memory` | `true` | `false` | 关闭锁页内存，减少对主机锁页内存的需求 |
| `OMP_NUM_THREADS` | 未指定 | `1` | 每个进程的 OpenMP 线程数 |
| `GRADIENT_ACCUMULATION_STEPS` | `32` | `1` | 每卡 1 个样本，每步更新一次，全局 batch size 为 8 |
| `MAX_STEPS` | `64000` | `100000` | 示例采用与 Stage 1 相同的训练步数上限，包含续训前已完成的步数 |
| `LOGGING_STEPS` | `5` | `1` | 每个优化器更新步记录一次训练指标 |
| `SAVE_STRATEGY` | `steps` | `steps` | `steps` 按步保存 checkpoint；`no` 不保存 |
| `SAVE_STEPS` | `500` | `500` | checkpoint 保存间隔；`SAVE_STRATEGY=steps` 时生效 |
| `RESUME_CHECKPOINT` | `null` | `null` | 从头训练；续训时填写完整 checkpoint 目录的绝对路径 |
| `data.train_dataset.chunk_ids` | `0-99` | `0-99` | 训练集使用 chunk 0–98 |
| `data.val_dataset.chunk_ids` | `99-100` | `99-100` | 验证集使用 chunk 99 |
| `trainer.deepspeed` | `configs/deepspeed/zero3.json` | `configs/deepspeed/zero3.json` | ZeRO-3 配置 |

```bash
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
STAGE1_VLM_CHECKPOINT=null  # 可选 Stage1 权重目录（含 model.safetensors 或其索引）；null 使用发布模型 VLM
NUM_WORKERS=4
GRADIENT_ACCUMULATION_STEPS=1
MAX_STEPS=100000
LOGGING_STEPS=1
SAVE_STRATEGY=steps
SAVE_STEPS=500
RESUME_CHECKPOINT=null

source /opt/dtk/env.sh
export OMP_NUM_THREADS=1
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_BUFFER_EXTRA_SIZE=0
export TORCH_BLAS_PREFER_HIPBLASLT=1
export LD_LIBRARY_PATH="/opt/hyhal/lib:${LD_LIBRARY_PATH:-}"
unset GPU_MAX_HW_QUEUES MIOPEN_FIND_MODE PYTORCH_MIOPEN_SUGGEST_NHWC

cd /workspace/alpamayo-recipes/recipes/alpamayo2_sft
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/workspace/outputs/alpamayo2-stage2-${STAMP}"
LOG_FILE="/workspace/logs/alpamayo2-stage2-${STAMP}.log"
mkdir -p /workspace/logs "$OUTPUT_DIR"
set -o pipefail

TURBO_CONFIG_DIR="$(/usr/local/bin/python3 -c 'from pathlib import Path; import turbo_physai; print(Path(turbo_physai.__file__).resolve().parent / "optimizations/models/alpamayo2/stage2/configs")')"

/usr/local/bin/turbo-physai run \
  --optimization-config "$TURBO_CONFIG_DIR/optimization.yaml" \
  --runtime-config "$TURBO_CONFIG_DIR/runtime.yaml" \
  --log-report \
  -- \
  /usr/local/bin/torchrun \
    --standalone --nnodes=1 --nproc_per_node=8 \
    -m alpamayo2_sft.train_hf \
    --config-path pkg://alpamayo2_sft/configs \
    --config-name sft_stage2 \
    model.pretrained_model_name_or_path="$MODEL_DIR" \
    model.stage1_vlm_checkpoint_path="$STAGE1_VLM_CHECKPOINT" \
    data.train_dataset.local_dir="$PAI_DIR" \
    data.train_dataset.chunk_ids="0-99" \
    data.val_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.chunk_ids="99-100" \
    trainer.deepspeed=configs/deepspeed/zero3.json \
    trainer.dataloader_num_workers="$NUM_WORKERS" \
    trainer.dataloader_pin_memory=false \
    trainer.gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
    trainer.max_steps="$MAX_STEPS" \
    trainer.logging_steps="$LOGGING_STEPS" \
    trainer.save_steps="$SAVE_STEPS" \
    +trainer.save_strategy="$SAVE_STRATEGY" \
    trainer.resume_from_checkpoint="$RESUME_CHECKPOINT" \
    paths.output_dir="$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"
```

## 7. 确认优化生效

两个阶段的启动命令均启用 `--log-report`。在训练日志 `$LOG_FILE` 中查找 rank 0 输出的 `TURBO_PHYSAI_OPTIMIZATION_REPORT_BEGIN`，检查以下内容：

- `Summary` 中的 `blocked`、`failed` 和 `rolled_back` 均为 `0`。
- `Execution` 中每个预期启用的优化组均显示 `status=applied`。如出现 `skipped`，核对组名和跳过原因。

`applied` 表示引擎已安装该组的替换逻辑。带运行时条件的优化仅在条件满足时执行。例如，Stage 1 后缀 LM head 仅用于带监督掩码的 VLM 训练。
