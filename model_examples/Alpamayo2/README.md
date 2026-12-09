# Alpamayo 2 应用说明

本文介绍在海光 HCU 上准备 [Alpamayo 2 Super](https://github.com/NVlabs/alpamayo2) Stage 1 / Stage 2 环境、安装 TurboPhysAI，并启动单节点八卡训练。

## 1. 启动容器

容器启动参数参考[安装指南](../../docs/zh/get_started/installation.md#使用产品镜像)：

```bash
export ALPA_WORKSPACE="$HOME/alpamayo2"
mkdir -p "$ALPA_WORKSPACE"
export CONTAINER_NAME=alpamayo2-v1
export IMAGE=dit-vla-wm-base:ubuntu22.04-dtk26.10-torch2.13-py3.12-cuiqi-80fkhsqb

docker run -dit \
  --network=host \
  --name="$CONTAINER_NAME" \
  --privileged \
  --device=/dev/kfd \
  --device=/dev/dri \
  --ipc=host \
  --shm-size=512G \
  --group-add video \
  --cap-add=SYS_PTRACE \
  --security-opt seccomp=unconfined \
  -u root \
  --ulimit stack=-1:-1 \
  --ulimit memlock=-1:-1 \
  --workdir=/workspace \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$ALPA_WORKSPACE:/workspace" \
  "$IMAGE" \
  /bin/bash

docker exec -it "$CONTAINER_NAME" bash
```

## 2. 获取模型源码

以下命令在容器内执行：

```bash
cd /workspace

git clone https://github.com/NVlabs/alpamayo-recipes.git
git -C /workspace/alpamayo-recipes checkout --detach 622f9d23ff9e4961ba8c6aac71367776cdf6b016

git clone https://github.com/NVlabs/alpamayo2.git
git -C /workspace/alpamayo2 checkout --detach 9596749e33552468f3ae70da8c237bdd0401e59a
```

## 3. 安装训练环境

基础镜像提供 Python 3.12、DTK 26.10 和海光 PyTorch 2.13。直接使用容器内的 `/usr/local/bin/python3` 安装依赖；不要直接执行可能安装 CUDA 版 PyTorch 的官方 `uv sync`。安装会改变当前容器中该 Python 环境的包，不会修改基础镜像。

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

## 4. 获取并安装 TurboPhysAI

继续使用容器内的 `/usr/local/bin/python3` 执行：

```bash
git clone --branch alpamayo2-two-stages --single-branch \
  https://github.com/Coulsonq/TurboPhysAI.git /workspace/TurboPhysAI

/usr/local/bin/python3 -m pip install --no-build-isolation /workspace/TurboPhysAI
```

## 5. 数据集与权重

模型权重和数据集需要 Hugging Face 访问权限。请先在[模型页面](https://huggingface.co/nvidia/Alpamayo2-Super)和[数据集页面](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)阅读并确认许可条款，并按页面要求申请访问权限。

### 5.1 下载模型权重

按照 [NVIDIA 官方说明](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/README.md#model-access)，下载完整模型快照：

```bash
export MODEL_DIR=/workspace/alpamayo2-super
huggingface-cli download nvidia/Alpamayo2-Super --local-dir "$MODEL_DIR"
```

下载目录应包含模型配置、tokenizer、processor 文件和全部权重分片。

### 5.2 下载数据集

参考 [NVIDIA 官方数据准备说明](https://github.com/NVlabs/alpamayo-recipes/blob/622f9d23ff9e4961ba8c6aac71367776cdf6b016/recipes/alpamayo2_sft/README.md#prepare-pai-chunks-099)，下载 chunk 0 的 7 路相机、标定和 egomotion 数据：

```bash
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
cd /workspace/alpamayo-recipes

/usr/local/bin/python3 scripts/download_pai.py \
  --chunk-ids 0-1 \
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
├── TurboPhysAI/                                      # TurboPhysAI 框架、Alpamayo2 优化代码和配置
├── alpamayo2/                                        # Alpamayo2 模型源码
├── alpamayo-recipes/                                 # 官方训练配方、训练入口和数据下载工具
├── alpamayo2-super/                                  # 预训练权重、模型配置及 tokenizer/processor 文件
├── PhysicalAI-Autonomous-Vehicles-stage1-7cam/         # 7 路相机视频、标定、egomotion 标签及数据索引
├── alpamayo2-compile/                                # 训练时生成，存放 TorchInductor、Triton 编译缓存
├── logs/                                            # 训练时生成，保存终端运行日志
└── outputs/                                         # 训练时生成，保存训练配置和运行输出
```

## 6. 单节点八卡 Stage 1 训练

| 变量 / 参数 | 默认值 / 路径 | 用途 |
| --- | --- | --- |
| `MODEL_DIR` | `/workspace/alpamayo2-super` | 初始模型权重目录 |
| `PAI_DIR` | `/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam` | 数据集目录 |
| `NUM_WORKERS` | `4` | 每个训练进程的 DataLoader worker 数 |
| `OMP_NUM_THREADS` | `1` | 每个进程的 OpenMP 线程数 |
| `GRADIENT_ACCUMULATION_STEPS` | `1` | 梯度累积次数 |
| `MAX_STEPS` | `100000` | 目标总步数，包含续训前已完成的步数 |
| `SAVE_STEPS` | `500` | 每隔多少个优化器更新步保存一次完整 checkpoint |
| `RESUME_CHECKPOINT` | `null` | 从头训练；续训时改为已有完整 checkpoint 目录的绝对路径 |
| `data.*.chunk_ids` | `0-1` | 数据分块范围，格式为 `起始-结束`（左闭右开）；训练集和验证集可分别配置 |
| `trainer.deepspeed` | `configs/deepspeed/zero3_optimizer_offload.json` | 直接使用官方全量 CPU optimizer offload 配置，`pin_memory=true`、`ratio` 默认 `1` |
| `OUTPUT_DIR` | `/workspace/outputs/alpamayo2-stage1-${STAMP}` | 本次运行输出目录；`STAMP` 为启动时间戳 |
| checkpoint 目录 | `$OUTPUT_DIR/checkpoint-<step>/` | 保存模型权重和完整续训状态 |
| `LOG_FILE` | `/workspace/logs/alpamayo2-stage1-${STAMP}.log` | 本次训练日志 |

CPU offload 配置独立于 compile 开关：关闭四区域 compile 后仍默认使用全量 CPU offload。四区域 compile 仅支持 `ratio=1`；不兼容部分 offload 或关闭 offload 的配置。`alpamayo2.cpu_adam_compat` 独立处理 CPUAdam 启动时的 CPU 信息查询，不依赖 compile。Runtime 保持 NUMA 绑定开启。

```bash
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
NUM_WORKERS=4
GRADIENT_ACCUMULATION_STEPS=1
MAX_STEPS=100000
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

/usr/local/bin/turbo-physai run \
  --optimization-config /workspace/TurboPhysAI/turbo_physai/optimizations/models/alpamayo2/stage1/configs/optimization.yaml \
  --runtime-config /workspace/TurboPhysAI/turbo_physai/optimizations/models/alpamayo2/stage1/configs/runtime.yaml \
  --log-report \
  -- \
  /usr/local/bin/torchrun \
    --standalone --nnodes=1 --nproc_per_node=8 \
    -m alpamayo2_sft.train_hf \
    --config-path pkg://alpamayo2_sft/configs \
    --config-name sft_stage1 \
    model.pretrained_model_name_or_path="$MODEL_DIR" \
    data.train_dataset.local_dir="$PAI_DIR" \
    data.train_dataset.chunk_ids="0-1" \
    data.val_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.chunk_ids="0-1" \
    trainer.deepspeed=configs/deepspeed/zero3_optimizer_offload.json \
    trainer.dataloader_num_workers="$NUM_WORKERS" \
    trainer.gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
    trainer.max_steps="$MAX_STEPS" \
    trainer.save_steps="$SAVE_STEPS" \
    +trainer.save_strategy=steps \
    trainer.resume_from_checkpoint="$RESUME_CHECKPOINT" \
    paths.output_dir="$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"
```

## 7. 单节点八卡 Stage 2 训练

Stage 1 与 Stage 2 的实现和配置分别位于 `turbo_physai/optimizations/models/alpamayo2/stage1/`、`stage2/`，各自使用独立的 Catalog、Recipe、生成配置及 RuntimeConfig。

Stage 2 冻结 VLM、训练轨迹专家，启用 VLM FA2、跳过无用 VLM LM head、padding 裁剪、BF16 梯度通信和六区域 DeepCompile；专家 Attention 使用 SDPA。

Stage 2 训练选择官方 `sft_stage2` 配方和 `configs/deepspeed/zero3.json`，并在 Turbo 启动参数中选择下列配置：

| 参数 | 路径 |
| --- | --- |
| `--optimization-config` | `/workspace/TurboPhysAI/turbo_physai/optimizations/models/alpamayo2/stage2/configs/optimization.yaml` |
| `--runtime-config` | `/workspace/TurboPhysAI/turbo_physai/optimizations/models/alpamayo2/stage2/configs/runtime.yaml` |

两个 Stage 的 RuntimeConfig 均复用 `/workspace/alpamayo2-compile/` 下的 TorchInductor、Triton 缓存。

以下命令按当前八卡配置启动：每卡 batch size 为 1、梯度累积为 1，默认运行 12 step。修改 `MAX_STEPS` 可调整训练步数；此示例关闭 checkpoint 保存。

`STAGE1_VLM_CHECKPOINT=null` 时使用发布模型中的 VLM 权重；衔接 Stage 1 训练结果时，将其改为包含 `model.safetensors` 或 `model.safetensors.index.json` 的 Hugging Face checkpoint 目录。

```bash
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
STAGE1_VLM_CHECKPOINT=null
NUM_WORKERS=4
GRADIENT_ACCUMULATION_STEPS=1
MAX_STEPS=12

source /opt/dtk/env.sh
export OMP_NUM_THREADS=1
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export HIP_BUFFER_EXTRA_SIZE=0
export LD_LIBRARY_PATH="/opt/hyhal/lib:${LD_LIBRARY_PATH:-}"
unset GPU_MAX_HW_QUEUES MIOPEN_FIND_MODE PYTORCH_MIOPEN_SUGGEST_NHWC

cd /workspace/alpamayo-recipes/recipes/alpamayo2_sft
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/workspace/outputs/alpamayo2-stage2-${STAMP}"
LOG_FILE="/workspace/logs/alpamayo2-stage2-${STAMP}.log"
mkdir -p /workspace/logs "$OUTPUT_DIR"
set -o pipefail

/usr/local/bin/turbo-physai run \
  --optimization-config /workspace/TurboPhysAI/turbo_physai/optimizations/models/alpamayo2/stage2/configs/optimization.yaml \
  --runtime-config /workspace/TurboPhysAI/turbo_physai/optimizations/models/alpamayo2/stage2/configs/runtime.yaml \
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
    data.train_dataset.chunk_ids="0-1" \
    data.val_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.chunk_ids="0-1" \
    trainer.deepspeed=configs/deepspeed/zero3.json \
    trainer.dataloader_num_workers="$NUM_WORKERS" \
    trainer.gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
    trainer.max_steps="$MAX_STEPS" \
    trainer.logging_steps=1 \
    +trainer.save_strategy=no \
    paths.output_dir="$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"
```
