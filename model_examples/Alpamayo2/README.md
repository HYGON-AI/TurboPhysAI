# Alpamayo 2 应用说明

本文介绍在海光 HCU 上准备 [Alpamayo 2 Super](https://github.com/NVlabs/alpamayo2) Stage 1 环境、安装 TurboPhysAI，并启动单节点八卡训练。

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
git clone --branch alpamayo2-no-comm-overlap-7opt --single-branch \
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
| `NUM_WORKERS` | `2` | 每个训练进程的 DataLoader worker 数 |
| `GRADIENT_ACCUMULATION_STEPS` | `1` | 梯度累积次数 |
| `CPU_OFFLOAD_RATIO` | `0` | `0` 关闭 CPU optimizer offload；`0 < ratio <= 1` 开启并设置卸载比例 |
| `MAX_STEPS` | `100000` | 目标总步数，包含续训前已完成的步数 |
| `SAVE_STEPS` | `500` | 每隔多少个优化器更新步保存一次完整 checkpoint |
| `RESUME_CHECKPOINT` | `null` | 从头训练；续训时改为已有完整 checkpoint 目录的绝对路径 |
| `data.*.chunk_ids` | `0-1` | 数据分块范围，格式为 `起始-结束`（左闭右开）；训练集和验证集可分别配置 |
| `trainer.deepspeed` | `$OUTPUT_DIR/zero3.json` | 由官方 `configs/deepspeed/zero3.json` 生成，按 `CPU_OFFLOAD_RATIO` 设置 optimizer offload |
| `OUTPUT_DIR` | `/workspace/outputs/alpamayo2-stage1-${STAMP}` | 本次运行输出目录；`STAMP` 为启动时间戳 |
| checkpoint 目录 | `$OUTPUT_DIR/checkpoint-<step>/` | 保存模型权重和完整续训状态 |
| `LOG_FILE` | `/workspace/logs/alpamayo2-stage1-${STAMP}.log` | 本次训练日志 |

启动前设置 `export CPU_OFFLOAD_RATIO=0` 关闭 CPU optimizer offload，或设置 `export CPU_OFFLOAD_RATIO=0.3` 使用部分卸载、`export CPU_OFFLOAD_RATIO=1` 使用全量卸载；不设置时默认为 `0`。比例按 DeepSpeed 参数子组生效，较低比例仍可能 OOM。下方命令只在本次输出目录生成配置，保留官方配置和原 7opt 优化项选择。

```bash
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
export CPU_OFFLOAD_RATIO="${CPU_OFFLOAD_RATIO:-0}"
NUM_WORKERS=2
GRADIENT_ACCUMULATION_STEPS=1
MAX_STEPS=100000
SAVE_STEPS=500
RESUME_CHECKPOINT=null

source /opt/dtk/env.sh
export OMP_NUM_THREADS=4
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export LD_LIBRARY_PATH="/opt/hyhal/lib:${LD_LIBRARY_PATH:-}"

cd /workspace/alpamayo-recipes/recipes/alpamayo2_sft
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/workspace/outputs/alpamayo2-stage1-${STAMP}"
LOG_FILE="/workspace/logs/alpamayo2-stage1-${STAMP}.log"
mkdir -p /workspace/logs "$OUTPUT_DIR"
set -o pipefail

export DEEPSPEED_CONFIG="$OUTPUT_DIR/zero3.json"
/usr/local/bin/python3 - <<'PY' || exit 1
import json
import os
from pathlib import Path

ratio = float(os.environ["CPU_OFFLOAD_RATIO"])
if not 0 <= ratio <= 1:
    raise ValueError("CPU_OFFLOAD_RATIO must be between 0 and 1")
config = json.loads(Path("configs/deepspeed/zero3.json").read_text())
zero = config["zero_optimization"]
if ratio == 0:
    zero.pop("offload_optimizer", None)
else:
    zero["offload_optimizer"] = {
        "device": "cpu", "pin_memory": True, "ratio": ratio,
    }
Path(os.environ["DEEPSPEED_CONFIG"]).write_text(json.dumps(config, indent=2) + "\n")
PY

/usr/local/bin/turbo-physai run \
  --optimization-config /workspace/TurboPhysAI/turbo_physai/optimizations/models/alpamayo2/configs/optimization.yaml \
  --runtime-config /workspace/TurboPhysAI/turbo_physai/optimizations/models/alpamayo2/configs/runtime.yaml \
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
    trainer.deepspeed="$DEEPSPEED_CONFIG" \
    trainer.dataloader_num_workers="$NUM_WORKERS" \
    trainer.gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
    trainer.max_steps="$MAX_STEPS" \
    trainer.save_steps="$SAVE_STEPS" \
    +trainer.save_strategy=steps \
    trainer.resume_from_checkpoint="$RESUME_CHECKPOINT" \
    paths.output_dir="$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"
```
