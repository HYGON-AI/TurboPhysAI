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
/usr/local/bin/python3 -m pip install --target=/workspace/deepspeed --no-deps --only-binary=:all: \
  --index-url https://pypi.sourcefind.cn/nightly/dtk2610/+simple/ \
  'deepspeed==0.19.7+dtk2610.torch2130.2611241241.g0b8d6a'

/usr/local/bin/python3 -m pip install --no-deps -e /workspace/alpamayo2 \
  -e /workspace/alpamayo-recipes/src \
  -e /workspace/alpamayo-recipes/recipes/alpamayo2_sft
```

## 4. 获取并安装 TurboPhysAI

继续使用容器内的 `/usr/local/bin/python3` 执行：

```bash
git clone --branch alpamayo2-no-comm-overlap --single-branch \
  https://github.com/Coulsonq/TurboPhysAI.git /workspace/TurboPhysAI

/usr/local/bin/python3 -m pip install --no-build-isolation /workspace/TurboPhysAI
```

当前配置共启用 10 个优化组：LM-head 仅计算 loss 所需的后缀、按 128 对齐
裁剪训练 padding、FlashAttention 2、non-blocking H2D、视觉卷积布局、BF16 通信、
四区域 DeepCompile、梯度范数编译、梯度视图和避免重复参数 gather。

本分支通过海光 DeepSpeed 的 ZeRO-3 编译后端，对 Embedding、视觉 Encoder、
Qwen 文本主干和 LM head 启用四区域 `fullgraph=True` 编译，并保留非重入 checkpoint
及 RNG 状态。参数 AllGather 和梯度 ReduceScatter 使用 DeepCompile 默认通信器。
DeepCompile 扩展由 `/workspace/deepspeed` 中的海光 DeepSpeed 提供；Turbo 侧提供区域拆分、
输入元数据准备及 Python 兼容处理。梯度范数编译继续独立使用普通 `torch.compile`。
runtime 继续复用 `/workspace/alpamayo2-compile/` 下的 Inductor 与 Triton 缓存。
当前配置未指定自定义 rocBLAS 选优库。

padding 裁剪的短跑对照曾出现 loss 和梯度范数数值差异；尚未通过完整任务精度评测，
不能据此认定最终精度一致。本分支已完成八卡短训和 checkpoint-20 恢复后第 21–25 步的续训功能验证；这些短训结果不代表完整训练稳定性或最终精度等价。

## 5. 数据集与权重

模型权重和数据集需要 Hugging Face 访问权限。请先在[模型页面](https://huggingface.co/nvidia/Alpamayo2-Super)和[数据集页面](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles)阅读并确认许可条款，并按页面要求申请访问权限。然后在容器内登录：

```bash
hf auth login
hf auth whoami
```

登录时按提示输入 Hugging Face 访问令牌，不要将令牌写入命令、日志或文档。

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

准备与训练涉及的主要一级目录及用途如下；训练时生成的目录已在备注中注明：

```text
/workspace/
├── TurboPhysAI/                                      # TurboPhysAI 框架、Alpamayo2 优化代码和配置
├── deepspeed/                                        # 海光版 DeepSpeed 的独立安装目录
├── alpamayo2/                                        # Alpamayo2 模型源码
├── alpamayo-recipes/                                 # 官方训练配方、训练入口和数据下载工具
├── alpamayo2-super/                                  # 预训练权重、模型配置及 tokenizer/processor 文件
├── PhysicalAI-Autonomous-Vehicles-stage1-7cam/         # 7 路相机视频、标定、egomotion 标签及数据索引
├── alpamayo2-compile/                                # 训练时生成，存放 TorchInductor、Triton 编译缓存
├── logs/                                            # 训练时生成，保存终端运行日志
└── outputs/                                         # 训练时生成，保存训练配置和运行输出
```

## 6. 单节点八卡 Stage 1 训练

| 配置 | 节点 / 卡数 | 相机 / 帧数 | 精度 | 每卡 batch size | 梯度累积 | 每进程 worker | 重计算 | DeepSpeed | 训练步数 | checkpoint |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 官方配置 | 4 节点 × 8 卡 | 7 路 / 每路 4 帧 | BF16 | 1 | 16 | 4 | 开启 | ZeRO-3 | 100000 | 默认保存 |
| 当前配置 | 1 节点 × 8 卡 | 7 路 / 每路 4 帧 | BF16 | 1 | 1（可调整） | 2 | 开启 | ZeRO-3 | 100000（可调整） | 每 500 步保存（可调整） |

训练和验证均使用 chunk 0，样本是否重叠取决于数据集划分；此配置用于调试，不能代表完整数据集训练或独立验证。

从头训练和断点续训使用下面同一份命令，通过开头的变量设置梯度累积、保存间隔、目标总步数和恢复路径：

```bash
# 模型权重目录与数据集目录
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
# 每个训练进程的 DataLoader worker 数
NUM_WORKERS=2
# 梯度累积次数，默认 1
GRADIENT_ACCUMULATION_STEPS=1
# 目标总训练步数；续训时也表示包含已完成步数的总数
MAX_STEPS=100000
# 每隔多少个优化器更新步保存一次完整 checkpoint
SAVE_STEPS=500
# 从头训练保留 null；续训时改成已有 checkpoint 目录的完整路径
RESUME_CHECKPOINT=null
# 续训示例：将原运行时间戳替换为实际值，并使用上面相同的启动命令
# RESUME_CHECKPOINT="/workspace/outputs/alpamayo2-stage1-YYYYMMDD_HHMMSS/checkpoint-500"

source /opt/dtk/env.sh
export OMP_NUM_THREADS=4
# 固定使用 workspace 中的海光版 DeepSpeed，覆盖旧 PYTHONPATH
export PYTHONPATH="/workspace/deepspeed:/workspace/alpamayo2/src:/workspace/alpamayo-recipes/recipes"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export LD_LIBRARY_PATH="/opt/hyhal/lib:${LD_LIBRARY_PATH:-}"

cd /workspace/alpamayo-recipes/recipes/alpamayo2_sft
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="/workspace/outputs/alpamayo2-stage1-${STAMP}"
LOG_FILE="/workspace/logs/alpamayo2-stage1-${STAMP}.log"
mkdir -p /workspace/logs "$OUTPUT_DIR"
set -o pipefail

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
    trainer.deepspeed=configs/deepspeed/zero3.json \
    trainer.dataloader_num_workers="$NUM_WORKERS" \
    trainer.gradient_accumulation_steps="$GRADIENT_ACCUMULATION_STEPS" \
    trainer.max_steps="$MAX_STEPS" \
    trainer.save_steps="$SAVE_STEPS" \
    +trainer.save_strategy=steps \
    trainer.resume_from_checkpoint="$RESUME_CHECKPOINT" \
    paths.output_dir="$OUTPUT_DIR" \
    2>&1 | tee "$LOG_FILE"
```

`GRADIENT_ACCUMULATION_STEPS` 默认是 1；当前每卡 batch size 为 1，八卡有效全局 batch size 为 `8 × GRADIENT_ACCUMULATION_STEPS`。`SAVE_STEPS` 按优化器更新步计数，不是每次梯度累积中的 micro-step。默认使用 `configs/deepspeed/zero3.json`，不启用 CPU offload；worker 和 OMP 线程数分别为 2 和 4。

### 6.1 断点续训

续训时，将同一份启动命令开头的 `RESUME_CHECKPOINT` 从 `null` 改为实际保存的完整 checkpoint 目录；其他训练参数、环境设置和启动命令继续使用上面的配置。例如从第 20 步恢复并训练到总步数 300，将变量设为：

```bash
RESUME_CHECKPOINT="/workspace/outputs/alpamayo2-stage1-YYYYMMDD_HHMMSS/checkpoint-20"
MAX_STEPS=300
```

将示例时间戳替换为原运行的实际值。框架从 checkpoint 自动恢复计数器、权重、优化器、学习率调度器和各 rank 的 RNG 状态，接着执行第 21 步，并在总步数 300 时停止，即再执行 280 步；若希望额外训练 300 步，应设为 320。续训时仍由 `SAVE_STEPS` 控制新 checkpoint 的保存间隔。

模型、数据集、卡数、batch/梯度累积和优化配置应与保存时保持一致。runtime 配置继续复用 `/workspace/alpamayo2-compile/` 下的 Inductor/Triton 缓存，但新进程仍可能需要重新构建编译图。

### 6.2 权重、checkpoint 和日志位置

每次启动会创建新的 `OUTPUT_DIR` 和 `LOG_FILE`；续训读取原 checkpoint，新产生的配置、checkpoint 和日志写入本次运行的目录。

| 内容 | 容器内位置 |
| --- | --- |
| 模型权重和完整续训状态 | `$OUTPUT_DIR/checkpoint-<step>/`，例如 `checkpoint-500/` |
| 训练配置 | `$OUTPUT_DIR/config.yaml` |
| 终端训练日志 | `$LOG_FILE`，即 `/workspace/logs/alpamayo2-stage1-<本次时间戳>.log` |

`OUTPUT_DIR` 默认为 `/workspace/outputs/alpamayo2-stage1-<本次时间戳>`。按第 1 节的挂载方式，宿主机对应目录为 `$ALPA_WORKSPACE/outputs/alpamayo2-stage1-<本次时间戳>/`，日志位于 `$ALPA_WORKSPACE/logs/`。

ZeRO-3 的模型和优化器状态按 rank 分片保存。请保留整个 `checkpoint-<step>/` 目录，包括模型/优化器分片、Trainer 进度和 RNG 状态；仅复制一个权重文件无法完整恢复训练。

旧版自定义配置使用 `alpamayo2.dataloader_workers_omp` 的，需改为 `alpamayo2.padding_crop` 并重新生成配置；worker 和 OMP 线程数在上述启动命令中设置。
