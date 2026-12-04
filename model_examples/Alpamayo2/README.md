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
| 当前配置 | 1 节点 × 8 卡 | 7 路 / 每路 4 帧 | BF16 | 1 | 1 | 2 | 开启 | ZeRO-3 | 100000 | 不保存 |

训练和验证均使用 chunk 0，样本是否重叠取决于数据集划分；此配置用于调试，不能代表完整数据集训练或独立验证。

八卡训练命令显式覆盖 `PYTHONPATH`，指向第 3 节确定的 `/workspace/deepspeed` 安装目录及模型、recipes 源码目录，确保使用指定的海光版 DeepSpeed。

```bash
# 模型权重目录与数据集目录
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
# 每个训练进程的 DataLoader worker 数，官方完整训练默认为 4
NUM_WORKERS=2
# 梯度累积次数，官方完整训练默认为 16
GRADIENT_ACCUMULATION_STEPS=1
# 训练 step 数，官方完整训练默认为 100000
MAX_STEPS=100000
source /opt/dtk/env.sh
# 启动 Python 训练进程前设置每进程 CPU 线程数
export OMP_NUM_THREADS=4
# 固定使用 workspace 中的海光版 DeepSpeed，覆盖旧 PYTHONPATH
export PYTHONPATH="/workspace/deepspeed:/workspace/alpamayo2/src:/workspace/alpamayo-recipes/recipes"
export HIP_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export LD_LIBRARY_PATH="/opt/hyhal/lib:${LD_LIBRARY_PATH:-}"

cd /workspace/alpamayo-recipes/recipes/alpamayo2_sft
mkdir -p /workspace/logs /workspace/outputs
STAMP="$(date +%Y%m%d_%H%M%S)"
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
    paths.output_dir="/workspace/outputs/alpamayo2-stage1-${STAMP}" \
    +trainer.save_strategy=no \
    2>&1 | tee "/workspace/logs/alpamayo2-stage1-${STAMP}.log"
```

默认使用 `configs/deepspeed/zero3.json`，不启用 CPU offload。根据实际目录修改 `MODEL_DIR` 和 `PAI_DIR`；命令通过 `NUM_WORKERS` 设置每个 rank 的 DataLoader worker 数，通过 `OMP_NUM_THREADS` 设置 CPU 线程数；当前分别为 2 和 4。通过 `GRADIENT_ACCUMULATION_STEPS` 和 `MAX_STEPS` 分别调整梯度累积次数和优化器更新步数。调整梯度累积次数会改变有效全局 batch size。`+trainer.save_strategy=no` 禁止保存 checkpoint；训练日志位于容器内 `/workspace/logs/`，对应宿主机 `$ALPA_WORKSPACE/logs/`。运行时配置设置 `HIP_BUFFER_EXTRA_SIZE=0`、`MIOPEN_FIND_MODE=1` 和 `PYTORCH_MIOPEN_SUGGEST_NHWC=1`。模型、数据和参数的实际使用以运行日志和生成的配置为准。

旧版自定义配置使用 `alpamayo2.dataloader_workers_omp` 的，需改为 `alpamayo2.padding_crop` 并重新生成配置；worker 和 OMP 线程数在上述启动命令中设置。

### 6.1 保存 checkpoint 与断点续训

第 6 节命令默认不保存 checkpoint。需要后续续训时，将训练命令中的 `+trainer.save_strategy=no` 替换为以下两个参数，仍放在 `2>&1 | tee` 之前：

```bash
    +trainer.save_strategy=steps \
    trainer.save_steps=20 \
```

这会每 20 个优化器更新步保存一次，生成 `${paths.output_dir}/checkpoint-20`、`checkpoint-40` 等目录。ZeRO-3 续训需要保留完整 checkpoint 目录，其中包含模型和优化器分片、学习率调度器、Trainer 进度及各 rank 的 RNG 状态；仅保留模型权重无法完整恢复训练。

续训时重新使用第 6 节的环境设置和八卡命令，将 `MAX_STEPS` 设为目标总步数，例如 `MAX_STEPS=300`，并在 `torchrun` 的训练参数中、`2>&1 | tee` 之前增加：

```bash
    trainer.resume_from_checkpoint="/workspace/outputs/alpamayo2-stage1-YYYYMMDD_HHMMSS/checkpoint-20" \
```

将 `YYYYMMDD_HHMMSS` 替换为原运行的实际时间戳，也可以直接指定其他已存在的完整 checkpoint 路径。框架从 checkpoint 读取 `global_step=20`，接着执行第 21 步；不需要手动设置计数器。`MAX_STEPS=300` 表示训练到总步数 300，因此从第 20 步恢复后还会执行 280 步；若需要额外训练 300 步，应设为 320。

模型、数据集、卡数、batch/梯度累积和优化配置应与保存时保持一致。现有 runtime 配置继续复用 Inductor/Triton 缓存，但新进程恢复后仍可能需要重新构建编译图。是否继续保存新的 checkpoint，由本次启动的保存策略决定。

## 7. 与官方配置的区别

| 项目 | 官方完整 Stage 1 | 本文八卡命令 |
| --- | --- | --- |
| 卡数 | 4 节点 × 8 卡 | 1 节点 × 8 卡 |
| 相机 / 帧 | 7 路 / 每路 4 帧 | 同官方完整配置 |
| 数据 chunk | 训练 0–98；验证 99 | 训练和验证均为 0 |
| 每卡 batch / 梯度累积 | 1 / 16 | 1 / 1 |
| 每进程 worker | 4 | 2；通过 `NUM_WORKERS` 调整 |
| 训练步数 | 100000 | 100000 |
| DeepSpeed | ZeRO-3 | ZeRO-3 |
| checkpoint | 默认保存，每 500 步 | 不保存 |

本文八卡命令使用海光镜像及其 PyTorch/DTK 环境，和官方 CUDA/H100 环境不同；启用第 4 节所述的完整优化组及 runtime 配置。路径、卡数、checkpoint 策略和可调整的 worker 以命令为准，其他未覆盖的训练参数由对应官方配置提供。
