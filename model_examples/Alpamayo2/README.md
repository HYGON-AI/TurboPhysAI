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
├── alpamayo2/                                        # Alpamayo2 模型源码
├── alpamayo-recipes/                                 # 官方训练配方、训练入口和数据下载工具
├── alpamayo2-super/                                  # 预训练权重、模型配置及 tokenizer/processor 文件
├── PhysicalAI-Autonomous-Vehicles-stage1-7cam/         # 7 路相机视频、标定、egomotion 标签及数据索引
├── alpamayo2-compile/                                # Stage 2 的 TorchInductor、Triton 编译缓存
├── logs/                                            # 训练时生成，保存终端运行日志
└── outputs/                                         # 训练时生成，保存训练配置和运行输出
```

## 5. 单节点八卡 Stage 1 训练

Stage 1 默认在容器内的 `/tmp/alpamayo2-compile/` 复用编译缓存。调度缓存由 `alpamayo2.compile_cache` 单独控制，依赖 `alpamayo2.zero3_module_compile`。关闭调度缓存后，四区域编译仍按原流程执行。DeepCompile 按区域分别保存前向和反向调度，只有各 rank 均命中且调度一致时才复用。修改某个区域后，其他区域仍可复用匹配的缓存。日志中的 `Stage1 schedule` 记录调度命中情况，Inductor 和 Triton 独立判断编译产物能否复用。

Stage 1 默认启用 `alpamayo2.reduce_recompute`。通过 `retain_last_text_layers: 32` 保留最后 32 层文本激活。前 32 层使用非重入 checkpoint，`save_attention: true` 保留注意力投影和海光 FA2 变长前向结果，MLP 仍按需重计算。将 `save_attention` 设为 `false` 可单独关闭注意力结果保留。视觉层的重计算策略不变。

Stage 1 的 `alpamayo2.zero3_module_compile` 默认设置 `segment_padding: true`。变长 FA2 将每条样本的左侧 padding 和有效 token 分段计算，再将 padding 位置的输出置零。此选项适用于连续左填充且注意力 dropout 为 0 的训练输入。设为 `false` 时按有效 token 索引提取和写回。

两项配置可分别在 Stage 1 的 [recipe.yaml](../../turbo_physai/optimizations/models/alpamayo2/stage1/configs/recipe.yaml) 中修改，修改后需重新生成配置。八卡短测中观察到梯度范数差异，长期收敛尚未验证。

Stage 1 默认启用后缀 LM head 优化。Transformer 仍处理完整上下文，词表投影仅计算首个受监督 token 的前一位置到序列末尾，保留原有两项加权交叉熵损失。此优化用于训练，返回值不包含完整 logits，可通过配置中的 `alpamayo2.loss_only_lm_head` 开关控制。

Stage 1 默认启用 `alpamayo2.gemm_layout`，依赖 `alpamayo2.zero3_module_compile`。它在 ZeRO-3 调度前匹配特定形状和步幅的 BF16 矩阵乘法，对下投影、K/V 投影及后缀 LM head 权重梯度选择连续的输入布局。可通过 `--disable-group alpamayo2.gemm_layout` 单独关闭。

Stage 1 默认启用 `alpamayo2.fused_rope`。文本注意力沿用 Qwen3-VL 的多模态位置编码表，调用 AITER 的 `rope_cached_2c_fwd` 和 `rope_cached_2c_bwd` 同时旋转 Q、K。验证环境使用海光 AITER `0.1.8+dtk2610.torch2130.2611032033.ga1a2bc`。融合计算的 BF16 舍入可能与原实现略有差异，可通过 `--disable-group alpamayo2.fused_rope` 关闭。

下列 Stage 1 优化默认开启。单独关闭某项时，在 `turbo-physai run` 的 `--` 前添加 `--disable-group` 和对应的 Group ID。

| Group ID | 作用与适用范围 |
| --- | --- |
| `alpamayo2.staged_allocator` | 模型初始化、首个训练步分别使用 32 MiB、128 MiB 的显存块拆分阈值，随后恢复默认。已设置 PyTorch 分配器环境变量时保留用户配置。 |
| `alpamayo2.embedding_grad` | 仅为当前批次出现的 token 分配 FP32 梯度累加空间，再写回完整词表梯度。依赖四区域编译。 |
| `alpamayo2.kv_pacing` | 在文本 K/V 投影处用设备事件限制预先提交的计算，减少 ZeRO-3 参数等待释放时占用的显存。依赖 `alpamayo2.gemm_layout`。 |

在 96 GiB HCU 上使用 `configs/deepspeed/zero3.json` 关闭 CPU offload 时，添加 `--disable-group alpamayo2.reduce_recompute` 保留完整重计算。

| 变量 / 参数 | 默认值 / 路径 | 说明 |
| --- | --- | --- |
| `MODEL_DIR` | `/workspace/alpamayo2-super` | 初始模型权重目录 |
| `PAI_DIR` | `/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam` | 数据集目录 |
| `NUM_WORKERS` | `4` | 每个训练进程的 DataLoader worker 数 |
| `trainer.dataloader_pin_memory` | `false` | 默认关闭 DataLoader 锁页内存 |
| `OMP_NUM_THREADS` | `1` | 每个进程的 OpenMP 线程数 |
| `GRADIENT_ACCUMULATION_STEPS` | `1` | 梯度累积次数 |
| `MAX_STEPS` | `100000` | 目标总步数，包含续训前已完成的步数 |
| `LOGGING_STEPS` | `1` | 日志记录间隔，单位为优化器更新步 |
| `SAVE_STRATEGY` | `steps` | `steps` 按步保存 checkpoint；`no` 不保存 |
| `SAVE_STEPS` | `500` | checkpoint 保存间隔；`SAVE_STRATEGY=steps` 时生效 |
| `RESUME_CHECKPOINT` | `null` | 从头训练；续训时填写完整 checkpoint 目录的绝对路径 |
| `data.*.chunk_ids` | `0-1` | 数据分块范围，左闭右开；训练集和验证集可分别修改 |
| `trainer.deepspeed`（开启 CPU offload，默认） | `configs/deepspeed/zero3_optimizer_offload.json` | 将优化器状态与更新卸载到 CPU；四区域 compile 下使用 `ratio=1` |
| `trainer.deepspeed`（关闭 CPU offload） | `configs/deepspeed/zero3.json` | 优化器状态与更新保留在 HCU |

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
    data.train_dataset.chunk_ids="0-1" \
    data.val_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.chunk_ids="0-1" \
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

| 变量 / 参数 | 默认值 / 路径 | 说明 |
| --- | --- | --- |
| `MODEL_DIR` | `/workspace/alpamayo2-super` | 初始模型权重目录 |
| `PAI_DIR` | `/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam` | 数据集目录 |
| `NUM_WORKERS` | `4` | 每个训练进程的 DataLoader worker 数 |
| `trainer.dataloader_pin_memory` | `false` | 默认关闭 DataLoader 锁页内存 |
| `OMP_NUM_THREADS` | `1` | 每个进程的 OpenMP 线程数 |
| `GRADIENT_ACCUMULATION_STEPS` | `1` | 梯度累积次数 |
| `MAX_STEPS` | `100000` | 目标总步数，包含续训前已完成的步数 |
| `LOGGING_STEPS` | `1` | 日志记录间隔，单位为优化器更新步 |
| `SAVE_STRATEGY` | `no` | `steps` 按步保存 checkpoint；`no` 不保存 |
| `SAVE_STEPS` | `500` | checkpoint 保存间隔；`SAVE_STRATEGY=steps` 时生效 |
| `RESUME_CHECKPOINT` | `null` | 从头训练；续训时填写完整 checkpoint 目录的绝对路径 |
| `data.*.chunk_ids` | `0-1` | 数据分块范围，左闭右开；训练集和验证集可分别修改 |
| `trainer.deepspeed` | `configs/deepspeed/zero3.json` | ZeRO-3 配置 |

```bash
export MODEL_DIR=/workspace/alpamayo2-super
export PAI_DIR=/workspace/PhysicalAI-Autonomous-Vehicles-stage1-7cam
STAGE1_VLM_CHECKPOINT=null  # 可选 Stage1 权重目录（含 model.safetensors 或其索引）；null 使用发布模型 VLM
NUM_WORKERS=4
GRADIENT_ACCUMULATION_STEPS=1
MAX_STEPS=100000
LOGGING_STEPS=1
SAVE_STRATEGY=no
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
    data.train_dataset.chunk_ids="0-1" \
    data.val_dataset.local_dir="$PAI_DIR" \
    data.val_dataset.chunk_ids="0-1" \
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
