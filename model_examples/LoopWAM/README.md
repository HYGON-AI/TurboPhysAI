# LoopWAM 应用说明

## 1. 模型简介

[LoopWAM](https://github.com/loop-wam/LoopWAM) 是面向机器人任务的世界动作模型。它以 Wan2.2-TI2V-5B 为视频基座，通过混合注意力让视频专家与动作专家交互，联合建模未来视频和机器人动作序列。

## 2. 优化接入基线

TurboPhysAI 的 LoopWAM 优化基于官方仓库 commit
`0bdcad41fcf274bffadad6e9af4f2aadfc4cde61` 接入。
支持的模型及其基线见[模型支持清单](../../docs/zh/models/support_list.md)。

## 3. 构建训练环境

### 3.1 创建容器并安装 TurboPhysAI

按[安装指南](../../docs/zh/get_started/installation.md#使用配套镜像)使用 DTK 26.04、PyTorch 2.10 的 VLA 镜像创建容器并安装 TurboPhysAI。以下命令在容器内执行。

### 3.2 安装 LoopWAM 训练依赖

将[训练依赖清单](requirements.txt)保存到容器内的 `/workspace/loopwam-requirements.txt`，然后执行以下命令。

```bash
python -m pip install --no-deps -r /workspace/loopwam-requirements.txt
```

## 4. 准备模型源码

```bash
mkdir -p /workspace/model
cd /workspace/model
git clone https://github.com/loop-wam/LoopWAM.git
cd LoopWAM
git checkout --detach 0bdcad41fcf274bffadad6e9af4f2aadfc4cde61
python -m pip install --no-deps -e .
```

## 5. 准备 RoboTwin 数据

按照[官方数据准备说明](https://github.com/loop-wam/LoopWAM/blob/0bdcad41fcf274bffadad6e9af4f2aadfc4cde61/README.md#dataset)
准备 RoboTwin 2.0 专家演示，并转换成训练使用的 stitched LeRobot 格式。
三类 rollout 数据可通过官方脚本下载并解压到 `data/`：

```bash
cd /workspace/model/LoopWAM
bash scripts/prepare_data.sh robotwin
```

训练配置使用以下目录，数据文件、视频和元数据需要完整：

```text
data/
├── robotwin2_0_stitched/
│   ├── meta/
│   ├── data/
│   ├── videos/
│   └── dataset_stats.json
└── robotwin2_0-ours/
    └── lerobot_format_new/
        ├── loopwam_processed_stitched/
        ├── pi05_processed_stitched/
        └── xvla_processed_stitched/
```

`dataset_stats.json` 使用专家数据的归一化统计。每个 rollout 目录也应包含
`meta/`、`data/` 和 `videos/`。TurboPhysAI 不随组件分发这些数据。

## 6. 准备预训练权重与文本缓存

训练需要 Wan2.2-TI2V-5B 的视频 DiT、VAE，以及插值得到的 ActionDiT 骨干。
按[官方预训练权重说明](https://github.com/loop-wam/LoopWAM/blob/0bdcad41fcf274bffadad6e9af4f2aadfc4cde61/README.md#pretrained-weights)
下载并生成权重：

```bash
cd /workspace/model/LoopWAM
bash scripts/download_pretrained.sh
ls -lh checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt
```

该脚本将 Wan 权重放在 `checkpoints/` 下，并生成上述 ActionDiT 文件。
数据和权重准备完成后，为训练任务预计算文本 embedding：

```bash
cd /workspace/model/LoopWAM
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"

turbo-physai run --model loopwam \
  python scripts/precompute_text_embeds.py \
    task=robotwin_quality_score_3low_1cam_stitched_384_1e-4_action_weighted
```

已准备好的缓存也可直接放到模型配置指定的位置：

```text
data/robotwin2_0-ours/text_embeds_cache/
├── robotwin2_0_quality_score/
├── loopwam_processed_new_quality_score/
├── pi05_processed_quality_score/
└── xvla_processed_quality_score/
```

训练配置不加载文本编码器，启动训练前必须准备完整的文本缓存。

## 7. 通过 turbo-physai run 启动训练

`turbo-physai run` 自动加载随包交付的
[OptimizationConfig](../../docs/zh/user_guide/optimization_config.md) 和
[RuntimeConfig](../../docs/zh/user_guide/runtime_config.md)，在训练进程启动时应用 LoopWAM 优化。
RuntimeConfig 包含 MIOpen、硬件队列和 NUMA 设置。

从 LoopWAM 仓库根目录运行。数据和文本缓存按第 5、6 节的目录结构放在 `./data/` 下。沿用上游的 Accelerate 和 ZeRO-1 配置，在工作目录生成一份启用梯度通信重叠和连续梯度缓冲区的 DeepSpeed 配置：

```bash
cd /workspace/model/LoopWAM
export DIFFSYNTH_MODEL_BASE_PATH="$PWD/checkpoints"
export DIFFSYNTH_SKIP_DOWNLOAD=true
python - <<'PYCONFIG'
import json
from pathlib import Path

config = json.loads(Path("scripts/ds_configs/ds_zero1_config.json").read_text())
config["zero_optimization"].update(overlap_comm=True, contiguous_gradients=True)
output = Path("runs/ds_zero1_overlap.json")
output.parent.mkdir(exist_ok=True)
output.write_text(json.dumps(config, indent=2))
PYCONFIG
```

### 7.1 快速验证（单机八卡）

```bash
turbo-physai run --model loopwam --log-report \
  accelerate launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
    --deepspeed_config_file "$PWD/runs/ds_zero1_overlap.json" --num_processes 8 \
    scripts/train.py task=robotwin_quality_score_3low_1cam_stitched_384_1e-4_action_weighted \
    model.video_cross_attend_proprio=false \
    data.train.num_frames=65 data.val.num_frames=65 \
    data.train.action_video_freq_ratio=8 data.val.action_video_freq_ratio=8 \
    batch_size=8 num_workers=4 gradient_accumulation_steps=1 \
    max_steps=300 log_every=1 eval_every=0 save_every=0 output_dir=./runs/loopwam_quick
```

### 7.2 单机八卡训练

受单卡显存限制，此处将上游默认的每卡 batch size 从 16 调整为 8。八卡训练时，梯度累积为 1，全局 batch size 为 64。

```bash
turbo-physai run --model loopwam --log-report \
  accelerate launch --config_file scripts/accelerate_configs/accelerate_zero1_ds.yaml \
    --deepspeed_config_file "$PWD/runs/ds_zero1_overlap.json" --num_processes 8 \
    scripts/train.py task=robotwin_quality_score_3low_1cam_stitched_384_1e-4_action_weighted \
    model.video_cross_attend_proprio=false \
    data.train.num_frames=65 data.val.num_frames=65 \
    data.train.action_video_freq_ratio=8 data.val.action_video_freq_ratio=8 \
    batch_size=8 num_workers=4 gradient_accumulation_steps=1 \
    output_dir=./runs/loopwam_train
```

优化应用状态的确认方法见[快速开始：通过日志确认优化状态](../../docs/zh/get_started/quick_start.md#3-通过日志确认优化状态)。
