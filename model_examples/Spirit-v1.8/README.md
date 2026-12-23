# Spirit v1.8 应用说明

本文说明如何在 dit-vla-wm 配套镜像中，基于 Spirit-v1.8 官方仓库接入 TurboPhysAI 的 HCU 优化并启动训练。

## 1. 模型简介

[Spirit-v1.8](https://github.com/Spirit-AI-Tech/spirit-v1.8) 一种用于机器人操作的视觉-语言-动作模型。本接入面向官方 Spirit-v1.8仓库在[DROID](https://droid-dataset.github.io/)数据集上训练配置。

## 2. 优化接入基线

TurboPhysAI 的 Spirit-v1.8 优化基于官方仓库 commit `7eeaa12cba5a5c376ddd3fcf52fddec3b88709ce` 接入。优化接入基线的使用建议见[模型支持清单](../../docs/zh/models/support_list.md)。

## 3. 构建训练环境

### 3.1 创建容器并安装 TurboPhysAI

请先按照[安装指南](../../docs/zh/get_started/installation.md#使用配套镜像)，使用 VLA 配套镜像创建容器并安装 TurboPhysAI。下文命令均在容器内执行。

### 3.2 安装 Spirit-v1.8 训练依赖

镜像已提供 HCU 版 PyTorch、Triton 和 FlashAttention，其余训练依赖见 [requirements.txt](requirements.txt)。将 `TURBO_PHYSAI_ROOT` 设置为容器内的 TurboPhysAI 仓库路径：

```bash
export TURBO_PHYSAI_ROOT=/path/to/TurboPhysAI
python3 -m pip install -r "$TURBO_PHYSAI_ROOT/model_examples/Spirit-v1.8/requirements.txt"
```

## 4. 准备模型源码

```bash
cd /workspace
git clone https://github.com/Spirit-AI-Tech/spirit-v1.8.git
cd spirit-v1.8
git checkout --detach 7eeaa12cba5a5c376ddd3fcf52fddec3b88709ce
git status --short
```

## 5. 准备 DROID 数据

按需选择 100 条样例或全量数据。下载完成后，执行第 5.2 节中对应的转换命令。

```bash
mkdir -p /workspace/datasets
cd "$TURBO_PHYSAI_ROOT/model_examples/Spirit-v1.8"
```

### 5.1 下载 DROID 数据

**部分数据（100 条样例，约 2.19 GB）**

```bash
python3 download_droid.py --release sample --root /workspace/datasets
```

**全量数据（约 1.87 TB）**

下载前请为原始数据和转换结果预留足够的磁盘空间。可在下载命令末尾加上 `--list-only`，仅查看文件数量、总大小和保存路径。

```bash
python3 download_droid.py --release full --root /workspace/datasets --workers 8
```

[download_droid.py](download_droid.py) 支持断点续传和 MD5 校验。下载中断后，重新执行相同命令即可。

### 5.2 转换为 LeRobot v2.1 格式

[convert_droid.py](convert_droid.py) 默认从 `/workspace/spirit-v1.8` 导入 `frankarobot`。
如果源码位于其他位置，转换前用 `export SPIRIT_ROOT=/path/to/spirit-v1.8` 指定包含 `frankarobot/` 的目录。
Franka 训练配置启用了 `sample_weights_cfg`，请保留 `--weighted`，以生成 `cam_high` 等相机列及对应的状态和动作列。

**转换部分数据**

```bash
python3 convert_droid.py \
    /workspace/datasets/droid_100/1.0.0 \
    /workspace/datasets/droid_100_spirit_franka \
    --weighted
```

**转换全量数据**

```bash
python3 convert_droid.py \
    /workspace/datasets/droid/1.0.1 \
    /workspace/datasets/droid_full_spirit_franka \
    --weighted
```

转换中断后，可用相同路径和参数重跑。转换脚本不会覆盖已完成的输出目录。

## 6. 准备预训练权重

下载Spirit-v1.8-Franka模型权重

```bash
cd /workspace
mkdir -p checkpoints
hf download Spirit-AI-robotics/Spirit-v1.8-Franka \
    --repo-type model \
    --local-dir /workspace/checkpoints
```


## 7. 通过 turbo-physai run 启动训练

`turbo-physai run --model spirit_v18 -- <训练命令>` 会从已安装的 TurboPhysAI 包的 `turbo_physai/optimizations/models/spirit_v18/configs/` 目录自动加载 `optimization.yaml` 和 `runtime.yaml`。`--` 后传入原始训练命令，`--log-report` 等 TurboPhysAI 选项放在 `--` 前。

### 7.1 单机八卡训练

`run.sh` 基于官方 [`training/train.sh`](https://github.com/Spirit-AI-Tech/spirit-v1.8/blob/7eeaa12cba5a5c376ddd3fcf52fddec3b88709ce/training/train.sh) 的单机八卡启动方式，使用 Franka 训练配置。脚本已包含 `--model spirit_v18` 和 `--log-report`，可直接运行。

```bash
bash "$TURBO_PHYSAI_ROOT/model_examples/Spirit-v1.8/run.sh"
```

[run.sh](run.sh) 默认使用转换后的 100 条样例。使用全量数据训练时，请将脚本中的 `--dataset` 路径改为 `/workspace/datasets/droid_full_spirit_franka`。

优化应用状态的确认方法见[快速开始：通过日志确认优化状态](../../docs/zh/get_started/quick_start.md#3-通过日志确认优化状态)。
