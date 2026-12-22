# FastWAM 应用说明

本文说明如何基于官方 FastWAM 仓库应用 TurboPhysAI 优化。请先按照[安装指南](../../docs/zh/get_started/installation.md#使用配套镜像)，使用 VLA 配套镜像创建容器并安装包含 FastWAM 优化的 TurboPhysAI 版本。

## 1. 模型简介

[FastWAM](https://github.com/yuantianyuan01/FastWAM) 基于 Wan2.2 视频模型，通过视频与动作专家的混合 Transformer（MoT）联合建模未来视频和机器人动作。TurboPhysAI 提供 DiT、MoT、VAE 编码及推理路径的优化，支持 FastWAM、Joint 和 IDM 变体。

## 2. 优化接入基线

TurboPhysAI 的 FastWAM 优化基于官方仓库 commit `7faa71108368fbb3b6885649f112af607427a2d4` 接入。优化接入基线的使用建议见[模型支持清单](../../docs/zh/models/support_list.md)。

## 3. 构建训练环境与准备源码

### 3.1 VLA 配套镜像与训练依赖

使用安装指南中的 VLA 配套镜像。镜像提供 HCU 版 PyTorch、torchvision、torchcodec 和 DeepSpeed。通过 [requirements.txt](requirements.txt) 补充模型依赖，保留镜像中的 HCU 运行时。将下方路径替换为安装当前版本所用的源码目录。

```bash
export TURBO_PHYSAI_ROOT=/workspace/TurboPhysAI
python -m pip install --no-deps -r "$TURBO_PHYSAI_ROOT/model_examples/FastWAM/requirements.txt"
```

### 3.2 准备模型源码

```bash
mkdir -p /workspace/model
cd /workspace/model
git clone https://github.com/yuantianyuan01/FastWAM.git
cd /workspace/model/FastWAM
git checkout --detach 7faa71108368fbb3b6885649f112af607427a2d4
python -m pip install --upgrade "setuptools>=68" wheel
python -m pip install --no-deps --no-build-isolation -e .
mkdir -p checkpoints data runs
```

下文命令均在上述容器和 FastWAM 模型仓库根目录中执行。`--no-deps` 保留镜像中的 HCU 运行时，额外 Python 依赖由上面的清单提供。

## 4. 准备 LIBERO 数据

从 [LIBERO-fastwam 数据集](https://huggingface.co/datasets/yuanty/LIBERO-fastwam) 下载并解压原模型使用的 LeRobot 数据，目录结构应为：

```text
data/libero_mujoco3.3.2/
├── libero_10_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
└── libero_spatial_no_noops_lerobot/
```

使用其他存储位置时，修改原仓库 `configs/data/libero_2cam.yaml` 中的 `train.dataset_dirs`。

## 5. 准备预训练权重和文本缓存

按原模型仓库说明准备 Wan2.2-TI2V-5B 及文本编码器权重，默认存放在 `checkpoints/`。生成 ActionDiT 初始权重：

```bash
python scripts/preprocess_action_dit_backbone.py \
  --model-config configs/model/fastwam.yaml \
  --output checkpoints/ActionDiT_linear_interp_Wan22_alphascale_1024hdim.pt \
  --device cuda --dtype bfloat16
```

训练前预计算任务使用的文本 embedding：

```bash
python scripts/precompute_text_embeds.py task=libero_uncond_2cam224_1e-4
```

缓存默认写入 `data/text_embeds_cache/libero`，训练时通过原模型配置读取。

## 6. 通过 turbo-physai run 启动训练

`turbo-physai run --model fastwam` 自动加载内置 [OptimizationConfig](../../docs/zh/user_guide/optimization_config.md)，在各训练 rank 中应用优化，无需修改原模型训练入口。需要自定义运行环境时，通过 `--runtime-config` 指定 [RuntimeConfig](../../docs/zh/user_guide/runtime_config.md)。

在 FastWAM 根目录使用上游 ZeRO-1 脚本。LIBERO 默认每卡 16 个样本，视频调度器 shift 为 5.0，动作调度器的训练和推理 shift 均为 1.0。

```bash
turbo-physai run --model fastwam --log-report bash scripts/train_zero1.sh 8 task=libero_uncond_2cam224_1e-4
```

如需在单机上尝试通信优化，可改用下面的[示例脚本](train_zero1.sh)。它通过已安装的 CLI 启动同一个 `scripts/train.py`，使用[示例 DeepSpeed 配置](configs/ds_zero1_config.json) 开启 BF16 通信、通信重叠和连续梯度缓冲，以减少通信开销。这些设置由 DeepSpeed 读取，关闭优化组不会撤销它们。两种入口均沿用上游任务的调度参数。

```bash
bash "$TURBO_PHYSAI_ROOT/model_examples/FastWAM/train_zero1.sh" 8 task=libero_uncond_2cam224_1e-4
```

示例脚本支持追加 `vae_encode_batch_size=4`、`async_param_allgather=false` 或 `profiler_active_steps=5`。默认分块大小为 16，Profiler 默认关闭。

| 优化组 | 作用 |
| --- | --- |
| `fastwam.vae` | 分块编码、Conv3D 通道后置、时序拼接和 AvgDown3D 通道顺序修复 |
| `fastwam.model` | 按帧调制、RoPE 设备缓存、注意力内核、训练和推理编译缓存隔离 |
| `fastwam.training` | Apex FusedAdam、ZeRO 梯度处理、异步参数同步、指标合并和吞吐统计 |
| `fastwam.data` | 对兼容变换提前选帧、保留 uint8、PyAV 回退和每个 worker 最多 64 条文本缓存 |

异步同步仅在该示例的 LIBERO 任务上默认开启，要求 DeepSpeed 0.18.5、ZeRO-1、无 CPU offload 且 VAE 已冻结。不满足条件时沿用同步通信。ZeRO 钩子优化仅在创建优化器期间对已验证的实现生效。没有 Apex 时使用 AdamW。训练热路径默认使用 PyTorch 默认编译模式，可通过 `TURBO_PHYSAI_FASTWAM_COMPILE_MODE` 显式指定模式。

[RuntimeConfig](../../turbo_physai/optimizations/models/fastwam/configs/runtime.yaml) 启用 NUMA 自动绑定和 MIOpen 布局提示。精度模式下移除示例中的两个 TF32 环境变量。ZeRO-2 可沿用官方启动参数，按需设置 `PYTORCH_HIP_ALLOC_CONF=expandable_segments:True`，并关闭异步参数同步。

优化应用状态的确认方法见[快速开始：通过日志确认优化状态](../../docs/zh/get_started/quick_start.md#3-通过日志确认优化状态)。

### 显存与 batch size

上面的命令保留官方每卡 `batch_size=16`，不额外开启 MoT mixed-attention checkpoint。显存充足时从该配置开始。

当前准备环境的节点为 8 张 BW1000 64G（每卡可见显存 65520 MiB）。此前示例中的 `batch_size=12` 与 `model.mot_checkpoint_mixed_attn=true` 是降低显存占用的配置选择，尚无完整训练或 OOM 对照记录证明 BW1000 64G 必须同时使用这两项设置，也未确认仅开 checkpoint 能否维持 batch size 16。

遇到 OOM 时先保持 `batch_size=16` 并追加 `model.mot_checkpoint_mixed_attn=true`；仍不足时再降低到 `batch_size=12`。checkpoint 用额外计算换取激活显存，降低 batch size 则会改变全局 batch。单机八卡、梯度累积为 1 时，两者全局 batch 分别为 128 和 96，比较训练效果时需考虑这一差异。其他卡型应按实测峰值显存选择，不能据此认定需要相同参数。

### 推理接口

`infer_action(..., compile_action_infer=False)` 使用 eager 路径，传 `True` 才启用推理 hotpath 的惰性编译。`TURBO_PHYSAI_DISABLE_TORCH_COMPILE=1` 始终优先关闭编译。IDM 和 Optional IDM 的 IDM 动作推理返回 `action`、`video_latents`，不解码视频；`infer_joint` 返回 `action`、`video` 并解码一次。上游评估可直接调用 `infer(action_cfg_scale=1.0)` 或省略该参数。联合推理尚不支持动作 CFG，其他取值会触发 `ValueError`。
