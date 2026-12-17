# OpenWAM 应用说明

本文说明如何在 HCU 容器环境中，基于 OpenWAM 官方仓库接入 TurboPhysAI 优化并启动训练。

## 1. 模型简介与接入基线

[OpenWAM](https://github.com/OpenWAM-Official/OpenWAM) 为统一世界模型与动作生成框架，本接入面向默认 `dual_system/joint_self_attn` + `separate_action_dit` + `wan22_ti2v_5b` 训练路径。

- 优化接入基线：官方仓库 commit `0c9ed80d80af1d0c5f4148afe65cc7f462ec3995`（见[模型支持清单](../../docs/zh/models/support_list.md)）。

## 2. 构建训练环境

使用 HCU PyTorch 开发镜像（验证版本 `2.13.0-ubuntu22.04-dtk26.10-nightly1117-py3.12`，gfx936），需包含 TorchVision 0.28.0、FlashAttention 2.8.4 和 LightOP 0.6.0。

按[创建容器](../../docs/zh/get_started/installation.md#创建容器)挂载 HCU 设备和工作目录，将当前版本的 TurboPhysAI 源码放在 `/workspace/TurboPhysAI`。单机使用 host 网络时，若容器内 `getent hosts "$(hostname)"` 无结果，创建容器时加 `--add-host "$(hostname):127.0.0.1"`。

在容器内构建并安装：

```bash
cd /workspace/TurboPhysAI
python -m pip install -r requirements.txt ninja wheel setuptools==79.0.1
PYTORCH_ROCM_ARCH=gfx936 MAX_JOBS=8 python setup.py bdist_wheel
cd /workspace
python -m pip install --force-reinstall --no-deps TurboPhysAI/dist/turbo_physai-*.whl
turbo-physai --help
```

安装训练依赖和模型源码：

```bash
cd /workspace
python -m pip install --no-deps -i https://pypi.sourcefind.cn/nightly/dtk2610/ \
  deepspeed==0.19.7+dtk2610.torch2130.2611241241.g0b8d6a
python -m pip list --format=freeze | grep -Ei '^(torch|torchvision|triton|flash[-_]attn|lightop|numpy|pandas|einops|setuptools)==' > hcu-constraints.txt
python -m pip install -c hcu-constraints.txt -r TurboPhysAI/model_examples/OpenWAM/requirements.txt
python -m pip check

git clone https://github.com/OpenWAM-Official/OpenWAM.git
cd OpenWAM
git checkout --detach 0c9ed80d80af1d0c5f4148afe65cc7f462ec3995
python -m pip install -e . --no-deps
python -c "import torch, flash_attn, lightop, deepspeed, hydra, transformers, openwam, turbo_physai"
```

HCU 训练使用 DeepSpeed 0.19.7 和 Transformers 5.2.0，与上游声明的版本范围不同。安装 OpenWAM 后，`pip check` 会报告这两项版本冲突。

## 3. 数据与模型权重

按上游 [Assets Preparation](https://github.com/OpenWAM-Official/OpenWAM/blob/0c9ed80d80af1d0c5f4148afe65cc7f462ec3995/README.md#assets-preparation) 准备 RoboTwin 2.0 `clean_50` 数据集与 OpenWAM-Alpha 预训练权重，放置于 `OpenWAM` 根目录（或按实际目录调整命令中的路径参数）：

- 数据集根目录：`assets/benchmark_data/robotwin2.0/dataset`
- Foundation checkpoint：`assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model`（`checkpoint_step_154000.safetensors`）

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

将冻结的 VAE 与 T5 编码预先落盘后复用于多轮训练。默认缓存目录为 `assets/openwam_latents_clean_50`（全量约 120 GiB，含 T5 缓存）。自定义目录时，在 `torchrun` 之前添加 `--set OPENWAM_VAE_LATENT_CACHE_DIR=/path/to/cache`（缓存生成阶段同时指定 `--set OPENWAM_TEXT_CACHE_DIR=/path/to/cache/text`）。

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

T5 编码期间可能长时间无日志。生成命令退出码应为 0，并确认缓存目录中存在 `meta.json` 且 `text/index.json` 的 `complete` 为 `true`。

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

在训练和缓存生成命令中追加以下参数。训练时将原有 `training.max_steps=300` 改为 `training.max_steps=20`，缓存生成仍遍历整个任务。

```bash
'+dataloader.tasks=[blocks_ranking_size]'
```

调试期间如需临时关闭全部 `torch.compile` 路径，可在 `turbo-physai run` 参数中增加 `--set TURBO_PHYSAI_DISABLE_TORCH_COMPILE=1`。

## 5. 复现检查

- 使用相同的 Foundation 权重、归一化统计和完整 `clean_50`（50 个任务，549787 个样本），固定 8 卡、每卡 batch 16、seed 42。确认 11 个优化组均为 `applied`，训练完成 300 步且退出码为 0。
- 性能：保留默认编译，关闭 profiler。取进度条首次达到第 299 步与第 30 步的累计秒数之差，除以 269，排除预热和最后一次延迟指标刷新。
- 精度：每步取进度条首次显示该完成步数时的 `loss`、`video`、`action`，按步对齐同模式基线，检查非有限值、平均绝对误差与相关系数。

## 6. 已知约束

- 本接入面向原生 Wan22Ti2v VAE38/T5、ZeRO-2、`gradient_accumulation_steps=1`、`DataLoader num_workers > 0`、开启 gradient checkpointing 且关闭 CPU offload 的训练配置。
- `runtime.yaml` 使用 `PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.8`，在 DTK 26.10 + PyTorch 2.13 环境下请勿额外设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
