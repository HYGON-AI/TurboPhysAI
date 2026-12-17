# OpenWAM 训练

## 1. 创建容器

在宿主机设置镜像，按[安装指南](../../docs/zh/get_started/installation.md#创建容器)创建并进入容器。单机运行时，在 `docker run` 中加入 `--add-host "$(hostname):127.0.0.1"`。

```bash
export IMAGE=42.228.13.241:5000/jenkins/model_test_env/pytorch:2.13.0-ubuntu22.04-dtk26.10-nightly1117-py3.12
```

## 2. 安装

将 TurboPhysAI 源码放在 `/workspace/TurboPhysAI`，在容器内执行：

```bash
cd /workspace/TurboPhysAI
python -m pip install -r requirements.txt ninja wheel setuptools==79.0.1
MAX_JOBS=8 python setup.py bdist_wheel
cd /workspace
python -m pip install --force-reinstall --no-deps TurboPhysAI/dist/turbo_physai-*.whl
turbo-physai --help

python -m pip install --no-deps -i https://pypi.sourcefind.cn/nightly/dtk2610/ \
  deepspeed==0.19.7+dtk2610.torch2130.2611241241.g0b8d6a
python -m pip install -r TurboPhysAI/model_examples/OpenWAM/requirements.txt
python -m pip check

git clone https://github.com/OpenWAM-Official/OpenWAM.git
cd OpenWAM
git checkout --detach 0c9ed80d80af1d0c5f4148afe65cc7f462ec3995
python -m pip install -e . --no-deps
```

## 3. 准备数据与权重

按[上游指南](https://github.com/OpenWAM-Official/OpenWAM/blob/0c9ed80d80af1d0c5f4148afe65cc7f462ec3995/README.md#assets-preparation)将以下资源放在 `/workspace/OpenWAM` 下。

- RoboTwin 2.0 `clean_50` 数据与归一化统计：`assets/benchmark_data/robotwin2.0/dataset`
- OpenWAM-Alpha Foundation（step 154000）：`assets/openwam_ckpt/openwam_alpha/OpenWAM-Alpha-Pretrain-Foundation-Model`

## 4. 训练

在 `/workspace/OpenWAM` 下执行，在线训练和离线缓存训练任选一种。

### 4.1 在线训练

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

### 4.2 离线缓存训练

先生成 VAE 和 T5 缓存，默认目录 `assets/openwam_latents_clean_50`，全量约 120 GiB。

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

确认缓存目录下存在 `meta.json` 且 `text/index.json` 中的 `complete` 为 `true` 后启动训练。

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

## 5. 验证

- 训练完成 300 步，退出码为 0，`--log-report` 显示 11 个优化组均为 `applied`。
- 性能：关闭 profiler，取进度条首次到达第 30 和 299 步的累计秒数，平均步时为 `(t299 - t30) / 269`。
- 精度：取每步首次显示的 `loss`、`video`、`action`，检查 NaN/Inf，并与同模式基线逐步对齐，计算平均绝对误差和相关系数。
