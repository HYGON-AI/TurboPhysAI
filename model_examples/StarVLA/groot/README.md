# starvla_groot 应用说明

## 1. 模型简介

`starvla_groot` 使用 StarVLA 的 [`QwenGR00T`](https://github.com/starVLA/starVLA/blob/c00b8e18c1b5ba6228fd68a8f38acca8df4e938a/starVLA/model/framework/VLM4A/QwenGR00T.py) 实现，将 Qwen3-VL 的视觉语言特征输入 GR00T 的流匹配动作头，预测连续动作。

## 2. 优化接入基线

TurboPhysAI 的 starvla_groot 优化基于 StarVLA 官方仓库 commit `c00b8e18c1b5ba6228fd68a8f38acca8df4e938a` 接入。基线的使用建议见[模型支持清单](../../../docs/zh/models/support_list.md)。

## 3. 构建训练环境

按照[安装指南](../../../docs/zh/get_started/installation.md#使用配套镜像)创建 VLA 容器并安装 TurboPhysAI。在容器中设置工作目录并安装 [StarVLA 训练依赖](../requirements.txt)。

```bash
export WORKSPACE=/workspace
export TURBO_PHYSAI_ROOT="$WORKSPACE/TurboPhysAI"
export STARVLA_ROOT="$WORKSPACE/starVLA"

python -m pip install -r "$TURBO_PHYSAI_ROOT/model_examples/StarVLA/requirements.txt"
```

## 4. 准备模型源码

```bash
git clone https://github.com/starVLA/starVLA.git "$STARVLA_ROOT"
git -C "$STARVLA_ROOT" checkout --detach c00b8e18c1b5ba6228fd68a8f38acca8df4e938a
```

## 5. 准备 LIBERO 数据

在 StarVLA 根目录执行上游数据准备脚本。训练从 `playground/Datasets/LEROBOT_LIBERO_DATA` 读取数据。

```bash
cd "$STARVLA_ROOT"
DEST="$WORKSPACE/datasets" bash examples/simBenchmarks/LIBERO/data_preparation.sh
```

## 6. 准备基座 VLM 权重

将 [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) 的权重和处理器文件放在 `$WORKSPACE/models/Qwen3-VL-4B-Instruct`。训练时通过 `--framework.qwenvl.base_vlm` 指定该目录。

## 7. 通过 turbo-physai run 启动训练

`--model starvla_groot` 加载该模型的优化配置和运行时配置。

FA2 后端不可用时，优化报告中 `starvla.attention.fa2` 显示 `decision=block`，Qwen3-VL 沿用上游 SDPA。以 `--accuracy` 启动时，运行时配置会设置 `FLASH_ATTENTION_DETERMINISTIC=1`，请求 FA2 使用确定性反向实现。

### 7.1 单机八卡训练

示例冻结 Qwen3-VL，每卡 batch 为 16，梯度累积步数为 1。

```bash
cd "$STARVLA_ROOT"
BASE_VLM="$WORKSPACE/models/Qwen3-VL-4B-Instruct"
ACCELERATE_CONFIG=starVLA/config/deepseeds/deepspeed_zero2.yaml

turbo-physai run \
  --model starvla_groot \
  --log-report -- \
  accelerate launch --config_file "$ACCELERATE_CONFIG" --num_processes 8 \
    starVLA/training/train_starvla.py \
    --config_yaml examples/simBenchmarks/LIBERO/train_files/starvla_cotrain_libero.yaml \
    --framework.name QwenGR00T \
    --framework.qwenvl.base_vlm "$BASE_VLM" \
    --datasets.vla_data.data_root_dir playground/Datasets/LEROBOT_LIBERO_DATA \
    --datasets.vla_data.data_mix libero_all \
    --datasets.vla_data.per_device_batch_size 16 \
    --trainer.freeze_modules qwen_vl_interface \
    --trainer.max_train_steps 80000 \
    --trainer.save_interval 10000 \
    --trainer.logging_frequency 100 \
    --trainer.eval_interval 100 \
    --run_root_dir "$WORKSPACE/checkpoints" \
    --run_id starvla_groot
```
