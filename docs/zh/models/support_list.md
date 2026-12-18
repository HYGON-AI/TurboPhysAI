# 模型支持清单

本页列出 TurboPhysAI 已支持的模型、基线和使用说明。

优化接入基线是模型优化开发、正确性验证和性能验证所使用的模型 commit。推荐使用表中基线，以保持模型代码与随包优化配置的验证条件一致。

TurboPhysAI 不强制模型仓库停留在优化接入基线（[可以在优化接入基线之外的模型版本上使用吗？](../faq.md#可以在优化接入基线之外的模型版本上使用吗)）。

## 已支持模型

|   模型   |     Method     | Backbone |                 优化接入基线                 |                       使用说明                       |
| :-------: | :------------: | :------: | :------------------------------------------: | :---------------------------------------------------: |
| BEVFormer | BEVFormer-base | R101-DCN | `66b65f3a1f58caf0507cb2a971b9c0e7f842376c` | [BEVFormer](../../../model_examples/BEVFormer/README.md) |
| BEVFusion |   BEVFusion   |    —    | `326653dc06e0938edf1aae7d01efcd158ba83de5` | [BEVFusion](../../../model_examples/BEVFusion/README.md) |
|  OpenVLA  |   OpenVLA-7B   | DINOv2+SigLIP | `c8f03f48af692657d3060c19588038c7220e9af9` | [OpenVLA](../../../model_examples/OpenVLA/README.md) |
| LingBot-VA | LingBot-VA LIBERO | Wan2.2 video-action | `7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb` | [LingBot-VA](../../../model_examples/LingBot-VA/README.md) |
| LingBot-VLA-V2 | LingBot-VLA-V2-6B | Qwen3-VL-4B | `be969b8fd117fb70550c5d4bf4bc328211b5b1b6` | [LingBot-VLA-V2](../../../model_examples/Lingbot-VLA-V2/README.md) |
| starvla_oft | QwenOFT | Qwen3-VL-4B-Instruct | `c00b8e18c1b5ba6228fd68a8f38acca8df4e938a` | [starvla_oft](../../../model_examples/StarVLA/oft/README.md) |
| starvla_groot | QwenGR00T | Qwen3-VL-4B-Instruct | `c00b8e18c1b5ba6228fd68a8f38acca8df4e938a` | [starvla_groot](../../../model_examples/StarVLA/groot/README.md) |
| starvla_pi_v3 | QwenPI_v3 | Qwen3-VL-4B-Instruct | `c00b8e18c1b5ba6228fd68a8f38acca8df4e938a` | [starvla_pi_v3](../../../model_examples/StarVLA/pi_v3/README.md) |

**自动驾驶**、**具身智能**和**世界模型**等方向的模型适配工作持续推进中，请关注后续更新。
