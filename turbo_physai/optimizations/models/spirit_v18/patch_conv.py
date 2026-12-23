"""Project Qwen3-VL patches with a channels-last linear projection."""

import torch
from torch.nn import functional as F


def supports_patch_conv(self, hidden_states: torch.Tensor) -> bool:
    """Only project a full, unpadded patch during HCU training."""
    if not self.training or hidden_states.device.type != "cuda" or not getattr(
        torch.version, "__hcu_version__", None
    ):
        return False
    proj = self.proj
    return (
        type(proj) is torch.nn.Conv3d
        and proj.kernel_size == (self.temporal_patch_size, self.patch_size, self.patch_size)
        and proj.groups == 1
        and proj.padding == (0, 0, 0)
        and proj.dilation == (1, 1, 1)
    )


def _flatten_channels_last(tensor):
    # Keep the FSDP2 parameter layout intact. Flatten both operands in DHWC order.
    return tensor.contiguous(memory_format=torch.channels_last_3d).movedim(1, -1).flatten(1)


def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    proj = self.proj
    patches = hidden_states.view(-1, self.in_channels, *proj.kernel_size).to(dtype=proj.weight.dtype)
    output = F.linear(_flatten_channels_last(patches), _flatten_channels_last(proj.weight))
    # Round the BF16 projection before adding bias, as in the original patch.
    if proj.bias is not None:
        output = output + proj.bias.to(output.dtype)
    return output.view(-1, self.embed_dim)
