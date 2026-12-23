"""Broadcast per-sample timestep projections over Spirit action tokens."""

from torch.nn import functional


def _apply_timestep_modulation(hidden, scale, shift, packed):
    # Packed actions contain equal-length chunks in sample order.
    if packed:
        hidden = hidden.reshape(scale.shape[0], -1, hidden.shape[-1])
    output = hidden * (1 + scale[:, None]) + shift[:, None]
    return output.flatten(0, 1).unsqueeze(0) if packed else output


def ada_rms_norm_forward(self, value, time_embedding, packed=False):
    scale, shift = self.linear(functional.silu(time_embedding)).chunk(2, dim=-1)
    return _apply_timestep_modulation(self.norm(value), scale, shift, packed)


def action_expert_finish(self, suffix, temb, packed=False):
    # The output projection stores shift before scale, unlike AdaRMSNorm.
    shift, scale = self.proj_out(functional.silu(temb)).chunk(2, dim=1)
    return _apply_timestep_modulation(self.norm_out(suffix), scale, shift, packed)
