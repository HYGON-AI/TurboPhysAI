"""Keep joint block activations while checkpointing language-only layers."""

import torch


def use_joint_activations(self, state, actions, time, prefix, cache=None):
    return self.training and self.gradient_checkpointing and cache is None


def velocity(self, state, actions, time, prefix, cache=None):
    from model.modeling_spirit import PackedAttention, attention_mask, suffix_positions
    from torch.utils.checkpoint import checkpoint

    suffix = self.embed_suffix(state, actions)
    temb = self.expert.timestep(time)
    valid = prefix["attention_mask"].bool()
    positions = suffix_positions(prefix["position_ids"], valid, suffix.shape[1])
    packed = self.packed_training
    lengths = PackedAttention(valid) if packed else None
    input_ids, text_positions = prefix["input_ids"], prefix["position_ids"]
    if packed:
        suffix = suffix.flatten(0, 1).unsqueeze(0)
        positions = positions.flatten(1).unsqueeze(1)
        input_ids = input_ids[valid].unsqueeze(0)
        text_positions = text_positions[:, valid].unsqueeze(1)
    suffix_rope = self.vlm.language_model.rotary_emb(suffix, positions)
    layers = self.vlm.language_model.layers
    hidden = self.vlm.get_input_embeddings()(input_ids)
    image_embeds, deepstack = self.vlm.get_image_features(
        prefix["pixel_values"], prefix["image_grid_thw"].int()
    )
    image_embeds = torch.cat(image_embeds, 0).to(hidden.device, hidden.dtype)
    image_mask, _ = self.vlm.get_placeholder_mask(
        input_ids, inputs_embeds=hidden, image_features=image_embeds
    )
    hidden = hidden.masked_scatter(image_mask, image_embeds)
    prefix_rope = self.vlm.language_model.rotary_emb(hidden, text_positions)
    if packed:
        native_mask = None
        kwargs = lengths.kwargs(lengths.lengths, lengths.lengths)
    else:
        native_mask = attention_mask(valid, hidden.shape[1], hidden.dtype, causal=True)
        kwargs = {}
    for index, layer in enumerate(layers):
        if index < self.layer_offset:
            hidden = checkpoint(
                layer,
                use_reentrant=False,
                hidden_states=hidden,
                position_embeddings=prefix_rope,
                attention_mask=native_mask,
                use_cache=False,
                **kwargs,
            )
        else:
            expert = self.expert.layers[index - self.layer_offset]
            # Keep activations for joint language/action blocks to avoid recomputation.
            hidden, suffix = expert(
                layer,
                hidden,
                suffix,
                prefix_rope,
                suffix_rope,
                lengths if packed else valid,
                temb,
                int(self.config.use_state),
            )
        if index < len(deepstack):
            hidden = self.vlm.language_model._deepstack_process(
                hidden, image_mask[..., 0], deepstack[index]
            )
    suffix = self.expert.finish(suffix, temb, packed)
    if packed:
        suffix = suffix.reshape(state.shape[0], -1, suffix.shape[-1])
    return self.action_out_proj(suffix[:, -self.config.horizon :].float())
