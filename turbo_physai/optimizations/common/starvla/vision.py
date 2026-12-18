# Copyright 2026 Hygon Information Technology Co., Ltd.
# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# SPDX-License-Identifier: Apache-2.0 AND MIT
# Derived from Qwen3VLVisionModel in Transformers v4.57.0,
# commit 8ac2b916b042b1f78b75c9eb941c0f5d2cdd8e10.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License. Modified by Hygon.
# Original model code: Copyright 2025 starVLA community, MIT License.
from __future__ import annotations

from collections import OrderedDict

def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
    """Build vision RoPE indices without per-scalar device synchronizations.

    ``grid_thw`` is metadata and never participates in autograd.  The upstream
    implementation iterates over a device tensor, which turns each Python
    scalar conversion into a separate D2H copy.  Copy the tiny metadata tensor
    once and reuse the coordinate template for repeated image resolutions.
    """
    import torch

    merge_size = self.spatial_merge_size
    grid_meta = grid_thw.detach().to(device="cpu").tolist()

    max_hw = max(max(height, width) for _, height, width in grid_meta)
    freq_table = self.rotary_pos_emb(max_hw)
    device = freq_table.device

    intra_block = torch.arange(merge_size, device=device)
    coords_cache = {}
    pos_id_chunks = []
    for num_frames, height, width in grid_meta:
        key = (height, width)
        coords = coords_cache.get(key)
        if coords is None:
            merged_h = height // merge_size
            merged_w = width // merge_size
            block_rows = torch.arange(merged_h, device=device)
            block_cols = torch.arange(merged_w, device=device)

            row_idx = block_rows[:, None, None, None] * merge_size + intra_block[None, None, :, None]
            col_idx = block_cols[None, :, None, None] * merge_size + intra_block[None, None, None, :]
            row_idx = row_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
            col_idx = col_idx.expand(merged_h, merged_w, merge_size, merge_size).reshape(-1)
            coords = torch.stack((row_idx, col_idx), dim=-1)
            coords_cache[key] = coords

        if num_frames > 1:
            coords = coords.repeat(num_frames, 1)
        pos_id_chunks.append(coords)

    pos_ids = torch.cat(pos_id_chunks, dim=0)
    return freq_table[pos_ids].flatten(1)

def cached_fast_pos_embed_interpolate(self, grid_thw):
    import torch

    shape_rows = tuple(
        tuple(int(value) for value in row)
        for row in grid_thw.detach().cpu().tolist()
    )
    cache_key = (
        shape_rows,
        str(self.pos_embed.weight.device),
        self.pos_embed.weight.dtype,
    )
    cache = getattr(self, "_turbo_physai_pos_interp_cache", None)
    if cache is None:
        cache = OrderedDict()
        self._turbo_physai_pos_interp_cache = cache

    cached = cache.get(cache_key)
    if cached is None:
        idx_chunks = [[] for _ in range(4)]
        weight_chunks = [[] for _ in range(4)]
        for _, height, width in shape_rows:
            h_idxs = torch.linspace(0, self.num_grid_per_side - 1, height)
            w_idxs = torch.linspace(0, self.num_grid_per_side - 1, width)

            h_floor = h_idxs.int()
            w_floor = w_idxs.int()
            h_ceil = (h_floor + 1).clip(max=self.num_grid_per_side - 1)
            w_ceil = (w_floor + 1).clip(max=self.num_grid_per_side - 1)
            dh = h_idxs - h_floor
            dw = w_idxs - w_floor
            base_h = h_floor * self.num_grid_per_side
            base_h_ceil = h_ceil * self.num_grid_per_side

            indices = (
                (base_h[:, None] + w_floor[None]).flatten(),
                (base_h[:, None] + w_ceil[None]).flatten(),
                (base_h_ceil[:, None] + w_floor[None]).flatten(),
                (base_h_ceil[:, None] + w_ceil[None]).flatten(),
            )
            weights = (
                ((1 - dh)[:, None] * (1 - dw)[None]).flatten(),
                ((1 - dh)[:, None] * dw[None]).flatten(),
                (dh[:, None] * (1 - dw)[None]).flatten(),
                (dh[:, None] * dw[None]).flatten(),
            )
            for corner in range(4):
                idx_chunks[corner].append(indices[corner])
                weight_chunks[corner].append(weights[corner])

        # Evaluation can populate the cache before a later training step.
        # Autograd needs ordinary tensors to save the indices and weights.
        with torch.inference_mode(False):
            idx_tensor = torch.stack(
                [torch.cat(chunks) for chunks in idx_chunks]
            ).to(device=self.pos_embed.weight.device, dtype=torch.long)
            weight_tensor = torch.stack(
                [torch.cat(chunks) for chunks in weight_chunks]
            ).to(
                device=self.pos_embed.weight.device,
                dtype=self.pos_embed.weight.dtype,
            )
        cached = (idx_tensor, weight_tensor)
        cache[cache_key] = cached
        if len(cache) > 64:
            cache.popitem(last=False)
    else:
        cache.move_to_end(cache_key)

    idx_tensor, weight_tensor = cached
    pos_embeds = self.pos_embed(idx_tensor) * weight_tensor[:, :, None]
    pos_embeds = pos_embeds[0] + pos_embeds[1] + pos_embeds[2] + pos_embeds[3]
    pos_embeds = pos_embeds.split([height * width for _, height, width in shape_rows])

    permuted = []
    merge_size = self.config.spatial_merge_size
    for pos_embed, (time, height, width) in zip(pos_embeds, shape_rows):
        pos_embed = pos_embed.repeat(time, 1)
        pos_embed = (
            pos_embed.view(
                time,
                height // merge_size,
                merge_size,
                width // merge_size,
                merge_size,
                -1,
            )
            .permute(0, 1, 3, 2, 4, 5)
            .flatten(0, 4)
        )
        permuted.append(pos_embed)
    return torch.cat(permuted)
