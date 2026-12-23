"""Cache Qwen3-VL grid geometry for uniform image batches in Spirit training."""

from contextlib import contextmanager
from functools import wraps

import torch


def _interpolation_axis(size, side):
    # Match Transformers' CPU linspace and rounding before casting to the model dtype.
    x = torch.linspace(0, side - 1, size, device="cpu")
    lower = x.int()
    return lower, (lower + 1).clamp(max=side - 1), x - lower


def _merge_order(x, count, height, width, merge):
    # Within each image, keep the merge x merge patches of each block together.
    x = x.reshape(count, height // merge, merge, width // merge, merge, -1)
    return x.transpose(2, 3).reshape(count * height * width, -1)


class VisionPositionCache:
    """One layout per visual module, outside state_dict and independent of FSDP weights."""

    def __init__(self, visual):
        self.visual = visual
        self._layout = None
        self._key = None
        self._freq = None

    @property
    def uniform_layout(self):
        """Validated (image count, patch rows, patch columns) for this batch."""
        return self._layout

    @contextmanager
    def for_batch(self, grid):
        """Read the actual CPU grid before FSDP moves the batch to the device."""
        previous = self._layout
        self._layout = None
        try:
            if (
                isinstance(grid, torch.Tensor)
                and grid.device.type == "cpu"
                and grid.dtype in (torch.int32, torch.int64)
                and grid.ndim == 2 and grid.shape[1] == 3 and len(grid)
            ):
                frames, height, width = grid[0].tolist()
                merge = self.visual.spatial_merge_size
                if (
                    frames == 1 and height > 0 and width > 0
                    and height % merge == width % merge == 0
                    and torch.equal(grid, grid[:1].expand_as(grid))
                ):
                    self._layout = (len(grid), height, width)
            yield
        finally:
            self._layout = previous

    @torch.no_grad()
    def _build(self, weight, count, height, width, side, merge):
        h0, h1, dh = _interpolation_axis(height, side)
        w0, w1, dw = _interpolation_axis(width, side)
        indices = torch.stack([h[:, None] * side + w for h in (h0, h1) for w in (w0, w1)])
        factors = torch.stack([h[:, None] * w for h in (1 - dh, dh) for w in (1 - dw, dw)])
        # Preserve all four full-batch lookups and the original embedding backward order.
        self._indices = indices.flatten(1).repeat(1, count).to(weight.device, torch.long)
        self._factors = factors.flatten(1).repeat(1, count).to(weight.device, weight.dtype)

        rows, cols = torch.meshgrid(
            torch.arange(height, device="cpu"), torch.arange(width, device="cpu"), indexing="ij"
        )
        coords = _merge_order(torch.stack((rows, cols), dim=-1), 1, height, width, merge)
        table = self.visual.rotary_pos_emb(max(height, width))
        self._rotary = table[coords.to(table.device)].flatten(1)

    def _prepare(self, grid_thw):
        if self._layout is None or len(grid_thw) != self._layout[0]:
            return False
        weight = self.visual.pos_embed.weight
        freq = self.visual.rotary_pos_emb.inv_freq
        side, merge = self.visual.num_grid_per_side, self.visual.spatial_merge_size
        key = (
            self._layout, side, merge, weight.device, weight.dtype, torch.get_default_dtype(),
            freq.device, freq.dtype, freq._version,
        )
        if self._key != key or self._freq is not freq:
            self._build(weight, *self._layout, side, merge)
            self._key, self._freq = key, freq
        return True

    def interpolate(self):
        # Never cache trainable embeddings or reuse an autograd graph across steps.
        pos = self.visual.pos_embed(self._indices) * self._factors.unsqueeze(-1)
        pos = pos[0] + pos[1] + pos[2] + pos[3]
        return _merge_order(pos, *self._layout, self.visual.spatial_merge_size)

    def rotary(self):
        return self._rotary.repeat(self._layout[0], 1)


def wrap_policy_call(original, options):
    """Read the grid before the FSDP2 root pre-hook moves it to the device."""

    @wraps(original)
    def call(self, *args, **kwargs):
        batch = args[0] if args else kwargs.get("batch")
        if not (
            self.training and getattr(torch.version, "__hcu_version__", None)
            and self.device.type == "cuda" and isinstance(batch, dict)
            and batch.get("norm_per_task") is True
        ):
            return original(self, *args, **kwargs)
        visual = self.vlm.visual
        cache = getattr(visual, "_spirit_position_cache", None)
        if cache is None:
            cache = visual._spirit_position_cache = VisionPositionCache(visual)
        with cache.for_batch(batch.get("prefix", {}).get("image_grid_thw")):
            return original(self, *args, **kwargs)

    return call


def wrap_interpolate(original, options):
    @wraps(original)
    def interpolate(self, grid_thw):
        cache = getattr(self, "_spirit_position_cache", None)
        if cache is not None and cache._prepare(grid_thw):
            return cache.interpolate()
        return original(self, grid_thw)

    return interpolate


def wrap_rotary(original, options):
    @wraps(original)
    def rotary(self, grid_thw):
        cache = getattr(self, "_spirit_position_cache", None)
        if cache is not None and cache._prepare(grid_thw):
            return cache.rotary()
        return original(self, grid_thw)

    return rotary
