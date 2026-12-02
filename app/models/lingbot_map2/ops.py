"""Torch fallbacks for the small WanGP operator surface used by LingBot-Map 2."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _paired_rope_(x: torch.Tensor, cosine: torch.Tensor, sine: torch.Tensor, *, interleaved: bool) -> torch.Tensor:
    if interleaved:
        first, second = x[..., 0::2], x[..., 1::2]
    else:
        first, second = x.chunk(2, dim=-1)
    scratch = first.clone()
    first.mul_(cosine).addcmul_(second, sine, value=-1)
    second.mul_(cosine).addcmul_(scratch, sine)
    return x


def rounded_norm_rope_(x: torch.Tensor, rope: torch.Tensor, norm=None, *, interleaved: bool = False) -> None:
    """Apply per-head normalization, round to the projected dtype, then rotate in FP32."""
    if (x.ndim != 4 or rope.ndim != 5 or rope.device != x.device or rope.size(0) not in (1, x.size(0))
            or rope.size(1) != x.size(1) or rope.size(2) not in (1, x.size(2))
            or rope.shape[-2:] != (x.size(3) // 2, 2) or x.size(3) % 2):
        raise ValueError("Expected a full rotary table for the projection's tokens, heads and channel pairs.")
    rows = max(1, (64 << 20) // (x.shape[0] * x.shape[2] * x.shape[3] * 4))
    for first in range(0, x.size(1), rows):
        part = x[:, first:first + rows]
        values = (part if norm is None else norm(part).to(x.dtype)).float()
        table = rope[:, first:first + rows]
        part.copy_(_paired_rope_(values, table[..., 0], table[..., 1], interleaved=interleaved))


def split_half_norm_rope_quant_(*args, **kwargs):
    """Return None to select the ordinary attention path when no fused kernel is installed."""
    return None


def mlp(x_list, fc1, fc2, act, *, residual=None, gate=None, **kwargs):
    x = x_list[0]
    x_list.clear()
    hidden = fc1(x)
    if act == "gelu_erf":
        hidden = F.gelu(hidden, approximate="none")
    elif act == "gelu":
        hidden = F.gelu(hidden, approximate="tanh")
    else:
        raise NotImplementedError(f"Unsupported LingBot MLP activation: {act!r}.")
    output = fc2(hidden)
    if residual is None:
        return output
    if gate is None:
        return residual.add_(output)
    return residual.addcmul_(output, gate)
