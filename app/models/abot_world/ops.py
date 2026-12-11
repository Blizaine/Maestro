"""PyTorch fallback operations for Iris's Wan attention and modulation blocks."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from models.lingbot_map2.ops import rounded_norm_rope_


def mean_square_scale_(rows, squares, eps, weight):
    """Apply full-head RMS statistics to one projected head group."""
    rows.mul_(squares.add(eps).rsqrt_()).mul_(weight)
    return rows


def norm_modulate(x_list, norm, shift, scale, segments, *, dtype=None):
    value = x_list.pop()
    value = norm(value)
    if dtype is not None:
        value = value.to(dtype)
    shift, scale = shift.to(value.dtype), scale.to(value.dtype)
    for start, stop, row in segments:
        value[start:stop].mul_(1.0 + scale[row]).add_(shift[row])
    return value


def mlp(x_list, fc1, fc2, act, *, residual=None, gate=None, segments=None, **kwargs):
    if kwargs:
        raise NotImplementedError(f"Unsupported Iris MLP options: {', '.join(kwargs)}")
    value = x_list.pop()
    hidden = fc1(value)
    if act in ("gelu", "gelu_erf"):
        hidden = F.gelu(hidden, approximate="tanh" if act == "gelu" else "none")
    else:
        raise NotImplementedError(f"Unsupported Iris MLP activation: {act!r}.")
    output = fc2(hidden)
    if residual is None:
        return output
    if gate is None:
        return residual.add_(output)
    if segments is None:
        return residual.add_(output * gate.to(output))
    flat_out = output.reshape(-1, output.shape[-1])
    flat_residual = residual.reshape(-1, residual.shape[-1])
    for start, stop, row in segments:
        selected = gate if gate.numel() == 1 else gate[row]
        flat_residual[start:stop].add_(flat_out[start:stop] * selected.to(flat_out))
    return residual


__all__ = ["mean_square_scale_", "mlp", "norm_modulate", "rounded_norm_rope_"]
