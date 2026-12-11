"""Q8 cache helpers used by Iris's rolling attention history."""

from __future__ import annotations

import torch


GROUP = 32


def quantize_q8_into(x, data, scales):
    if x.shape[-1] % GROUP or data.shape != x.shape or scales.shape != (*x.shape[:-1], x.shape[-1] // GROUP):
        raise ValueError("Iris Q8 cache shapes must use 32-channel groups.")
    for start in range(0, x.shape[1], 256):
        stop = min(start + 256, x.shape[1])
        part = x[:, start:stop].float().unflatten(-1, (-1, GROUP))
        scale = part.abs().amax(-1).div_(127).clamp_min_(1e-8)
        data[:, start:stop].copy_(torch.div(part, scale.unsqueeze(-1)).round_().clamp_(-127, 127).flatten(-2))
        scales[:, start:stop].copy_(scale)
    return data, scales


def dequantize_q8_into(out, data, scales):
    if out.shape != data.shape or out.shape[-1] % GROUP or scales.shape != (*out.shape[:-1], out.shape[-1] // GROUP):
        raise ValueError("Iris Q8 cache shapes must use 32-channel groups.")
    for start in range(0, out.shape[1], 256):
        stop = min(start + 256, out.shape[1])
        values = data[:, start:stop].float().unflatten(-1, (-1, GROUP))
        out[:, start:stop].copy_((values * scales[:, start:stop].float().unsqueeze(-1)).flatten(-2))
    return out


__all__ = ["dequantize_q8_into", "quantize_q8_into"]
