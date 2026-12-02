"""Bounded groupwise Q8 cache helpers used by LingBot's streamed attention history."""

from __future__ import annotations

import torch

GROUP = 32
_Q8_ROWS = 4096


def quantize_q8_into(x: torch.Tensor, data: torch.Tensor, scales: torch.Tensor) -> None:
    """Store rows in symmetric Q8, with one FP16 scale per 32 channels."""
    for start in range(0, x.shape[1], _Q8_ROWS):
        stop = start + _Q8_ROWS
        part = x[:, start:stop].float().unflatten(-1, (-1, GROUP))
        scale = part.abs().amax(-1).div_(127).clamp_min_(1e-8)
        data[:, start:stop] = torch.div(part, scale.unsqueeze(-1)).round_().clamp_(-127, 127).flatten(-2)
        scales[:, start:stop] = scale


def dequantize_q8_into(out: torch.Tensor, data: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """Expand Q8 rows into a caller-owned FP16/BF16 buffer."""
    for start in range(0, out.shape[1], _Q8_ROWS):
        stop = start + _Q8_ROWS
        out[:, start:stop] = (
            data[:, start:stop].float().unflatten(-1, (-1, GROUP))
            * scales[:, start:stop].float().unsqueeze(-1)
        ).flatten(-2)
    return out
