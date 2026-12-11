# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0
"""Small eager PyTorch fallback for operations used by the pinned image models.

Maestro 4.3 does not include ``shared.kernels.ops``. These functions keep the
upstream module APIs and math on the ordinary PyTorch path; fused CUDA kernels
remain an optional optimization supplied by newer Maestro runtimes.
"""

import torch
import torch.nn.functional as F


def _take(values):
    value = values[0]
    values.clear()
    return value


def linear(layer, x_list, **kwargs):
    if kwargs:
        raise NotImplementedError("The eager fallback does not implement fused linear options.")
    return layer(_take(x_list))


def scale_shift(x_list, scale, shift=None, *, in_place=True, frames=False, fused_add=False):
    x = _take(x_list)
    original_shape = x.shape
    if frames and scale.shape[1] != x.shape[1]:
        x = x.reshape(x.shape[0], scale.shape[1], -1, x.shape[-1])
        scale = scale.unsqueeze(2)
        shift = None if shift is None else shift.unsqueeze(2)
    if fused_add:
        result = torch.addcmul(shift, 1 + scale, x, out=x if in_place else None)
    else:
        result = x.mul_(1 + scale) if in_place else x * (1 + scale)
        if shift is not None:
            result = result.add_(shift) if in_place else result + shift
    return result.reshape(original_shape)


def norm_scale_shift(x_list, norm, scale, shift, *, in_place=True, fused_add=False):
    normalized = norm(_take(x_list))
    return scale_shift([normalized], scale, shift, in_place=in_place, fused_add=fused_add)


def swiglu(x_list, *, packed=True, in_place=True):
    if packed:
        packed_values = _take(x_list)
        gate, value = packed_values.chunk(2, dim=-1)
    else:
        gate, value = x_list
        x_list.clear()
    return F.silu(gate, inplace=in_place).mul_(value)


def gated_mlp(x_list, gate_proj, up_proj, down_proj, activation):
    x = _take(x_list)
    gate = activation(gate_proj(x))
    gate.mul_(up_proj(x))
    return linear(down_proj, [gate])


def rms_norm_rounded(x_list, eps=1e-6, *, manual=False):
    x = _take(x_list)
    dtype = x.dtype
    x = x.float()
    if manual:
        x = x * torch.rsqrt(torch.mean(x.square(), dim=-1, keepdim=True) + eps)
    else:
        x = F.rms_norm(x, (x.shape[-1],), eps=eps)
    return x.to(dtype)


def paired_rope_(x, cosine, sine, scratch=None, *, interleaved=False):
    if interleaved:
        first, second = x[..., 0::2], x[..., 1::2]
    else:
        first, second = x.chunk(2, dim=-1)
    if scratch is None:
        scratch = first.clone()
    else:
        scratch = scratch[tuple(slice(0, size) for size in first.shape)]
        scratch.copy_(first)
    first.mul_(cosine).addcmul_(second, sine, value=-1)
    second.mul_(cosine).addcmul_(scratch, sine)
    return x


def indexed_rope(x_list, cosine, sine, partner):
    x = _take(x_list)
    rotated = x[..., partner]
    return x.mul_(cosine).addcmul_(rotated, sine)


def linear_residual_(layer, x_list, residual, scale=None):
    x = _take(x_list)
    y = layer(x)
    if scale is None:
        return residual.add_(y)
    if isinstance(scale, (int, float)):
        return residual.add_(y, alpha=scale)
    return residual.addcmul_(y, scale.to(y.dtype))


def mlp(x_list, fc1, fc2, act, *, up=None, prefix=None, residual=None, gate=None, segments=None):
    if prefix is not None or gate is not None or segments is not None:
        raise NotImplementedError("The eager fallback only supports plain and residual MLP calls.")
    x = _take(x_list)
    hidden = fc1(x)
    if act == "swiglu":
        hidden = swiglu([hidden, up(x)], packed=False) if up is not None else swiglu([hidden])
    elif act == "silu":
        hidden = F.silu(hidden)
    elif act in ("gelu", "gelu_erf"):
        hidden = F.gelu(hidden, approximate="tanh" if act == "gelu" else "none")
    else:
        raise NotImplementedError(f"Unsupported eager fallback MLP activation: {act!r}.")
    output = fc2(hidden)
    return output if residual is None else residual.add_(output)


def interleaved_norm_rope_(q, k, rope, q_norm, k_norm, *, rope_first=False):
    if rope_first:
        raise NotImplementedError("RoPE-before-norm is not used by Ming or SenseNova.")
    for x, norm in ((q, q_norm), (k, k_norm)):
        if x is None:
            continue
        normalized = x if norm is None else norm(x).to(x.dtype)
        if rope is not None:
            normalized = paired_rope_(
                normalized.clone(), rope[..., 0], rope[..., 1], interleaved=True
            )
        x.copy_(normalized)
    return q, k


def split_half_norm_rope_quant_(*args, **kwargs):
    # Returning None asks attention_kit to run the ordinary norm, RoPE, and
    # staged-quantization path, as the upstream helper does when no fused CUDA
    # kernel matches the active device/layout.
    return None
