"""Streaming QKV attention adapter for WanGP's LingBot-Map 2 checkpoint."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _join_prefix(prefix, which, current, heads):
    if prefix is None:
        return current
    if callable(prefix):
        return prefix(which, current, heads)
    return torch.cat((prefix[which - 1][:, :, heads], current), dim=1)


def _store_window(window, which, joined, heads, prefix_rows):
    target, keep = window[which - 1][:, :, heads], int(window[2])
    if keep:
        target[:, :keep].copy_(joined[:, prefix_rows - keep:prefix_rows])
    new_rows = target.shape[1] - keep
    if new_rows:
        target[:, keep:].copy_(joined[:, -new_rows:])


def qkv_attention(x_list, q_proj, k_proj, v_proj, heads, head_dim, norm_rope, *,
                  kv_prefix=None, kv_window=None, out_proj=None, residual=None, gate=None,
                  fused_quant=None, **kwargs):
    """Project, attend over the supplied stream cache, and optionally gate into the residual."""
    x = x_list[0]
    x_list.clear()
    batch, tokens = x.shape[:2]
    query = q_proj(x).reshape(batch, tokens, heads, head_dim)
    key = k_proj(x).reshape(batch, tokens, heads, head_dim)
    value = v_proj(x).reshape(batch, tokens, heads, head_dim)
    norm_rope(query, key, None)

    # Bound temporary dequantized cache memory while preserving the checkpoint's
    # full 16-head attention and projection order.
    attended = torch.empty_like(query)
    prefix_rows = kv_prefix[0].shape[1] if kv_window is not None and kv_prefix is not None else 0
    group_size = 4
    for first in range(0, heads, group_size):
        last = min(heads, first + group_size)
        head_range = slice(first, last)
        key_rows = _join_prefix(kv_prefix, 1, key[:, :, head_range], head_range)
        value_rows = _join_prefix(kv_prefix, 2, value[:, :, head_range], head_range)
        if kv_window is not None:
            _store_window(kv_window, 1, key_rows, head_range, prefix_rows)
            _store_window(kv_window, 2, value_rows, head_range, prefix_rows)
        attended[:, :, head_range] = F.scaled_dot_product_attention(
            query[:, :, head_range].transpose(1, 2),
            key_rows.transpose(1, 2),
            value_rows.transpose(1, 2),
            dropout_p=0.0,
            is_causal=False,
        ).transpose(1, 2)

    output = attended.flatten(2)
    if out_proj is not None:
        output = out_proj(output)
    if residual is not None:
        if gate is None:
            return residual.add_(output)
        return residual.addcmul_(output, gate)
    return attended
