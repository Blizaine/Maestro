# Copyright 2026 The MiniMax and Hugging Face teams.
# Copyright 2026 Maestro contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""MMGP-native MiniMax H3 transformer for the compact consumer checkpoints.

The released Comfy-Org checkpoints replace H3's large timestep MLP and AdaLN
inputs with a sampled eight-dimensional curve.  This implementation keeps its
grouped QKV and SwiGLU projections fused; full head-interleaved checkpoints can
be split into independent streamable weights without expanding the transformer.

Packing, modality tags, schedules, and rotary coordinates follow the official
Diffusers MiniMax H3 implementation pinned in ``UPSTREAM.md``. Fused QKV can
retain either grouped ``[Q, K, V]`` rows or the official head-interleaved rows.
"""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass
from types import SimpleNamespace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sol_attention import MiniMaxH3SolAttention
from .sla_attention import MiniMaxH3SLAAttention
from . import denoiser_kernels
from .hyperflow_flash import DroppedBlock, two_time_rows

MODALITY_VIDEO = 0
MODALITY_TEXT = 1
MODALITY_AUDIO = 2
MODALITY_COUNT = 3

# A 10-second 480p H3 request contains well over 100,000 packed tokens.
# Projecting all of those tokens through the fused QKV and 2x-SwiGLU layers
# in one call creates 5-7 GB temporary tensors.  These projections are
# token-wise, so bounded chunks are mathematically equivalent and leave room
# for attention plus MMGP's streamed transformer blocks on consumer GPUs.
MINIMAX_H3_ACTIVATION_CHUNK_TOKENS = 8192
MINIMAX_H3_ADAPTIVE_CHUNK_MAX_TOKENS = 32768
MINIMAX_H3_LARGE_SEQUENCE_TOKENS = 50000
MINIMAX_H3_RMS_NORM_NATIVE_MAX_TOKENS = 75000
# Split Q/K/V groups still need per-token RMSNorm, but smaller chunks limit
# PyTorch's FP32 scratch while the residual and assembled attention output live.
MINIMAX_H3_GROUPED_RMS_NORM_CHUNK_BYTES = 64 << 20


def _row_lora_range(start: int, stop: int):
    """Scope one token chunk to its absolute packed-sequence row range."""

    try:
        from mmgp import offload

        factory = getattr(offload, "row_scoped_lora_range", None)
        return factory(start, stop) if callable(factory) else nullcontext()
    except Exception:
        return nullcontext()


def _activation_chunk_tokens(
    length: int,
    input_width: int,
    output_width: int,
) -> int:
    """Choose a larger, allocation-bounded token chunk for H3 projections.

    The historical fixed 8,192-token chunk is safe but makes a native H3
    sequence execute each QKV/MLP projection through roughly thirteen small
    launches. WanGP's current H3 path sizes a chunk so its largest expanded
    projection is about one packed-hidden-state buffer. Keep the fixed value
    as a floor and explicit test/user override, then apply the same bounded
    principle with a conservative 32K ceiling.
    """

    length = max(1, int(length))
    configured = max(1, int(MINIMAX_H3_ACTIVATION_CHUNK_TOKENS))
    # Tests and advanced overrides intentionally replace the historical
    # constant. Honor those values exactly instead of silently adapting them.
    if configured != 8192:
        return min(length, configured)
    if length <= configured:
        return length
    # A measured 960x544 / 345-frame Full request packs about 54K rows.
    # Expanding its independently streamed Q/K/V projections to a 32K-row
    # chunk consumed the remaining allocator headroom late in denoising and
    # pushed Windows into shared-memory copies, while the larger 720p path
    # remained stable because its 91K-row sequence already selected 8K
    # chunks. Keep the known-safe chunk for both full-duration classes;
    # genuinely shorter sequences still receive the adaptive launch-count
    # optimization below.
    if length >= MINIMAX_H3_LARGE_SEQUENCE_TOKENS:
        return min(length, configured)
    input_width = max(1, int(input_width))
    output_width = max(1, int(output_width))
    bounded = max(1, (length * input_width) // output_width)
    bounded = max(
        configured,
        min(MINIMAX_H3_ADAPTIVE_CHUNK_MAX_TOKENS, bounded),
    )
    # Stable launch sizes reduce allocator churn between blocks.
    bounded = max(configured, (bounded // 256) * 256)
    return min(length, bounded)


def _rms_norm_in_chunks(norm: nn.RMSNorm, hidden_states: torch.Tensor) -> torch.Tensor:
    """Bound RMSNorm's FP32 temporaries without changing its per-token math."""

    if torch.is_grad_enabled() or hidden_states.ndim < 2 or len(norm.normalized_shape) != 1:
        return norm(hidden_states)
    length, width = hidden_states.shape[-2:]
    # Native RMSNorm avoids chunking overhead for moderate consumer-GPU
    # workloads, including observed 71K-73K-row two-window reference jobs.
    # Keep the bounded path for genuinely large reference sequences,
    # including the 264K-row case that motivated it. Explicit activation
    # chunk overrides still force chunking for tests and diagnostics.
    if (
        MINIMAX_H3_ACTIVATION_CHUNK_TOKENS == 8192
        and length <= MINIMAX_H3_RMS_NORM_NATIVE_MAX_TOKENS
    ):
        return norm(hidden_states)
    chunk = _activation_chunk_tokens(length, width, width)
    if length <= chunk:
        return norm(hidden_states)

    # High-detail reference sequences can exceed 260K rows. A full FP32
    # normalization temporary then costs 5.3 GiB, even though QKV and MLP
    # projections already stream in chunks. Keep the native norm operation
    # (including its dtype promotion and MMGP hooks) on bounded token slices.
    output = None
    for start in range(0, length, chunk):
        normalized = norm(hidden_states[..., start:start + chunk, :])
        if output is None:
            output = normalized.new_empty(hidden_states.shape)
        output[..., start:start + chunk, :].copy_(normalized)
        del normalized
    return output


def _split_contiguous_qkv(src, dim, split_sizes, _context):
    """Split grouped ``[Q, K, V]`` rows without aliasing their storage.

    ``torch.split`` returns views.  MMGP's residency profiler correctly treats
    parameters sharing storage as tied weights, so passing those views through
    makes the independently streamed Q, K, and V projections alias one
    another.  Clone each slice because these projections are distinct model
    weights even though they originated in one fused checkpoint tensor.
    """

    return [
        part.clone(memory_format=torch.contiguous_format)
        for part in torch.split(src, split_sizes, dim=dim)
    ]


def _split_fused_qkv(
    qkv: torch.Tensor,
    heads: int,
    head_dim: int,
    layout: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return Q, K, and V shaped as ``[batch, tokens, heads, dim]`` rows."""

    batch_tokens = qkv.shape[:-1]
    if layout == "grouped":
        query, key, value = qkv.chunk(3, dim=-1)
        shape = (*batch_tokens, heads, head_dim)
        return query.reshape(shape), key.reshape(shape), value.reshape(shape)
    if layout == "interleaved":
        interleaved = qkv.reshape(*batch_tokens, heads, 3, head_dim)
        return (
            interleaved.select(-2, 0).contiguous(),
            interleaved.select(-2, 1).contiguous(),
            interleaved.select(-2, 2).contiguous(),
        )
    raise ValueError(f"Unsupported MiniMax H3 fused QKV layout {layout!r}")


def _normalize_qkv_layout(layout: str) -> str:
    normalized = str(layout).strip().lower().replace("-", "_")
    if normalized in {"grouped", "contiguous"}:
        return "grouped"
    if normalized in {"interleaved", "head_interleaved"}:
        return "interleaved"
    raise ValueError(
        "MiniMax H3 QKV layout must be 'grouped' or 'interleaved', "
        f"got {layout!r}"
    )


def _split_interleaved_qkv(src, dim, split_sizes, context):
    """Split official ``[head, qkv, channel]`` H3 rows into Q, K, and V."""

    info = context["info"]
    heads = int(info["num_attention_heads"])
    head_dim = int(info["attention_head_dim"])
    grouped = src.reshape(heads, 3, head_dim, *src.shape[1:])
    return [
        grouped[:, index]
        .reshape(split_sizes[index], *src.shape[1:])
        .clone(memory_format=torch.contiguous_format)
        for index in range(3)
    ]


def get_linear_split_map(
    inner_size: int,
    *,
    interleaved: bool = False,
    num_attention_heads: int = 56,
    attention_head_dim: int = 128,
) -> dict[str, dict[str, object]]:
    """Map H3's fused QKV checkpoint rows to independently streamed modules."""

    info: dict[str, object] = {
        "mapped_modules": ["q_proj", "k_proj", "v_proj"],
        "split_sizes": [inner_size, inner_size, inner_size],
    }
    split_handler = _split_interleaved_qkv if interleaved else _split_contiguous_qkv
    info["split_handlers"] = {"weight": split_handler}
    if interleaved:
        info.update(
            {
                "num_attention_heads": num_attention_heads,
                "attention_head_dim": attention_head_dim,
            }
        )
    return {"qkv_proj": info}


@dataclass
class MiniMaxH3TransformerOutput:
    sample: torch.Tensor
    audio_sample: torch.Tensor | None
    dwd_video: torch.Tensor | None = None


def _weight_dtype(module: nn.Module, fallback: torch.dtype) -> torch.dtype:
    weight = getattr(module, "weight", None)
    dtype = getattr(weight, "dtype", None)
    if dtype is None or dtype == torch.uint8:
        return fallback
    return dtype


def _project_token_rows_into_packed(
    projection: nn.Module,
    input_rows: torch.Tensor,
    indices: torch.Tensor,
    packed: torch.Tensor,
) -> None:
    """Project modality rows directly into packed storage in bounded chunks.

    H3's video input projection is a FP32 precision island. Materializing its
    full output before casting to the packed dtype can require multiple GiB
    and keeps that full FP32 tensor alive throughout every transformer block.
    In inference, project and copy bounded row groups so each temporary is
    released immediately. Preserve the ordinary full projection when autograd
    is active and for sequences that already fit in one chunk.
    """

    length = input_rows.shape[1]
    input_dtype = _weight_dtype(projection, torch.float32)
    chunk_size = _activation_chunk_tokens(
        length,
        input_rows.shape[-1],
        projection.out_features,
    )
    if torch.is_grad_enabled() or length <= chunk_size:
        embeds = projection(input_rows.to(dtype=input_dtype))
        packed.index_copy_(1, indices, embeds.to(dtype=packed.dtype))
        return

    for start in range(0, length, chunk_size):
        end = min(length, start + chunk_size)
        rows = input_rows[:, start:end].to(dtype=input_dtype)
        embeds = projection(rows)
        packed.index_copy_(1, indices[start:end], embeds.to(dtype=packed.dtype))
        del rows, embeds


def _project_selected_rows(
    projection: nn.Module,
    packed: torch.Tensor,
    indices: torch.Tensor,
) -> torch.Tensor:
    """Apply an output projection to selected packed rows without a full copy."""

    length = indices.numel()
    # The H3 output heads are FP32 precision islands; match the previous
    # full-sequence path's explicit activation upcast.
    input_dtype = torch.float32
    chunk_size = _activation_chunk_tokens(
        length,
        projection.in_features,
        projection.out_features,
    )
    if torch.is_grad_enabled() or length <= chunk_size:
        rows = packed.index_select(1, indices).to(dtype=input_dtype)
        return projection(rows)

    first_end = min(length, chunk_size)
    rows = packed.index_select(1, indices[:first_end]).to(dtype=input_dtype)
    projected = projection(rows)
    output = projected.new_empty(
        (packed.shape[0], length, projection.out_features)
    )
    output[:, :first_end].copy_(projected)
    del rows, projected

    for start in range(first_end, length, chunk_size):
        end = min(length, start + chunk_size)
        rows = packed.index_select(1, indices[start:end]).to(dtype=input_dtype)
        projected = projection(rows)
        output[:, start:end].copy_(projected)
        del rows, projected
    return output


def _project_attention_output_reusing_storage(
    projection: nn.Module,
    attended: torch.Tensor,
    batch: int,
    length: int,
) -> torch.Tensor:
    """Project long grouped-attention output into its own smaller buffer.

    The grouped H3 routes already own a contiguous attention result. When an
    inference Linear narrows its last dimension, its output can occupy a
    prefix of that storage. Project each token chunk before copying it into
    the prefix: for output width <= input width, a completed chunk cannot
    overwrite any later, unread input row.
    """

    attended_width = (
        int(attended.numel() // (batch * length))
        if batch > 0 and length > 0
        else int(getattr(projection, "in_features", 0) or 0)
    )
    input_width = int(getattr(projection, "in_features", attended_width) or 0)

    def full_projection():
        return projection(attended.reshape(batch, length, attended_width))

    compiler = getattr(torch, "compiler", None)
    is_compiling = getattr(compiler, "is_compiling", None)
    if (
        (callable(is_compiling) and is_compiling())
        or torch.is_grad_enabled()
        or getattr(projection, "training", True)
        or not isinstance(projection, nn.Linear)
        or input_width <= 0
        or input_width != attended_width
        or int(getattr(projection, "out_features", 0) or 0) <= 0
        or attended.ndim != 4
        or attended.shape[0] != batch
        or attended.shape[1] != length
        or attended.shape[2] * attended.shape[3] != input_width
        or not attended.is_floating_point()
        or not attended.is_contiguous()
        or attended.requires_grad
        or getattr(projection, "_mm_lora_data", None)
    ):
        return full_projection()

    try:
        autocast_enabled = torch.is_autocast_enabled(attended.device.type)
        storage = attended.untyped_storage()
        storage_ptr = storage.data_ptr()
        storage_bytes = storage.nbytes()
    except (AttributeError, RuntimeError, TypeError):
        return full_projection()
    if autocast_enabled or attended.storage_offset() != 0:
        return full_projection()
    if storage_bytes != attended.numel() * attended.element_size():
        return full_projection()

    output_width = int(projection.out_features)
    total_rows = batch * length
    if output_width > input_width or total_rows < MINIMAX_H3_LARGE_SEQUENCE_TOKENS:
        return full_projection()
    chunk_size = _activation_chunk_tokens(total_rows, input_width, output_width)
    if chunk_size >= total_rows:
        return full_projection()

    source = attended.view(total_rows, input_width)
    first_end = min(total_rows, chunk_size)
    first_projected = projection(source[:first_end])
    if (
        not torch.is_tensor(first_projected)
        or tuple(first_projected.shape) != (first_end, output_width)
        or first_projected.device != attended.device
        or first_projected.dtype != attended.dtype
        or first_projected.untyped_storage().data_ptr() == storage_ptr
    ):
        del first_projected
        return full_projection()

    # Prefix elements [0, first_end * output_width) end no later than the
    # first unread input row at first_end * input_width. The same inequality
    # holds for every later chunk because output_width <= input_width.
    destination = source.view(-1)[: total_rows * output_width].view(
        total_rows, output_width
    )
    destination[:first_end].copy_(first_projected)
    del first_projected

    for start in range(first_end, total_rows, chunk_size):
        stop = min(total_rows, start + chunk_size)
        projected = projection(source[start:stop])
        if (
            not torch.is_tensor(projected)
            or tuple(projected.shape) != (stop - start, output_width)
            or projected.device != attended.device
            or projected.dtype != attended.dtype
        ):
            raise RuntimeError(
                "H3 output projection changed shape or dtype between token chunks"
            )
        destination[start:stop].copy_(projected)
        del projected

    return destination.view(batch, length, output_width)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply split-half RoPE to the leading rotary channels."""

    rotary_dim = cos.shape[-1]
    rotary, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = rotary.chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    cos = cos.to(dtype=x.dtype, device=x.device)[None, :, None]
    sin = sin.to(dtype=x.dtype, device=x.device)[None, :, None]
    rotary = rotary * cos + rotated * sin
    return torch.cat((rotary, passthrough), dim=-1)


def _rms_norm_inplace(
    norm: nn.Module,
    tensor: torch.Tensor,
    chunk_bytes: int = 256 << 20,
) -> torch.Tensor:
    """Normalize owned inference rows in place, bounding the norm temporary."""

    if torch.is_grad_enabled():
        return norm(tensor)
    if tensor.shape[1] == 0:
        return tensor
    row_bytes = tensor[0, 0].numel() * tensor.element_size()
    rows_per_chunk = max(1, chunk_bytes // max(1, row_bytes))
    for start in range(0, tensor.shape[1], rows_per_chunk):
        part = tensor[:, start:start + rows_per_chunk]
        normalized = norm(part)
        part.copy_(normalized)
        del normalized
    return tensor


def _apply_rope_inplace(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Apply H3 split-half RoPE with one bounded scratch tensor."""

    if torch.is_grad_enabled():
        return _apply_rope(x, cos, sin)
    rotary_dim = int(cos.shape[-1])
    half = rotary_dim // 2
    if half <= 0:
        return x
    cosine = cos.to(dtype=x.dtype, device=x.device)[None, :, None]
    sine = sin.to(dtype=x.dtype, device=x.device)[None, :, None]
    first = x[..., :half]
    second = x[..., half:rotary_dim]
    scratch = first.clone()
    first.mul_(cosine[..., :half]).addcmul_(
        second,
        sine[..., :half],
        value=-1,
    )
    second.mul_(cosine[..., half:rotary_dim]).addcmul_(
        scratch,
        sine[..., half:rotary_dim],
    )
    return x


def _run_h3_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
) -> torch.Tensor:
    """Use Maestro's selected fast attention backend when applicable."""

    # Shared Sage/Flash implementations operate on CUDA half/bfloat16. Keep
    # CPU and FP32 numerical tests on PyTorch SDPA. Packed H3 production
    # sequences have no padding, so their normal path reaches Sage2; a real
    # mask intentionally makes the shared wrapper use SDPA.
    if query.device.type == "cuda" and query.dtype in {
        torch.float16,
        torch.bfloat16,
    }:
        from shared.attention import pay_attention

        qkv = [query, key, value]
        return pay_attention(
            qkv,
            attention_mask=attention_mask,
            recycle_q=True,
        )

    query = query.transpose(1, 2)
    key = key.transpose(1, 2)
    value = value.transpose(1, 2)
    attended = F.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=attention_mask,
        dropout_p=0.0,
        is_causal=False,
    )
    return attended.transpose(1, 2)


def _index_runs(indices: torch.Tensor) -> tuple[tuple[int, int, int], ...]:
    """Compress a token-to-curve map into contiguous broadcastable runs."""

    values, counts = torch.unique_consecutive(indices, return_counts=True)
    values = values.detach().cpu().tolist()
    counts = counts.detach().cpu().tolist()
    cursor = 0
    runs = []
    for value, count in zip(values, counts):
        end = cursor + int(count)
        runs.append((cursor, end, int(value)))
        cursor = end
    return tuple(runs)


def _modulate_by_runs(
    hidden_states: torch.Tensor,
    shift: torch.Tensor,
    scale: torch.Tensor,
    runs: tuple[tuple[int, int, int], ...],
) -> torch.Tensor:
    """Apply AdaLN without expanding shift and scale to every token."""

    # Inference owns this freshly-normalized tensor, so updating it in place
    # avoids another sequence x hidden-size allocation.  Keep an autograd-safe
    # path for the small numerical regression tests and downstream training.
    output = hidden_states if not torch.is_grad_enabled() else hidden_states.clone()
    for start, end, value in runs:
        row_scale = scale[value].to(device=output.device, dtype=output.dtype)
        row_shift = shift[value].to(device=output.device, dtype=output.dtype)
        output[:, start:end].mul_(1.0 + row_scale).add_(row_shift)
    return output


def _scale_by_runs(
    hidden_states: torch.Tensor,
    scale: torch.Tensor,
    runs: tuple[tuple[int, int, int], ...],
) -> torch.Tensor:
    """Apply a per-curve residual gate without a token-sized index_select."""

    output = hidden_states if not torch.is_grad_enabled() else hidden_states.clone()
    for start, end, value in runs:
        row_scale = scale[value].to(device=output.device, dtype=output.dtype)
        output[:, start:end].mul_(row_scale)
    return output


class MiniMaxH3RotaryEmbedding(nn.Module):
    def __init__(self, freq_dim: int = 16, theta: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, 2 * freq_dim, 2, dtype=torch.float32) / (2 * freq_dim)))
        # Consumer checkpoints include this tensor, so keep it persistent.
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    def forward(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = positions.to(device=self.inv_freq.device, dtype=torch.float32)
        angles = positions.unsqueeze(-1) * self.inv_freq.view(1, 1, -1)
        temporal, vertical, horizontal = angles.unbind(dim=1)
        angles = torch.cat((temporal, vertical, horizontal), dim=-1)
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()


class MiniMaxH3TimeEmbedder(nn.Module):
    """Full-33B H3 timestep MLP (replaced by curves in pruned checkpoints)."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.proj_in = nn.Linear(input_dim, hidden_dim, bias=True, dtype=dtype)
        self.proj_out = nn.Linear(hidden_dim, output_dim, bias=True, dtype=dtype)
        self.proj_in._lock_dtype = dtype
        self.proj_out._lock_dtype = dtype

    def forward(self, timestep: torch.Tensor) -> torch.Tensor:
        half = self.input_dim // 2
        frequencies = torch.exp(
            -math.log(10000.0)
            * torch.arange(half, dtype=torch.float32, device=timestep.device)
            / half
        )
        angles = timestep.to(torch.float32).unsqueeze(1) * frequencies.unsqueeze(0)
        embedding = torch.cat((angles.cos(), angles.sin()), dim=-1)
        return self.proj_out(F.silu(self.proj_in(embedding)))


class MiniMaxH3Attention(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        heads: int,
        head_dim: int,
        eps: float,
        dtype: torch.dtype,
        sol_attention: MiniMaxH3SolAttention | None = None,
        sla_attention: MiniMaxH3SLAAttention | None = None,
        vdn: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.head_dim = head_dim
        # Training and existing callers use grouped rows unless the loader
        # explicitly configures the checkpoint's fused output-row layout.
        self.qkv_layout = "grouped"
        self.sol_attention = sol_attention
        self.sla_attention = sla_attention
        inner = heads * head_dim
        self.qkv_proj = nn.Linear(hidden_size, inner * 3, bias=False, dtype=dtype)
        self.q_norm = nn.RMSNorm(head_dim, eps=eps, dtype=dtype)
        self.k_norm = nn.RMSNorm(head_dim, eps=eps, dtype=dtype)
        self.out_proj = nn.Linear(inner, hidden_size, bias=False, dtype=dtype)
        if vdn:
            from .vdn_attention import VDNHybridAttention
            self.vdn = VDNHybridAttention(hidden_size, heads, head_dim, dtype=dtype)
        else:
            self.vdn = None

    def set_qkv_layout(self, layout: str) -> None:
        """Configure how this attention module reads its fused QKV rows."""

        self.qkv_layout = _normalize_qkv_layout(layout)

    def forward(
        self,
        hidden_states: torch.Tensor | list[torch.Tensor],
        rotary: tuple[torch.Tensor, torch.Tensor] | None = None,
        attention_mask: torch.Tensor | None = None,
        input_again=None,
    ) -> torch.Tensor:
        # Internal inference callers can transfer ownership in a one-item
        # list. Popping it lets the normalized packed sequence be released as
        # soon as Q/K/V are projected instead of retaining another ~1 GB copy
        # through SDPA on a native 768p full-duration request. Direct tensor
        # calls remain supported for tests and downstream integrations.
        if isinstance(hidden_states, list):
            if len(hidden_states) != 1:
                raise ValueError("MiniMax H3 attention expects one owned input tensor")
            hidden_states = hidden_states.pop()
        batch, length, _ = hidden_states.shape
        fast_attention = getattr(self, "fasth3_attention", None)
        if fast_attention is not None:
            if batch != 1 or attention_mask is not None:
                raise ValueError("FastH3 VSA requires one unpadded T2AV sequence.")
            # The compression gate is a trained fourth projection, not a
            # generic sparse-attention approximation. Keep it on the same
            # normalized input as Q/K/V and preserve its raw linear values.
            shape = (batch, length, self.heads, self.head_dim)
            chunk = _activation_chunk_tokens(length, hidden_states.shape[-1], self.heads * self.head_dim * 3)
            projected = []
            if hasattr(self, "q_proj"):
                projections = (self.q_proj, self.k_proj, self.v_proj, self.to_gate_compress)
                for index, projection in enumerate(projections):
                    target = hidden_states.new_empty(shape)
                    for start in range(0, length, chunk):
                        end = min(length, start + chunk)
                        with _row_lora_range(start, end):
                            rows = projection(hidden_states[:, start:end]).view(batch, end - start, self.heads, self.head_dim)
                        if index < 2:
                            rows = _rms_norm_inplace(self.q_norm if index == 0 else self.k_norm, rows)
                            if rotary is not None:
                                rows = _apply_rope_inplace(rows, rotary[0][start:end], rotary[1][start:end])
                        target[:, start:end].copy_(rows)
                    projected.append(target)
            else:
                projected = [hidden_states.new_empty(shape) for _ in range(4)]
                for start in range(0, length, chunk):
                    end = min(length, start + chunk)
                    with _row_lora_range(start, end):
                        qkv_rows = self.qkv_proj(hidden_states[:, start:end])
                        gate_rows = self.to_gate_compress(hidden_states[:, start:end])
                    q, k, v = _split_fused_qkv(qkv_rows, self.heads, self.head_dim, self.qkv_layout)
                    q = _rms_norm_inplace(self.q_norm, q)
                    k = _rms_norm_inplace(self.k_norm, k)
                    if rotary is not None:
                        q = _apply_rope_inplace(q, rotary[0][start:end], rotary[1][start:end])
                        k = _apply_rope_inplace(k, rotary[0][start:end], rotary[1][start:end])
                    gate = gate_rows.view(batch, end - start, self.heads, self.head_dim)
                    for target, rows in zip(projected, (q, k, v, gate)):
                        target[:, start:end].copy_(rows)
            hidden_states = rows = target = None
            attended = fast_attention(*projected)
            projected.clear()
            with _row_lora_range(0, length):
                return self.out_proj(attended.reshape(batch, length, self.heads * self.head_dim))
        if self.vdn is not None:
            if batch != 1 or attention_mask is not None:
                raise ValueError("H3 VDN requires one unpadded packed sequence")
            legacy_forward = getattr(self.vdn, "forward_legacy", None)
            if torch.is_grad_enabled() or not callable(legacy_forward):
                shape = (batch, length, self.heads, self.head_dim)
                if hasattr(self, "q_proj"):
                    raw = [projection(hidden_states).view(shape) for projection in (self.q_proj, self.k_proj, self.v_proj)]
                else:
                    raw = list(
                        _split_fused_qkv(
                            self.qkv_proj(hidden_states),
                            self.heads,
                            self.head_dim,
                            self.qkv_layout,
                        )
                    )
                query, key = self.q_norm(raw[0]), self.k_norm(raw[1])
                if rotary is not None:
                    query, key = _apply_rope_inplace(query, *rotary), _apply_rope_inplace(key, *rotary)
                legacy_args = (
                    [hidden_states[0]],
                    [part[0] for part in raw],
                    [query, key, raw[2]],
                    self.out_proj,
                )
                result = (
                    legacy_forward(*legacy_args)
                    if callable(legacy_forward)
                    else self.vdn(*legacy_args)
                )
                return result.unsqueeze(0)

            if hasattr(self, "q_proj"):
                qkv = (self.q_proj, self.k_proj, self.v_proj)
            else:
                fused = self.qkv_proj(hidden_states)
                qkv = _split_fused_qkv(
                    fused,
                    self.heads,
                    self.head_dim,
                    self.qkv_layout,
                )
                fused = None

            def norm_rope(query, key):
                if query is not None:
                    _rms_norm_inplace(self.q_norm, query)
                if key is not None:
                    _rms_norm_inplace(self.k_norm, key)
                if rotary is not None:
                    if query is not None:
                        _apply_rope_inplace(query, *rotary)
                    if key is not None:
                        _apply_rope_inplace(key, *rotary)

            recompute_input = (
                None
                if input_again is None
                else lambda: input_again()[0]
            )
            x_handoff = [hidden_states[0]]
            hidden_states = None
            result = self.vdn(
                x_handoff,
                qkv,
                norm_rope,
                self.out_proj,
                recompute_input,
            )
            return result.unsqueeze(0)
        if attention_mask is not None:
            attention_mask = attention_mask[None, None].to(device=hidden_states.device)
        use_veda = bool(getattr(self, "veda", None) is not None and self.veda.policy.enabled)
        if use_veda and attention_mask is not None:
            raise ValueError("H3 Veda does not support padded attention documents.")
        use_sla = (
            not use_veda
            and self.sla_attention is not None
            and self.sla_attention.use_for_layer(length, attention_mask)
        )
        use_sol = (
            not use_veda
            and not use_sla
            and self.sol_attention is not None
            and self.sol_attention.use_for_layer(length, attention_mask)
        )
        fused_rms_rope = (
            rotary is not None
            and not use_sla
            and not use_sol
            and denoiser_kernels.can_rms_rope(
                hidden_states,
                rotary,
                self.q_norm,
                self.k_norm,
            )
        )
        if (
            not torch.is_grad_enabled()
            and use_sol
            and attention_mask is None
            and self.sol_attention is not None
            and hasattr(self, "q_proj")
            and self.sol_attention.staged(
                hidden_states, (self.q_proj, self.k_proj, self.v_proj)
            )
        ):
            def norm_rope(query, key):
                if query is not None:
                    _rms_norm_inplace(self.q_norm, query)
                if key is not None:
                    _rms_norm_inplace(self.k_norm, key)
                if rotary is not None:
                    if query is not None:
                        _apply_rope_inplace(query, *rotary)
                    if key is not None:
                        _apply_rope_inplace(key, *rotary)

            owned_input = [hidden_states]
            hidden_states = None
            attended = self.sol_attention.attention(
                owned_input,
                (self.q_proj, self.k_proj, self.v_proj),
                norm_rope,
                self.heads,
                self.head_dim,
            )
            with _row_lora_range(0, length):
                return self.out_proj(
                    attended.reshape(batch, length, self.heads * self.head_dim)
                )
        if (
            not torch.is_grad_enabled()
            and self.vdn is None
            and not use_sol
            and attention_mask is None
            and hasattr(self, "q_proj")
        ):
            try:
                from mmgp import offload
            except ImportError:
                offload = None
            projections = (self.q_proj, self.k_proj, self.v_proj)
            supports_rows = (
                None
                if offload is None
                else getattr(offload, "linear_rows_supported", None)
            )
            try:
                can_project_rows = bool(
                    supports_rows is not None
                    and supports_rows(projections, hidden_states)
                )
            except (TypeError, ValueError, NotImplementedError, RuntimeError):
                can_project_rows = False
            if can_project_rows:
                from shared import attention_kit

                chunker_mode = attention_kit.current_chunker()
                chunker_active = length * batch >= attention_kit.MIN_SPLIT_TOKENS and (
                    chunker_mode in ("on", "extreme")
                    or attention_kit.chunking_needed(
                        hidden_states.device,
                        4 * length * batch * self.heads * self.head_dim * hidden_states.element_size(),
                        ("h3_attention", batch, length, self.heads, self.head_dim),
                    )
                )
                split_requested = attention_kit.head_groups(
                    self.heads,
                    length * batch,
                    device=hidden_states.device,
                    heads=self.heads,
                    head_dim=self.head_dim,
                    element_size=hidden_states.element_size(),
                ) > 1

                def norm_rows(norm, rows):
                    if split_requested:
                        return _rms_norm_inplace(
                            norm,
                            rows,
                            MINIMAX_H3_GROUPED_RMS_NORM_CHUNK_BYTES,
                        )
                    return _rms_norm_inplace(norm, rows)

                def norm_rope(query, key, group):
                    rotary_rows = rotary
                    if rotary_rows is not None and group.rows is not None:
                        rotary_rows = tuple(table[group.rows] for table in rotary_rows)
                    if (
                        fused_rms_rope
                        and query is not None
                        and key is not None
                    ):
                        normalized = denoiser_kernels.rms_rope(
                            query,
                            key,
                            rotary,
                            0,
                            length,
                            self.q_norm,
                            self.k_norm,
                        )
                        if normalized is not None:
                            query.copy_(normalized[0])
                            key.copy_(normalized[1])
                            return
                    if query is not None:
                        norm_rows(self.q_norm, query)
                    if key is not None:
                        norm_rows(self.k_norm, key)
                    if rotary_rows is not None:
                        if query is not None:
                            _apply_rope_inplace(query, *rotary_rows)
                        if key is not None:
                            _apply_rope_inplace(key, *rotary_rows)

                if use_veda:
                    owned_input = [hidden_states]
                    hidden_states = None
                    attended = attention_kit.qkv_attention(
                        owned_input, self.q_proj, self.k_proj, self.v_proj,
                        self.heads, self.head_dim, norm_rope,
                        attention_group_fn=self.veda,
                    )
                    return _project_attention_output_reusing_storage(
                        self.out_proj, attended, batch, length
                    )

                if use_sla and split_requested:
                    owned_input = [hidden_states]
                    hidden_states = None
                    attended = attention_kit.qkv_attention(
                        owned_input,
                        self.q_proj,
                        self.k_proj,
                        self.v_proj,
                        self.heads,
                        self.head_dim,
                        norm_rope,
                        attention_fn=lambda qkv: self.sla_attention(
                            qkv, self.sla_attention.enabled
                        ),
                    )
                    return _project_attention_output_reusing_storage(
                        self.out_proj, attended, batch, length
                    )

                if not use_sla:
                    staged_sage2 = (
                        self.head_dim in (64, 128)
                        and attention_kit.sage2_staged_settings(hidden_states.device)
                        is not None
                    )
                    if not fused_rms_rope or split_requested or staged_sage2 or chunker_active:
                        owned_input = [hidden_states]
                        hidden_states = None
                        chunker_options = (
                            {"out_proj": self.out_proj, "norm_rope_rows": True}
                            if chunker_active and chunker_mode != "on"
                            else {}
                        )
                        attended = attention_kit.qkv_attention(
                            owned_input,
                            self.q_proj,
                            self.k_proj,
                            self.v_proj,
                            self.heads,
                            self.head_dim,
                            norm_rope,
                            **chunker_options,
                        )
                        if chunker_options:
                            return attended
                        if split_requested:
                            return _project_attention_output_reusing_storage(
                                self.out_proj, attended, batch, length
                            )
                        return self.out_proj(
                            attended.reshape(
                                batch, length, self.heads * self.head_dim
                            )
                        )
        projection_width = (
            self.heads * self.head_dim
            if hasattr(self, "q_proj")
            else self.heads * self.head_dim * 3
        )
        chunk_size = _activation_chunk_tokens(
            length,
            hidden_states.shape[-1],
            projection_width,
        )
        if hasattr(self, "q_proj"):
            # MMGP can now stream Q, K, and V independently instead of
            # materializing the checkpoint's 3x fused projection.  Preserve
            # the existing token chunk bound as well; the three final tensors
            # are required by attention, but no fused 3x temporary survives.
            shape = (batch, length, self.heads, self.head_dim)

            def project_rows(projection, normalization=None, rope=None):
                output = None
                for start in range(0, length, chunk_size):
                    end = min(length, start + chunk_size)
                    with _row_lora_range(start, end):
                        rows = projection(hidden_states[:, start:end]).view(
                            batch, end - start, self.heads, self.head_dim
                        )
                    if normalization is not None:
                        rows = _rms_norm_inplace(normalization, rows)
                    if rope is not None:
                        cos, sin = rope
                        rows = _apply_rope_inplace(
                            rows,
                            cos[start:end],
                            sin[start:end],
                        )
                    if output is None:
                        output = torch.empty(shape, device=rows.device, dtype=rows.dtype)
                    output[:, start:end].copy_(rows)
                return output

            if fused_rms_rope:
                query = key = None
                for start in range(0, length, chunk_size):
                    end = min(length, start + chunk_size)
                    with _row_lora_range(start, end):
                        q_rows = self.q_proj(hidden_states[:, start:end]).view(
                            batch, end - start, self.heads, self.head_dim
                        )
                        k_rows = self.k_proj(hidden_states[:, start:end]).view(
                            batch, end - start, self.heads, self.head_dim
                        )
                    normalized = denoiser_kernels.rms_rope(
                        q_rows,
                        k_rows,
                        rotary,
                        start,
                        end,
                        self.q_norm,
                        self.k_norm,
                    )
                    if normalized is None:
                        q_rows = _rms_norm_inplace(self.q_norm, q_rows)
                        k_rows = _rms_norm_inplace(self.k_norm, k_rows)
                        cos, sin = rotary
                        q_rows = _apply_rope_inplace(q_rows, cos[start:end], sin[start:end])
                        k_rows = _apply_rope_inplace(k_rows, cos[start:end], sin[start:end])
                    else:
                        q_rows, k_rows = normalized
                    if query is None:
                        query = torch.empty(shape, device=q_rows.device, dtype=q_rows.dtype)
                        key = torch.empty(shape, device=k_rows.device, dtype=k_rows.dtype)
                    query[:, start:end].copy_(q_rows)
                    key[:, start:end].copy_(k_rows)
                assert query is not None and key is not None
            else:
                query = project_rows(self.q_proj, self.q_norm, rotary)
                key = project_rows(self.k_proj, self.k_norm, rotary)
            value = project_rows(self.v_proj)
            qkv = None
        elif length <= chunk_size:
            with _row_lora_range(0, length):
                qkv = self.qkv_proj(hidden_states)
            query, key, value = _split_fused_qkv(
                qkv,
                self.heads,
                self.head_dim,
                self.qkv_layout,
            )
            if fused_rms_rope:
                normalized = denoiser_kernels.rms_rope(
                    query,
                    key,
                    rotary,
                    0,
                    length,
                    self.q_norm,
                    self.k_norm,
                )
                if normalized is None:
                    query = self.q_norm(query)
                    key = self.k_norm(key)
                    cos, sin = rotary
                    query = _apply_rope_inplace(query, cos, sin)
                    key = _apply_rope_inplace(key, cos, sin)
                else:
                    query, key = normalized
            else:
                query = _rms_norm_inplace(self.q_norm, query)
                key = _rms_norm_inplace(self.k_norm, key)
                if rotary is not None:
                    query = _apply_rope_inplace(query, *rotary)
                    key = _apply_rope_inplace(key, *rotary)
        else:
            # Keep only Q/K/V themselves resident.  The fused projection,
            # normalization, and RoPE temporaries are bounded to one chunk.
            shape = (batch, length, self.heads, self.head_dim)
            query = key = value = None
            for start in range(0, length, chunk_size):
                end = min(length, start + chunk_size)
                with _row_lora_range(start, end):
                    qkv = self.qkv_proj(hidden_states[:, start:end])
                chunk_length = end - start
                q_chunk, k_chunk, v_chunk = _split_fused_qkv(
                    qkv,
                    self.heads,
                    self.head_dim,
                    self.qkv_layout,
                )
                if fused_rms_rope:
                    normalized = denoiser_kernels.rms_rope(
                        q_chunk,
                        k_chunk,
                        rotary,
                        start,
                        end,
                        self.q_norm,
                        self.k_norm,
                    )
                    if normalized is None:
                        q_chunk = self.q_norm(q_chunk)
                        k_chunk = self.k_norm(k_chunk)
                        cos, sin = rotary
                        q_chunk = _apply_rope_inplace(
                            q_chunk,
                            cos[start:end],
                            sin[start:end],
                        )
                        k_chunk = _apply_rope_inplace(
                            k_chunk,
                            cos[start:end],
                            sin[start:end],
                        )
                    else:
                        q_chunk, k_chunk = normalized
                else:
                    q_chunk = _rms_norm_inplace(self.q_norm, q_chunk)
                    k_chunk = _rms_norm_inplace(self.k_norm, k_chunk)
                if rotary is not None and not fused_rms_rope:
                    cos, sin = rotary
                    q_chunk = _apply_rope_inplace(
                        q_chunk,
                        cos[start:end],
                        sin[start:end],
                    )
                    k_chunk = _apply_rope_inplace(
                        k_chunk,
                        cos[start:end],
                        sin[start:end],
                    )
                if query is None:
                    query = torch.empty(shape, device=q_chunk.device, dtype=q_chunk.dtype)
                    key = torch.empty(shape, device=k_chunk.device, dtype=k_chunk.dtype)
                    value = torch.empty(shape, device=v_chunk.device, dtype=v_chunk.dtype)
                query[:, start:end].copy_(q_chunk)
                key[:, start:end].copy_(k_chunk)
                value[:, start:end].copy_(v_chunk)
            assert query is not None and key is not None and value is not None
            qkv = q_chunk = k_chunk = v_chunk = None
        # All projections are complete. Drop our final input reference before
        # allocating the attention result; owned callers have already removed
        # theirs from the transfer list.
        hidden_states = None
        if attention_mask is not None and attention_mask.device != query.device:
            attention_mask = attention_mask.to(device=query.device)
        if use_veda:
            from shared.attention_kit import HeadGroup
            attended = self.veda([query, key, value], HeadGroup(range(self.heads), range(self.heads), None))
        elif use_sla:
            attended = self.sla_attention([query, key, value], True)
        elif use_sol:
            attended = self.sol_attention([query, key, value], True)
        else:
            attended = _run_h3_attention(
                query,
                key,
                value,
                attention_mask,
            )
        query = key = value = qkv = None
        attended = attended.reshape(batch, length, self.heads * self.head_dim)
        with _row_lora_range(0, length):
            return self.out_proj(attended)


class MiniMaxH3MLP(nn.Module):
    def __init__(self, hidden_size: int, ffn_dim: int, dtype: torch.dtype):
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, ffn_dim * 2, bias=False, dtype=dtype)
        self.fc2 = nn.Linear(ffn_dim, hidden_size, bias=False, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # The released H3/Comfy checkpoint stores the fused projection as
        # [gate, value].  Keeping that native order avoids a 14k x 10k tensor
        # rewrite while loading the quantized transformer.
        def project(rows: torch.Tensor, start: int, stop: int) -> torch.Tensor:
            with _row_lora_range(start, stop):
                projected = self.fc1(rows)
            gate, value = projected.chunk(2, dim=-1)
            if not torch.is_grad_enabled():
                gate = F.silu(gate, inplace=True)
                gate.mul_(value)
                with _row_lora_range(start, stop):
                    return self.fc2(gate)
            with _row_lora_range(start, stop):
                return self.fc2(value * F.silu(gate))

        length = hidden_states.shape[1]
        chunk_size = _activation_chunk_tokens(
            length,
            hidden_states.shape[-1],
            self.fc1.out_features,
        )
        if length <= chunk_size:
            return project(hidden_states, 0, length)

        # Each token is independent in the MLP. During inference this input is
        # the freshly normalized/modulated branch, so recycle its storage for
        # the projected rows just as the current upstream H3 implementation
        # does. This removes one full sequence x hidden allocation. Preserve
        # an ordinary output tensor when autograd is active.
        output = (
            torch.empty_like(hidden_states)
            if torch.is_grad_enabled()
            else hidden_states
        )
        for start in range(0, length, chunk_size):
            end = min(length, start + chunk_size)
            projected = project(hidden_states[:, start:end], start, end)
            output[:, start:end].copy_(projected)
            del projected
        return output


class MiniMaxH3AdaLNProjection(nn.Module):
    def __init__(
        self,
        curve_dim: int,
        hidden_size: int,
        outputs: int,
        modalities: int,
        dtype: torch.dtype,
        apply_silu: bool = False,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.outputs = outputs
        self.modalities = modalities
        self.apply_silu = apply_silu
        self.linear = nn.Linear(curve_dim, outputs * modalities * hidden_size, bias=True, dtype=dtype)
        # Preserve the checkpoint storage dtype for MMGP. Compact projections
        # without adapters still use FP32 math, like Comfy's curve path.
        self.linear._lock_dtype = dtype

    def forward(self, curve: torch.Tensor, offset: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
        if self.apply_silu:
            curve = F.silu(curve)
        if self.apply_silu or getattr(self.linear, "_mm_lora_data", None):
            # The module forward applies ConvRot and MMGP's low-rank and bias
            # deltas, including pi-H3's adapter on the compact curve projections.
            # Use the checkpoint dtype to avoid a large FP32 copy of the full
            # model's projection and to preserve MMGP's dtype contract.
            projected = self.linear(
                curve.to(
                    device=curve.device,
                    dtype=_weight_dtype(self.linear, curve.dtype),
                )
            )
        else:
            weight = self.linear.weight.to(device=curve.device, dtype=torch.float32)
            bias = self.linear.bias
            if bias is not None:
                bias = bias.to(device=curve.device, dtype=torch.float32)
            projected = F.linear(curve.to(dtype=torch.float32), weight, bias)
        if offset is not None:
            projected = projected.float() + offset.to(device=projected.device, dtype=torch.float32)
        projected = projected.view(curve.shape[0] * self.modalities, self.outputs * self.hidden_size)
        return projected.chunk(self.outputs, dim=-1)


class MiniMaxH3RefinerBlock(nn.Module):
    def __init__(self, hidden_size: int, heads: int, head_dim: int, ffn_dim: int, eps: float, dtype: torch.dtype):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=eps, dtype=dtype)
        self.norm2 = nn.RMSNorm(hidden_size, eps=eps, dtype=dtype)
        self.attn = MiniMaxH3Attention(hidden_size, heads, head_dim, eps, dtype)
        self.mlp = MiniMaxH3MLP(hidden_size, ffn_dim, dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.attn(_rms_norm_in_chunks(self.norm1, hidden_states))
        return hidden_states + self.mlp(_rms_norm_in_chunks(self.norm2, hidden_states))


class MiniMaxH3TokenRefiner(nn.Module):
    def __init__(
        self,
        layers: int,
        hidden_size: int,
        heads: int,
        head_dim: int,
        ffn_dim: int,
        eps: float,
        dtype: torch.dtype,
    ):
        super().__init__()
        self.blocks = nn.ModuleList(
            [MiniMaxH3RefinerBlock(hidden_size, heads, head_dim, ffn_dim, eps, dtype) for _ in range(layers)]
        )
        self.final_norm = nn.RMSNorm(hidden_size, eps=eps, dtype=dtype)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden_states = block(hidden_states)
        return _rms_norm_in_chunks(self.final_norm, hidden_states)


class MiniMaxH3Block(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        heads: int,
        head_dim: int,
        ffn_dim: int,
        curve_dim: int,
        eps: float,
        dtype: torch.dtype,
        *,
        compressed_modulation: bool,
        sol_attention: MiniMaxH3SolAttention | None = None,
        sla_attention: MiniMaxH3SLAAttention | None = None,
        vdn: bool = False,
    ):
        super().__init__()
        self.norm1 = nn.RMSNorm(hidden_size, eps=eps, dtype=dtype)
        self.norm2 = nn.RMSNorm(hidden_size, eps=eps, dtype=dtype)
        self.attn = MiniMaxH3Attention(
            hidden_size,
            heads,
            head_dim,
            eps,
            dtype,
            sol_attention=sol_attention,
            sla_attention=sla_attention,
            vdn=vdn,
        )
        self.mlp = MiniMaxH3MLP(hidden_size, ffn_dim, dtype)
        self.adaln_proj = MiniMaxH3AdaLNProjection(
            curve_dim,
            hidden_size,
            6,
            MODALITY_COUNT,
            torch.float16 if compressed_modulation else dtype,
            apply_silu=not compressed_modulation,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        curve: torch.Tensor,
        adaln_runs: tuple[tuple[int, int, int], ...],
        rotary: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        residual_signature_elements: int = 0,
        adaln_offset: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self.adaln_proj(curve, adaln_offset)
        # Transfer the attention input rather than retaining it in this stack
        # frame through the packed SDPA call. Attention empties the list once
        # it owns the tensor and releases the storage after Q/K/V projection.
        attention_input = [
            _modulate_by_runs(
                _rms_norm_in_chunks(self.norm1, hidden_states),
                shift_attn,
                scale_attn,
                adaln_runs,
            )
        ]
        input_again = None
        if self.attn.vdn is not None and not torch.is_grad_enabled():
            # VDN can recompute q after its window attention, then release the
            # large modulated input while the linear branch and output run.
            input_again = lambda: _modulate_by_runs(
                _rms_norm_in_chunks(self.norm1, hidden_states),
                shift_attn,
                scale_attn,
                adaln_runs,
            )
        attn_output = _scale_by_runs(
            self.attn(
                attention_input,
                rotary,
                attention_mask,
                input_again=input_again,
            ),
            gate_attn,
            adaln_runs,
        )
        signature = None
        signature_stride = 0
        if residual_signature_elements:
            signature_stride = max(
                1,
                math.ceil(hidden_states.numel() / residual_signature_elements),
            )
            signature = attn_output.reshape(-1)[::signature_stride].clone()
        if not torch.is_grad_enabled():
            hidden_states.add_(attn_output)
        else:
            hidden_states = hidden_states + attn_output
        del attention_input, attn_output
        normed = _modulate_by_runs(_rms_norm_in_chunks(self.norm2, hidden_states), shift_mlp, scale_mlp, adaln_runs)
        mlp_output = _scale_by_runs(self.mlp(normed), gate_mlp, adaln_runs)
        if signature is not None:
            signature.add_(mlp_output.reshape(-1)[::signature_stride])
        if not torch.is_grad_enabled():
            hidden_states.add_(mlp_output)
            del normed, mlp_output
            return (
                (hidden_states, signature)
                if signature is not None
                else hidden_states
            )
        hidden_states = hidden_states + mlp_output
        return (
            (hidden_states, signature)
            if signature is not None
            else hidden_states
        )


class MiniMaxH3FinalLayer(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        curve_dim: int,
        video_dim: int,
        audio_dim: int | None,
        eps: float,
        dtype: torch.dtype,
        *,
        compressed_modulation: bool,
        video_pdd_steps: int = 1,
    ):
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=eps, dtype=dtype)
        self.adaln_proj = MiniMaxH3AdaLNProjection(
            curve_dim,
            hidden_size,
            2,
            1,
            torch.float16 if compressed_modulation else dtype,
            apply_silu=not compressed_modulation,
        )
        self.video_out = nn.Linear(
            hidden_size,
            video_dim * video_pdd_steps,
            bias=True,
            dtype=torch.float32,
        )
        self.audio_out = (
            nn.Linear(hidden_size, audio_dim, bias=True, dtype=torch.float32)
            if audio_dim is not None
            else None
        )
        # The output heads are the checkpoint's FP32 precision island.
        self.video_out._lock_dtype = torch.float32
        if self.audio_out is not None:
            self.audio_out._lock_dtype = torch.float32

    def forward(
        self,
        hidden_states: torch.Tensor,
        curve: torch.Tensor,
        timestep_runs: tuple[tuple[int, int, int], ...],
        adaln_offset: torch.Tensor | None = None,
    ) -> torch.Tensor:
        shift, scale = self.adaln_proj(curve, adaln_offset)
        normed = _rms_norm_in_chunks(self.norm, hidden_states)
        return _modulate_by_runs(normed, shift, scale, timestep_runs)


class MiniMaxH3Transformer(nn.Module):
    """MiniMax H3 transformer supporting both full and pruned checkpoints."""

    def __init__(
        self,
        hidden_size: int = 5376,
        num_layers: int = 50,
        token_refiner_layers: int = 2,
        num_attention_heads: int = 56,
        attention_head_dim: int = 128,
        ffn_dim: int = 14336,
        video_channels: int = 24,
        audio_channels: int | None = 32,
        video_pdd_steps: int = 1,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        text_dim: int = 5120,
        curve_grid: int | None = 1025,
        curve_dim: int = 8,
        timestep_input_dim: int = 256,
        time_embed_hidden_size: int = 5376,
        rope_freq_dim: int = 16,
        eps: float = 1e-5,
        dtype: torch.dtype = torch.bfloat16,
        sla_config=None,
        vdn: bool = False,
        dwd_head: bool = False,
        dropped_blocks=(),
        endpoint_gate: float | None = None,
    ):
        super().__init__()
        video_patch_dim = video_channels * math.prod(patch_size)
        self.use_adaln_curves = curve_grid is not None
        self.endpoint_gate = None if endpoint_gate is None else float(endpoint_gate)
        self.config = SimpleNamespace(
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_attention_heads=num_attention_heads,
            attention_head_dim=attention_head_dim,
            patch_size=patch_size,
            in_channels=video_channels,
            audio_in_channels=audio_channels,
            text_dim=text_dim,
            curve_grid=curve_grid,
            curve_dim=curve_dim,
        )
        self.video_patch_proj = nn.Linear(video_patch_dim, hidden_size, bias=True, dtype=torch.float32)
        self.audio_patch_proj = (
            nn.Linear(audio_channels, hidden_size, bias=True, dtype=torch.float32)
            if audio_channels is not None
            else None
        )
        # Input projections are also released and evaluated in FP32.
        self.video_patch_proj._lock_dtype = torch.float32
        if self.audio_patch_proj is not None:
            self.audio_patch_proj._lock_dtype = torch.float32
        self.condition_proj = nn.Linear(text_dim, hidden_size, bias=True, dtype=dtype)
        if self.use_adaln_curves:
            self.register_buffer(
                "adaln_t_table",
                torch.empty(curve_grid, curve_dim, dtype=torch.float32),
                persistent=True,
            )
        else:
            self.time_embedder = MiniMaxH3TimeEmbedder(
                timestep_input_dim,
                time_embed_hidden_size,
                curve_dim,
                torch.float32,
            )
            if self.endpoint_gate is not None:
                self.endpoint_time_embedder = MiniMaxH3TimeEmbedder(
                    timestep_input_dim,
                    time_embed_hidden_size,
                    curve_dim,
                    torch.float32,
                )
        self.rope = MiniMaxH3RotaryEmbedding(rope_freq_dim)
        self.token_refiner = MiniMaxH3TokenRefiner(
            token_refiner_layers,
            hidden_size,
            num_attention_heads,
            attention_head_dim,
            ffn_dim,
            eps,
            dtype,
        )
        # One policy object is shared across the 50 main DiT blocks. The
        # token refiner intentionally retains dense attention.
        self.sol_attention = MiniMaxH3SolAttention()
        self.sla_attention = MiniMaxH3SLAAttention(sla_config)
        dropped_blocks = {int(index) for index in dropped_blocks}
        self.dropped_blocks = frozenset(dropped_blocks)
        if any(index < 0 or index >= num_layers for index in dropped_blocks):
            raise ValueError("HyperFlow dropped-block indices are outside the H3 transformer.")
        self.blocks = nn.ModuleList(
            [
                DroppedBlock()
                if index in dropped_blocks
                else MiniMaxH3Block(
                    hidden_size,
                    num_attention_heads,
                    attention_head_dim,
                    ffn_dim,
                    curve_dim,
                    eps,
                    dtype,
                    compressed_modulation=self.use_adaln_curves,
                    sol_attention=self.sol_attention,
                    sla_attention=self.sla_attention,
                    vdn=vdn,
                )
                for index in range(num_layers)
            ]
        )
        self.final_layer = MiniMaxH3FinalLayer(
            hidden_size,
            curve_dim,
            video_patch_dim,
            audio_channels,
            eps,
            dtype,
            compressed_modulation=self.use_adaln_curves,
            video_pdd_steps=video_pdd_steps,
        )
        self.dwd_head = None
        if dwd_head:
            from .dwd import MiniMaxH3DWDHead

            self.dwd_head = MiniMaxH3DWDHead(hidden=hidden_size, dtype=dtype)
        self._interrupt = False

    def set_qkv_layout(self, layout: str) -> None:
        """Set the fused QKV row layout for main and token-refiner attention.

        Loaders should call this after loading a fused checkpoint. When Q, K,
        and V were already split into separate projections, those projections
        keep their existing interpretation and this setting has no effect on
        their forward path.
        """

        normalized = _normalize_qkv_layout(layout)
        for module in self.modules():
            if isinstance(module, MiniMaxH3Attention):
                module.set_qkv_layout(normalized)
        self.h3_qkv_layout = normalized

    def preprocess_loras(self, model_type: str, state_dict: dict) -> dict:
        """Adapt AdaLN width without changing fused QKV adapter row order.

        Diffusers and PDD adapters identify Q, K, and V independently, so
        their fused B rows can be arranged to match the target projection.
        Already-fused native adapters do not identify their source layout and
        are preserved unchanged. Packed base weights remain in their
        checkpoint layout. Full and pruned LoRAs do use different AdaLN input
        widths, so convert only that projection with WanGP's revision-pinned
        affine fit.
        """

        from .lora_affine import convert_adaln_loras, pop_source_package
        from .lora_names import normalize_flattened_lora_names
        from .pdd import is_pdd_state_dict, preprocess_pdd_lora_state_dict
        from .lora_vdn import (
            interleave_qkv_lora_b_rows,
            normalize_diffusers_lora,
        )
        state_dict = dict(state_dict)
        source_package = pop_source_package(state_dict)
        if any(key.startswith("hyperflow_adaln.") for key in state_dict):
            state_dict = {key: value for key, value in state_dict.items() if not key.startswith("hyperflow_adaln.")}

        pdd_adapter = is_pdd_state_dict(state_dict)
        if pdd_adapter:
            first_active = next(
                (block for block in self.blocks if not isinstance(block, DroppedBlock)),
                None,
            )
            if first_active is None:
                raise ValueError("MiniMax H3 transformer has no active DiT blocks.")
            split_qkv = hasattr(first_active.attn, "q_proj")
            converted = preprocess_pdd_lora_state_dict(
                state_dict,
                split_qkv=split_qkv,
            )
            if not split_qkv:
                marker = ".qkv_proj.lora_B.weight"
                for key in tuple(converted):
                    if not key.endswith(marker):
                        continue
                    module_path = key[: -len(marker)]
                    attention = self.get_submodule(module_path)
                    if attention.qkv_layout == "interleaved":
                        converted[key] = interleave_qkv_lora_b_rows(
                            converted[key],
                            attention.heads,
                            attention.head_dim,
                        )
        else:
            converted = normalize_diffusers_lora(state_dict, self)
        converted = normalize_flattened_lora_names(converted, self)
        dropped_blocks = getattr(self, "dropped_blocks", ())
        if dropped_blocks:
            ignored = [
                key for key in converted
                if key.startswith("blocks.")
                and key.split(".", 2)[1].isdecimal()
                and int(key.split(".", 2)[1]) in dropped_blocks
            ]
            for key in ignored:
                converted.pop(key)
            if ignored:
                print(
                    "[MiniMax H3 LoRA] Skipped tensors for Flash-pruned blocks: "
                    + ", ".join(map(str, sorted(dropped_blocks)))
                )
        if getattr(self, "endpoint_gate", None) is not None:
            from .hyperflow_flash import convert_adaln_loras as convert_flash_adaln_loras

            count = convert_flash_adaln_loras(self, model_type, converted)
            if count:
                print(
                    f"[MiniMax H3 LoRA] Mapped {count} AdaLN adapter tensors to "
                    "HyperFlow Flash two-time conditioning."
                )
            return converted
        started = time.perf_counter()
        count, architecture, source_width, target_width = convert_adaln_loras(
            getattr(self, "h3_lora_model_type", model_type),
            converted,
            self.adaln_t_table if self.use_adaln_curves else None,
            source_package=source_package,
        )
        if count:
            source = (
                f"full AdaLN width {source_width}"
                if source_width == 2688
                else f"{architecture.upper()} pruned AdaLN width {source_width}"
            )
            target = (
                f"full AdaLN width {target_width}"
                if target_width == 2688
                else f"{architecture.upper()} pruned AdaLN width {target_width}"
            )
            print(
                f"[MiniMax H3 LoRA] Converted {count} AdaLN adapter(s) "
                f"from {source} to {target} in "
                f"{time.perf_counter() - started:.2f}s."
            )
        if pdd_adapter:
            print(
                "[MiniMax H3 PDD] Mapped Alibaba PAI's interval adapter "
                f"to {len(converted)} MMGP-managed low-rank tensors "
                f"({'split' if split_qkv else 'fused'} QKV)."
            )
        return converted

    def _curve_at(
        self,
        timestep: torch.Tensor,
        device: torch.device,
        endpoint_timestep: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.use_adaln_curves:
            current = self.time_embedder(timestep.to(device=device, dtype=torch.float32))
            if self.endpoint_gate is not None:
                if endpoint_timestep is None:
                    raise ValueError("HyperFlow H3 Flash requires two-time endpoint conditioning.")
                endpoint = self.endpoint_time_embedder(
                    endpoint_timestep.to(device=device, dtype=torch.float32)
                )
                current = current + (endpoint - current) * self.endpoint_gate
            return current
        table = self.adaln_t_table.to(device=device, dtype=torch.float32)
        position = timestep.to(device=device, dtype=torch.float32).clamp_(0.0, 1.0) * (table.shape[0] - 1)
        lower = position.floor().long().clamp_(max=table.shape[0] - 2)
        fraction = (position - lower).unsqueeze(-1)
        return torch.lerp(table.index_select(0, lower), table.index_select(0, lower + 1), fraction)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor | None,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        return_dict: bool = True,
        first_block_cache=None,
        target_start_index: int | None = None,
        video_sink_tokens: int | None = None,
        **_kwargs,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor] | None:
        if self._interrupt:
            return None
        if hidden_states.shape[0] != 1:
            raise ValueError("MiniMax H3 currently supports batch size 1.")
        sequence_length = position_ids.shape[0]
        if position_ids.shape != (sequence_length, 3):
            raise ValueError("MiniMax H3 position_ids must have shape [sequence, 3].")
        reference_lora_rows = _kwargs.get("reference_lora_rows")
        if reference_lora_rows is not None:
            if first_block_cache is not None or self.endpoint_gate is not None:
                raise ValueError(
                    "Row-scoped H3 reference LoRA requires the full single-pass transformer path without caching."
                )
            if (
                getattr(self, "fasth3_attention", None) is not None
                or any(
                    not isinstance(block, DroppedBlock)
                    and (
                        block.attn.vdn is not None
                        or getattr(block.attn, "veda", None) is not None
                    )
                    for block in self.blocks
                )
            ):
                raise ValueError(
                    "Row-scoped H3 reference LoRA is unavailable with VSA-H3, VDN, or Veda attention."
                )
            try:
                from mmgp import offload

                attention_mode = str(
                    offload.shared_state.get("_attention", "")
                ).lower().split("/", 1)[0].strip()
            except Exception:
                attention_mode = ""
            if attention_mode in {"sol", "sol3", "sla"}:
                raise ValueError(
                    f"Row-scoped H3 reference LoRA is unavailable with {attention_mode} attention."
                )
        device = hidden_states.device
        video_indices = video_indices.to(device=device, dtype=torch.long)
        audio_indices = (
            torch.empty(0, device=device, dtype=torch.long)
            if audio_indices is None
            else audio_indices.to(device=device, dtype=torch.long)
        )
        text_indices = text_indices.to(device=device, dtype=torch.long)
        target_order = _kwargs.get("target_video_order")
        target_inverse = _kwargs.get("target_video_inverse_order")
        condition_video_rows = int(_kwargs.get("condition_video_rows", 0))
        if target_order is not None:
            target_indices = video_indices[condition_video_rows:]
            position_ids = position_ids.clone()
            position_ids[target_indices.to(position_ids.device)] = position_ids[
                target_indices.index_select(0, target_order).to(position_ids.device)]
            hidden_states = torch.cat((hidden_states[:, :condition_video_rows],
                hidden_states[:, condition_video_rows:].index_select(1, target_order)), dim=1)
        timestep_indices = timestep_indices.to(device=device, dtype=torch.long)
        token_tags = token_tags.to(device=device, dtype=torch.long)
        endpoint_timestep = None
        if self.endpoint_gate is not None:
            if first_block_cache is not None:
                raise ValueError("HyperFlow H3 Flash does not support step caching.")
            layout = _kwargs.get("packed_layout")
            endpoint_sigmas = _kwargs.get("endpoint_sigmas")
            if layout is None or endpoint_sigmas is None:
                raise ValueError("HyperFlow H3 Flash requires its packed layout and next-step sigmas.")
            endpoint_video_sigma, endpoint_audio_sigma = endpoint_sigmas
            condition_video_timestep = _kwargs.get("hyperflow_condition_video_timestep")
            if condition_video_timestep is None:
                raise ValueError("HyperFlow H3 Flash requires the conditioning-row timestep.")
            timestep, endpoint_timestep, timestep_indices = two_time_rows(
                layout,
                timestep,
                timestep_indices,
                (
                    1.0 - float(endpoint_video_sigma),
                    1.0 - float(endpoint_audio_sigma),
                ),
                float(condition_video_timestep),
            )
            timestep = timestep.to(device=device)
            endpoint_timestep = endpoint_timestep.to(device=device)
            timestep_indices = timestep_indices.to(device=device, dtype=torch.long)

        text_dtype = _weight_dtype(self.condition_proj, torch.bfloat16)
        text_embeds = self.condition_proj(encoder_hidden_states.to(dtype=text_dtype))
        text_embeds = self.token_refiner(text_embeds)

        packed = text_embeds.new_zeros((1, sequence_length, text_embeds.shape[-1]))
        packed.index_copy_(1, text_indices, text_embeds)
        del text_embeds
        _project_token_rows_into_packed(
            self.video_patch_proj,
            hidden_states,
            video_indices,
            packed,
        )
        if self.audio_patch_proj is not None:
            if audio_hidden_states is None:
                raise ValueError("MiniMax H3 video requires audio_hidden_states.")
            _project_token_rows_into_packed(
                self.audio_patch_proj,
                audio_hidden_states,
                audio_indices,
                packed,
            )
        elif audio_hidden_states is not None and audio_hidden_states.numel():
            raise ValueError("The audio-free MiniMax H3 image transformer cannot consume audio rows.")

        curve = self._curve_at(timestep, device, endpoint_timestep)
        adaln_indices = timestep_indices * MODALITY_COUNT + token_tags.clamp_min(0)
        adaln_runs = _index_runs(adaln_indices)
        timestep_runs = _index_runs(timestep_indices)
        rotary = self.rope(position_ids.to(device))
        attention_mask = None
        padding = token_tags < 0
        if bool(padding.any()):
            attention_mask = padding[:, None] == padding[None, :]

        # All rows before the first generated video row are kept as exact
        # conditioning keys/values by sparse H3 backends. This includes text,
        # references, keyframes, and the synchronized target-audio stream.
        if video_sink_tokens is None:
            video_sink_tokens = (
                int(video_indices[0].item())
                if video_indices.numel()
                else sequence_length
            )
        self.sol_attention.begin_forward(
            video_sink_tokens,
            device,
            packed.dtype,
        )
        self.sla_attention.begin_forward(
            video_sink_tokens,
            device,
            packed.dtype,
        )
        if getattr(self, "veda_attention", None) is not None:
            layout = _kwargs.get("packed_layout")
            payload = _kwargs.get("veda_payload")
            if layout is None or payload is None:
                raise ValueError("H3 Veda requires packed reference and target geometry.")
            self.veda_attention.begin_forward(layout, payload["target_grid"], payload, device, packed.dtype)
        if getattr(self, "fasth3_attention", None) is not None:
            layout = _kwargs.get("packed_layout")
            latent_shape = _kwargs.get("latent_shape")
            if layout is None or latent_shape is None or target_order is not None:
                raise ValueError("FastH3 VSA requires the original packed geometry.")
            if _kwargs.get("prepared_references") is not None:
                self.fasth3_attention.begin_forward(layout, latent_shape, self.config.patch_size,
                                                  references=_kwargs["prepared_references"])
            else:
                self.fasth3_attention.begin_forward(layout, latent_shape, self.config.patch_size)
            if first_block_cache is not None:
                raise ValueError("FastH3 V2 requires all eight forwards without First Block Cache.")
        active_blocks = [
            (index, block)
            for index, block in enumerate(self.blocks)
            if not isinstance(block, DroppedBlock)
        ]
        if not active_blocks:
            raise ValueError("MiniMax H3 transformer has no active DiT blocks.")
        first_active_index, first_active_block = active_blocks[0]
        if first_active_block.attn.vdn is not None:
            layout = _kwargs.get("packed_layout")
            latent_shape = _kwargs.get("latent_shape")
            if layout is None or latent_shape is None:
                raise ValueError("H3 VDN requires the packed layout and target latent geometry")
            for _, block in active_blocks:
                block.attn.vdn.begin_forward(layout, *latent_shape, self.config.patch_size)
        else:
            rotary = denoiser_kernels.prepare_rope(rotary)

        hyperflow_offsets = _kwargs.get("hyperflow_block_offsets")
        if hyperflow_offsets is not None and first_block_cache is not None:
            raise ValueError("HyperFlow requires all eight evaluations without step caching.")
        if first_block_cache is None:
            for index, block in enumerate(self.blocks):
                if self._interrupt:
                    return None
                if isinstance(block, DroppedBlock):
                    continue
                row_context = (
                    reference_lora_rows.on()
                    if reference_lora_rows is not None
                    else nullcontext()
                )
                with row_context:
                    packed = block(
                        packed,
                        curve,
                        adaln_runs,
                        rotary,
                        attention_mask,
                        **({"adaln_offset": hyperflow_offsets[index]} if hyperflow_offsets is not None else {}),
                    )
        else:
            if self._interrupt:
                return None
            row_context = (
                reference_lora_rows.on()
                if reference_lora_rows is not None
                else nullcontext()
            )
            with row_context:
                packed, signature = first_active_block(
                    packed,
                    curve,
                    adaln_runs,
                    rotary,
                    attention_mask,
                    residual_signature_elements=(
                        first_block_cache.MAX_SIGNATURE_ELEMENTS
                    ),
                )
            if target_start_index is None:
                # Backward-compatible direct calls have no reference-row
                # counts, so fall back to the first media row. Production
                # callers pass the exact start of generated audio/video.
                target_starts = []
                if audio_indices.numel():
                    target_starts.append(int(audio_indices[0].item()))
                if video_indices.numel():
                    target_starts.append(int(video_indices[0].item()))
                target_start = min(target_starts) if target_starts else 0
            else:
                target_start = max(
                    0,
                    min(sequence_length, int(target_start_index)),
                )
            if first_block_cache.should_compute(signature):
                head_output = first_block_cache.capture_head_output(
                    packed[:, target_start:]
                )
                for _, block in active_blocks[1:]:
                    if self._interrupt:
                        return None
                    row_context = (
                        reference_lora_rows.on()
                        if reference_lora_rows is not None
                        else nullcontext()
                    )
                    with row_context:
                        packed = block(
                            packed,
                            curve,
                            adaln_runs,
                            rotary,
                            attention_mask,
                        )
                first_block_cache.store_tail_residual(
                    packed[:, target_start:],
                    head_output,
                )
            else:
                first_block_cache.apply_tail_residual(
                    packed[:, target_start:]
                )

        dwd_video = None
        dwd_convert = _kwargs.get("dwd_convert")
        if dwd_convert is not None:
            if self.dwd_head is None:
                raise ValueError("A DWD pixel conversion callback requires the dedicated pi-H3 DWD model.")
            latent_shape = _kwargs.get("latent_shape")
            if not isinstance(latent_shape, (tuple, list)) or len(latent_shape) != 3:
                raise ValueError("MiniMax H3 DWD requires its latent video geometry.")
            target_indices = video_indices[condition_video_rows:]
            target_hidden = packed[0].index_select(0, target_indices)
            target_timestep_indices = timestep_indices.index_select(0, target_indices)
            if target_inverse is not None:
                target_hidden = target_hidden.index_select(0, target_inverse)
                target_timestep_indices = target_timestep_indices.index_select(0, target_inverse)
            target_latent_t, target_latent_h, target_latent_w = (
                int(value) for value in latent_shape
            )
            patch_t, patch_h, patch_w = (int(value) for value in self.config.patch_size)
            if target_latent_t * (target_latent_h // patch_h) * (target_latent_w // patch_w) != target_hidden.shape[0]:
                raise ValueError("MiniMax H3 DWD target rows do not match the generated latent grid.")
            dwd_features = self.dwd_head.features(
                target_hidden,
                timestep,
                target_timestep_indices,
                packed.dtype,
            )
            del target_hidden, target_timestep_indices
            dwd_video = self.dwd_head.decode(
                [dwd_features],
                (
                    target_latent_t,
                    target_latent_h // patch_h,
                    target_latent_w // patch_w,
                ),
                dwd_convert,
                lambda: self._interrupt,
            )
        final_offset = _kwargs.get("hyperflow_final_offset")
        packed = self.final_layer(packed, curve, timestep_runs, adaln_offset=final_offset)
        video_output = _project_selected_rows(
            self.final_layer.video_out,
            packed,
            video_indices,
        )
        if target_inverse is not None:
            video_output = torch.cat((video_output[:, :condition_video_rows],
                video_output[:, condition_video_rows:].index_select(1, target_inverse)), dim=1)
        audio_output = (
            _project_selected_rows(self.final_layer.audio_out, packed, audio_indices)
            if self.final_layer.audio_out is not None
            else None
        )
        if not return_dict:
            return video_output, audio_output
        return MiniMaxH3TransformerOutput(video_output, audio_output, dwd_video)
