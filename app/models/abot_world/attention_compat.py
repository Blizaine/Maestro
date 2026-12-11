"""Legacy cached-prefix attention path for the optional Iris model."""

from __future__ import annotations

from types import SimpleNamespace

from shared.attention import pay_attention

CROSS_ATTENTION_CHUNK_SIZE = 1024


def add_cross_attention_by_chunks(
    cross_attention, hidden_states, norm, context, dtype, *, chunk_size=None
):
    """Apply Wan text cross-attention in query chunks, adding into the states.

    Maestro's Wan 2.2 attention class exposes ``text_cross_attention`` but not
    WanGP's convenience ``add_by_chunks_`` method. Each query row is independent,
    so chunking preserves the attention result while bounding temporary memory.
    """
    if hidden_states.ndim != 3:
        raise ValueError("Iris text cross-attention expects batch, tokens, channels.")
    chunk_size = CROSS_ATTENTION_CHUNK_SIZE if chunk_size is None else int(chunk_size)
    if chunk_size <= 0:
        raise ValueError("Iris cross-attention chunk size must be positive.")
    if hidden_states.shape[1] == 0:
        return hidden_states

    for start in range(0, hidden_states.shape[1], chunk_size):
        stop = min(start + chunk_size, hidden_states.shape[1])
        target = hidden_states[:, start:stop]
        normalized = norm(target).to(dtype=dtype)
        attended, _ = cross_attention.text_cross_attention([normalized], context)
        projected = cross_attention.o(attended)
        if projected.shape != target.shape:
            raise ValueError(
                "Iris cross-attention returned an unexpected shape: "
                f"{tuple(projected.shape)} for {tuple(target.shape)}."
            )
        target.add_(projected.to(dtype=dtype))
    return hidden_states


def qkv_attention_with_prefix(
    x_list,
    q_proj,
    k_proj,
    v_proj,
    heads,
    head_dim,
    norm_rope,
    *,
    norm_spans_heads=False,
    kv_prefix=None,
    attention_mask=None,
    force_attention=None,
    out_proj=None,
    residual=None,
    gate=None,
    segments=None,
):
    """Project Q/K/V, join Iris's rolling cache, attend, and gate the residual.

    The pinned Iris adapter supplies ``kv_prefix`` as a callback. Its key path
    appends normalized but unrotated cached rows, applies the logical-window
    RoPE to the joined K, and stores the current unrotated rows for later moves.
    This ordering matters when the rolling window evicts old frames.
    """
    # The fallback keeps all heads together, so its normalization callback sees
    # the same full-head statistics as the native norm_spans_heads path.
    del norm_spans_heads
    if not x_list:
        raise ValueError("Iris attention needs one current hidden-state tensor.")
    x = x_list.pop()
    shape = tuple(x.shape[:-1]) if x.dim() > 2 else (1, x.shape[0])
    query = q_proj(x).view(*shape, heads, head_dim)
    key = k_proj(x).view(*shape, -1, head_dim)
    value = v_proj(x).view(*shape, -1, head_dim)
    kv_heads = key.shape[-2]
    group = SimpleNamespace(
        q=slice(0, heads), kv=slice(0, kv_heads), mean_squares=None, rows=None
    )

    # Iris normalizes Q/K and rotates Q here. Its cache callback rotates the
    # joined K using the rebased temporal rows for the retained window.
    norm_rope(query, key, group)
    if kv_prefix is not None:
        key = kv_prefix(1, key, group.kv)
        value = kv_prefix(2, value, group.kv)

    attended = pay_attention(
        [query, key, value],
        causal=False,
        attention_mask=attention_mask,
        force_attention=force_attention,
    )
    output = attended
    if out_proj is not None:
        output = out_proj(attended.flatten(2))
    elif residual is not None:
        output = attended.flatten(2)
    if residual is None:
        return output

    flat_output = output.reshape(-1, output.shape[-1])
    flat_residual = residual.reshape(-1, residual.shape[-1])
    if gate is None:
        flat_residual.add_(flat_output)
    elif segments is None:
        flat_residual.add_(flat_output * gate.to(flat_output))
    else:
        for start, stop, row in segments:
            selected = gate if gate.numel() == 1 else gate[row]
            flat_residual[start:stop].add_(
                flat_output[start:stop] * selected.to(flat_output)
            )
    return residual
