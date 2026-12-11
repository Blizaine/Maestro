from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F


APP_ROOT = Path(__file__).resolve().parents[1] / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def test_ming_selects_sdpa_when_flash_attention_kernels_are_unavailable(monkeypatch):
    from models.ming_image import ming_pipeline

    monkeypatch.setattr(
        ming_pipeline.modeling_bailing_moe_v2,
        "is_flash_attn_2_available",
        lambda: False,
    )
    assert ming_pipeline._bailing_attention_backend() == "sdpa"

    for module, name in (
        (ming_pipeline.modeling_bailing_moe_v2, "flash_attn_func"),
        (ming_pipeline.modeling_bailing_moe_v2, "flash_attn_varlen_func"),
        (ming_pipeline.qwen2_5_vit, "flash_attn_varlen_func"),
        (ming_pipeline.qwen2_5_vit, "apply_rotary_emb"),
    ):
        monkeypatch.setattr(module, name, lambda *args, **kwargs: None, raising=False)
    monkeypatch.setattr(
        ming_pipeline.modeling_bailing_moe_v2,
        "is_flash_attn_2_available",
        lambda: True,
    )
    monkeypatch.setattr(
        "shared.attention.flash_attn_kernels_available", lambda: False
    )
    assert ming_pipeline._bailing_attention_backend() == "sdpa"

    monkeypatch.setattr(
        "shared.attention.flash_attn_kernels_available", lambda: True
    )
    assert ming_pipeline._bailing_attention_backend() == "flash_attention_2"


def test_ming_configures_sdpa_for_bailing_and_vision_subconfigs():
    from models.ming_image.ming_pipeline import _configure_bailing_attention

    config = SimpleNamespace(
        llm_config=SimpleNamespace(_attn_implementation="flash_attention_2"),
        vision_config=SimpleNamespace(_attn_implementation="flash_attention_2"),
    )
    assert _configure_bailing_attention(config, "sdpa") == "sdpa"
    assert config._attn_implementation == "sdpa"
    assert config.llm_config._attn_implementation == "sdpa"
    assert config.vision_config._attn_implementation == "sdpa"


def test_ming_vision_rotary_falls_back_when_flash_triton_lacks_compiler(monkeypatch):
    from models.ming_image.upstream import qwen2_5_vit as vision

    tensor = torch.randn(1, 5, 2, 4, dtype=torch.bfloat16)
    freqs = torch.randn(5, 2)

    def missing_compiler(*args, **kwargs):
        raise RuntimeError("Failed to find C compiler. Please specify via CC environment variable.")

    monkeypatch.setattr(vision, "apply_rotary_emb", missing_compiler)
    actual = vision.apply_rotary_pos_emb_flashatt(tensor, freqs)
    expected = vision.apply_rotary_pos_emb_vision(tensor, freqs)

    assert actual.dtype == tensor.dtype
    assert torch.allclose(actual, expected)


def test_ming_bailing_sdpa_path_uses_torch_attention(monkeypatch):
    from models.ming_image.upstream import modeling_bailing_moe_v2 as bailing
    from models.ming_image.upstream.configuration_bailing_moe_v2 import BailingMoeV2Config

    config = BailingMoeV2Config(
        vocab_size=32,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        partial_rotary_factor=1.0,
        rope_scaling={"type": "mrope", "mrope_section": [1, 1, 0]},
        use_qkv_bias=True,
        use_bias=True,
        attention_dropout=0.0,
        _attn_implementation="sdpa",
    )
    layer = bailing.BailingMoeV2Attention(config, layer_idx=0)
    monkeypatch.setattr(
        bailing,
        "apply_3d_rotary_pos_emb",
        lambda query, key, *args, **kwargs: (query, key),
    )
    original_sdpa = F.scaled_dot_product_attention
    calls = []

    def tracked_sdpa(*args, **kwargs):
        calls.append(kwargs)
        return original_sdpa(*args, **kwargs)

    monkeypatch.setattr(bailing.F, "scaled_dot_product_attention", tracked_sdpa)
    hidden = torch.randn(2, 3, 8)
    output, weights, _ = layer(
        hidden,
        position_embeddings=(torch.empty(0), torch.empty(0)),
    )

    assert output.shape == hidden.shape
    assert weights is None
    assert len(calls) == 1
    assert calls[0]["is_causal"] is True


def test_ming_attention_uses_legacy_sdpa_fallback_for_masks():
    from models.ming_image.upstream.diffusion.transformer import MingSelfAttention

    layer = MingSelfAttention(dim=8, heads=2, qk_norm=False)
    hidden = torch.randn(2, 4, 8)
    mask = torch.tensor(
        [[True, True, True, False], [True, True, False, False]], dtype=torch.bool
    )
    output = layer([hidden], mask, freqs_cis=None)

    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()


def test_ming_caches_sdpa_after_missing_triton_compiler(monkeypatch):
    from models.ming_image.upstream.diffusion import transformer as ming_transformer

    monkeypatch.setattr(ming_transformer, "_FORCE_SDPA_DEVICES", set())
    layer = ming_transformer.MingSelfAttention(dim=8, heads=2, qk_norm=False)
    calls = []

    def legacy_qkv_attention(
        x_list, q_proj, k_proj, v_proj, heads, head_dim, norm_rope, *, out_proj=None, force_attention=None
    ):
        calls.append(force_attention)
        hidden = x_list.pop()
        if force_attention is None:
            raise RuntimeError("Failed to find C compiler. Please specify via CC environment variable.")
        batch, tokens, _ = hidden.shape
        query = q_proj(hidden).view(batch, tokens, heads, head_dim)
        key = k_proj(hidden).view(batch, tokens, heads, head_dim)
        value = v_proj(hidden).view(batch, tokens, heads, head_dim)
        norm_rope(query, key, None)
        return out_proj((query + key + value).flatten(2))

    monkeypatch.setattr(ming_transformer.attention_kit, "qkv_attention", legacy_qkv_attention)
    hidden = torch.randn(1, 3, 8)

    first = layer([hidden.clone()], attention_mask=None, freqs_cis=None)
    second = layer([hidden.clone()], attention_mask=None, freqs_cis=None)

    assert first.shape == hidden.shape
    assert second.shape == hidden.shape
    assert calls == [None, "sdpa", "sdpa"]
    assert "cpu" in ming_transformer._FORCE_SDPA_DEVICES


def test_sensenova_legacy_attention_fallback_preserves_expanded_kv_prefix():
    from models.sensenova_u1.neo_unify import modeling_qwen3 as qwen3

    class AttentionFixture:
        def __init__(self):
            self.config = SimpleNamespace(num_attention_heads=2, num_key_value_heads=1)
            self.head_dim = 4
            self.q_proj_mot_gen = nn.Linear(8, 8, bias=False)
            self.k_proj_mot_gen = nn.Linear(8, 4, bias=False)
            self.v_proj_mot_gen = nn.Linear(8, 4, bias=False)
            self.o_proj_mot_gen = nn.Linear(8, 8, bias=False)

        @staticmethod
        def _norm_rope_gen_(query, key, rope):
            return None

        def _o_proj_gen(self, output_list, residual):
            output = self.o_proj_mot_gen(output_list.pop())
            return output if residual is None else residual.add_(output)

    torch.manual_seed(7)
    layer = AttentionFixture()
    hidden = torch.randn(2, 3, 8)
    prefix_key = torch.randn(1, 2, 1, 4)
    prefix_value = torch.randn(1, 2, 1, 4)

    actual = qwen3.Qwen3Attention._forward_gen_kit(
        layer,
        [hidden.clone()],
        indexes=None,
        kv_prefix=(prefix_key, prefix_value),
        rope=object(),
        residual=None,
    )

    query = layer.q_proj_mot_gen(hidden).view(2, 3, 2, 4).transpose(1, 2)
    current_key = layer.k_proj_mot_gen(hidden).view(2, 3, 1, 4)
    current_value = layer.v_proj_mot_gen(hidden).view(2, 3, 1, 4)
    key = torch.cat((prefix_key.expand(2, -1, -1, -1), current_key), dim=1)
    value = torch.cat((prefix_value.expand(2, -1, -1, -1), current_value), dim=1)
    key = key.transpose(1, 2).repeat_interleave(2, dim=1)
    value = value.transpose(1, 2).repeat_interleave(2, dim=1)
    expected = F.scaled_dot_product_attention(query, key, value, is_causal=False)
    expected = layer.o_proj_mot_gen(expected.transpose(1, 2).flatten(2))

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_sensenova_norm_rope_fallback_writes_qk_across_bounded_rows(monkeypatch):
    from models.sensenova_u1.neo_unify import modeling_qwen3 as qwen3

    monkeypatch.setattr(qwen3.attention_kit, "rows_", None, raising=False)
    norm_rows = []
    rope_rows = []

    def rms_norm_rounded(tensors, epsilon):
        values = tensors.pop()
        norm_rows.append(values.shape[1])
        values_float = values.float()
        variance = values_float.square().mean(dim=-1, keepdim=True)
        return (values_float * torch.rsqrt(variance + epsilon)).to(values.dtype)

    def indexed_rope(tensors, cos, sin, partner):
        values = tensors.pop()
        rope_rows.append(values.shape[1])
        return values * cos + values.index_select(-1, partner) * sin

    monkeypatch.setattr(qwen3.ops, "rms_norm_rounded", rms_norm_rounded)
    monkeypatch.setattr(qwen3.ops, "indexed_rope", indexed_rope)

    def norm(weight):
        return SimpleNamespace(weight=weight, variance_epsilon=1e-6)

    layer = SimpleNamespace(
        q_norm_mot_gen=norm(torch.tensor([1.0, 0.5])),
        q_norm_hw_mot_gen=norm(torch.tensor([0.75, 1.25])),
        k_norm_mot_gen=norm(torch.tensor([0.5, 1.5])),
        k_norm_hw_mot_gen=norm(torch.tensor([1.25, 0.75])),
    )
    query = torch.randn(1, 2050, 2, 4)
    key = torch.randn(1, 2050, 1, 4)
    cosine = torch.full((1, 2050, 1, 4), 0.8)
    sine = torch.full((1, 2050, 1, 4), 0.6)
    partner = torch.tensor([1, 0, 3, 2])

    expected_query = qwen3._norm_rope_rows(
        query.clone(),
        layer.q_norm_mot_gen,
        layer.q_norm_hw_mot_gen,
        cosine,
        sine,
        partner,
    )
    expected_key = qwen3._norm_rope_rows(
        key.clone(),
        layer.k_norm_mot_gen,
        layer.k_norm_hw_mot_gen,
        cosine,
        sine,
        partner,
    )
    norm_rows.clear()
    rope_rows.clear()

    qwen3.Qwen3Attention._norm_rope_gen_(
        layer, query, key, (cosine, sine, partner)
    )

    assert torch.allclose(query, expected_query)
    assert torch.allclose(key, expected_key)
    expected_slice_rows = [1024, 1024, 2] * 2
    assert norm_rows == expected_slice_rows
    assert rope_rows == expected_slice_rows


def test_sensenova_norm_rope_keeps_native_rows_helper_path(monkeypatch):
    from models.sensenova_u1.neo_unify import modeling_qwen3 as qwen3

    native_calls = []

    def native_rows(tensor, function):
        native_calls.append(tensor)
        for first in range(0, tensor.shape[1], 1024):
            last = min(first + 1024, tensor.shape[1])
            part = tensor[:, first:last]
            part.copy_(function(part, first, last))

    monkeypatch.setattr(qwen3.attention_kit, "rows_", native_rows, raising=False)
    tensor = torch.zeros(1, 2050, 1, 2)
    visited = []

    def transform(part, first, last):
        visited.append((part.shape[1], first, last))
        return torch.full_like(part, first + 1)

    qwen3._apply_attention_rows(tensor, transform)

    assert len(native_calls) == 1
    assert native_calls[0] is tensor
    assert visited == [(1024, 0, 1024), (1024, 1024, 2048), (2, 2048, 2050)]
    assert torch.equal(tensor[:, :1024], torch.ones_like(tensor[:, :1024]))
    assert torch.equal(tensor[:, 1024:2048], torch.full_like(tensor[:, 1024:2048], 1025))
    assert torch.equal(tensor[:, 2048:], torch.full_like(tensor[:, 2048:], 2049))


def test_sensenova_self_correction_adapts_legacy_cuda_graph_kit(monkeypatch):
    from models.sensenova_u1.neo_unify import modeling_neo_chat as neo_chat

    class LegacyKit:
        def __init__(self, name):
            self.name = name
            self.releases = 0

        def run(self, name, function, *inputs):
            return function(*inputs)

        def release(self):
            self.releases += 1

    monkeypatch.setattr(neo_chat, "AutoRegressiveCudaGraphKit", LegacyKit)
    kit = neo_chat._SelfCorrectionCudaGraphKit(
        "self-correction-test", owner=object(), resident=object()
    )
    cache = object()

    kit.register_state(cache)
    assert kit.run("decode", lambda value: value + 1, 1) == 2
    kit.register_state(cache)  # a cache growth invalidates the legacy graph
    assert kit._kit.releases == 1
    kit.release()
    assert kit._kit.releases == 2
