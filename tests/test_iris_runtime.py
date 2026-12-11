from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

APP = Path(__file__).resolve().parents[1] / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))

from models.abot_world import attention_compat, pipeline as iris_pipeline
from models.abot_world.transformer import IrisBlock


def test_constructor_selects_complete_umt5_folder_and_initializes_decoder_state(monkeypatch, tmp_path):
    from models.abot_world.iris_handler import UMT5_TOKENIZER_FILES

    class DummyModule:
        def eval(self):
            return self

        def requires_grad_(self, _enabled):
            return self

    seen = {}
    primary_folder = tmp_path / "primary" / "umt5-xxl"
    linked_folder = tmp_path / "linked" / "umt5-xxl"
    primary_folder.mkdir(parents=True)
    linked_folder.mkdir(parents=True)
    (primary_folder / "models_t5_umt5-xxl-enc-quanto_int8.safetensors").write_bytes(b"weights")
    for filename in UMT5_TOKENIZER_FILES:
        (linked_folder / filename).write_bytes(b"tokenizer")

    class DummyVae:
        def __init__(self, *, vae_pth, **_kwargs):
            seen["vae_pth"] = vae_pth
            self.model = torch.nn.Linear(2, 2, dtype=torch.bfloat16)

    monkeypatch.setattr(iris_pipeline, "init_empty_weights", nullcontext)
    monkeypatch.setattr(iris_pipeline, "IrisTransformer", DummyModule)
    monkeypatch.setattr(iris_pipeline.offload, "load_model_data", lambda *_args, **_kwargs: None)
    def dummy_text_encoder(*_args, **kwargs):
        seen["tokenizer_path"] = _args[4]
        return SimpleNamespace(model=DummyModule())

    monkeypatch.setattr(iris_pipeline, "T5EncoderModel", dummy_text_encoder)
    monkeypatch.setattr(iris_pipeline.fl, "locate_file", lambda _name: Path("Wan2.2_VAE.pth"))
    monkeypatch.setattr(
        iris_pipeline.fl,
        "_checkpoints_paths",
        [str(tmp_path / "primary"), str(tmp_path / "linked")],
    )
    monkeypatch.setattr(
        "models.abot_world.prepare_vae.convert_official_vae",
        lambda _source: Path("Wan2.2_VAE.official.safetensors"),
    )
    monkeypatch.setattr(iris_pipeline, "Wan2_2_VAE", DummyVae)

    model = iris_pipeline.IrisWorld(
        "iris.safetensors", "abot_world_iris_5b", "umt5.safetensors", torch.float16, False,
    )

    assert seen["vae_pth"] == "Wan2.2_VAE.official.safetensors"
    assert isinstance(seen["vae_pth"], str)
    assert seen["tokenizer_path"] == str(linked_folder)
    assert isinstance(seen["tokenizer_path"], str)
    assert model.decoder is None
    assert model.vae.model.weight.dtype is torch.float16
    assert model.vae.model._model_dtype is torch.float16


def test_iris_tokenizer_folder_reports_missing_files(monkeypatch, tmp_path):
    from models.abot_world.iris_handler import MODEL, UMT5_TOKENIZER_FILES

    partial_root = tmp_path / "partial"
    partial_folder = partial_root / "umt5-xxl"
    partial_folder.mkdir(parents=True)
    (partial_folder / "spiece.model").write_bytes(b"partial tokenizer")
    monkeypatch.setattr(iris_pipeline.fl, "_checkpoints_paths", [str(partial_root)])
    monkeypatch.setattr(
        iris_pipeline,
        "IrisTransformer",
        lambda: pytest.fail("tokenizer preflight should run before allocating the transformer"),
    )

    with pytest.raises(FileNotFoundError, match="Iris requires a complete UMT5 tokenizer folder") as error:
        iris_pipeline.IrisWorld("iris.safetensors", MODEL, "umt5.safetensors", torch.float16, False)

    assert str(partial_folder) in str(error.value)
    for filename in UMT5_TOKENIZER_FILES[1:]:
        assert filename in str(error.value)


def test_legacy_attention_joins_cached_prefix_after_rope_and_preserves_mask(monkeypatch):
    q_proj = torch.nn.Linear(4, 4, bias=False)
    k_proj = torch.nn.Linear(4, 4, bias=False)
    v_proj = torch.nn.Linear(4, 4, bias=False)
    out_proj = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        out_proj.weight.copy_(torch.eye(4))
    hidden = torch.arange(8, dtype=torch.float32).view(2, 4)
    cached_key = torch.full((1, 3, 2, 2), 11.0)
    cached_value = torch.full((1, 3, 2, 2), 17.0)
    mask = torch.zeros((1, 1, 2, 5), dtype=torch.bool)
    gate = torch.tensor([[0.5, 1.0, 2.0, 3.0]])
    residual = torch.zeros((2, 4))
    seen = {"prefix_calls": []}
    attended = torch.ones((1, 2, 2, 2))

    def norm_rope(query, key, group):
        seen["group"] = group
        query.add_(1)
        key.mul_(2)

    def join(which, current, heads_range):
        seen["prefix_calls"].append((which, heads_range))
        prefix = cached_key if which == 1 else cached_value
        joined = torch.cat((prefix, current), dim=1)
        return joined + 5 if which == 1 else joined

    def pay_attention(qkv_list, *, causal, attention_mask, force_attention):
        seen["qkv"] = qkv_list
        seen["causal"] = causal
        seen["mask"] = attention_mask
        seen["force_attention"] = force_attention
        return attended

    monkeypatch.setattr(attention_compat, "pay_attention", pay_attention)

    result = attention_compat.qkv_attention_with_prefix(
        [hidden], q_proj, k_proj, v_proj, 2, 2, norm_rope,
        kv_prefix=join, attention_mask=mask, force_attention="sdpa",
        out_proj=out_proj, residual=residual, gate=gate, segments=[(0, 2, 0)],
    )

    assert result is residual
    assert seen["prefix_calls"] == [(1, slice(0, 2)), (2, slice(0, 2))]
    assert seen["qkv"][0].shape == (1, 2, 2, 2)
    assert seen["qkv"][1].shape == seen["qkv"][2].shape == (1, 5, 2, 2)
    assert torch.equal(seen["qkv"][1][:, :3], cached_key + 5)
    assert torch.equal(seen["qkv"][2][:, :3], cached_value)
    assert seen["mask"] is mask
    assert seen["causal"] is False
    assert seen["force_attention"] == "sdpa"
    assert seen["group"].mean_squares is None
    assert seen["group"].q == slice(0, 2)
    assert seen["group"].kv == slice(0, 2)
    assert torch.equal(residual, gate.expand_as(residual))


def test_legacy_attention_matches_sdpa_with_cached_prefix_and_mask():
    q_proj = torch.nn.Linear(4, 4, bias=False)
    k_proj = torch.nn.Linear(4, 4, bias=False)
    v_proj = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        for projection in (q_proj, k_proj, v_proj):
            projection.weight.copy_(torch.eye(4))
    hidden = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    prefix_key = torch.arange(12, dtype=torch.float32).view(1, 3, 2, 2)
    prefix_value = prefix_key + 20
    mask = torch.tensor(
        [[[[True, True, False, True, True]], [[True, False, True, True, True]]]]
    )

    def join(which, current, _heads):
        prefix = prefix_key if which == 1 else prefix_value
        return torch.cat((prefix, current), dim=1)

    result = attention_compat.qkv_attention_with_prefix(
        [hidden], q_proj, k_proj, v_proj, 2, 2, lambda *_args: None,
        kv_prefix=join, attention_mask=mask, force_attention="sdpa",
    )
    query = hidden.view(1, 2, 2, 2)
    key = torch.cat((prefix_key, query), dim=1)
    value = torch.cat((prefix_value, query), dim=1)
    expected = torch.nn.functional.scaled_dot_product_attention(
        query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2),
        attn_mask=mask.transpose(1, 2), is_causal=False,
    ).transpose(1, 2)

    assert torch.allclose(result, expected)


def test_iris_block_forward_runs_self_cross_and_feedforward_on_cpu(monkeypatch):
    monkeypatch.setattr("models.abot_world.transformer.HEADS", 2)
    monkeypatch.setattr(attention_compat, "CROSS_ATTENTION_CHUNK_SIZE", 2)

    class RecordingLinear(torch.nn.Linear):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.calls = 0

        def forward(self, value):
            self.calls += 1
            return super().forward(value)

    class FakeCrossAttention:
        def __init__(self):
            self.chunk_sizes = []
            self.o = RecordingLinear(256, 256)

        def text_cross_attention(self, x_list, context):
            value = x_list.pop()
            self.chunk_sizes.append(value.shape[1])
            return context[:, :1].expand_as(value).clone(), None

    self_attention = SimpleNamespace(
        q=RecordingLinear(256, 256),
        k=RecordingLinear(256, 256),
        v=RecordingLinear(256, 256),
        o=RecordingLinear(256, 256),
        norm_q=torch.nn.Identity(),
        norm_k=torch.nn.Identity(),
    )
    cross_attention = FakeCrossAttention()
    ffn1, ffn2 = RecordingLinear(256, 32), RecordingLinear(32, 256)
    modulation = torch.zeros((1, 6, 256))
    modulation[:, 2] = 1
    modulation[:, 5] = 1
    block = SimpleNamespace(
        modulation=torch.zeros_like(modulation),
        self_attn=self_attention,
        norm1=torch.nn.Identity(),
        cross_attn=cross_attention,
        norm3=torch.nn.Identity(),
        norm2=torch.nn.Identity(),
        ffn=[ffn1, torch.nn.GELU(), ffn2],
    )

    class FakeHistory:
        frames = 1

        def __init__(self):
            self.prefix_calls = []
            self.committed = []

        def prefix(self, layer, rope):
            def join(which, current, head_range):
                self.prefix_calls.append((layer, which, head_range))
                prefix_rows = rope.shape[1] - current.shape[1]
                if prefix_rows:
                    cached = current.new_zeros((current.shape[0], prefix_rows, *current.shape[2:]))
                    joined = torch.cat((cached, current), dim=1)
                else:
                    joined = current
                if which == 1:
                    from models.abot_world import ops as iris_ops
                    iris_ops.rounded_norm_rope_(joined, rope, interleaved=True)
                return joined

            return join

        def commit_layer(self, layer):
            self.committed.append(layer)

    history = FakeHistory()
    x = torch.randn((4, 256))
    original = x.clone()
    context = torch.randn((1, 3, 256))
    rope = torch.zeros((1, 5, 1, 64, 2))
    rope[..., 0] = 1

    real_pay_attention = __import__("shared.attention", fromlist=["pay_attention"]).pay_attention

    def sdpa(qkv_list, **kwargs):
        kwargs["force_attention"] = "sdpa"
        return real_pay_attention(qkv_list, **kwargs)

    monkeypatch.setattr(attention_compat, "pay_attention", sdpa)
    result = IrisBlock.forward(block, x, 3, context, modulation, history, rope, ref_rows=1)

    assert result is x
    assert result.shape == original.shape
    assert torch.isfinite(result).all()
    assert not torch.equal(result, original)
    assert self_attention.q.calls == self_attention.k.calls == self_attention.v.calls == 1
    assert self_attention.o.calls == 1
    assert cross_attention.chunk_sizes == [2, 1]
    assert cross_attention.o.calls == 2
    assert ffn1.calls == ffn2.calls == 1
    assert history.prefix_calls == [(3, 1, slice(0, 2)), (3, 2, slice(0, 2))]
    assert history.committed == [3]


def test_cross_attention_chunk_adapter_matches_maestro_wan_attention(monkeypatch):
    from models.wan.modules import model as wan_model

    def sdpa(qkv_list, **_kwargs):
        query, key, value = qkv_list
        return torch.nn.functional.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)

    monkeypatch.setattr(wan_model, "pay_attention", sdpa)
    attention = wan_model.WanT2VCrossAttention(8, 2)
    norm = wan_model.WanLayerNorm(8, elementwise_affine=True)
    hidden = torch.randn((1, 5, 8))
    context = torch.randn((1, 4, 8))
    expected = hidden.clone()
    normalized = norm(expected).to(dtype=expected.dtype)
    attended, _ = attention.text_cross_attention([normalized], context)
    expected.add_(attention.o(attended).to(dtype=expected.dtype))
    actual = hidden.clone()
    attention_compat.add_cross_attention_by_chunks(
        attention, actual, norm, context, actual.dtype, chunk_size=2
    )

    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-6)


def test_iris_video_output_concatenates_causal_frames_and_keeps_rgb_poster(monkeypatch):
    class DummyProgress:
        def __init__(self, total, desc):
            self.total = total

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            return False

        def update(self, _amount=1):
            pass

    class DummyDecoderState:
        mode = "vram"
        write_q8 = False

        def close(self):
            pass

    class DummyDecoder:
        exact = None

    decoded = iter((
        torch.full((1, 3, 1, 2, 2), -1.0),
        torch.full((1, 3, 4, 2, 2), -0.5),
        torch.full((1, 3, 4, 2, 2), 0.0),
        torch.full((1, 3, 4, 2, 2), 0.5),
    ))
    monkeypatch.setattr(iris_pipeline, "tqdm", DummyProgress)
    monkeypatch.setattr(iris_pipeline, "vae_decoding_progress", lambda *_args, **_kwargs: nullcontext())
    monkeypatch.setattr(iris_pipeline.runtime, "execution_device", lambda _model: torch.device("cpu"))
    monkeypatch.setattr(iris_pipeline.runtime, "ensure_loaded", lambda _model: None)
    monkeypatch.setattr(iris_pipeline, "decode_stream", lambda *_args: next(decoded))

    world = object.__new__(iris_pipeline.IrisWorld)
    world._interrupt = False
    world.model_type = "abot_world_iris_5b"
    world.tile = 0
    world.latents = [torch.zeros((48, 1, 1, 1)), torch.zeros((48, 3, 1, 1))]
    world.manifest = {"iris_vae_mode": "manual", "height": 2, "width": 2}
    world.vae = SimpleNamespace(device=torch.device("cpu"), model=SimpleNamespace(decoder=object()))
    world.decoder = DummyDecoder()
    world.decoder_state = DummyDecoderState()
    world.decoder_state.write_q8 = False
    world.history = SimpleNamespace(close=lambda: None)
    world.poster = None
    world._new = lambda *_args, **_kwargs: None
    world._prepare_move = lambda _description, _keys, event, count: [event] * count
    world._move = lambda *_args: None
    world.close_session = lambda: None

    real_decode = world._decode
    poster = {}

    def capture_poster(*args, **kwargs):
        video = real_decode(*args, **kwargs)
        poster["image"] = world.poster.clone()
        return video

    world._decode = capture_poster
    result = world.generate("A quiet test scene", 42, 5, 2, 2, world_output="video")

    assert result["x"].shape == (3, 13, 2, 2)
    assert result["x"].dtype is torch.uint8
    assert poster["image"].shape == (3, 2, 2)
    assert torch.equal(poster["image"], result["x"][:, -1])
    assert result["x"][0, :, 0, 0].tolist() == [0] + [64] * 4 + [128] * 4 + [191] * 4
