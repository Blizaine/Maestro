from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

APP_ROOT = Path(__file__).resolve().parents[1] / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from models.ideogram46.bundle import BUNDLE_FILES, REPO_ID, REVISION, download_bundle  # noqa: E402
from models.ideogram46.runtime import (  # noqa: E402
    Ideogram46Runtime,
    _load_indexed_component,
    _masked_edit_caption,
    apply_region_mask,
    check_sizes,
    clean_prompt,
    is_bundle_ready,
    verify_native,
)
from models.ideogram46.vendor.sampler_configs import PRESETS_4_6  # noqa: E402
from models.ideogram46.vendor.scheduler import get_schedule_for_resolution, make_step_intervals  # noqa: E402


GENERATE_JSON = json.dumps(
    {
        "high_level_description": "A quiet observatory above snow.",
        "style_description": {
            "aesthetics": "restrained",
            "lighting": "moonlit",
            "medium": "illustration",
            "art_style": "screen print",
            "color_palette": ["#112233"],
        },
        "compositional_deconstruction": {"background": "snowy ridge", "elements": []},
    },
    ensure_ascii=False,
)
EDIT_JSON = json.dumps(
    {
        "instruction_caption": {
            "high_level_instruction": "Change the sign to say NIGHT WATCH.",
            "content_change_instructions": [],
            "content_that_stay_the_same": [],
            "style_change_instructions": [],
            "style_that_stay_the_same": [],
        }
    },
    ensure_ascii=False,
)


def test_native_prompts_accept_plain_and_mode_matched_upstream_json():
    assert verify_native("A quiet observatory above snow.", mode="generate") is None
    assert verify_native(GENERATE_JSON, mode="generate") is None
    assert verify_native(EDIT_JSON, mode="edit") is None
    assert clean_prompt("  Keep this wording.  ", mode="generate") == "  Keep this wording.  "
    assert "instruction_caption" in (verify_native(EDIT_JSON, mode="generate") or "")
    assert "instruction_caption" in (verify_native(GENERATE_JSON, mode="edit") or "")
    assert "not valid JSON" in (verify_native("{broken", mode="generate") or "")


def test_official_turbo_12_sampler_and_resolution_schedule():
    preset = PRESETS_4_6["V4_6_TURBO_12"]
    assert (preset.num_steps, preset.mu, preset.std, preset.alpha) == (12, 1.25, 2.25, 0.25)
    schedule = get_schedule_for_resolution(
        (1024, 1024),
        known_mean=preset.mu,
        std=preset.std,
        alpha=preset.alpha,
    )
    assert schedule.std == 2.25
    assert math.isclose(schedule.mean, 1.25 + 0.25 * math.log(4.0))
    assert tuple(make_step_intervals(12).shape) == (13,)


def test_split_qkv_full_attention_matches_fused_attention_for_an_unpadded_sample():
    import torch
    from models.ideogram46.vendor.modeling_ideogram4_6 import Ideogram4_6Attention

    fused = Ideogram4_6Attention(hidden_size=32, num_heads=4)
    split = Ideogram4_6Attention(hidden_size=32, num_heads=4, split_qkv=True)
    weights = fused.state_dict()
    q, k, v = weights.pop("qkv.weight").chunk(3)
    split.load_state_dict({**weights, "q.weight": q, "k.weight": k, "v.weight": v})

    source = torch.randn(1, 9, 32)
    angle = torch.randn(1, 9, 8)
    segment_ids = torch.ones(1, 9, dtype=torch.long)
    torch.testing.assert_close(
        split(source, None, angle.cos(), angle.sin()),
        fused(source, segment_ids, angle.cos(), angle.sin()),
    )


def test_compact_text_conditioning_matches_the_packed_reference_and_output_tokens():
    import torch
    from models.ideogram46.vendor.constants import (
        INPUT_IMAGE_LATENT_INDICATOR,
        LLM_TOKEN_INDICATOR,
        OUTPUT_IMAGE_INDICATOR,
    )
    from models.ideogram46.vendor.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer

    model = Ideogram4_6Transformer(Ideogram4_6Config(
        emb_dim=32, num_heads=4, num_layers=1, intermediate_size=64,
        adanln_dim=16, in_channels=8, ref_in_channels=8, llm_features_dim=16,
        mrope_section=(2, 1, 1), split_qkv=True,
    ))
    indicator = torch.tensor([[
        LLM_TOKEN_INDICATOR, LLM_TOKEN_INDICATOR, LLM_TOKEN_INDICATOR,
        INPUT_IMAGE_LATENT_INDICATOR, OUTPUT_IMAGE_INDICATOR, OUTPUT_IMAGE_INDICATOR,
    ]])
    text = torch.randn(1, 6, 16)
    inputs = dict(
        x=torch.randn(1, 6, 8), ref_latents=torch.randn(1, 6, 8),
        t=torch.tensor([0.5]), position_ids=torch.zeros(1, 6, 3, dtype=torch.long),
        segment_ids=None, indicator=indicator,
    )
    torch.testing.assert_close(model(llm_features=text, **inputs), model(llm_features=text[:, :3], **inputs))


def test_pipeline_checks_for_cancelled_text_encoding_after_encoding(monkeypatch):
    import torch

    from models.ideogram46.vendor.pipeline_ideogram4_6 import (
        Ideogram4_6Pipeline,
        Ideogram4_6PipelineConfig,
    )

    pipeline = Ideogram4_6Pipeline(
        conditional_transformer=SimpleNamespace(config=SimpleNamespace(in_channels=4)),
        text_encoder=None,
        text_tokenizer=lambda *_args, **_kwargs: {"input_ids": torch.tensor([[1, 2]])},
        autoencoder=None,
        config=Ideogram4_6PipelineConfig(),
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    encode_calls = []

    def cancelled_encoding(*args):
        encode_calls.append(args)
        return None

    monkeypatch.setattr(pipeline, "_encode_text", cancelled_encoding)
    assert pipeline("A quiet observatory.", height=256, width=256) is None
    assert len(encode_calls) == 1


def test_qwen_layer_taps_survive_in_place_residual_updates(monkeypatch):
    import torch

    from models.ideogram46.vendor import pipeline_ideogram4_6 as upstream

    def apply_layer(hidden, **_kwargs):
        return hidden.add_(1)

    tap_layers = upstream.QWEN3_VL_ACTIVATION_LAYERS
    encoder = SimpleNamespace(
        config=object(),
        embed_tokens=lambda ids: torch.zeros((*ids.shape, 1)),
        rotary_emb=lambda *_args: None,
        layers=[apply_layer] * (max(tap_layers) + 1),
    )
    pipeline = upstream.Ideogram4_6Pipeline.__new__(upstream.Ideogram4_6Pipeline)
    pipeline.text_encoder = SimpleNamespace(language_model=encoder)
    pipeline._interrupt = False
    monkeypatch.setattr(upstream, "create_causal_mask", lambda **_kwargs: None)
    ids = torch.zeros((1, 1), dtype=torch.long)
    captured = pipeline._get_qwen3_vl_embeddings(ids, torch.ones_like(ids), ids)
    assert [hidden.item() for hidden in captured] == [index + 1 for index in tap_layers]


def test_ideogram_text_attention_uses_sdpa_for_unmasked_conditioning(monkeypatch):
    import torch

    pytest.importorskip("optimum.quanto")
    from models.ideogram4 import qwen3_vl_transformers as qwen
    from models.ideogram46.runtime import _QwenTextEncoder

    settings = dict(
        hidden_size=4,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=4,
        attention_dropout=0.0,
        attention_bias=False,
        rms_norm_eps=1e-6,
    )
    calls = []

    def capture_attention(qkv, **kwargs):
        calls.append((kwargs["causal"], kwargs["force_attention"]))
        return torch.zeros_like(qkv[0])

    monkeypatch.setattr(qwen, "pay_attention", capture_attention)
    ordinary = qwen.Qwen3VLTextAttention(SimpleNamespace(**settings), layer_idx=0)
    ideogram = _QwenTextEncoder(
        SimpleNamespace(text_config=SimpleNamespace(**settings)),
        lambda config: qwen.Qwen3VLTextAttention(config, layer_idx=0),
        torch,
    )
    hidden = torch.ones((1, 2, 4))
    cosine = torch.ones((1, 2, 2))
    positions = (cosine, torch.zeros_like(cosine))

    for attention in (ideogram.language_model, ordinary):
        output, _ = attention(hidden, positions, attention_mask=None)
        assert output.shape == hidden.shape

    assert calls == [(True, "sdpa"), (True, None)]


def test_source_geometry_snaps_to_reference_grid_and_enforces_token_cap(monkeypatch):
    source = Image.new("RGB", (1000, 750), "white")
    assert check_sizes([[source]], height=None, width=None) == (992, 736)
    assert check_sizes(None, width=4096, height=4096) == (4096, 4096)
    with pytest.raises(ValueError, match="multiples of 16"):
        check_sizes(None, width=1025, height=1024)

    # Exercise the official cap without allocating multiple 4K RGB images.
    monkeypatch.setattr(
        "models.ideogram46.runtime._snap_reference_size",
        lambda _size: (4096, 4096),
    )
    small_refs = [Image.new("RGB", (16, 16), "white") for _ in range(2)]
    with pytest.raises(ValueError, match="20,480"):
        check_sizes([small_refs], width=1024, height=1024)


def test_indexed_cpu_loader_assigns_safetensors_shard(tmp_path):
    torch = pytest.importorskip("torch")
    safetensors_torch = pytest.importorskip("safetensors.torch")

    component_dir = tmp_path / "transformer"
    component_dir.mkdir()
    shard_path = component_dir / "weights.safetensors"
    expected_weight = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    expected_bias = torch.tensor([0.25, -0.5], dtype=torch.float32)
    safetensors_torch.save_file(
        {"weight": expected_weight, "bias": expected_bias},
        str(shard_path),
    )
    index_path = component_dir / "model.safetensors.index.json"
    index_path.write_text(
        json.dumps({"weight_map": {"weight": shard_path.name, "bias": shard_path.name}}),
        encoding="utf-8",
    )
    with torch.device("meta"):
        model = torch.nn.Linear(3, 2)

    loaded = _load_indexed_component(
        model,
        tmp_path,
        "transformer/model.safetensors.index.json",
        torch.float32,
    )
    assert loaded.weight.device.type == "cpu"
    assert torch.equal(loaded.weight, expected_weight)
    assert torch.equal(loaded.bias, expected_bias)


def test_runtime_receives_source_and_composites_white_mask_over_generated_pixels():
    source = Image.new("RGB", (256, 256), (0, 0, 255))
    generated = Image.new("RGB", source.size, (255, 0, 0))
    mask = Image.new("L", source.size, 0)
    for y in range(source.height):
        for x in range(source.width // 2, source.width):
            mask.putpixel((x, y), 255)

    class PipelineStub:
        def __init__(self):
            self.calls = []
            self._interrupt = False

        def __call__(self, prompt, **kwargs):
            self.calls.append((prompt, kwargs))
            assert kwargs["reference_images"][0][0].getpixel((0, 0)) == (0, 0, 255)
            return [generated]

    pipeline = PipelineStub()
    runtime = Ideogram46Runtime(pipeline)
    result = runtime.generate(
        prompt="Change the right half.",
        references=[source],
        width=1024,
        height=1024,
        seed=17,
        mode="edit",
        snapback=True,
        region_mask=mask,
        match_source=True,
    )
    assert result is not None
    assert result.size == source.size
    assert result.getpixel((10, 128)) == (0, 0, 255)
    assert result.getpixel((240, 128)) == (255, 0, 0)
    caption, call = pipeline.calls[0]
    assert caption == (
        "Edit the right area of the first image. Apply the requested change naturally "
        "in that area and preserve the rest of the image. Requested change: Change the right half."
    )
    assert call["width"] is None and call["height"] is None
    assert call["num_steps"] == 12
    assert call["mu"] == 1.25 and call["std"] == 2.25 and call["alpha"] == 0.25
    assert call["snapback"] is True


@pytest.mark.parametrize("prompt", ["Ice cream cone", EDIT_JSON])
def test_runtime_reports_an_edit_that_only_changed_pixels_outside_the_mask(prompt):
    source = Image.new("RGB", (600, 400), "blue")
    mask = Image.new("L", source.size)
    mask.paste(255, (75, 22, 226, 206))
    output = source.copy()
    output.putpixel((500, 300), (255, 0, 0))
    captions = []

    def pipeline(caption, **_kwargs):
        captions.append(caption)
        return [output]

    with pytest.raises(ValueError, match="Ideogram made no change in the selected area"):
        Ideogram46Runtime(pipeline).generate(
            prompt=prompt, references=[source], width=None, height=None, seed=17,
            mode="edit", region_mask=mask, match_source=True,
        )
    expected = prompt if prompt == EDIT_JSON else (
        "Edit the upper-left area of the first image. Apply the requested change naturally "
        "in that area and preserve the rest of the image. Requested change: Ice cream cone"
    )
    assert captions == [expected]


def test_region_mask_rejects_empty_and_mismatched_dimensions():
    base = Image.new("RGB", (256, 256), "blue")
    output = Image.new("RGB", (256, 256), "red")
    with pytest.raises(ValueError, match="empty"):
        apply_region_mask(output, base, Image.new("L", base.size, 0))
    with pytest.raises(ValueError, match="must match"):
        apply_region_mask(output, base, Image.new("L", (128, 128), 255))


def test_broad_mask_guides_the_full_target_across_image_regions():
    prompt = "Black leather jacket"
    caption = _masked_edit_caption(prompt, (145, 267, 1000, 800), (1200, 800))

    assert verify_native(caption, mode="edit") is None
    instruction = json.loads(caption)["instruction_caption"]
    assert "complete visible target" in instruction["high_level_instruction"]
    assert prompt in instruction["high_level_instruction"]
    assert "all visible connected parts" in instruction["content_change_instructions"][0]["desc"]
    assert "texture and highlights" in instruction["style_change_instructions"][0]["desc"]
    assert _masked_edit_caption(EDIT_JSON, (145, 267, 1000, 800), (1200, 800)) == EDIT_JSON


def test_runtime_directs_short_removal_commands_at_each_disconnected_selection():
    source = Image.new("RGB", (256, 256), "blue")
    mask = Image.new("L", source.size)
    boxes = [(31, 75, 50, 96), (112, 46, 133, 67), (192, 110, 213, 131)]
    for box in boxes:
        mask.paste(255, box)
    mask.putpixel((100, 200), 255)  # A stray pixel is not another object.
    captions = []

    def pipeline(caption, **_kwargs):
        captions.append(caption)
        return [Image.new("RGB", source.size, "gray")]

    result = Ideogram46Runtime(pipeline).generate(
        prompt=" Remove! ", references=[source], width=None, height=None,
        seed=17, mode="edit", region_mask=mask, match_source=True,
    )

    assert result is not None
    assert result.getpixel((10, 10)) == source.getpixel((10, 10))
    for left, top, _, _ in boxes:
        assert result.getpixel((left, top)) == (128, 128, 128)
    assert len(captions) == 1
    assert verify_native(captions[0], mode="edit") is None
    instruction = json.loads(captions[0])["instruction_caption"]
    assert "Remove all 3 selected objects" in instruction["high_level_instruction"]
    changes = instruction["content_change_instructions"]
    assert [entry["type"] for entry in changes] == ["object_remove"] * 3
    for change, (x, y) in zip(changes, [(16, 33), (48, 22), (79, 47)]):
        assert f"{x}% from the left and {y}% from the top" in change["desc"]


def test_bundle_readiness_is_local_metadata_only(tmp_path):
    assert not is_bundle_ready(tmp_path)
    # Readiness does not imply weight access, authentication, or a model load.
    assert not any(tmp_path.iterdir())


def test_bundle_download_uses_shared_login_and_only_fetches_pinned_assets_once(tmp_path, monkeypatch):
    from huggingface_hub.utils import build_hf_headers

    shared_token_path = tmp_path / "pinokio-token"
    destination = tmp_path / "bundle"
    monkeypatch.setattr("huggingface_hub.constants.HF_TOKEN_PATH", str(shared_token_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    calls = []

    def snapshot(**kwargs):
        headers = build_hf_headers(token=kwargs["token"])
        assert headers["authorization"] == "Bearer fixture-pinokio-token"
        calls.append(kwargs)
        for relative in kwargs["allow_patterns"]:
            path = Path(kwargs["local_dir"]) / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("fixture", encoding="utf-8")

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    with pytest.raises(PermissionError, match="needs a Hugging Face sign-in"):
        download_bundle(destination)
    shared_token_path.write_text("fixture-pinokio-token", encoding="utf-8")
    assert download_bundle(destination) == destination
    assert download_bundle(destination) == destination
    assert calls == [{
        "repo_id": REPO_ID, "revision": REVISION, "local_dir": str(destination),
        "allow_patterns": list(BUNDLE_FILES), "token": True,
    }]


def test_int8_download_shares_gated_assets_and_preserves_the_other_variant(tmp_path, monkeypatch):
    from models.ideogram46 import bundle

    checkpoint = b"int8 fixture"
    monkeypatch.setattr(bundle, "INT8_SIZE", len(checkpoint))
    monkeypatch.setattr(bundle, "INT8_SHA256", hashlib.sha256(checkpoint).hexdigest())
    requested_files = []

    def snapshot(**kwargs):
        assert kwargs["revision"] == REVISION and kwargs["token"] is True
        for name in kwargs["allow_patterns"]:
            path = tmp_path / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            requested_files.append(name)

    def download_checkpoint(**kwargs):
        assert kwargs["repo_id"] == bundle.INT8_REPO_ID
        assert kwargs["revision"] == bundle.INT8_REVISION
        assert kwargs["filename"] == bundle.INT8_FILENAME
        (tmp_path / bundle.INT8_FILENAME).write_bytes(checkpoint)

    monkeypatch.setattr("huggingface_hub.snapshot_download", snapshot)
    monkeypatch.setattr("huggingface_hub.hf_hub_download", download_checkpoint)

    assert download_bundle(tmp_path, int8=True) == tmp_path
    assert requested_files == list(bundle.SHARED_BUNDLE_FILES)
    assert is_bundle_ready(tmp_path, int8=True)
    assert not is_bundle_ready(tmp_path)
    assert bundle.verify_int8_checkpoint(tmp_path) == tmp_path / bundle.INT8_FILENAME

    assert download_bundle(tmp_path) == tmp_path
    assert is_bundle_ready(tmp_path)
    assert bundle.bundle_asset_paths(tmp_path, int8=True, owned_only=True) == (tmp_path / bundle.INT8_FILENAME,)
    assert bundle.bundle_asset_paths(tmp_path, owned_only=True) == tuple(
        tmp_path / name for name in bundle.FP8_CHECKPOINT_FILES
    )


@pytest.mark.parametrize(("status", "expected"), [
    (401, "rejected the saved sign-in"),
    (403, "denied access"),
])
def test_bundle_download_explains_access_failure(tmp_path, monkeypatch, status, expected):
    def rejected(**kwargs):
        error = RuntimeError("private diagnostic details")
        error.response = SimpleNamespace(status_code=status)
        raise error

    monkeypatch.setattr("huggingface_hub.snapshot_download", rejected)
    with pytest.raises(PermissionError, match=expected) as rejection:
        download_bundle(tmp_path)
    assert "Pinokio Settings → Logins → Hugging Face" in str(rejection.value)
    assert "private diagnostic details" not in str(rejection.value)


def test_missing_local_bundle_fails_before_backend_load(tmp_path):
    with pytest.raises(FileNotFoundError, match="assets are incomplete"):
        Ideogram46Runtime.from_pretrained(tmp_path, device="cpu")


def test_wgp_wrapper_uses_original_references_and_emits_native_image_tensor():
    from models.ideogram46.runtime import model_factory

    source = Image.new("RGB", (256, 256), "blue")
    resized = Image.new("RGB", (512, 512), "green")

    class RuntimeStub:
        pipeline = SimpleNamespace(conditional_transformer=object())
        _interrupt = False

        def __init__(self):
            self.calls = []

        def generate(self, **kwargs):
            self.calls.append(kwargs)
            return Image.new("RGB", (256, 256), "red")

    stub = RuntimeStub()
    wrapper = model_factory(stub)
    assert wrapper.transformer is stub.pipeline.conditional_transformer
    result = wrapper.generate(
        input_prompt="Edit the image.",
        width=1024,
        height=1024,
        seed=9,
        batch_size=1,
        input_ref_images=[resized],
        original_input_ref_images=[source],
        custom_settings={
            "ideogram46_snapback": False,
            "ideogram46_match_source": True,
        },
    )

    assert result["x"].shape == (3, 1, 256, 256)
    assert str(result["x"].dtype) == "torch.uint8"
    call = stub.calls[0]
    assert call["references"][0].size == source.size
    assert call["references"][0].getpixel((0, 0)) == (0, 0, 255)
    assert call["match_source"] is True
    assert call["snapback"] is False
