import json
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

from models.ideogram4.ideogram4_handler import MODEL_TYPE, family_handler
from shared.checkpoint_downloads import find_named_checkpoint_source


def test_download_manifest_and_studio_presets():
    definition = json.loads((ROOT / "app" / "defaults" / f"{MODEL_TYPE}.json").read_text(encoding="utf-8"))
    model = definition["model"]
    assert model["architecture"] in family_handler.query_supported_types()
    assert model["URLs"] != model["URLs2"]
    for filename in model["URLs"] + model["URLs2"]:
        source = find_named_checkpoint_source(model, filename)
        assert source["url"].endswith(f"/{filename}")
        assert source["size_bytes"] > 9_000_000_000
        assert len(source["sha256"]) == 64

    options = family_handler.query_model_def(MODEL_TYPE, model)
    assert options["image_outputs"]
    assert "image_ref_choices" not in options
    assert options["resolution_preset_order"] == ["1k", "2k"]
    for tier in options["resolution_presets"].values():
        for size in tier["values"].values():
            assert family_handler.validate_generative_settings(
                MODEL_TYPE, options, {"prompt": 'A sign that reads "OPEN"', "resolution": size}
            ) is None


@pytest.mark.parametrize(
    ("inputs", "message"),
    [
        ({"image_mode": 2}, "text-to-image"),
        ({"image_refs": ["portrait.png"]}, "text-to-image"),
        ({"image_mask": "mask.png"}, "text-to-image"),
        ({"resolution": "auto"}, "explicit"),
        ({"resolution": "1024x4096"}, "between 256 and 2048"),
        ({"resolution": "1023x1024"}, "multiples of 16"),
        ({"resolution": "2048x256"}, "6:1"),
        ({"prompt": '{"compositional_deconstruction":{}}'}, "background"),
    ],
)
def test_ideogram4_rejects_unsupported_or_malformed_requests(inputs, message):
    error = family_handler.validate_generative_settings(MODEL_TYPE, {}, {"prompt": "Hello", **inputs})
    assert message in error


def test_small_dual_transformer_sampling_and_decode(monkeypatch):
    import torch

    from models.ideogram4.ideogram4_main import Ideogram4WanPipeline, model_factory
    from models.ideogram4.modeling_ideogram4 import Ideogram4Config, Ideogram4Transformer

    brief = 'A blue lighthouse with a sign that reads "OPEN".'
    encoded_captions = []

    class TestTokenizer:
        def apply_chat_template(self, messages, **_):
            return messages[0]["content"][0]["text"]

        def __call__(self, text, **_):
            caption = json.loads(text)
            assert caption["high_level_description"] == brief
            encoded_captions.append(caption["compositional_deconstruction"]["elements"])
            token_count = 4 if encoded_captions[-1] else 3
            return {"input_ids": torch.arange(token_count).unsqueeze(0)}

    class TestAutoencoder:
        decoder = torch.nn.Sequential(torch.nn.Conv2d(32, 3, 1), torch.nn.Upsample(scale_factor=8))

    config = Ideogram4Config(
        emb_dim=128, num_layers=1, num_heads=1, intermediate_size=192,
        adanln_dim=16, llm_features_dim=16,
    )
    pipe = Ideogram4WanPipeline(
        Ideogram4Transformer(config), Ideogram4Transformer(config), None, TestTokenizer(), TestAutoencoder()
    )
    monkeypatch.setattr(Ideogram4WanPipeline, "runtime_device", property(lambda _: torch.device("cpu")))
    monkeypatch.setattr(pipe, "_encode_text", lambda tokens, *_: torch.ones(*tokens.shape, config.llm_features_dim))
    denoising_steps = []

    def record_denoising(step, *args, **kwargs):
        if "denoising_extra" in kwargs:
            denoising_steps.append(step)

    runtime = model_factory.__new__(model_factory)
    runtime.pipeline = pipe
    output = runtime.generate(input_prompt=brief, height=256, width=256, sampling_steps=2, seed=42,
                              callback=record_denoising)

    assert output.shape == (3, 1, 256, 256)
    assert torch.isfinite(output).all()
    assert output.max() > output.min()
    assert denoising_steps == [-1, 0, 1]
    elements = encoded_captions[0]
    assert any(element["type"] == "obj" for element in elements)
    assert [element["text"] for element in elements if element["type"] == "text"] == ["OPEN"]

    pipe.max_text_tokens = 3
    assert runtime.generate(input_prompt=brief, height=256, width=256, sampling_steps=2, seed=42) is not None
    assert encoded_captions == [elements, elements, []]

    pipe._interrupt = True
    assert runtime.generate(input_prompt=brief, height=256, width=256, sampling_steps=2) is None
