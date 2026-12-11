from __future__ import annotations

import json
import sys
from pathlib import Path


APP_ROOT = Path(__file__).resolve().parents[1] / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))


def _model_default(name: str) -> dict:
    path = APP_ROOT / "defaults" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _asset_names(groups: list[dict]) -> set[str]:
    return {
        filename
        for group in groups
        for file_list in group.get("fileList", [])
        for filename in file_list
    }


def test_ming_image_02_uses_the_pinned_native_assets():
    from models.ming_image.ming_handler import family_handler

    model_type = "ming_image_0_2_design"
    config = _model_default(model_type)
    model = config["model"]
    architecture_base = _model_default("ming_image_0_1_design")["model"]
    prepared_revision = model["prepared_checkpoint_revision"]

    assert model["architecture"] == "ming_image_0_1_design"
    assert architecture_base["architecture"] == "ming_image_0_1_design"
    assert architecture_base["visible"] is False
    assert architecture_base["prepared_checkpoint_revision"] == prepared_revision
    assert model["ming_release"] == "0.2"
    assert all(f"/resolve/{prepared_revision}/" in url for url in model["URLs"])
    assert "MIT" in model["license_name"]
    assert {"ming_image_0_1_design", "ming_image_0_1_design_layer"} <= set(
        family_handler.query_supported_types()
    )

    definition = family_handler.query_model_def(model["architecture"], model)
    definition.update(model)
    resolved = family_handler.resolve_runtime_model_def(
        definition, {"text_encoder_quantization": "int8"}
    )
    assert resolved["ming_encoder_variant"] == "int8_convrot"
    assert any(
        f"/resolve/{prepared_revision}/" in url
        and "BailingMM2-Ming-Image-Core_int8_convrot.safetensors" in url
        for url in resolved["text_encoder_URLs"]
    )

    assets = family_handler.query_model_files(
        [], model["architecture"], resolved
    )
    assert {group["revision"] for group in assets} == {prepared_revision}
    names = _asset_names(assets)
    assert "conditioning_0_2_int8_convrot.safetensors" in names
    assert "vision_encoder_int8_convrot.safetensors" in names
    assert "vae.safetensors" in names

    defaults = {}
    family_handler.update_default_settings(model["architecture"], model, defaults)
    assert defaults["image_mode"] == 1
    assert defaults["num_inference_steps"] == 12
    assert defaults["guidance_scale"] == 1.0
    lora_root = Path("test-loras")
    assert Path(family_handler.get_lora_dir(model["architecture"], None, str(lora_root))) == lora_root / "ming_image"
    assert Path(family_handler.get_lora_dir("ming_image_0_1_design_layer", None, str(lora_root))) == lora_root / "ming_image_layer"


def test_ming_image_02_resolution_presets_match_native_buckets():
    from models.ming_image.upstream.bailingmm_utils import process_ratio

    model = _model_default("ming_image_0_2_design")["model"]
    assert model["resolution_preset_order"] == [
        "auto", "480p", "540p", "720p", "1080p", "2k"
    ]
    assert model["supports_auto_aspect"] is True
    assert model["auto_resolution_budgets"] == {
        "auto_1k": 1024 * 1024,
        "auto_2k": 2048 * 2048,
    }
    assert model["auto_resolution_fallbacks"] == {
        "auto_1k": "1024x1024",
        "auto_2k": "2048x2048",
    }

    aspects = ("21:9", "16:9", "9:16", "1:1", "4:3", "3:4")
    assert set(model["resolution_presets"]) == {"2k"}
    preset = model["resolution_presets"]["2k"]
    assert preset["label"] == "2K"
    assert "1K native pass" in preset["hint"]
    values = preset["values"]
    assert values["auto"] == "auto_2k"
    assert set(values) == {"auto", *aspects}
    for aspect in aspects:
        width, height = map(int, values[aspect].split("x"))
        native_size, _ = process_ratio(height, width, highres=2048)
        assert native_size == [height, width], (aspect, values[aspect])


def test_sensenova_u16_uses_pinned_weights_tokenizer_and_accelerators():
    from models.sensenova_u1.sensenova_u1_handler import family_handler

    model_type = "sensenova_u1_6_8b_mot"
    config = _model_default(model_type)
    model = config["model"]
    prepared_revision = model["prepared_checkpoint_revision"]

    assert model["architecture"] == model_type
    assert "Apache-2.0" in model["license_name"]
    assert all(f"/resolve/{prepared_revision}/" in url for url in model["URLs"])
    assert model_type in family_handler.query_supported_types()
    assert Path(family_handler.get_lora_dir(model_type, None, "test-loras")) == Path("test-loras") / "sensenova_u1_5_8b_mot"

    definition = family_handler.query_model_def(model_type, model)
    assert definition["image_outputs"] is True
    assert definition["vision_rope_cpu_tables"] is True
    assert "self_correction" in {
        setting["id"] for setting in definition["custom_settings"]
    }

    assets = family_handler.query_model_files([], model_type, model)
    assert assets[0]["revision"] == prepared_revision
    assert assets[0]["sourceFolderList"] == ["sensenova_u1_5"]
    assert "tokenizer_config.json" in _asset_names(assets)

    defaults = {}
    family_handler.update_default_settings(model_type, model, defaults)
    assert defaults["image_mode"] == 1
    assert defaults["multi_prompts_gen_type"] == 2
    assert defaults["num_inference_steps"] == 50
    assert defaults["guidance_scale"] == 4.0
    saved_defaults = _model_default(model_type)
    assert saved_defaults["multi_prompts_gen_type"] == 2
    assert "TOP STATISTICS:\n" in saved_defaults["prompt"]
    stale_defaults = {"multi_prompts_gen_type": "PG"}
    family_handler.fix_settings(model_type, 0, model, stale_defaults)
    assert stale_defaults["multi_prompts_gen_type"] == 2

    for filename, steps in (
        ("Official 4-Step Accelerator.json", 4),
        ("Official 8-Step Accelerator.json", 8),
    ):
        profile = json.loads(
            (APP_ROOT / "profiles" / model_type / filename).read_text(
                encoding="utf-8"
            )
        )
        assert profile["num_inference_steps"] == steps
        assert profile["guidance_scale"] == 1.0
        assert f"/resolve/{prepared_revision}/" in profile["activated_loras"][0]


def test_sensenova_legacy_embedding_stays_out_of_mmgp_parameter_walk():
    import torch
    from torch import nn

    from models.sensenova_u1.runtime import legacy_lookup_on_cpu

    embedding = nn.Embedding(32, 8)
    token_ids = torch.tensor([[1, 7, 15], [2, 8, 16]])
    expected = embedding(token_ids).detach()
    original_weight = embedding.weight.detach().clone()

    legacy_lookup_on_cpu(embedding)

    actual = embedding(token_ids)
    assert torch.equal(actual, expected)
    assert torch.equal(embedding.weight, original_weight)
    assert list(embedding.parameters()) == []
    assert torch.equal(embedding.state_dict()["weight"], original_weight)
