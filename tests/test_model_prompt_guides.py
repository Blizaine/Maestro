"""Check model-specific prompt contracts through the existing authoring paths."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest

APP_ROOT = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_ROOT))

from services.authoring_guides import authoring_guide_bundle
from services.enhance_guides import get_enhance_guide
from services.guide_loader import load_guide


@pytest.mark.parametrize(("model_type", "mode", "guide_name"), [
    ("hidream_o1_dev", "image", "hidream_o1_image"),
    ("ming_image_0_2_design", "image", "ming_image_design"),
    ("sensenova_u1_6_8b_mot", "image", "sensenova_u1_6_image"),
    ("pi_flux2", "image", "flux_image"),
    ("flux_srpo_uso", "image", "flux1_uso_image"),
    ("flux_dev_kontext_dreamomni2", "image", "flux1_dreamomni2_image"),
    ("qwen_image_layered_20B", "image", "qwen_image_layered"),
    ("z_image_control2_1", "image", "z_image"),
    ("magi2", "video", "magi2_video"),
    ("k5_pro_t2v_10s_sft", "video", "kandinsky5_video"),
    ("ltxv_distilled", "video", "ltxv_video"),
    ("longcat_video", "video", "longcat_video"),
    ("longcat_avatar_multi", "video", "longcat_avatar"),
    ("hunyuan_1_5_upsampler_1080", "video", "hunyuan_upsampler"),
    ("hunyuan_custom_audio", "video", "hunyuan_custom"),
    ("hunyuan_avatar", "video", "hunyuan_avatar"),
    ("wanmove", "video", "wan_control_video"),
    ("vace_standin_14B", "video", "wan_subject_reference_video"),
    ("vace_ditto_14B", "video", "wan_video_edit"),
    ("vace_multitalk_14B", "video", "wan_audio_video"),
    ("ovi_1_1_10s", "video", "ovi_1_1_audio_video"),
    ("ovi_fastwan", "video", "ovi_audio_video"),
    ("viggle_remake_swap_aligned", "avatar", "viggle_h3_controls"),
    ("hy_nomas", "video", "hy_nomas_world_video"),
    ("abot_world_iris_5b", "video", "abot_world_iris_video"),
])
def test_catalog_siblings_and_new_families_resolve_a_native_guide(model_type, mode, guide_name):
    definition_path = APP_ROOT / "defaults" / f"{model_type}.json"
    definition = json.loads(definition_path.read_text(encoding="utf-8"))["model"]
    expected = load_guide("enhance", guide_name)
    assert expected
    guide = get_enhance_guide(model_type, mode, model_def=definition)
    assert guide.startswith(expected)
    workflow = "image.generate" if mode == "image" else f"{mode}.frames"
    assert authoring_guide_bundle(model_type, workflow, {}, definition)["format_guide"] == guide


def test_reference_edit_uses_edit_guide_with_a_control_image_and_parent_metadata():
    model_type = "imported-flux-checkpoint"
    definition = {"architecture": "flux2_dev"}
    expected = load_guide("enhance", "flux_image_edit")
    assert expected
    result = authoring_guide_bundle(
        model_type, "image.edit", {"params": {"image_guide": "reference.png"}}, definition,
    )
    assert result["format_guide"] == expected
    assert result["format_guide"] != get_enhance_guide(model_type, "image", model_def=definition)


def test_versioned_ovi_guides_disambiguate_audio_syntax():
    original = get_enhance_guide("ovi_fastwan", "video", model_def={"architecture": "ovi"})
    newer = get_enhance_guide("ovi_1_1_fastwan", "video", model_def={"architecture": "ovi"})
    assert "<AUDCAP>sound description<ENDAUDCAP>" in original
    assert "Audio:" not in original
    assert "Audio: quiet rain on wood" in newer
    assert "<AUDCAP>" not in newer


def test_director_uses_native_guidance_for_each_prompt_field():
    from services.director.image_prompt_rules import get_image_prompt_rules
    from services.director.prompt_polish import build_polish_block, get_video_guide

    assert "LTX-Video 0.9.x visual prompting" in get_video_guide("ltxv_distilled", "light")
    assert load_guide("enhance", "ming_image_design") in get_image_prompt_rules(
        has_reference=True, image_model="ming_image_0_2_design",
    )
    block = build_polish_block("magi2", "flux2_klein_9b", "light", has_image_references=True)
    assert load_guide("enhance", "magi2_video") in block
    assert load_guide("enhance", "flux_image_edit") in block


def test_ming_studio_writer_preserves_structured_text_and_layer_geometry():
    from services import llm_service

    layer = {
        "coordinates": "cx: 0.500, cy: 0.500, w: 0.400, h: 0.200",
        "description": 'Print "TEA **ROOM**" exactly as written.',
        "hierarchy_and_relation": "In front.",
        "color_specs": ["#000000"],
    }
    layout = json.dumps({
        "canvas_settings": {"aspect_ratio": "1:1", "ambient_lighting": "Flat", "image_style": "Linocut"},
        "layers": [layer, layer, layer],
    }, indent=2)
    fence = chr(96) * 3
    with patch.object(llm_service, "generate", return_value=f"{fence}json\n{layout}\n{fence}") as writer:
        result = llm_service.enhance_prompt(
            'Use a Ming JSON layout for a linocut reading "TEA **ROOM**".',
            mode="image",
            model_type="ming_image_0_2_design",
            resolution="1024x1024",
        )
    assert result == layout
    assert "Ming Image 0.1 / 0.2 Design Prompt Guide" in writer.call_args.kwargs["system_prompt"]
    assert "Selected Ming Image canvas: 1024x1024" in writer.call_args.kwargs["prompt"]


def test_magi_studio_writer_keeps_timed_native_labels():
    from services import llm_service

    repeated = "   - action <subject 1>: the wind-up robot takes a small step"
    caption = "\n".join([
        "context: a stop-motion set",
        "A small wind-up robot walks along a paper path.",
        "aesthetics: style=stop-motion",
        "audio: speakers=; ambience=gentle mechanical clicks",
        "subjects:",
        " - <subject 1> | wind-up robot",
        "timeline:",
        *[f" - {begin}-{end}\n{repeated}" for begin, end in (
            ("00:00.0", "00:03.0"), ("00:03.0", "00:07.0"), ("00:07.0", "00:10.0"),
        )],
    ])
    with patch.object(llm_service, "generate", return_value=caption) as writer:
        result = llm_service.enhance_prompt(
            "A wind-up robot crosses a paper path in stop motion.",
            mode="video", model_type="magi2", duration_seconds=10, planning_style="adaptive",
        )
    assert result == caption
    writer.assert_called_once()
    request = writer.call_args.kwargs
    assert "Return only the native MAGI-2 caption." in request["system_prompt"]
    assert "No headers, no labels" not in request["system_prompt"]
    assert request["max_new_tokens"] >= 1024
