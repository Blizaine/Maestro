"""Model-free and optional runtime regressions for MiniMax H3 support."""
from __future__ import annotations

import ast
import asyncio
from contextlib import nullcontext
import importlib.util
import json
import os
from pathlib import Path
import re
import struct
import sys
import tempfile
import types
import typing
import unittest
from unittest import mock


_ROOT = Path(__file__).resolve().parents[1]
_APP = _ROOT / "app"
_HANDLER_PATH = _APP / "models" / "minimax_h3" / "minimax_h3_handler.py"
_MAIN_PATH = _APP / "models" / "minimax_h3" / "minimax_h3_main.py"
_PACKING_PATH = _APP / "models" / "minimax_h3" / "packing.py"
_VIDEO_VAE_PATH = _APP / "models" / "minimax_h3" / "video_vae.py"
_REF2VA_PATH = _APP / "models" / "minimax_h3" / "ref2va.py"
_TRANSFORMER_PATH = _APP / "models" / "minimax_h3" / "transformer.py"
_CONDITIONER_PATH = _APP / "models" / "minimax_h3" / "conditioner.py"
_CHECKPOINT_PATH = _APP / "models" / "minimax_h3" / "checkpoint.py"
_TURBO_PATH = _APP / "models" / "minimax_h3" / "turbo.py"
_TURBO_MANIFEST_PATH = _APP / "models" / "minimax_h3" / "turbo_presets.json"
_NVFP4_PATH = _APP / "shared" / "qtypes" / "nvfp4.py"
_INT8_CONVROT_PATH = _APP / "shared" / "qtypes" / "int8_convrot.py"
_WGP_PATH = _APP / "wgp.py"
_LAUNCH_PATH = _APP / "launch.py"
_LLM_SERVICE_PATH = _APP / "services" / "llm_service.py"
_DEFAULT_PATH = _APP / "defaults" / "minimax_h3.json"
_REF2VA_DEFAULT_PATH = _APP / "defaults" / "minimax_h3_ref2va.json"
_FULL_DEFAULT_PATH = _APP / "defaults" / "minimax_h3_full.json"
_REF2VA_FULL_DEFAULT_PATH = _APP / "defaults" / "minimax_h3_ref2va_full.json"
_STORE_PATH = _ROOT / "ui" / "src" / "stores" / "useStore.ts"
_PROMPT_INPUT_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "PromptInput.tsx"
_DURATION_SLIDER_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "DurationSlider.tsx"
_ADVANCED_SETTINGS_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "AdvancedSettings.tsx"
_INPUTS_PANEL_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "InputsPanel.tsx"
_H3_OPTIMIZATIONS_PATH = (
    _ROOT / "ui" / "src" / "components" / "Sidebar" / "MiniMaxH3Optimizations.tsx"
)
_SIDEBAR_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "Sidebar.tsx"
_TYPES_PATH = _ROOT / "ui" / "src" / "types" / "index.ts"
_OMNI_REFERENCE_SECTION_PATH = (
    _ROOT / "ui" / "src" / "components" / "Sidebar" / "OmniReferenceSection.tsx"
)
_H3_MULTI_WINDOW_CONTROLS_PATH = (
    _ROOT / "ui" / "src" / "components" / "Sidebar" / "H3MultiWindowControls.tsx"
)
_GENERATE_BUTTON_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "GenerateButton.tsx"
_GLOBAL_QUEUE_PATH = _ROOT / "ui" / "src" / "components" / "GlobalQueuePopover.tsx"
_MAIN_CONTENT_PATH = _ROOT / "ui" / "src" / "components" / "MainContent" / "MainContent.tsx"
_PROMPT_ACTIVITY_PATH = _ROOT / "ui" / "src" / "lib" / "promptEnhancementActivity.ts"
_RESOLUTION_PRESETS_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "ResolutionPresets.tsx"
_DIRECTOR_CHAT_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "DirectorChat.tsx"
_ASPECT_RATIO_GRID_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "AspectRatioGrid.tsx"
_MODEL_SELECTOR_PATH = _ROOT / "ui" / "src" / "components" / "Sidebar" / "ModelSelector.tsx"
_LORA_SELECTOR_PATH = _ROOT / "ui" / "src" / "components" / "SettingsDrawer" / "LoraSelector.tsx"
_ENHANCE_GUIDES_PATH = _APP / "services" / "enhance_guides.py"
_H3_ENHANCE_GUIDE_PATH = _APP / "services" / "llm_guides" / "enhance" / "minimax_h3_video.md"
_H3_REF2VA_GUIDE_PATH = (
    _APP / "services" / "llm_guides" / "enhance" / "minimax_h3_ref2va_video.md"
)
_H3_DIALECT_GUIDE_PATH = _APP / "services" / "llm_guides" / "dialect" / "minimax_h3_video.md"
_H3_REF2VA_DIALECT_GUIDE_PATH = (
    _APP / "services" / "llm_guides" / "dialect" / "minimax_h3_ref2va_video.md"
)


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def _duration_recommendations_namespace():
    app_path = str(_APP)
    added_app_path = app_path not in sys.path
    if added_app_path:
        sys.path.insert(0, app_path)
    try:
        from services import h3_duration_recommendations
        return {
            name: getattr(h3_duration_recommendations, name)
            for name in (
                "attach_h3_duration_recommendations",
                "h3_duration_recommendations_enabled",
                "load_h3_duration_recommendations",
                "match_h3_duration_recommendation",
            )
        }
    finally:
        if added_app_path:
            sys.path.remove(app_path)


def _video_vae_assets_namespace():
    app_path = str(_APP)
    added_app_path = app_path not in sys.path
    if added_app_path:
        sys.path.insert(0, app_path)
    try:
        from models.minimax_h3.video_vae_assets import (
            LIGHT_VIDEO_VAE_FILES,
            VIDEO_VAE_FULL_FILE,
            VIDEO_VAE_FULL_INT8_FILE,
            VIDEO_VAE_LIGHT_REVISION,
            VIDEO_VAE_VARIANT_FILENAMES,
            get_video_vae_variant_choices,
        )
        return {
            "LIGHT_VIDEO_VAE_FILES": LIGHT_VIDEO_VAE_FILES,
            "VIDEO_VAE_FULL_FILE": VIDEO_VAE_FULL_FILE,
            "VIDEO_VAE_FULL_INT8_FILE": VIDEO_VAE_FULL_INT8_FILE,
            "VIDEO_VAE_LIGHT_REVISION": VIDEO_VAE_LIGHT_REVISION,
            "VIDEO_VAE_VARIANT_FILENAMES": VIDEO_VAE_VARIANT_FILENAMES,
            "get_video_vae_variant_choices": get_video_vae_variant_choices,
        }
    finally:
        if added_app_path:
            sys.path.remove(app_path)


def _load_handler_class():
    app_path = str(_APP)
    added_app_path = app_path not in sys.path
    if added_app_path:
        sys.path.insert(0, app_path)
    try:
        from models.minimax_h3.vae_upsampler import (
            X2_VAE_FILE,
            X2_VAE_LICENSE_FILE,
            X2_VAE_NOTICE_FILE,
            X2_VAE_REPO,
            X2_VAE_REPO_SUBFOLDER,
            X2_VAE_REVISION,
            X2_VAE_VALUE,
            x2_vae_asset_candidates,
        )
        from models.minimax_h3.video_vae_assets import (
            LIGHT_VIDEO_VAE_FILES,
            VIDEO_VAE_FULL_FILE,
            VIDEO_VAE_FULL_INT8_FILE,
            VIDEO_VAE_LIGHT_REVISION,
            VIDEO_VAE_VARIANT_FILENAMES,
            get_video_vae_variant_choices,
        )
        from shared.utils import files_locator as fl
    finally:
        if added_app_path:
            sys.path.remove(app_path)

    tree = ast.parse(_read(_HANDLER_PATH), filename=str(_HANDLER_PATH))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if any(name.startswith("_") for name in names):
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in {
            "_hf_url",
            "_text_encoder_variants",
            "_recommend_text_encoder",
            "align_h3_num_frames",
            "normalize_h3_clip_frame_count",
            "normalize_h3_window_geometry",
            "normalize_h3_overlap_frames",
            "pace_h3_sliding_window_prompt",
            "enforce_h3_source_continuation_prompt",
            "resolve_h3_long_sequence_discard_frames",
            "resolve_h3_long_sequence_window_policy",
        }:
            selected.append(node)
        elif isinstance(node, ast.ClassDef) and node.name == "family_handler":
            selected.append(node)
    namespace = {
        "os": os,
        "torch": types.SimpleNamespace(bfloat16="bfloat16"),
        "X2_VAE_FILE": X2_VAE_FILE,
        "X2_VAE_LICENSE_FILE": X2_VAE_LICENSE_FILE,
        "X2_VAE_NOTICE_FILE": X2_VAE_NOTICE_FILE,
        "X2_VAE_REPO": X2_VAE_REPO,
        "X2_VAE_REPO_SUBFOLDER": X2_VAE_REPO_SUBFOLDER,
        "X2_VAE_REVISION": X2_VAE_REVISION,
        "X2_VAE_VALUE": X2_VAE_VALUE,
        "x2_vae_asset_candidates": x2_vae_asset_candidates,
        "LIGHT_VIDEO_VAE_FILES": LIGHT_VIDEO_VAE_FILES,
        "VIDEO_VAE_FULL_FILE": VIDEO_VAE_FULL_FILE,
        "VIDEO_VAE_FULL_INT8_FILE": VIDEO_VAE_FULL_INT8_FILE,
        "VIDEO_VAE_LIGHT_REVISION": VIDEO_VAE_LIGHT_REVISION,
        "VIDEO_VAE_VARIANT_FILENAMES": VIDEO_VAE_VARIANT_FILENAMES,
        "get_video_vae_variant_choices": get_video_vae_variant_choices,
        "fl": fl,
        **_duration_recommendations_namespace(),
    }
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_HANDLER_PATH), "exec"), namespace)
    return namespace["family_handler"]


def _load_source_function(path: Path, name: str, *, include_private_assignments: bool = False):
    tree = ast.parse(_read(path), filename=str(path))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == name
    )
    namespace = {}
    body = []
    if include_private_assignments:
        if path.resolve() == _HANDLER_PATH.resolve():
            namespace.update(_video_vae_assets_namespace())
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if any(item.startswith("_") for item in names):
                body.append(node)
    body.append(function)
    module = ast.Module(body=body, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace[name]


def _load_h3_memory_helpers():
    names = {
        "_normalize_h3_resolution",
        "_h3_resolution_pixels",
        "recommended_h3_window_profile",
        "recommended_h3_window_frames",
        "recommended_h3_omni_sequence_profile",
        "h3_runtime_preflight",
        "apply_h3_window_memory_policy",
        "apply_h3_omni_sequence_memory_policy",
        "apply_h3_native_omni_memory_policy",
        "normalize_h3_clip_frame_count",
        "normalize_h3_clip_frame_schedule",
        "normalize_h3_window_geometry",
        "normalize_h3_overlap_frames",
        "pace_h3_sliding_window_prompt",
        "resolve_h3_long_sequence_discard_frames",
        "resolve_h3_long_sequence_window_policy",
    }
    tree = ast.parse(_read(_HANDLER_PATH), filename=str(_HANDLER_PATH))
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            assigned = [
                target.id for target in node.targets if isinstance(target, ast.Name)
            ]
            if any(name.startswith("_") for name in assigned):
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in names:
            selected.append(node)
    namespace = _duration_recommendations_namespace()
    namespace.update(_video_vae_assets_namespace())
    module = ast.Module(body=selected, type_ignores=[])
    exec(
        compile(ast.fix_missing_locations(module), str(_HANDLER_PATH), "exec"),
        namespace,
    )
    return namespace


def _literal_assignment(path: Path, name: str):
    tree = ast.parse(_read(path), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == name for target in node.targets
        ):
            return ast.literal_eval(node.value)
    raise AssertionError(f"Could not find literal assignment {name}")


def _load_minimax_h3_lora_routing_helpers():
    tree = ast.parse(_read(_LAUNCH_PATH), filename=str(_LAUNCH_PATH))
    from app.services.civitai_catalog import adapter_architectures

    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"_is_minimax_h3_identity", "_civitai_lora_arch"}
    ]
    namespace = {"adapter_architectures": adapter_architectures}
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_LAUNCH_PATH), "exec"), namespace)
    return namespace


def _load_frame_aligner():
    tree = ast.parse(_read(_WGP_PATH), filename=str(_WGP_PATH))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "align_model_frame_count"
    )
    namespace = {}
    module = ast.Module(body=[function], type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_WGP_PATH), "exec"), namespace)
    return namespace["align_model_frame_count"]


def _load_turbo_helpers():
    spec = importlib.util.spec_from_file_location("maestro_minimax_h3_turbo_test", _TURBO_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_llm_enhance_helpers():
    from services.h3_story_ledger import normalize_h3_dialogue_tags
    from services.h3_performance_audio import has_h3_performance_audio

    tree = ast.parse(_read(_LLM_SERVICE_PATH), filename=str(_LLM_SERVICE_PATH))
    helper_names = {
        "_canonical_h3_language_tag",
        "_detect_h3_dialogue_language",
        "_h3_quote_is_visible_text",
        "_extract_h3_source_dialogue_entries",
        "_h3_explicit_cast_speakers",
        "_h3_explicit_cast_section_spans",
        "_canonicalize_h3_source_cast_markers",
        "_h3_source_speaker_marker_match_for_dialogue",
        "_h3_source_speaker_marker_for_dialogue",
        "_h3_ref2va_scene_subject_ids",
        "_extract_h3_ref2va_audio_sections",
        "_h3_ref2va_subject_speaker_map",
        "_extract_h3_quoted_dialogue",
        "_h3_requests_speech",
        "_extract_h3_dialogue_blocks",
        "_extract_h3_dialogue_entries",
        "_h3_dialogue_schedule",
        "_build_h3_timed_silence_clause",
        "_build_h3_dialogue_requirement",
        "_h3_dialogue_comparison_text",
        "_h3_dialogue_words_pattern",
        "_h3_dialogue_contract_satisfied",
        "_h3_timed_silence_contract_satisfied",
        "_h3_ref2va_reference_rows",
        "_h3_ref2va_normalized_name",
        "_parse_h3_ref2va_subject_manifest",
        "_canonical_h3_ref2va_subject_fields",
        "_replace_h3_structured_field",
        "_canonicalize_h3_ref2va_reference_fields",
        "_canonicalize_h3_ref2va_dialogue_speakers",
        "_h3_ref2va_reference_contract_issues",
        "_h3_ref2va_reference_contract_satisfied",
        "_h3_ref2va_dialogue_binding_contract_satisfied",
        "_h3_voice_binding_contract_satisfied",
        "_has_complete_h3_ref2va_structure",
        "_has_complete_h3_context_structure",
        "_compile_h3_explicit_dialogue",
        "_inject_missing_h3_dialogue",
        "_inject_h3_generated_dialogue",
        "_strip_h3_untagged_dialogue_duplicates",
        "_enforce_h3_soundscape_silence",
        "_enforce_h3_music_request",
        "_build_h3_ref2va_tagged_fallback",
        "_build_h3_context_fallback",
        "_clean_enhance_output",
    }
    selected = []
    for node in tree.body:
        if isinstance(node, ast.Assign):
            names = [target.id for target in node.targets if isinstance(target, ast.Name)]
            if any(name in names for name in (
                "_H3_REF2VA_FIELDS",
                "_H3_CONTEXT_FIELDS",
                "_H3_LANGUAGE_ALIASES",
            )):
                selected.append(node)
        elif isinstance(node, ast.FunctionDef) and node.name in helper_names:
            selected.append(node)
    namespace = {
        "Optional": typing.Optional,
        "repair_text": lambda value: str(value or ""),
        "normalize_h3_dialogue_tags": normalize_h3_dialogue_tags,
        "has_h3_performance_audio": has_h3_performance_audio,
    }
    module = ast.Module(body=selected, type_ignores=[])
    exec(compile(ast.fix_missing_locations(module), str(_LLM_SERVICE_PATH), "exec"), namespace)
    return namespace


class TestMiniMaxH3Definition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.handler = _load_handler_class()

    def test_default_model_is_pinned_and_consumer_friendly(self):
        defaults = json.loads(_DEFAULT_PATH.read_text(encoding="utf-8"))
        model = defaults["model"]
        self.assertEqual(model["architecture"], "minimax_h3")
        self.assertEqual(defaults["num_inference_steps"], 20)
        self.assertEqual(defaults["video_length"], 124)
        self.assertEqual(defaults["resolution"], "864x480")
        self.assertEqual(
            [os.path.basename(url) for url in model["URLs"]],
            [
                "MiniMax-H3-FL2VA-pruned_rank8_bf16.safetensors",
                "MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors",
                "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
            ],
        )
        self.assertTrue(
            all(
                "fec7846aef352e58a1cfb699455e3d104281e68b" in url
                for url in model["URLs"][:2]
            )
        )
        self.assertIn("0543966fbdce5ba05709a8f2031c94bdba629b4a", model["URLs"][2])
        self.assertNotIn("minimax_h3_text_encoder", defaults)

    def test_handler_exposes_base_fl2va_contract(self):
        model_def = self.handler.query_model_def("minimax_h3", {})
        self.assertEqual(
            self.handler.query_supported_types(),
            [
                "minimax_h3",
                "minimax_h3_full",
                "minimax_h3_ref2va",
                "minimax_h3_ref2va_full",
                "minimax_h3_voice_audio",
                "viggle_animate",
                "viggle_remake_swap",
                "viggle_remake_swap_aligned",
                "viggle_remake_edit",
                "minimax_h3_regenerate_ic",
            ],
        )
        self.assertEqual((model_def["fps"], model_def["frames_minimum"]), (24, 124))
        self.assertEqual((model_def["frames_steps"], model_def["frames_maximum"]), (17, 345))
        self.assertEqual(
            (model_def["frame_alignment_modulus"], model_def["frame_alignment_remainder"]),
            (17, 5),
        )
        self.assertEqual(model_def["image_prompt_types_allowed"], "TSEV")
        self.assertTrue(model_def["end_frames_always_enabled"])
        self.assertTrue(model_def["t2v_class"])
        self.assertTrue(model_def["i2v_class"])
        self.assertTrue(model_def["custom_frames_injection"])
        self.assertTrue(model_def["returns_audio"])
        self.assertFalse(model_def["supports_reference_audio"])
        self.assertTrue(model_def["no_negative_prompt"])
        self.assertTrue(model_def["sliding_window"])
        self.assertTrue(model_def["video_continuation"])
        self.assertTrue(model_def["first_block_cache"])
        self.assertEqual(
            tuple(model_def["first_block_cache_thresholds"]),
            (0.06, 0.08, 0.10, 0.12, 0.14),
        )
        self.assertEqual(
            model_def["skip_steps_multiplier_label"],
            "First Block Cache Threshold",
        )
        self.assertTrue(model_def["sliding_window_exact_total_frames"])
        self.assertTrue(model_def["sliding_window_auto_prompt_pacing"])
        self.assertTrue(
            model_def["sliding_window_memory_policy"]["manual_override"]
        )
        self.assertEqual(
            model_def["sliding_window_memory_policy"]["checkpoint"],
            "pruned",
        )
        self.assertEqual(
            model_def["sliding_window_defaults"],
            {
                "window_min": 124,
                "window_max": 345,
                "window_step": 17,
                "window_default": 345,
                "overlap_min": 1,
                "overlap_max": 103,
                "overlap_step": 17,
                "overlap_offset": 1,
                "overlap_default": 18,
                "discard_last_frames": 0,
            },
        )

        self.assertTrue(model_def["audio_guide_window_slicing"])
        self.assertTrue(model_def["sliding_window_audio_history"])
        self.assertTrue(model_def["any_audio_prompt"])
        self.assertTrue(model_def["audio_prompt_choices"])
        self.assertTrue(model_def["output_audio_is_input_audio"])
        self.assertTrue(model_def["infer_audio_prompt_from_guide"])
        self.assertTrue(model_def["minimax_h3_media_sources"])
        self.assertTrue(model_def["video_to_video_inpaint"])
        self.assertEqual(
            model_def["mask_preprocessing"]["selection"],
            ["", "A", "NA"],
        )
        self.assertEqual(
            model_def["audio_prompt_type_sources"]["selection"],
            ["", "A", "K", "2"],
        )
        self.assertIn(
            ("Use Control Video", "GV"),
            model_def["guide_custom_choices"]["choices"],
        )
        self.assertEqual(model_def["director_video_strategy"], "bounded_start_end")
        self.assertEqual(model_def["director_shot_image_support"], "optional")
        self.assertEqual(model_def["director_audio_input_mode"], "none")
        self.assertIn("FIRST / LAST", model_def["selector_help"])
        self.assertIn("source-media workflows", model_def["selector_help"])
        self.assertIn("Control Video's audio", model_def["selector_help"])
        self.assertIn("converts Full adapters", model_def["lora_compatibility_note"])
        self.assertTrue(model_def["director_endpoint_continuity"])
        self.assertFalse(model_def["director_trim_end_frames"])
        self.assertEqual(
            set(model_def["runtime_custom_settings"]),
            {
                "h3_long_sequence_clean_tail",
                "h3_long_sequence_single_frame_after_three",
                "h3_long_sequence_vary_seed",
                "h3_long_sequence_periodic_reset",
                "h3_long_sequence_diagnostics",
            },
        )
        self.assertIn("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", model_def["text_encoder_URLs"][0])
        self.assertEqual(model_def["minimax_h3_text_encoder_default"], "nvfp4_awq")
        self.assertEqual(
            set(model_def["minimax_h3_text_encoder_variants"]),
            {"nvfp4_awq", "gguf_q2_k", "gguf_q4_k_m", "int8", "bf16", "distilled_4b"},
        )
        self.assertEqual(
            model_def["compatible_model_paths"][
                "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
            ],
            ["MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"],
        )
        self.assertEqual(
            model_def["compatible_model_qkv_layouts"][
                "MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
            ],
            "interleaved",
        )
        self.assertEqual(
            model_def["compatible_model_paths"][
                "MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
            ],
            ["minimax_h3_fl2va_pruned_fp8_scaled.safetensors"],
        )
        self.assertEqual(
            model_def["compatible_model_qkv_layouts"][
                "MiniMax-H3-FL2VA-pruned_rank8_bf16.safetensors"
            ],
            "interleaved",
        )
        self.assertEqual(
            model_def["compatible_text_encoder_paths"][
                "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
            ],
            [
                os.path.join(
                    "Qwen3-VL-32B-Instruct",
                    "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                )
            ],
        )

    def test_aligned_remake_type_resolves_ref2va_and_preflights_one_identity(self):
        from models.minimax_h3.viggle_remake import normalize_request

        model_def = self.handler.query_model_def(
            "viggle_remake_swap_aligned", {}
        )
        self.assertTrue(model_def["minimax_h3_aligned_guide"])
        self.assertTrue(model_def["omni_reference"])
        self.assertEqual(model_def["minimax_h3_lora_workflow"], "ref2va")
        self.assertEqual(model_def["set_video_prompt_type"], "IVU2")
        body = {
            "model_type": "viggle_remake_swap_aligned",
            "video_guide": "source.mp4",
            "image_refs": ["identity.png"],
            "viggle_trim_start": 0,
            "viggle_trim_end": 4,
            "prompt": "",
        }
        normalize_request(body, aligned_guide=True)
        self.assertIsNone(
            self.handler.validate_generative_settings(
                "viggle_remake_swap_aligned", model_def, body
            )
        )

    def test_fl2va_media_source_validation_fails_before_generation(self):
        model_def = self.handler.query_model_def("minimax_h3", {})
        base = {
            "video_length": 124,
            "sliding_window_size": 124,
            "sliding_window_overlap": 18,
            "video_prompt_type": "",
            "audio_prompt_type": "",
            "video_guide": None,
            "audio_guide": None,
        }
        missing_control = {**base, "audio_prompt_type": "2"}
        self.assertIn(
            "requires a Control Video",
            self.handler.validate_generative_settings(
                "minimax_h3", model_def, missing_control
            ),
        )
        conflicting = {
            **base,
            "audio_prompt_type": "A2",
            "video_prompt_type": "GV",
            "video_guide": "control.mp4",
            "audio_guide": "soundtrack.wav",
        }
        self.assertIn(
            "cannot also use a source soundtrack",
            self.handler.validate_generative_settings(
                "minimax_h3", model_def, conflicting
            ),
        )
        missing_soundtrack = {**base, "audio_prompt_type": "A"}
        self.assertIn(
            "requires an uploaded Soundtrack",
            self.handler.validate_generative_settings(
                "minimax_h3", model_def, missing_soundtrack
            ),
        )

        missing_mask = {
            **base,
            "video_prompt_type": "GVA",
            "video_guide": "control.mp4",
        }
        self.assertIn(
            "requires a mask video",
            self.handler.validate_generative_settings(
                "minimax_h3", model_def, missing_mask
            ),
        )
        bad_strength = {
            **base,
            "video_prompt_type": "GV",
            "video_guide": "control.mp4",
            "denoising_strength": 1.1,
        }
        self.assertIn(
            "between 0 and 1",
            self.handler.validate_generative_settings(
                "minimax_h3", model_def, bad_strength
            ),
        )

    def test_text_encoder_recommendation_is_hardware_aware(self):
        model_def = self.handler.query_model_def("minimax_h3", {})
        recommend = self.handler.recommend_text_encoder
        # RTX 50 native NVFP4 does not remove the host-RAM pressure of loading
        # the encoder beside H3's transformer and VAEs.
        self.assertEqual(
            recommend(
                {"supports_nvfp4": True, "ram_gb": 31.8, "gpu_vram_gb": 24},
                model_def,
            ),
            "gguf_q2_k",
        )
        self.assertEqual(
            recommend(
                {"supports_nvfp4": True, "ram_gb": 32, "gpu_vram_gb": 24},
                model_def,
            ),
            "gguf_q2_k",
        )
        # Match the detector's half-GiB tolerance around nominal tier edges:
        # clearly below 48 GiB is low-RAM; the tolerated edge retains NVFP4.
        self.assertEqual(
            recommend(
                {"supports_nvfp4": True, "ram_gb": 47.4, "gpu_vram_gb": 24},
                model_def,
            ),
            "gguf_q2_k",
        )
        self.assertEqual(
            recommend(
                {"supports_nvfp4": True, "ram_gb": 47.5, "gpu_vram_gb": 24},
                model_def,
            ),
            "nvfp4_awq",
        )
        self.assertEqual(
            recommend({"supports_nvfp4": False, "ram_gb": 64}, model_def),
            "nvfp4_awq",
        )
        self.assertEqual(
            recommend(
                {"supports_nvfp4": True, "ram_gb": 64, "gpu_vram_gb": 24},
                model_def,
            ),
            "nvfp4_awq",
        )
        self.assertEqual(
            recommend(
                {
                    "supports_nvfp4": True,
                    "ram_gb": 64,
                    "gpu_vram_gb": 12,
                },
                model_def,
            ),
            "gguf_q2_k",
        )
        self.assertEqual(
            recommend(
                {"supports_nvfp4": True, "ram_gb": 64, "gpu_vram_gb": 16},
                model_def,
            ),
            "gguf_q2_k",
        )
        self.assertEqual(
            recommend(
                {"supports_nvfp4": False, "ram_gb": 32, "gpu_vram_gb": 24},
                model_def,
            ),
            "gguf_q2_k",
        )
        self.assertEqual(
            recommend({"supports_nvfp4": False, "ram_gb": 16}, model_def),
            "gguf_q2_k",
        )

    def test_text_encoder_recommendation_handles_unknown_hardware_and_variants(self):
        model_def = self.handler.query_model_def("minimax_h3", {})
        recommend = self.handler.recommend_text_encoder

        # Missing RAM is unknown, not zero: native support plus known 24 GiB
        # VRAM keeps the native choice instead of triggering low-RAM Q2.
        self.assertEqual(
            recommend({"supports_nvfp4": True, "gpu_vram_gb": 24}, model_def),
            "nvfp4_awq",
        )
        # With no probe data, use the smallest generally available fallback
        # without treating the missing RAM measurement as a low-RAM result.
        self.assertEqual(recommend(None, model_def), "gguf_q2_k")

        # The recommendation must stay within the model's available variants.
        reduced = {"minimax_h3_text_encoder_variants": {"gguf_q4_k_m": {}}}
        self.assertEqual(
            recommend(
                {"supports_nvfp4": True, "ram_gb": 32, "gpu_vram_gb": 24},
                reduced,
            ),
            "gguf_q4_k_m",
        )
        only_native = {"minimax_h3_text_encoder_variants": {"nvfp4_awq": {}}}
        self.assertEqual(
            recommend(
                {"supports_nvfp4": True, "ram_gb": 32, "gpu_vram_gb": 24},
                only_native,
            ),
            "nvfp4_awq",
        )

    def test_all_h3_variants_expose_native_portrait_and_auto_aspect(self):
        for model_type in self.handler.query_supported_types():
            model_def = self.handler.query_model_def(model_type, {})
            self.assertTrue(model_def["supports_auto_aspect"])
            self.assertEqual(
                model_def["resolution_preset_order"],
                ["480p", "540p", "720p", "768p", "1080p"],
            )
            presets = model_def["resolution_presets"]
            self.assertEqual(presets["480p"]["values"]["21:9"], "1120x480")
            self.assertEqual(presets["480p"]["values"]["9:16"], "480x864")
            self.assertEqual(presets["540p"]["values"]["21:9"], "1280x544")
            self.assertEqual(presets["540p"]["values"]["9:16"], "544x960")
            self.assertEqual(presets["720p"]["label"], "720p")
            self.assertEqual(presets["720p"]["values"]["16:9"], "1280x704")
            self.assertEqual(presets["720p"]["values"]["9:16"], "704x1280")
            self.assertEqual(presets["720p"]["values"]["21:9"], "1632x704")
            self.assertEqual(presets["720p"]["values"]["auto"], "auto_720p")
            self.assertEqual(presets["768p"]["label"], "768p")
            self.assertEqual(presets["768p"]["values"]["16:9"], "1344x768")
            self.assertEqual(presets["768p"]["values"]["21:9"], "1792x768")
            self.assertEqual(presets["768p"]["values"]["auto"], "auto_768p")
            self.assertIn("native trained resolution", presets["768p"]["hint"])
            self.assertTrue(presets["1080p"]["experimental"])
            self.assertEqual(presets["1080p"]["label"], "1080p")
            self.assertEqual(presets["1080p"]["values"]["16:9"], "1920x1088")
            self.assertEqual(presets["1080p"]["values"]["21:9"], "2528x1088")
            self.assertEqual(presets["1080p"]["values"]["9:16"], "1088x1920")
            self.assertEqual(presets["1080p"]["values"]["4:3"], "1440x1088")
            self.assertEqual(presets["1080p"]["values"]["3:4"], "1088x1440")

    def test_source_bound_settings_keep_exact_duration_and_finish_canvas(self):
        for model_type in ("viggle_remake_edit", "viggle_remake_swap", "minimax_h3_regenerate_ic"):
            with self.subTest(model_type=model_type):
                model_def = self.handler.query_model_def(model_type, {})
                settings = {"video_length": 99, "resolution": "2560x1440"}
                self.handler.fix_settings(model_type, 2.58, model_def, settings)
                self.assertEqual(settings, {"video_length": 99, "resolution": "2560x1440"})

    def test_old_generic_resolutions_snap_without_changing_orientation(self):
        normalize = _load_source_function(
            _HANDLER_PATH,
            "_normalize_h3_resolution",
            include_private_assignments=True,
        )
        self.assertEqual(normalize("1280x720"), "1280x704")
        self.assertEqual(normalize("1280x704"), "1280x704")
        self.assertEqual(normalize("1792x768"), "1792x768")
        self.assertEqual(normalize("720x1280"), "704x1280")
        self.assertEqual(normalize("704x1280"), "704x1280")
        self.assertEqual(normalize("1104x832"), "1024x768")
        self.assertEqual(normalize("832x1104"), "768x1024")
        self.assertEqual(normalize("1024x1024"), "768x768")
        self.assertEqual(normalize("1920x1088"), "1920x1088")
        self.assertEqual(normalize("1088x1920"), "1088x1920")
        self.assertEqual(normalize("auto_1080p"), "auto_1080p")
        self.assertEqual(normalize("auto_768p"), "auto_768p")
        self.assertEqual(normalize("auto_540p"), "auto_540p")
        self.assertEqual(normalize("900x1600"), "768x1344")
        self.assertEqual(normalize("not-a-size"), "864x480")

    def test_legacy_and_media_clip_lengths_snap_up_to_the_h3_lattice(self):
        helpers = _load_h3_memory_helpers()
        normalize = helpers["normalize_h3_clip_frame_count"]
        schedule = helpers["normalize_h3_clip_frame_schedule"]

        self.assertEqual(normalize(120), 124)
        self.assertEqual(normalize(124), 124)
        self.assertEqual(normalize(125), 141)
        self.assertEqual(normalize(144), 158)
        self.assertEqual(normalize(345), 345)
        self.assertEqual(normalize(360), 345)
        self.assertEqual(normalize(None), 124)
        self.assertEqual(normalize(340, maximum_frames=340), 328)
        self.assertEqual(
            schedule([120, 124, 144, "175", None]),
            [124, 124, 141, 175, 124],
        )

    def test_h3_window_recommendations_are_checkpoint_aware(self):
        helpers = _load_h3_memory_helpers()
        recommend = helpers["recommended_h3_window_frames"]
        profile = helpers["recommended_h3_window_profile"]
        apply_policy = helpers["apply_h3_window_memory_policy"]
        normalize_overlap = helpers["normalize_h3_overlap_frames"]
        pruned = {
            "architecture": "minimax_h3",
            "omni_reference": False,
            "minimax_h3_full_checkpoint": False,
        }
        full = {
            "architecture": "minimax_h3_full",
            "omni_reference": False,
            "minimax_h3_full_checkpoint": True,
        }
        self.assertEqual(normalize_overlap(1), 1)
        self.assertEqual(normalize_overlap(20), 18)
        self.assertEqual(normalize_overlap(35), 35)
        self.assertEqual(normalize_overlap(120, window_frames=124), 103)

        # Each checkpoint has its own measured peak-memory curve. Pruned
        # streams fewer weights, while Full's split projections can reduce
        # peak activation pressure at some resolutions.
        self.assertEqual(recommend(12, "1344x768", pruned), 124)
        self.assertEqual(recommend(16, "1344x768", pruned), 124)
        self.assertEqual(recommend(24, "1344x768", pruned), 243)
        self.assertEqual(recommend(32, "1344x768", pruned), 345)
        self.assertEqual(recommend(16, "1344x768", full), 124)
        self.assertEqual(recommend(24, "1344x768", full), 243)
        # The aligned 720p tier is deliberately allowed longer windows as
        # VRAM increases.  It must not collapse every consumer GPU onto the
        # same conservative five-second recommendation.
        self.assertEqual(recommend(8, "1280x704", pruned), 124)
        self.assertEqual(recommend(12, "1280x704", pruned), 124)
        self.assertEqual(recommend(16, "1280x704", pruned), 243)
        self.assertEqual(recommend(23, "1280x704", pruned), 243)
        self.assertEqual(recommend(24, "1280x704", pruned), 345)
        self.assertEqual(recommend(32, "1280x704", pruned), 345)
        # The H3-specific residency cap now leaves enough packed-sequence
        # workspace for both checkpoints to complete 345 frames on 24 GB.
        self.assertEqual(recommend(16, "1280x704", full), 243)
        self.assertEqual(recommend(24, "1280x704", full), 345)
        self.assertEqual(
            profile(8, "1344x768", pruned)["fallback_resolution"],
            "480p",
        )
        self.assertEqual(recommend(12, "1920x1088", pruned), 0)
        self.assertEqual(recommend(16, "1920x1088", pruned), 124)
        self.assertEqual(recommend(24, "1920x1088", pruned), 158)
        self.assertEqual(recommend(32, "1920x1088", pruned), 243)
        self.assertEqual(recommend(40, "1920x1088", pruned), 345)
        self.assertEqual(recommend(24, "1920x1088", full), 192)
        self.assertEqual(recommend(32, "auto_1080p", full), 192)
        self.assertEqual(recommend(12, "960x544", pruned), 243)
        self.assertEqual(recommend(16, "960x544", pruned), 345)
        self.assertEqual(recommend(8, "960x544", pruned), 124)
        self.assertEqual(recommend(8, "864x480", pruned), 243)
        self.assertEqual(recommend(12, "864x480", pruned), 345)
        self.assertEqual(recommend(8, "960x544", full), 0)
        self.assertEqual(recommend(8, "864x480", full), 124)
        self.assertEqual(recommend(12, "864x480", full), 243)
        # Recommendations use actual pixel load, so lower-pixel square/4:3
        # variants within a preset can safely use a longer window than its
        # 16:9 or 9:16 variant.
        self.assertEqual(recommend(24, "1024x768", full), 345)
        self.assertEqual(recommend(24, "1440x1088", full), 243)
        self.assertEqual(recommend(24, "1088x1920", full), 192)
        self.assertEqual(recommend(32, "1344x768", full), 345)

        # Within one checkpoint, more VRAM never shortens the recommendation,
        # and more pixels never lengthen it. Checkpoints are deliberately not
        # compared because fused versus split projections change peak shape.
        vram_samples = [8, 12, 16, 24, 32, 40, 48]
        resolutions = [
            "864x480",
            "960x544",
            "1280x704",
            "1344x768",
            "1920x1088",
        ]
        for model in (pruned, full):
            for resolution in resolutions:
                values = [recommend(vram, resolution, model) for vram in vram_samples]
                self.assertEqual(values, sorted(values))
            for vram in vram_samples:
                values = [recommend(vram, resolution, model) for resolution in resolutions]
                self.assertEqual(values, sorted(values, reverse=True))

        params = {
            "resolution": "1344x768",
            "video_length": 345,
            "sliding_window_size": 345,
        }
        adjustment = apply_policy(
            params,
            pruned,
            {"gpu_vram_gb": 12},
        )
        self.assertEqual(params["video_length"], 345)
        self.assertEqual(params["sliding_window_size"], 124)
        self.assertEqual(adjustment["effective_window_frames"], 124)
        self.assertEqual(adjustment["checkpoint"], "pruned")

        unsupported = {
            "resolution": "1920x1088",
            "video_length": 345,
            "sliding_window_size": 345,
        }
        rejection = apply_policy(
            unsupported,
            pruned,
            {"gpu_vram_gb": 12},
        )
        self.assertTrue(rejection["unsupported"])
        self.assertEqual(unsupported["sliding_window_size"], 345)
        self.assertIn("720p or lower", rejection["message"])
        self.assertIn("124-frame", rejection["message"])

        manual = dict(params, sliding_window_size=345)
        manual["sliding_window_memory_override"] = True
        self.assertIsNone(
            apply_policy(
                manual,
                pruned,
                {"gpu_vram_gb": 16},
            )
        )
        self.assertEqual(manual["sliding_window_size"], 345)

        omni = dict(params, sliding_window_size=345)
        self.assertIsNone(
            apply_policy(
                omni,
                {"omni_reference": True},
                {"gpu_vram_gb": 16},
            )
        )
        self.assertEqual(omni["sliding_window_size"], 345)

    def test_h3_omni_sequence_recomputes_native_clip_budget(self):
        helpers = _load_h3_memory_helpers()
        recommend = helpers["recommended_h3_omni_sequence_profile"]
        apply_policy = helpers["apply_h3_omni_sequence_memory_policy"]
        omni = {
            "architecture": "minimax_h3_ref2va",
            "omni_reference": True,
            "minimax_h3_full_checkpoint": False,
            "frames_minimum": 124,
            "frames_maximum": 345,
            "frames_steps": 17,
            "omni_sequence_memory_policy": {
                "reference_margin_steps": 1,
            },
        }

        # Auto tracks canvas pressure and reserves one legal Ref2VA step.
        self.assertEqual(recommend(24, "960x544", omni)["frames"], 328)
        self.assertEqual(recommend(24, "1280x704", omni)["frames"], 328)
        self.assertEqual(recommend(24, "1920x1088", omni)["frames"], 141)

        full_omni = dict(
            omni,
            architecture="minimax_h3_ref2va_full",
            minimax_h3_full_checkpoint=True,
        )
        self.assertEqual(
            recommend(24, "1920x1088", full_omni)["frames"],
            175,
        )

        params = {
            "resolution": "1280x704",
            "video_length": 960,
            "minimax_h3_sequence_clip_frames": 345,
        }
        adjustment = apply_policy(params, omni, {"gpu_vram_gb": 24})
        self.assertEqual(params["video_length"], 960)
        self.assertEqual(params["minimax_h3_sequence_clip_frames"], 328)
        self.assertEqual(adjustment["effective_clip_frames"], 328)
        self.assertEqual(adjustment["reference_margin_frames"], 17)

        manual = dict(
            params,
            minimax_h3_sequence_clip_frames=345,
            minimax_h3_sequence_memory_override=True,
        )
        manual_adjustment = apply_policy(
            manual,
            omni,
            {"gpu_vram_gb": 24},
        )
        self.assertEqual(manual["minimax_h3_sequence_clip_frames"], 345)
        self.assertTrue(manual_adjustment["manual_override"])

        unsupported = {
            "resolution": "1920x1088",
            "video_length": 960,
        }
        rejection = apply_policy(
            unsupported,
            omni,
            {"gpu_vram_gb": 12},
        )
        self.assertTrue(rejection["unsupported"])
        self.assertIn("Sequence Window Length", rejection["message"])

    def test_h3_native_omni_one_shot_uses_the_base_pass_budget(self):
        helpers = _load_h3_memory_helpers()
        apply_policy = helpers["apply_h3_native_omni_memory_policy"]
        pruned = {
            "architecture": "minimax_h3_ref2va",
            "omni_reference": True,
            "minimax_h3_full_checkpoint": False,
        }
        full = {
            "architecture": "minimax_h3_ref2va_full",
            "omni_reference": True,
            "minimax_h3_full_checkpoint": True,
        }

        params = {
            "resolution": "1920x1088",
            "video_length": 345,
            # Auto's 24 GB / 1080p recommendation. A larger matching window
            # is an intentional native-pass override, tested below.
            "sliding_window_size": 158,
        }
        adjustment = apply_policy(params, pruned, {"gpu_vram_gb": 24})
        self.assertEqual(params["video_length"], 158)
        self.assertEqual(params["sliding_window_size"], 158)
        self.assertEqual(adjustment["effective_frames"], 158)

        # Issue #64: v1.7.0-v1.7.2 could lose the explicit override boolean
        # while leaving the selected native Duration and Window Length in
        # sync. That request must not be silently shortened to 124 frames.
        legacy_manual = {
            "resolution": "704x1280",
            "video_length": 359,
            "sliding_window_size": 345,
        }
        self.assertIsNone(
            apply_policy(legacy_manual, pruned, {"gpu_vram_gb": 12})
        )
        self.assertEqual(legacy_manual["video_length"], 359)
        self.assertEqual(legacy_manual["sliding_window_size"], 345)
        self.assertTrue(legacy_manual["sliding_window_memory_override"])
        self.assertEqual(
            helpers["normalize_h3_clip_frame_count"](
                legacy_manual["video_length"]
            ),
            345,
        )

        legacy_ten_seconds = {
            "resolution": "704x1280",
            "video_length": 240,
            "sliding_window_size": 240,
        }
        self.assertIsNone(
            apply_policy(legacy_ten_seconds, pruned, {"gpu_vram_gb": 12})
        )
        self.assertEqual(legacy_ten_seconds["video_length"], 240)
        self.assertTrue(
            legacy_ten_seconds["sliding_window_memory_override"]
        )

        safe = {
            "resolution": "1920x1088",
            "video_length": 141,
        }
        self.assertIsNone(apply_policy(safe, pruned, {"gpu_vram_gb": 24}))
        self.assertEqual(safe["video_length"], 141)

        sequence = {
            "resolution": "1920x1088",
            "video_length": 960,
            "minimax_h3_reference_sequence": True,
        }
        self.assertIsNone(
            apply_policy(sequence, pruned, {"gpu_vram_gb": 24})
        )
        self.assertEqual(sequence["video_length"], 960)

        unsupported = {
            "resolution": "1920x1088",
            "video_length": 124,
        }
        rejection = apply_policy(unsupported, full, {"gpu_vram_gb": 16})
        self.assertTrue(rejection["unsupported"])
        self.assertIn("Multi-window sequence", rejection["message"])

        launch = _read(_LAUNCH_PATH)
        duration_slider = _read(_DURATION_SLIDER_PATH)
        self.assertIn("apply_h3_native_omni_memory_policy", launch)
        self.assertIn("VRAM-aware default", duration_slider)
        self.assertIn("manually raise the native pass", duration_slider)

    def test_native_omni_memory_policy_without_gpu_preserves_auto_requests(self):
        apply_policy = _load_h3_memory_helpers()[
            "apply_h3_native_omni_memory_policy"
        ]
        model_def = {
            "architecture": "minimax_h3_ref2va",
            "omni_reference": True,
        }
        request = {
            "resolution": "704x1280",
            "video_length": 345,
            "sliding_window_size": 158,
        }
        before = dict(request)

        self.assertIsNone(
            apply_policy(request, model_def, {"gpu_vram_gb": 0})
        )
        self.assertEqual(request, before)

        pika_request = {
            **request,
            "minimax_h3_reference_sequence": False,
        }
        pika_before = dict(pika_request)
        pika_model_def = {**model_def, "minimax_h3_pika_flex": True}
        self.assertIsNone(
            apply_policy(pika_request, pika_model_def, {"gpu_vram_gb": 0})
        )
        self.assertEqual(pika_request, pika_before)

    def test_full_h3_preflight_recommends_pruned_turbo_without_blocking(self):
        preflight = _load_h3_memory_helpers()["h3_runtime_preflight"]
        full_first_last = {
            "architecture": "minimax_h3_full",
            "omni_reference": False,
            "minimax_h3_full_checkpoint": True,
        }
        full_omni = {
            "architecture": "minimax_h3_ref2va_full",
            "omni_reference": True,
            "minimax_h3_full_checkpoint": True,
        }
        pruned = {
            "architecture": "minimax_h3",
            "omni_reference": False,
            "minimax_h3_full_checkpoint": False,
        }

        warning = preflight(
            full_first_last,
            {"supports_triton": False, "ram_gb": 32},
        )
        self.assertEqual(warning["level"], "warning")
        self.assertFalse(warning["blocking"])
        self.assertTrue(warning["recommended_turbo"])
        self.assertEqual(warning["recommended_model_type"], "minimax_h3")
        self.assertEqual(
            {reason["code"] for reason in warning["reasons"]},
            {"triton_unavailable", "system_ram_low"},
        )
        self.assertIn("54 GB", warning["message"])
        self.assertEqual(
            preflight(
                full_omni,
                {"supports_triton": False, "ram_gb": 128},
            )["recommended_model_type"],
            "minimax_h3_ref2va",
        )
        self.assertIsNone(
            preflight(
                full_first_last,
                {"supports_triton": True, "ram_gb": 128},
            )
        )
        self.assertIsNone(
            preflight(pruned, {"supports_triton": False, "ram_gb": 16})
        )

    def test_h3_continuation_windows_never_expand_past_the_safe_cap(self):
        tree = ast.parse(_read(_WGP_PATH), filename=str(_WGP_PATH))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "compute_next_sliding_window_length"
        )
        namespace = {
            "align_model_frame_count": lambda frames, _model_def, **_kwargs: max(
                124,
                ((int(frames) - 5 + 16) // 17) * 17 + 5,
            )
        }
        module = ast.Module(body=[function], type_ignores=[])
        exec(
            compile(ast.fix_missing_locations(module), str(_WGP_PATH), "exec"),
            namespace,
        )
        size_next = namespace["compute_next_sliding_window_length"]
        model_def = {"sliding_window_exact_total_frames": True}
        # After a 124-frame first pass, H3 has 221 output frames left plus
        # its 18-frame continuation overlap. The next pass must still remain
        # at the selected 124-frame safe cap.
        self.assertEqual(size_next(239, 124, 17, model_def), 124)
        self.assertEqual(size_next(99, 124, 17, model_def), 124)

    def test_planned_seamless_frames_fit_one_pass_without_padding_the_result(self):
        normalize = _load_h3_memory_helpers()["normalize_h3_window_geometry"]
        timeline = {
            "video_length": 248, "sliding_window_size": 345,
            "minimax_h3_multi_window": True, "h3_window_prompts": ["Opening scene."],
        }
        normalize(timeline, {"frames_maximum": 345})
        self.assertEqual(timeline["video_length"], 248)
        self.assertEqual(timeline["sliding_window_size"], 345)

    def test_h3_single_prompt_is_paced_and_dialogue_partitioned_per_window(self):
        pace = _load_h3_memory_helpers()["pace_h3_sliding_window_prompt"]
        prompt = (
            "A three-part action unfolds. "
            "<d>[English] Opening line.</d> "
            "<d>[English] Middle line.</d> "
            "<d>[English] Final line.</d>"
        )
        first = pace(
            prompt,
            1,
            3,
            fps=24,
            current_video_length=124,
            requested_frames_to_generate=345,
            num_frames_generated=0,
            reuse_frames=18,
        )
        middle = pace(
            prompt,
            2,
            3,
            fps=24,
            current_video_length=124,
            requested_frames_to_generate=345,
            num_frames_generated=124,
            reuse_frames=18,
        )
        final = pace(
            prompt,
            3,
            3,
            fps=24,
            current_video_length=124,
            requested_frames_to_generate=345,
            num_frames_generated=230,
            reuse_frames=18,
        )
        self.assertIn("continuation window 1 of 3", first)
        self.assertIn("Opening line", first)
        self.assertNotIn("Middle line", first)
        self.assertIn("Middle line", middle)
        self.assertNotIn("Opening line", middle)
        self.assertIn("Final line", final)
        self.assertNotIn("Middle line", final)

        self.assertEqual(
            self.handler.custom_prompt_preprocess(
                prompt,
                window_no=1,
                total_windows=2,
                prompts=["explicit first", "explicit second"],
                model_def={"omni_reference": False},
            ),
            prompt,
        )

    def test_h3_video_extend_enforces_same_shot_boundary_continuity(self):
        original = "The Hulk transforms into Bruce Banner."
        extended = self.handler.custom_prompt_preprocess(
            original,
            window_no=1,
            total_windows=1,
            prompts=[original],
            model_def={"omni_reference": False},
            video_source="source.mp4",
            image_prompt_type="V",
        )
        self.assertIn("SOURCE-VIDEO CONTINUATION CONTRACT", extended)
        self.assertIn("same uninterrupted take", extended)
        self.assertIn("Do not cut", extended)
        self.assertIn(original, extended)

        later_window = self.handler.custom_prompt_preprocess(
            original,
            window_no=2,
            total_windows=2,
            prompts=["first", "second"],
            model_def={"omni_reference": False},
            video_source="source.mp4",
            image_prompt_type="V",
        )
        self.assertEqual(later_window, original)

        ordinary_i2v = self.handler.custom_prompt_preprocess(
            original,
            window_no=1,
            total_windows=1,
            prompts=[original],
            model_def={"omni_reference": False},
            video_source=None,
            image_prompt_type="S",
        )
        self.assertEqual(ordinary_i2v, original)

    def test_conditioner_namespaces_cover_wangp_int8_bf16_and_gguf(self):
        normalize = _load_source_function(
            _MAIN_PATH,
            "_normalize_conditioner_checkpoint_namespaces",
        )
        state, quantization, tied = normalize(
            {
                "language_model.embed_tokens.weight": "embedding",
                "language_model.layers.0.self_attn.q_proj.weight._data": "q",
                "visual.patch_embed.proj.weight": "vision",
                "model.layers.1.mlp.up_proj.weight": "already-normalized",
            },
            {"language_model.layers.0.self_attn.q_proj": "int8"},
            {"language_model.embed_tokens.weight": "language_model.lm_head.weight"},
        )
        self.assertEqual(state["model.embed_tokens.weight"], "embedding")
        self.assertEqual(
            state["model.layers.0.self_attn.q_proj.weight._data"],
            "q",
        )
        self.assertEqual(state["visual.patch_embed.proj.weight"], "vision")
        self.assertEqual(
            state["model.layers.1.mlp.up_proj.weight"],
            "already-normalized",
        )
        self.assertIn("model.layers.0.self_attn.q_proj", quantization)
        self.assertEqual(
            tied["model.embed_tokens.weight"],
            "model.lm_head.weight",
        )

    def test_conditioner_namespaces_normalize_wrapped_qwen_aliases_together(self):
        normalize = _load_source_function(
            _MAIN_PATH,
            "_normalize_conditioner_checkpoint_namespaces",
        )
        state, quantization, tied = normalize(
            {
                "model.language_model.embed_tokens.weight": "same embedding",
                "model.embed_tokens.weight": "same embedding",
                "model.visual.patch_embed.proj.weight": "vision",
                "text_encoder.model.language_model.layers.0.weight": "wrapped",
                "text_encoder.model.visual.proj.weight": "wrapped vision",
                "model.layers.1.mlp.up_proj.weight": "canonical",
            },
            {
                "model.language_model.layers.0.self_attn.q_proj": {"weights": "int8", "activations": None},
                "text_encoder.language_model.layers.0.self_attn.q_proj": {"weights": "int8", "activations": None},
            },
            {
                "model.language_model.embed_tokens.weight": [
                    "model.language_model.lm_head.weight"
                ],
                "text_encoder.language_model.embed_tokens.weight": [
                    "language_model.lm_head.weight"
                ],
            },
        )

        self.assertEqual(state["model.embed_tokens.weight"], "same embedding")
        self.assertEqual(state["visual.patch_embed.proj.weight"], "vision")
        self.assertEqual(
            state["model.layers.0.weight"],
            "wrapped",
        )
        self.assertEqual(state["visual.proj.weight"], "wrapped vision")
        self.assertEqual(state["model.layers.1.mlp.up_proj.weight"], "canonical")
        self.assertEqual(len(state), 5)
        self.assertEqual(
            quantization,
            {"model.layers.0.self_attn.q_proj": {"weights": "int8", "activations": None}},
        )
        self.assertEqual(
            tied,
            {
                "model.embed_tokens.weight": ["model.lm_head.weight"],
            },
        )

    def test_conditioner_namespace_collisions_raise_without_comparing_tensors(self):
        normalize = _load_source_function(
            _MAIN_PATH,
            "_normalize_conditioner_checkpoint_namespaces",
        )

        class TensorLike:
            def __eq__(self, other):
                raise AssertionError("collision handling compared tensor contents")

        with self.assertRaisesRegex(ValueError, "state_dict.*model.weight"):
            normalize(
                {
                    "model.language_model.weight": TensorLike(),
                    "model.weight": TensorLike(),
                }
            )

        with self.assertRaisesRegex(ValueError, "quantization_map"):
            normalize(
                {},
                {
                    "model.language_model.proj": "int8",
                    "model.proj": "fp8",
                },
            )

        with self.assertRaisesRegex(ValueError, "tied_weights_map"):
            normalize(
                {},
                None,
                {
                    "model.language_model.embed_tokens.weight": [
                        "model.language_model.lm_head.weight"
                    ],
                    "model.embed_tokens.weight": ["model.output.weight"],
                },
            )

    def test_h3_resolution_and_encoder_capabilities_reach_the_ui_and_backend(self):
        launch = _read(_LAUNCH_PATH)
        wgp = _read(_WGP_PATH)
        store = _read(_STORE_PATH)
        presets = _read(_RESOLUTION_PRESETS_PATH)
        director = _read(_DIRECTOR_CHAT_PATH)
        aspects = _read(_ASPECT_RATIO_GRID_PATH)
        self.assertIn("_recommended_minimax_h3_encoder", launch)
        self.assertIn('"recommended": key == _h3_encoder_default', launch)
        self.assertIn('"resolution_presets": md.get("resolution_presets")', launch)
        self.assertIn("elif minimax_h3_references:", wgp)
        self.assertIn("_h3_auto_budgets", wgp)
        self.assertIn("_h3_auto_fallbacks", wgp)
        self.assertIn("resolveResolution(state.modelOptions, preset, ratio)", store)
        self.assertIn("findResolutionSelection(res, get().modelOptions)", store)
        self.assertIn("modelOptions?.resolution_preset_order", presets)
        self.assertNotIn("value !== '768p'", director)
        self.assertIn("supportsUltraWide", aspects)
        self.assertIn("supportsUltraWide", director)
        self.assertIn("modelOptions?.supports_auto_aspect", aspects)

    def test_full_33b_defaults_are_pinned_and_keep_existing_ids_as_pruned_aliases(self):
        fl2va = json.loads(_FULL_DEFAULT_PATH.read_text(encoding="utf-8"))
        ref2va = json.loads(_REF2VA_FULL_DEFAULT_PATH.read_text(encoding="utf-8"))
        for defaults, architecture, filename in (
            (fl2va, "minimax_h3_full", "MiniMax-H3-FL2VA_int8_convrot.safetensors"),
            (ref2va, "minimax_h3_ref2va_full", "MiniMax-H3-Ref2VA_int8_convrot.safetensors"),
        ):
            model = defaults["model"]
            self.assertEqual(model["architecture"], architecture)
            self.assertEqual(model["minimax_h3_qkv_layout"], "interleaved")
            self.assertTrue(any(filename in url for url in model["URLs"]))
            self.assertTrue(
                all("fec7846aef352e58a1cfb699455e3d104281e68b" in url for url in model["URLs"])
            )
        self.assertEqual(
            json.loads(_DEFAULT_PATH.read_text(encoding="utf-8"))["model"]["architecture"],
            "minimax_h3",
        )
        self.assertEqual(
            json.loads(_REF2VA_DEFAULT_PATH.read_text(encoding="utf-8"))["model"]["architecture"],
            "minimax_h3_ref2va",
        )

    def test_ref2va_default_and_handler_contract_are_separate_from_fl2va(self):
        defaults = json.loads(_REF2VA_DEFAULT_PATH.read_text(encoding="utf-8"))
        model = defaults["model"]
        self.assertEqual(model["architecture"], "minimax_h3_ref2va")
        self.assertEqual(
            [os.path.basename(url) for url in model["URLs"]],
            [
                "MiniMax-H3-Ref2VA-pruned_rank8_bf16.safetensors",
                "MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors",
                "minimax_h3_ref2va_pruned_fp8_scaled.safetensors",
            ],
        )
        self.assertTrue(
            all(
                "fec7846aef352e58a1cfb699455e3d104281e68b" in url
                for url in model["URLs"][:2]
            )
        )
        self.assertIn("0543966fbdce5ba05709a8f2031c94bdba629b4a", model["URLs"][2])
        self.assertEqual(defaults["minimax_h3_references"], [])
        self.assertEqual(defaults["minimax_h3_reference_detail"], "match")

        model_def = self.handler.query_model_def("minimax_h3_ref2va", {})
        self.assertTrue(model_def["omni_reference"])
        self.assertTrue(model_def["supports_reference_audio"])
        self.assertTrue(model_def["t2v_class"])
        self.assertFalse(model_def["i2v_class"])
        self.assertFalse(model_def["end_frames_always_enabled"])
        self.assertEqual(
            model_def["compatible_model_paths"][
                "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
            ],
            ["MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors"],
        )
        self.assertEqual(
            model_def["compatible_model_qkv_layouts"][
                "MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors"
            ],
            "interleaved",
        )
        self.assertEqual(
            model_def["compatible_model_paths"][
                "MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors"
            ],
            ["minimax_h3_ref2va_pruned_fp8_scaled.safetensors"],
        )
        self.assertEqual(
            model_def["compatible_model_qkv_layouts"][
                "MiniMax-H3-Ref2VA-pruned_rank8_bf16.safetensors"
            ],
            "interleaved",
        )
        self.assertTrue(model_def["sliding_window"])
        self.assertTrue(model_def["video_continuation"])
        self.assertTrue(model_def["sliding_window_exact_total_frames"])
        self.assertTrue(model_def["sliding_window_audio_history"])
        self.assertNotIn("infer_audio_prompt_from_guide", model_def)
        self.assertEqual(model_def["image_prompt_types_allowed"], "")
        self.assertEqual(
            model_def["omni_reference_limits"],
            {"image": 9, "video": 3, "audio": 3, "total": 12},
        )
        self.assertEqual(model_def["omni_reference_detail_default"], "match")
        self.assertEqual(model_def["director_video_strategy"], "omni_reference")
        self.assertEqual(
            model_def["director_shot_image_support"],
            "direct_references",
        )
        self.assertEqual(model_def["director_audio_input_mode"], "reference_manifest")
        self.assertFalse(model_def["director_endpoint_continuity"])
        self.assertEqual(model_def["director_memory_policy"]["checkpoint"], "pruned")
        self.assertNotIn("sliding_window_memory_policy", model_def)
        self.assertEqual(
            model_def["omni_sequence_memory_policy"]["checkpoint"],
            "pruned",
        )
        self.assertEqual(
            model_def["omni_sequence_memory_policy"]["reference_margin_steps"],
            1,
        )
        self.assertEqual(
            model_def["sliding_window_defaults"]["overlap_default"],
            18,
        )
        self.assertIn("OMNI REFERENCES", model_def["selector_help"])
        self.assertIn("audio references", model_def["selector_help"])

    def test_ref2va_long_duration_requires_reference_sequence(self):
        inserted = False
        if str(_APP) not in sys.path:
            sys.path.insert(0, str(_APP))
            inserted = True
        try:
            from models.minimax_h3.minimax_h3_handler import (
                family_handler as runtime_handler,
            )
            model_def = runtime_handler.query_model_def("minimax_h3_ref2va", {})
        finally:
            if inserted:
                sys.path.remove(str(_APP))
        ordinary = {
            "video_length": 720,
            "sliding_window_size": 345,
            "sliding_window_overlap": 18,
            "resolution": "864x480",
        }
        self.assertIsNone(
            runtime_handler.validate_generative_settings(
                "minimax_h3_ref2va",
                model_def,
                ordinary,
            )
        )
        self.assertEqual(ordinary["video_length"], 345)
        self.assertEqual(ordinary["sliding_window_size"], 345)

        sequence = {
            **ordinary,
            "video_length": 720,
            "minimax_h3_reference_sequence": True,
        }
        self.assertIsNone(
            runtime_handler.validate_generative_settings(
                "minimax_h3_ref2va",
                model_def,
                sequence,
            )
        )
        self.assertEqual(sequence["video_length"], 720)
        self.assertEqual(sequence["sliding_window_size"], 345)
        self.assertEqual(sequence["sliding_window_overlap"], 18)

        from services.h3_sequence_planner import compute_h3_native_sequence_windows

        two_window_sequence = {**sequence, "video_length": 230, "sliding_window_size": 124}
        fix_settings = _load_source_function(_APP / "wgp.py", "fix_settings")
        fix_settings.__globals__.update({
            "get_model_def": lambda _model: model_def,
            "get_base_model_type": lambda _model: "minimax_h3_ref2va",
            "get_model_handler": lambda _model: runtime_handler,
            "any_audio_track": lambda _model: False,
            "del_in_sequence": lambda value, _letters: value,
        })
        # Live submissions are stamped before preset migration. Existing
        # versionless presets still need the original migration path.
        stamp = _load_source_function(_LAUNCH_PATH, "_stamp_live_generation_settings_version")
        stamp.__globals__["wgp"] = types.SimpleNamespace(settings_version=2.58)
        stamp(two_window_sequence)
        fix_settings("minimax_h3_ref2va", two_window_sequence)
        self.assertEqual(two_window_sequence["video_length"], 230)
        self.assertIsNone(runtime_handler.validate_generative_settings(
            "minimax_h3_ref2va", model_def, two_window_sequence,
        ))
        self.assertEqual(two_window_sequence["video_length"], 230)
        windows = compute_h3_native_sequence_windows(
            two_window_sequence["video_length"],
            window_frames=two_window_sequence["sliding_window_size"],
            overlap_frames=two_window_sequence["sliding_window_overlap"],
        )
        self.assertEqual([(window["start_frame"], window["end_frame"]) for window in windows], [(0, 124), (124, 230)])

    def test_first_last_multi_window_toggle_enforces_one_native_pass(self):
        inserted = False
        if str(_APP) not in sys.path:
            sys.path.insert(0, str(_APP))
            inserted = True
        try:
            from models.minimax_h3.minimax_h3_handler import (
                family_handler as runtime_handler,
            )
            model_def = runtime_handler.query_model_def("minimax_h3", {})
        finally:
            if inserted:
                sys.path.remove(str(_APP))
        request = {
            "video_length": 720,
            "sliding_window_size": 243,
            "sliding_window_overlap": 18,
            "resolution": "864x480",
            "minimax_h3_multi_window": False,
        }
        self.assertIsNone(
            runtime_handler.validate_generative_settings(
                "minimax_h3",
                model_def,
                request,
            )
        )
        self.assertEqual(request["video_length"], 243)
        self.assertEqual(request["sliding_window_size"], 243)

        # First / Last now opens as one native pass. An older preset without
        # the new checkbox field must therefore behave exactly like False;
        # only an explicit True opts into a long sliding-window timeline.
        legacy_request = {
            "video_length": 720,
            "sliding_window_size": 243,
            "sliding_window_overlap": 18,
            "resolution": "864x480",
        }
        self.assertIsNone(
            runtime_handler.validate_generative_settings(
                "minimax_h3",
                model_def,
                legacy_request,
            )
        )
        self.assertEqual(legacy_request["video_length"], 243)

    def test_native_omni_manual_window_override_is_not_silently_capped(self):
        helpers = _load_h3_memory_helpers()
        apply_policy = helpers["apply_h3_native_omni_memory_policy"]
        model_def = self.handler.query_model_def("minimax_h3_ref2va", {})
        request = {
            "resolution": "1920x1088",
            "video_length": 345,
            "sliding_window_size": 345,
            "sliding_window_memory_override": True,
        }
        self.assertIsNone(apply_policy(request, model_def, {"gpu_vram_gb": 24}))
        self.assertEqual(request["video_length"], 345)
        self.assertEqual(request["sliding_window_size"], 345)

    def test_ref2va_manual_sequence_bypasses_the_llm_planner(self):
        launch = _read(_LAUNCH_PATH)
        store = _read(_STORE_PATH)
        prompt_input = _read(_PROMPT_INPUT_PATH)
        multi_window_controls = _read(_H3_MULTI_WINDOW_CONTROLS_PATH)
        wgp = _read(_WGP_PATH)

        self.assertIn("minimax_h3_sequence_prompt_mode", multi_window_controls)
        self.assertIn("Manual - one per line", multi_window_controls)
        self.assertIn("h3ManualSequencePrompts", store)
        self.assertIn("h3OmniSequenceWindowCount", store)
        self.assertIn("usesH3ManualSequence", prompt_input)
        self.assertIn("build_manual_h3_reference_sequence_plan", launch)
        self.assertIn("the sequence planner LLM is bypassed", launch)
        self.assertIn('minimax_h3_sequence_prompt_mode="auto"', wgp)

    def test_long_sequence_experiments_are_opt_in_and_window_local(self):
        helpers = _load_h3_memory_helpers()
        discard = helpers["resolve_h3_long_sequence_discard_frames"]
        policy = helpers["resolve_h3_long_sequence_window_policy"]

        self.assertEqual(discard({}, enabled=True), 0)
        self.assertEqual(
            discard({"h3_long_sequence_clean_tail": True}, enabled=False),
            0,
        )
        self.assertEqual(
            discard({"h3_long_sequence_clean_tail": True}, enabled=True),
            17,
        )

        default = policy(4, 18, 123, {})
        self.assertEqual(default["conditioning_frames"], 18)
        self.assertEqual(default["seed"], 123)
        self.assertFalse(default["periodic_reset"])

        fallback = policy(
            4,
            18,
            123,
            {"h3_long_sequence_single_frame_after_three": True},
        )
        self.assertEqual(fallback["conditioning_frames"], 1)
        self.assertTrue(fallback["persistent_single_frame"])

        periodic = policy(
            7,
            18,
            123,
            {"h3_long_sequence_periodic_reset": True},
        )
        self.assertEqual(periodic["conditioning_frames"], 1)
        self.assertTrue(periodic["periodic_reset"])
        self.assertEqual(
            policy(
                8,
                18,
                123,
                {"h3_long_sequence_periodic_reset": True},
            )["conditioning_frames"],
            18,
        )

        varied = policy(
            4,
            18,
            123,
            {"h3_long_sequence_vary_seed": True},
        )
        self.assertNotEqual(varied["seed"], 123)
        self.assertEqual(
            varied["seed"],
            policy(
                4,
                18,
                123,
                {"h3_long_sequence_vary_seed": True},
            )["seed"],
        )

        advanced = _read(_ADVANCED_SETTINGS_PATH)
        store = _read(_STORE_PATH)
        wgp = _read(_WGP_PATH)
        self.assertIn("H3_LONG_SEQUENCE_TESTS_VISIBLE = false", advanced)
        self.assertIn("H3_LONG_SEQUENCE_TESTS_VISIBLE\n    && isVideo", advanced)
        self.assertIn("Long-sequence tests", advanced)
        self.assertIn("Single-frame handoff after window 3", advanced)
        self.assertIn("newParams.custom_settings", store)
        self.assertIn("_h3_sequence_tensor_fingerprint", wgp)

    def test_first_last_manual_sequence_routes_one_prompt_per_window(self):
        launch = _read(_LAUNCH_PATH)
        store = _read(_STORE_PATH)
        prompt_input = _read(_PROMPT_INPUT_PATH)

        self.assertIn("h3ManualFirstLastPrompts", store)
        self.assertIn("h3SlidingWindowCount", store)
        self.assertIn("h3ManualFirstLastSequence", store)
        self.assertIn("parse_h3_manual_window_prompts", launch)
        self.assertIn("Manual First / Last sequence ready", launch)
        self.assertIn("usesH3ManualFirstLast", prompt_input)
        self.assertIn("usesH3ManualPrompts", prompt_input)

    def test_studio_load_settings_round_trips_h3_window_mode_and_optimizations(self):
        store = _read(_STORE_PATH)
        controls = _read(_H3_MULTI_WINDOW_CONTROLS_PATH)

        # New First / Last clips persist an explicit mode; existing clips infer
        # the same choice from their saved storyboard switch.
        self.assertIn("setParam('minimax_h3_sequence_prompt_mode', mode)", controls)
        self.assertIn("const restoredH3SequencePromptMode", store)
        self.assertIn("p.minimax_h3_sequence_prompt_mode === 'creative'", store)
        self.assertIn("p.minimax_h3_window_storyboard === false ? 'manual' : 'auto'", store)
        self.assertTrue(
            re.search(
                r"newParams\.minimax_h3_sequence_prompt_mode\s*=\s*isDirectorClip"
                r"\s*\?\s*'manual'\s*:\s*restoredH3SequencePromptMode",
                store,
            ),
            "Director clips retain their exact prompt; ordinary Studio clips restore their saved writer mode",
        )
        non_omni_cleanup = store.split("if (isOmniReference) {", 1)[1].split(
            "if (!isH3Model) {", 1
        )[0]
        self.assertNotIn("delete params.minimax_h3_sequence_prompt_mode", non_omni_cleanup)

        # Disabled values are as important as enabled values: they clear a
        # different clip's optimization state instead of leaking it forward.
        for field in (
            "override_attention",
            "skip_steps_cache_type",
            "skip_steps_multiplier",
            "skip_steps_start_step_perc",
            "minimax_h3_turbo_mode",
            "minimax_h3_turbo_preset",
            "minimax_h3_text_encoder",
            "sliding_window_memory_override",
            "sliding_window_discard_last_frames",
        ):
            self.assertIn(f"newParams.{field}", store, field)
        self.assertIn("const activeTurboPreset", store)
        self.assertIn("const legacyTurboEnabled", store)

    def test_shared_h3_window_ui_and_durable_overrides_are_wired(self):
        controls = _read(_H3_MULTI_WINDOW_CONTROLS_PATH)
        output_controls = _read(_ROOT / "ui/src/components/Sidebar/OutputFormatControls.tsx")
        advanced = _read(_ADVANCED_SETTINGS_PATH)
        duration = _read(_DURATION_SLIDER_PATH)
        store = _read(_STORE_PATH)
        launch = _read(_LAUNCH_PATH)
        client = _read(_ROOT / "ui" / "src" / "api" / "client.ts")

        self.assertIn("Long sequence", controls)
        self.assertIn("automatic", controls)
        self.assertNotIn("setEnabled", controls)
        self.assertIn("Prompt writing", controls)
        self.assertIn("AI - Faithful", controls)
        self.assertIn("AI - Creative story + dialogue", controls)
        self.assertIn("minimax_h3_multi_window", controls)
        self.assertIn("minimax_h3_reference_sequence", controls)
        self.assertIn("Window prompts", controls)
        self.assertIn('<H3MultiWindowControls section="continuity"/>', output_controls)
        self.assertNotIn("Plan Prompt Across Windows", advanced)
        self.assertIn("Window Length", duration)
        self.assertIn("h3RecommendationLabel(windowRecommendation.basis)", duration)
        self.assertIn("saveH3WindowOverride", duration)
        self.assertIn("h3MaximumFrames(modelOptions, extendedDuration) ?? 345", duration)
        self.assertIn("h3WindowOverrideKey", store)
        self.assertIn("api.fetchH3WindowOverrides()", store)
        self.assertIn('@api.get("/api/v1/h3-window-overrides")', launch)
        self.assertIn('@api.put("/api/v1/h3-window-overrides")', launch)
        self.assertIn("updateH3WindowOverrides", client)

    def test_legacy_deferred_enhancement_still_waits_for_generation_slot(self):
        # Studio now enhances only on an explicit click (browser coverage in
        # tests/ui/studio_enhancement.cjs). Previously saved/API jobs retain
        # their deferred worker contract.
        launch = _read(_LAUNCH_PATH)
        activity = _read(_PROMPT_ACTIVITY_PATH)
        queue = _read(_GLOBAL_QUEUE_PATH)
        gallery = _read(_MAIN_CONTENT_PATH)
        self.assertIn("PROMPT_ENHANCEMENT_ACTIVITY", activity)
        self.assertIn("Enhancing prompt with AI...", activity)
        self.assertIn("isEnhancing ? [PROMPT_ENHANCEMENT_ACTIVITY", queue)
        self.assertIn("Studio · AI planning", queue)
        self.assertIn("!isPromptPlanning &&", queue)
        self.assertIn("isEnhancing ? [PROMPT_ENHANCEMENT_ACTIVITY", gallery)
        self.assertIn("Planning with AI...", gallery)
        self.assertIn("j.kind === 'prompt_enhancement' ? undefined", gallery)
        self.assertIn("async def _llm_enhance_prompt_payload(body: dict):", launch)
        self.assertIn("def _apply_deferred_prompt_enhancement", launch)
        worker_start = launch.index("def _run_generation(")
        worker = launch[worker_start:]
        self.assertLess(
            worker.index("generation_slot(_gen_lock, job)"),
            worker.index("_apply_deferred_prompt_enhancement(job, raw_params)"),
        )
        self.assertLess(
            worker.index("_apply_deferred_prompt_enhancement(job, raw_params)"),
            worker.index("_apply_per_job_coefficient(job, defer_h3_residency_reload=True)"),
        )

    def test_automatic_multi_window_planners_share_the_generation_lock(self):
        detector = _load_source_function(
            _LAUNCH_PATH,
            "_generation_request_uses_serial_auto_planner",
        )
        model_defs = {
            "h3_fl": {
                "architecture": "minimax_h3",
                "omni_reference": False,
            },
            "h3_omni": {
                "architecture": "minimax_h3",
                "omni_reference": True,
            },
            "ltx": {
                "architecture": "ltx2",
                "multi_window_sequence_controls": True,
            },
        }
        detector.__globals__["wgp"] = types.SimpleNamespace(
            get_model_def=lambda model_type: model_defs.get(model_type)
        )

        self.assertTrue(detector({
            "model_type": "h3_fl",
            "minimax_h3_multi_window": True,
            "minimax_h3_window_storyboard": True,
        }))
        self.assertFalse(detector({
            "model_type": "h3_fl",
            "minimax_h3_multi_window": True,
            "minimax_h3_window_storyboard": False,
        }))
        self.assertTrue(detector({
            "model_type": "h3_omni",
            "minimax_h3_reference_sequence": True,
            "minimax_h3_sequence_prompt_mode": "auto",
        }))
        self.assertTrue(detector({
            "model_type": "h3_omni",
            "minimax_h3_reference_sequence": True,
            "minimax_h3_sequence_prompt_mode": "creative",
        }))
        self.assertFalse(detector({
            "model_type": "h3_omni",
            "minimax_h3_reference_sequence": True,
            "minimax_h3_sequence_prompt_mode": "manual",
        }))
        self.assertTrue(detector({
            "model_type": "ltx",
            "ltx_multi_window": True,
            "ltx_window_prompt_mode": "auto",
        }))
        self.assertTrue(detector({
            "model_type": "ltx",
            "ltx_multi_window": True,
            "ltx_window_prompt_mode": "creative",
        }))
        self.assertFalse(detector({
            "model_type": "ltx",
            "ltx_multi_window": True,
            "ltx_window_prompt_mode": "manual",
        }))

        launch = _read(_LAUNCH_PATH)
        endpoint = launch[
            launch.index('@api.post("/api/v1/generate")'):
            launch.index('@api.post("/api/v1/retake")')
        ]
        self.assertIn(
            "return _enqueue_deferred_generation_preparation(body)",
            endpoint,
        )
        worker_node = next(node for node in ast.parse(launch).body
                           if isinstance(node, ast.FunctionDef) and node.name == "_run_generation")
        worker = ast.get_source_segment(launch, worker_node)
        self.assertLess(
            worker.index("generation_slot(_gen_lock, job)"),
            worker.index("_apply_deferred_generation_preparation(job)"),
        )
        self.assertIn("nullcontext(True) if _slot_owned else generation_slot", worker)
        self.assertIn(
            "_prepare_generation_submission(request_body, prepare_only=True)",
            launch,
        )
        self.assertIn("Planning window prompts with AI…", launch)
        self.assertIn('"h3_window_plan": j.get("h3_window_plan")', launch)

        store = _read(_STORE_PATH)
        self.assertIn(
            "A generation is already using or waiting for the GPU.",
            store,
        )
        self.assertIn(
            "h3WindowPlan: status.h3_window_plan ?? j.h3WindowPlan ?? null",
            store,
        )

    def test_deferred_multi_window_preparation_replaces_frozen_params(self):
        apply_deferred = _load_source_function(
            _LAUNCH_PATH,
            "_apply_deferred_generation_preparation",
        )
        captured = {}
        updates = []

        async def fake_prepare(body, *, prepare_only=False):
            from services.studio_enhancement import fidelity_retry_limit
            self.assertEqual(fidelity_retry_limit(), 3)
            captured.update(body)
            captured["prepare_only"] = prepare_only
            return {
                "params": {
                    "model_type": "minimax_h3_ref2va",
                    "prompt": "Window one\nWindow two",
                    "h3_window_plan": {"signature": "planned"},
                },
                "workspace": "Test",
                "out_dir": "outputs/Test",
                "h3_window_plan": {"signature": "planned"},
                "ltx_window_plan": None,
            }

        def fake_update(job, **fields):
            updates.append(fields)
            job.update(fields)
            return True

        fake_llm = types.SimpleNamespace(
            is_loaded=lambda: True,
            get_status=lambda: {"provider": "local"},
            unload_model=mock.Mock(),
        )
        services_module = types.ModuleType("services")
        services_module.llm_service = fake_llm
        from services import studio_enhancement
        apply_deferred.__globals__.update({
            "asyncio": asyncio,
            "_prepare_generation_submission": fake_prepare,
            "update_job": fake_update,
            "enhancement_context": studio_enhancement.enhancement_context,
            "_enhancement_settings_snapshot": lambda: {"enhance_fidelity_retries": 3},
            "is_cancel_requested": lambda job: False,
        })
        job = {
            "id": "planned-1",
            "status": "running",
            "workspace": "Old",
            "out_dir": "outputs/Old",
            "params": {
                "model_type": "minimax_h3_ref2va",
                "prompt": "Raw story",
                "_queue_mode": "held",
                "_deferred_generation_prepare": True,
            },
        }

        with mock.patch.dict(sys.modules, {"services": services_module,
                                          "services.studio_enhancement": studio_enhancement}):
            apply_deferred(job)

        self.assertTrue(captured["prepare_only"])
        self.assertNotIn("_deferred_generation_prepare", captured)
        self.assertEqual(job["workspace"], "Test")
        self.assertEqual(job["out_dir"], "outputs/Test")
        self.assertEqual(job["params"]["prompt"], "Window one\nWindow two")
        self.assertEqual(job["h3_window_plan"]["signature"], "planned")
        self.assertEqual(updates[0]["phase"], "Prompt planning")
        self.assertEqual(updates[-1]["message"], "Preparing…")
        fake_llm.unload_model.assert_called_once_with()

    def test_interactive_prompt_planner_refuses_to_overlap_generation(self):
        guard = _load_source_function(
            _LAUNCH_PATH,
            "_guard_interactive_llm_against_generation",
        )

        class FakeHttpError(Exception):
            def __init__(self, *, status_code, detail):
                super().__init__(detail)
                self.status_code = status_code
                self.detail = detail

        guard.__globals__.update({
            "_gen_lock": types.SimpleNamespace(locked=lambda: False),
            "_jobs": {"busy": {"status": "running"}},
            "snapshot_job": lambda job: dict(job),
            "HTTPException": FakeHttpError,
        })
        with self.assertRaises(FakeHttpError) as raised:
            guard()
        self.assertEqual(raised.exception.status_code, 409)
        self.assertIn("AI prompt planning has not started", raised.exception.detail)

        guard.__globals__["_jobs"] = {"held": {"status": "held"}}
        guard()

    def test_deferred_prompt_enhancement_updates_frozen_job_and_unloads_llm(self):
        apply_deferred = _load_source_function(
            _LAUNCH_PATH,
            "_apply_deferred_prompt_enhancement",
        )
        captured = {}
        updates = []

        enhanced_prompt = (
            "subject_definitions: <Subject 1> is Blaine.\n"
            "summary: Blaine speaks with Yoda.\n"
            "detailed_description: <Subject 1> (S1) says "
            "<d>[English] Hello.</d>"
        )

        async def fake_enhance(payload):
            captured.update(payload)
            return {"original": payload["prompt"], "enhanced": enhanced_prompt}

        fake_llm = types.SimpleNamespace(
            is_loaded=lambda: True,
            unload_model=mock.Mock(),
        )
        from services import enhance_guides

        services_module = types.ModuleType("services")
        services_module.llm_service = fake_llm
        apply_deferred.__globals__.update({
            "asyncio": asyncio,
            "_llm_enhance_prompt_payload": fake_enhance,
            "update_job": lambda job, **fields: updates.append(fields),
        })
        job = {
            "id": "queued-1",
            "params": {
                "model_type": "minimax_h3_ref2va",
                "prompt": "Raw idea",
                "multi_prompts_gen_type": 0,
                "_deferred_prompt_enhance": {
                    "prompt": "Raw idea",
                    "mode": "video",
                    "model_type": "minimax_h3_ref2va",
                    "window_count": 1,
                },
            },
        }
        raw_params = dict(job["params"])

        with mock.patch.dict(sys.modules, {"services": services_module,
                                           "services.enhance_guides": enhance_guides}):
            apply_deferred(job, raw_params)

        self.assertEqual(captured["prompt"], "Raw idea")
        self.assertNotIn("_deferred_prompt_enhance", raw_params)
        self.assertNotIn("_deferred_prompt_enhance", job["params"])
        self.assertEqual(raw_params["prompt"], enhanced_prompt)
        self.assertEqual(job["params"]["prompt"], enhanced_prompt)
        self.assertEqual(raw_params["multi_prompts_gen_type"], 2)
        self.assertEqual(job["params"]["multi_prompts_gen_type"], 2)
        self.assertEqual(raw_params["_h3_original_prompt"], "Raw idea")
        self.assertEqual(job["params"]["_h3_original_prompt"], "Raw idea")
        fake_llm.unload_model.assert_called_once_with()
        self.assertEqual(updates[0]["phase"], "Prompt enhancement")
        self.assertEqual(updates[-1]["message"], "Preparing…")

    def test_h3_selector_names_and_audio_badges_are_user_facing(self):
        expected_names = {
            _DEFAULT_PATH: "H3 First / Last — Pruned",
            _FULL_DEFAULT_PATH: "H3 First / Last — Full",
            _REF2VA_DEFAULT_PATH: "H3 Omni — Pruned",
            _REF2VA_FULL_DEFAULT_PATH: "H3 Omni — Full",
        }
        for path, expected_name in expected_names.items():
            defaults = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(defaults["model"]["name"], expected_name)

        full_fl2va = self.handler.query_model_def("minimax_h3_full", {})
        full_omni = self.handler.query_model_def("minimax_h3_ref2va_full", {})
        self.assertIn("FULL 33B", full_fl2va["selector_help"])
        self.assertEqual(
            full_fl2va["sliding_window_memory_policy"]["checkpoint"],
            "full",
        )
        self.assertIn("converts Pruned adapters", full_omni["lora_compatibility_note"])

        selector = _read(_MODEL_SELECTOR_PATH)
        self.assertIn("Audio Out", selector)
        self.assertIn("Audio In", selector)
        self.assertNotIn("badges.push('Audio')", selector)
        self.assertIn("lora_compatibility_note", _read(_LORA_SELECTOR_PATH))
        launch = _read(_LAUNCH_PATH)
        self.assertIn('"selector_help": md.get("selector_help", "")', launch)
        self.assertIn('"lora_compatibility_note": md.get("lora_compatibility_note", "")', launch)
        self.assertIn('"director_memory_policy": md.get', launch)

    def test_h3_reserves_transformer_activation_workspace(self):
        source = _read(_HANDLER_PATH)
        self.assertIn("_TRANSFORMER_WORKING_VRAM_MB = 10 * 1024", source)
        self.assertIn('"workingVRAM": {', source)
        self.assertIn('"transformer": int((model_def or {}).get("minimax_h3_transformer_working_vram_gb", 10) * 1024)', source)

    def test_h3_video_references_get_a_dedicated_memory_profile(self):
        launch = _read(_LAUNCH_PATH)
        wgp = _read(_WGP_PATH)
        transformer = _read(_TRANSFORMER_PATH)
        self.assertIn("_h3_video_reference_count", launch)
        self.assertIn("h3_reference_activation_gb", launch)
        self.assertIn("compute_h3_weight_budget", launch)
        self.assertIn("h3_weight_budget_gb", launch)
        self.assertIn("resident H3 profile will reload with packed-sequence ", launch)
        self.assertIn("activation headroom", launch)
        self.assertIn("_maestro_profile_vram_coefficient", wgp)
        self.assertIn("get_linear_split_map", transformer)
        self.assertIn("MINIMAX_H3_ACTIVATION_CHUNK_TOKENS", transformer)
        self.assertIn("from shared.attention import pay_attention", transformer)
        self.assertIn("[MiniMax H3 Perf]", _read(_MAIN_PATH))
        self.assertIn('"first_block_cache": md.get', launch)

    def test_all_auxiliary_downloads_are_revision_pinned(self):
        downloads = self.handler.query_model_files(lambda item: [item], "minimax_h3")
        self.assertEqual(len(downloads), 2)
        self.assertEqual(downloads[0]["repoId"], "Comfy-Org/MiniMax-H3")
        self.assertEqual(downloads[0]["revision"], "0543966fbdce5ba05709a8f2031c94bdba629b4a")
        self.assertEqual(downloads[0]["sourceFolderList"], ["vae"])
        self.assertIn("minimax_h3_video_vae_fp16.safetensors", downloads[0]["fileList"][0])
        self.assertIn("minimax_h3_audio_vae_fp32.safetensors", downloads[0]["fileList"][0])
        self.assertEqual(downloads[1]["repoId"], "MiniMaxAI/MiniMax-H3")
        self.assertEqual(downloads[1]["revision"], "5d9b308a59ab12e67147f191e184baf704185bd1")

    def test_maestro_registers_the_family_and_uses_its_native_frame_grid(self):
        source = _read(_WGP_PATH)
        self.assertIn('"models.minimax_h3.minimax_h3_handler"', source)
        self.assertIn("video_length = normalize_model_total_frame_count(video_length, model_def, window_size=sliding_window_size)", source)
        self.assertIn(
            "frame_num=align_model_frame_count(current_video_length, model_def, for_generation=True)",
            source,
        )
        self.assertIn('model_def.get("frames_maximum", None)', source)

    def test_studio_h3_duration_and_window_controls_are_model_aware(self):
        duration = _read(_DURATION_SLIDER_PATH)
        advanced = _read(_ADVANCED_SETTINGS_PATH)
        store = _read(_STORE_PATH)
        launch = _read(_LAUNCH_PATH)

        self.assertIn(
            "supportsSlidingWindows = modelOptions?.sliding_window === true",
            duration,
        )
        self.assertIn("modelOptions?.frames_maximum", duration)
        self.assertIn("const directOmni = isOmniReference && !omniReferenceSequence", duration)
        self.assertIn("const h3MultiWindowEnabled = isOmniReference", duration)
        self.assertIn("LONG_FORM_MAX_SECONDS", duration)
        self.assertIn("<DurationPresetControl", duration)
        self.assertIn(
            "s.params.minimax_h3_multi_window === true",
            duration,
        )
        self.assertIn("continuationFirstWindowSeconds(windowSize, overlap, fps)", duration)
        # Native duration, sequence transitions and window overrides run in
        # real React/Zustand tests (tests/ui/studio_duration.cjs).
        self.assertIn("max={isH3 ? maximumFrames : windowMaxSeconds}", duration)
        self.assertIn("value={isH3 ? currentWindowFrames : windowSize}", duration)
        self.assertIn("sliderValue / fps", duration)
        self.assertNotIn("Math.max(minDuration, windowSize)", duration)
        self.assertIn("modelOptions?.sliding_window", advanced)
        self.assertIn("if (!supportsSlidingWindows && maximumFrames != null)", store)
        self.assertIn("delete params.sliding_window_size", store)
        self.assertIn('"frames_maximum": md.get("frames_maximum")', launch)
        self.assertIn("sliding_window_memory_policy", duration)
        self.assertIn("s.params.resolution", duration)
        self.assertIn("safeWindowFrames", duration)
        self.assertIn("unsupportedAutoResolution", duration)
        self.assertIn("fallbackResolution", duration)
        self.assertIn("sliding_window_memory_override", store)
        self.assertIn("const h3DirectOmniPass = (", store)
        self.assertIn("let windowFrames = h3DirectOmniPass", store)
        self.assertIn("Reviewed window prompts", duration)
        self.assertIn('"sliding_window_memory_policy": md.get(', launch)
        self.assertIn('"omni_sequence_memory_policy": md.get(', launch)
        self.assertIn('h3_window_adjustment.get("unsupported")', launch)
        self.assertIn(
            'body.get("minimax_h3_multi_window", False) is True',
            launch,
        )

    def test_h3_defaults_and_existing_install_migrations(self):
        store = _read(_STORE_PATH)
        default_block = store.split("const DEFAULT_ENABLED_MODELS = new Set([", 1)[1].split("])\n", 1)[0]
        self.assertIn("'minimax_h3'", default_block)
        self.assertIn("'minimax_h3_full'", default_block)
        self.assertIn("'minimax_h3_ref2va'", default_block)
        self.assertIn("'minimax_h3_ref2va_fused_turbo'", default_block)
        self.assertNotIn("'minimax_h3_ref2va_full'", default_block)
        defaults_version = int(
            store.split("const DEFAULTS_VERSION = ", 1)[1].splitlines()[0]
        )
        self.assertGreaterEqual(defaults_version, 8)
        self.assertIn("6: ['minimax_h3']", store)
        self.assertIn("7: ['minimax_h3_ref2va']", store)
        self.assertIn("8: ['minimax_h3_full', 'minimax_h3_ref2va_full']", store)
        self.assertIn('md.get("returns_audio", False)', _read(_LAUNCH_PATH))

    def test_h3_prompt_guides_cover_native_audio_and_director(self):
        with mock.patch.object(sys, "path", [str(_APP), *sys.path]):
            from services.director.prompt_polish import get_video_guide
            from services.enhance_guides import get_enhance_guide

        enhance_guide = _read(_H3_ENHANCE_GUIDE_PATH)
        dialect_guide = _read(_H3_DIALECT_GUIDE_PATH)
        ref2va_dialect_guide = _read(_H3_REF2VA_DIALECT_GUIDE_PATH)
        self.assertEqual(get_enhance_guide("minimax_h3", "video"), enhance_guide.strip())
        self.assertEqual(get_video_guide("minimax_h3", "light"), dialect_guide.strip())
        self.assertEqual(get_video_guide("minimax_h3_ref2va", "light"), ref2va_dialect_guide.strip())
        self.assertIn("joint video-and-audio", enhance_guide)
        for required in (
            "integrated_multimodal_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
            "(S1)",
            "<d>[English]",
            "remain silent with their mouths closed",
        ):
            self.assertIn(required, enhance_guide)
        self.assertIn("but supplies no script", enhance_guide)
        self.assertIn("TIMED SILENCE AROUND DIALOGUE", enhance_guide)
        self.assertIn("idle staring", enhance_guide)
        self.assertIn("<d>[English] Exact words.</d>", dialect_guide)
        self.assertIn("Never invent extra speech", dialect_guide)
        self.assertIn("proper names", dialect_guide)
        self.assertIn("ordered reference inventory as authoritative", ref2va_dialect_guide)
        self.assertIn("Never invent or renumber", ref2va_dialect_guide)
        self.assertIn("subject_definitions, summary, retention_analysis", ref2va_dialect_guide)
        self.assertIn("Subject IDs and speaker IDs are independent", ref2va_dialect_guide)
        for official_rule in (
            "At MM:SS.mmm",
            "says in an off-screen voiceover",
            "voice-timbre reference",
            "2.8 words per second by default, allowing up to 3 words per second",
            "do not inflate it to a word quota",
        ):
            self.assertIn(official_rule, _read(_H3_REF2VA_GUIDE_PATH))
        self.assertIn("At MM:SS.mmm", enhance_guide)
        self.assertIn("480", enhance_guide)

    def test_h3_enhancer_schedules_exact_dialogue_at_new_default_pace(self):
        helpers = _load_llm_enhance_helpers()
        prompt = 'Blaine says "' + ' '.join(['word'] * 25) + '."'
        duration, start, end = helpers['_h3_dialogue_schedule'](prompt, 10)
        self.assertEqual(duration, 10)
        self.assertEqual(start, 0.25)
        self.assertAlmostEqual(end - start, 25 / 2.8)
        requirement = helpers['_build_h3_dialogue_requirement']('Blaine talks about Maestro.', 10)
        self.assertIn('2.8 words per second', requirement)
        self.assertIn('allowing up to 3', requirement)

    def test_h3_enhance_path_preserves_context_ir_contract(self):
        launch = _read(_LAUNCH_PATH)
        llm_service = _read(_LLM_SERVICE_PATH)
        self.assertIn("needs_h3_context_ir", launch)
        self.assertIn("and not needs_h3_context_ir", launch)
        self.assertIn("and not needs_ltx_window_plan", launch)
        self.assertIn("is_h3_context_ir", llm_service)
        self.assertIn("is_h3_ref2va", llm_service)
        self.assertIn("is_h3_structured = is_h3_context_ir or is_h3_ref2va", llm_service)
        self.assertIn('mode in ("video", "avatar") and not is_h3_structured', llm_service)
        self.assertIn("CRITICAL MINIMAX H3 OUTPUT CONTRACT", llm_service)
        self.assertIn("effective_max_tokens = max(effective_max_tokens, 1280)", llm_service)
        self.assertIn("effective_max_tokens = max(effective_max_tokens, 1200)", llm_service)

    def test_ref2va_prompt_guide_uses_official_labels_and_six_sections(self):
        self.assertIn(
            '"minimax_h3_ref2va": "minimax_h3_ref2va_video.md"',
            _read(_ENHANCE_GUIDES_PATH),
        )
        guide = _read(_H3_REF2VA_GUIDE_PATH)
        for required in (
            "<Picture 1>",
            "<Video 1>",
            "<Audio 1>",
            "subject_definitions:",
            "summary:",
            "retention_analysis:",
            "detailed_description:",
            "overall_soundscape:",
            "non_diegetic_music:",
            "Subject IDs and speaker IDs are separate",
            "Prefer positive, performable prose",
        ):
            self.assertIn(required, guide)

    def test_omni_reference_request_and_ui_are_wired_end_to_end(self):
        launch = _read(_LAUNCH_PATH)
        main = _read(_MAIN_PATH)
        wgp = _read(_WGP_PATH)
        store = _read(_STORE_PATH)
        section = _read(_OMNI_REFERENCE_SECTION_PATH)
        director = _read(_DIRECTOR_CHAT_PATH)
        generate_button = _read(_GENERATE_BUTTON_PATH)
        self.assertIn('if _generation_model_def.get("omni_reference"):', launch)
        self.assertIn("validate_reference_manifest", launch)
        self.assertIn("per_clip_minimax_h3_references", launch)
        self.assertIn("director_trim_end_frames", launch)
        self.assertIn('"minimax_h3_references": (', wgp)
        self.assertIn("minimax_h3_runtime_references", wgp)
        self.assertIn('multi_clip_info.get("concat_audio_path")', wgp)
        self.assertIn("build_ref2va_packed_sequence", main)
        self.assertIn("duration_seconds=target_frame_num / fps", main)
        self.assertIn("num_condition_video_rows", main)
        self.assertIn("const omniReferences = state.params.minimax_h3_references ?? []", store)
        self.assertIn("delete params.minimax_h3_references", store)
        self.assertIn("reference_context: referenceContext", store)
        self.assertIn("intent=AUDIO REUSE / PERFORMANCE DRIVER", store)
        self.assertIn("intent=VOICE REFERENCE", store)
        self.assertIn('draggable', section)
        self.assertIn("soundtrack role", section)
        self.assertIn("Preserve soundtrack / performance timeline", section)
        self.assertIn("Attach audio", section)
        self.assertIn("audio_path", section)
        self.assertIn("High detail (official PDD recipe)", section)
        self.assertIn("Voice reference", section)
        self.assertIn("Music / performance timeline", section)
        self.assertIn("Music / sound style only", section)
        self.assertIn("groupActiveReferences", section)
        # The compact inline editor replaced the old dialog's explanatory
        # copy. Keep checking the voice binding rather than obsolete wording.
        self.assertIn("audio_intent: 'voice' as const", section)
        self.assertIn("timeline_start_frame=window_start_frame_no", main)
        self.assertNotIn('accept="image/*,video/*,audio/*', section)
        self.assertNotIn('accept="audio/*', section)
        self.assertIn("type !== 'audio' && type !== 'video'", section)
        self.assertIn("scope?: 'studio' | 'director'", section)
        self.assertIn('scope="director"', director)
        self.assertIn("directorH3References", store)

    def test_studio_video_frames_and_references_have_separate_model_contracts(self):
        launch = _read(_LAUNCH_PATH)
        store = _read(_STORE_PATH)
        sidebar = _read(_SIDEBAR_PATH)
        model_selector = _read(_MODEL_SELECTOR_PATH)
        generate_button = _read(_GENERATE_BUTTON_PATH)

        self.assertIn('"omni_reference": bool(md.get("omni_reference", False))', launch)
        self.assertIn("StudioVideoEffectiveCreateRoute = 'generate' | 'guided' | 'audio' | 'omni'", _read(_TYPES_PATH))
        self.assertIn("function _studioCreateInputState", store)
        self.assertIn("function _isStudioLtxVideoModel", store)
        self.assertIn("function _isH3FirstLastVideoModel", store)
        self.assertIn("modelSupportsStudioVideoMediaIntent", store)
        self.assertIn("reference.audio_intent === 'drive'", store)
        self.assertIn("if (intent.workflow === 'references') return isOmni", store)
        self.assertIn("if (isOmni) return false", store)
        self.assertIn("if (intent.hasOmniReferences) return false", store)
        self.assertIn("supportsFrameGeneration && model.supports_audio_input === true", store)
        self.assertIn("if (intent.hasFrameGuidance) return supportsFrameGeneration", store)
        self.assertIn("model.supports_audio_input === true", store)
        self.assertIn("return supportsTextGeneration || supportsFrameGeneration", store)
        self.assertIn("useStudioFrameInputs", store)
        self.assertIn("delete params.minimax_h3_references", store)
        self.assertIn("delete params.image_refs", store)
        self.assertIn("replace(/KFI/g, '')", store)
        self.assertNotIn("VideoCreateRouteSelector", sidebar)
        self.assertIn("<InputsPanel />", sidebar)
        self.assertIn("<OmniReferenceSection />", sidebar)
        self.assertIn("isReferencesWorkflow && <OmniReferenceSection />", sidebar)
        self.assertIn("modelSupportsStudioVideoMediaIntent", model_selector)
        self.assertIn("No compatible model", model_selector)
        self.assertIn("needsGuidance", generate_button)
        self.assertIn("routeModelCompatible", generate_button)
        self.assertIn("minimax_h3_reference_detail: state.directorH3ReferenceDetail", store)
        self.assertIn("const hasFlexibleOmniReferences = useStore(s =>", generate_button)
        self.assertNotIn(
            "useStore(s => s.params.minimax_h3_references ?? [])",
            generate_button,
        )

    def test_non_sliding_h3_enhance_request_stays_one_timeline(self):
        store = _read(_STORE_PATH)
        prompt_input = _read(_PROMPT_INPUT_PATH)
        expected = "supportsSlidingWindows = state.modelOptions?.sliding_window === true"
        self.assertIn(expected, store)
        self.assertIn("(!isH3FirstLast || params.minimax_h3_multi_window === true)", store)
        self.assertIn("const plannedDuration = durationWindowPlan(", store)
        self.assertIn("? plannedDuration.windowCount", store)
        self.assertIn("supportsSlidingWindows = modelOptions?.sliding_window === true", prompt_input)
        self.assertIn("(!isH3FirstLast || h3FirstLastMultiWindow)", prompt_input)
        self.assertIn("const plannedDuration = durationWindowPlan(", prompt_input)
        self.assertIn("? plannedDuration.windowCount", prompt_input)

    def test_omni_drive_audio_adopts_timeline_without_mutating_voice_or_style(self):
        section = _read(_OMNI_REFERENCE_SECTION_PATH)
        duration_slider = _read(_DURATION_SLIDER_PATH)
        handler_start = section.index("const applyDriveDuration =")
        handler_end = section.index("const attachAudio =", handler_start)
        handler = section[handler_start:handler_end]

        self.assertIn("if (intent === 'drive') applyDriveDuration", handler)
        self.assertIn("Number(reference?.duration_seconds)", handler)
        self.assertIn("audioDuration > slidingWindowSeconds + (1 / fps)", handler)
        self.assertIn("setParam('minimax_h3_reference_sequence', true)", handler)
        self.assertIn("setDurationSeconds(audioDuration)", handler)
        self.assertLess(
            handler.index("setParam('minimax_h3_reference_sequence', true)"),
            handler.index("setDurationSeconds(audioDuration)"),
        )
        self.assertIn("onChange={event => setAudioIntent(", section)
        self.assertIn(
            "setDuration(useStore.getState().durationSeconds)",
            duration_slider,
        )

    def test_single_pass_omni_multiline_prompt_stays_one_prompt(self):
        store = _read(_STORE_PATH)
        launch = _read(_LAUNCH_PATH)
        wgp = _read(_WGP_PATH)

        self.assertIn("const h3WindowPromptRoutingEnabled = !isH3Model", store)
        self.assertIn("&& h3WindowPromptRoutingEnabled", store)
        self.assertIn(
            "params.minimax_h3_reference_sequence === true",
            store,
        )
        self.assertIn(
            "[MiniMax H3 Omni] Preserving the complete multiline ",
            launch,
        )
        self.assertIn(
            'and body.get("multi_prompts_gen_type") in (None, 0, 1, "0", "1")',
            launch,
        )
        self.assertIn("else if (!hasSlidingWindow && prompt.includes('\\n'))", store)
        self.assertIn("_h3_omni_context_ir", wgp)
        self.assertIn("Preserving one structured Context-IR", wgp)
        self.assertIn("prompt instead of splitting its sections", wgp)

    def test_ref2va_enhance_cleanup_preserves_structured_reference_reuse(self):
        helpers = _load_llm_enhance_helpers()
        structured = "\n".join(
            (
                "subject_definitions: <Subject 1> comes from <Picture 1> and uses <Audio 1>.",
                "summary: <Subject 1> speaks.",
                "retention_analysis: <Picture 1> reference; <Audio 1> reference.",
                "detailed_description: <Subject 1> (S1) says <d>[English] Hello.</d>.",
                "overall_soundscape: <Audio 1> guides the voice over room ambience.",
                "non_diegetic_music: N/A",
            )
        )
        cleaned = helpers["_clean_enhance_output"](structured, preserve_structure=True)
        self.assertTrue(helpers["_has_complete_h3_ref2va_structure"](cleaned))
        self.assertGreaterEqual(cleaned.count("<Audio 1>"), 3)

        fallback = helpers["_build_h3_ref2va_tagged_fallback"](
            'A man says, "Hello."',
            "<Picture 1>: identity\n<Audio 1>: intent=VOICE REFERENCE",
        )
        self.assertTrue(helpers["_has_complete_h3_ref2va_structure"](fallback))
        self.assertTrue(
            helpers["_h3_dialogue_contract_satisfied"]('A man says, "Hello."', fallback)
        )
        self.assertIn("<d>[English] Hello.</d>", fallback)
        self.assertIn("Render the requested dialogue clearly", fallback)
        self.assertNotIn("Continuous scene-appropriate stereo ambience", fallback)
        self.assertTrue(
            helpers["_h3_voice_binding_contract_satisfied"](
                fallback,
                "<Picture 1>: identity\n<Audio 1>: intent=VOICE REFERENCE",
            )
        )

        omitted = structured.replace("<d>[English] Hello.</d>", "the requested line")
        self.assertFalse(
            helpers["_h3_dialogue_contract_satisfied"]('A man says, "Hello."', omitted)
        )
        repaired = helpers["_inject_missing_h3_dialogue"](
            omitted,
            'A man says, "Hello."',
            ref2va=True,
        )
        self.assertTrue(
            helpers["_h3_dialogue_contract_satisfied"]('A man says, "Hello."', repaired)
        )

        base = helpers["_build_h3_context_fallback"](
            'Jim says, "Run it locally."',
            has_start_image=False,
        )
        self.assertTrue(helpers["_has_complete_h3_context_structure"](base))
        self.assertIn("<d>[English] Run it locally.</d>", base)
        requirement = helpers["_build_h3_dialogue_requirement"](
            'Jim says, "Run it locally."',
            10,
        )
        self.assertIn("REQUIRED VERBATIM", requirement)
        self.assertIn("Run it locally.", requirement)
        self.assertIn("From 0.00 to 0.25 seconds", requirement)
        self.assertIn("no human voice", requirement)

        visible_text_request = (
            'A red neon sign reading "CALL ME, BABY" glows while the woman says '
            '"Meet me outside."'
        )
        self.assertEqual(
            helpers["_extract_h3_quoted_dialogue"](visible_text_request),
            ["Meet me outside."],
        )
        self.assertFalse(helpers["_h3_requests_speech"](
            'A neon sign says "CALL ME, BABY" above the street.',
        ))
        compiled_visible_text = helpers["_compile_h3_explicit_dialogue"](
            visible_text_request,
        )
        self.assertIn('sign reading "CALL ME, BABY"', compiled_visible_text)
        self.assertIn(
            "<d>[English] Meet me outside.</d>",
            compiled_visible_text,
        )

        timed = helpers["_build_h3_ref2va_tagged_fallback"](
            'Blaine says, "Snap this, bitch" before punching.',
            "<Picture 1>: Blaine identity\n<Audio 1>: Blaine voice",
            duration_seconds=10,
        )
        self.assertTrue(
            helpers["_h3_timed_silence_contract_satisfied"](
                'Blaine says, "Snap this, bitch" before punching.',
                timed,
                10,
            )
        )
        duplicated = timed.replace(
            "summary: [reference generation + audio reference] A finished video matching the requested action, identity, setting and explicitly tagged dialogue.",
            'summary: Blaine declares, "Snap this, bitch."',
        )
        deduplicated = helpers["_strip_h3_untagged_dialogue_duplicates"](
            duplicated,
            'Blaine says, "Snap this, bitch" before punching.',
        )
        self.assertIn("summary: Blaine declares, the scripted line", deduplicated)
        self.assertIn("<d>[English] Snap this, bitch</d>", deduplicated)

        noisy = timed.replace(
            "overall_soundscape: Continuous",
            "overall_soundscape: Blaine grunts loudly. Continuous",
        ).replace(
            "non_diegetic_music: N/A",
            "non_diegetic_music: Epic orchestral score.",
        )
        cleaned_sound = helpers["_enforce_h3_soundscape_silence"](
            noisy,
            'Blaine says, "Snap this, bitch" before punching.',
        )
        self.assertNotIn("grunts loudly", cleaned_sound)
        self.assertIn("no human voices", cleaned_sound)
        no_invented_music = helpers["_enforce_h3_music_request"](
            cleaned_sound,
            'A cinematic fight. Blaine says, "Snap this, bitch".',
            "<Audio 1>: intent=VOICE REFERENCE",
        )
        self.assertTrue(no_invented_music.endswith("non_diegetic_music: N/A"))

        silent_discussion = helpers["_build_h3_context_fallback"](
            "Jim and Dwight discuss local AI.",
            has_start_image=False,
        )
        # Human-readable instructions inside a runtime prompt must never emit
        # a bare opening <d> marker. A later focused dialogue insertion would
        # otherwise make the parser swallow all intervening scene prose as
        # one enormous spoken line.
        self.assertNotIn("<d>", silent_discussion)
        generated = helpers["_inject_h3_generated_dialogue"](
            silent_discussion,
            "Jim (S1): <d>[English] It runs locally.</d>\n"
            "Dwight (S2): <d>[English] Good. More secure.</d>\nIgnore this narration.",
            ref2va=False,
        )
        self.assertEqual(
            helpers["_extract_h3_dialogue_blocks"](generated),
            ["It runs locally.", "Good. More secure."],
        )
        self.assertTrue(
            helpers["_h3_dialogue_contract_satisfied"](
                "Jim and Dwight discuss local AI.",
                generated,
            )
        )
        self.assertNotIn("Ignore this narration", generated)

    def test_ref2va_saved_characters_keep_exact_subjects_voices_and_dialogue(self):
        helpers = _load_llm_enhance_helpers()
        references = "\n".join((
            'Saved character "Yoda" is exactly <Subject 1> (S1): <Picture 1> + '
            '<Audio 1> all define this one stable character.',
            'Saved character "Blaine" is exactly <Subject 2> (S2): <Picture 2> + '
            '<Audio 2> all define this one stable character.',
            '<Picture 1>: visual identity/appearance reference for Yoda; retention=reference',
            '<Audio 1>: Yoda voice; intent=VOICE REFERENCE; retention=reference',
            '<Picture 2>: visual identity/appearance reference for Blaine; retention=reference',
            '<Audio 2>: Blaine voice; intent=VOICE REFERENCE; retention=reference',
        ))
        prompt = (
            'Blaine says to Yoda, <d>Master Yoda, how powerful is Maestro?</d> '
            'Yoda waves his hand while saying, <d>Powerful, it has become.</d>'
        )
        manifest = helpers["_parse_h3_ref2va_subject_manifest"](references)
        self.assertEqual([item["index"] for item in manifest], [1, 2])
        self.assertEqual(manifest[0]["name"], "Yoda")
        self.assertEqual(manifest[0]["pictures"], ["<Picture 1>"])
        self.assertEqual(manifest[0]["audios"], ["<Audio 1>"])
        self.assertEqual(manifest[1]["name"], "Blaine")

        source_dialogue = helpers["_extract_h3_source_dialogue_entries"](
            prompt, references
        )
        self.assertEqual(
            [
                (entry["subject_id"], entry["speaker_id"], entry["words"])
                for entry in source_dialogue
            ],
            [
                (2, 1, "Master Yoda, how powerful is Maestro?"),
                (1, 2, "Powerful, it has become."),
            ],
        )

        fallback = helpers["_build_h3_ref2va_tagged_fallback"](
            prompt, references, duration_seconds=14
        )
        self.assertNotIn("<Subject N>", fallback)
        self.assertNotIn("<Subject 3>", fallback)
        self.assertNotIn("<Subject 4>", fallback)
        self.assertIn(
            "(S1) <d>[English] Master Yoda, how powerful is Maestro?</d>",
            fallback,
        )
        self.assertIn("(S2) <d>[English] Powerful, it has become.</d>", fallback)
        self.assertIn('<Subject 1> (S2) is the stable character "Yoda"', fallback)
        self.assertIn('<Subject 2> (S1) is the stable character "Blaine"', fallback)
        self.assertIn("reject source room tone, reverberation, echo", fallback)
        self.assertIn("no other subject repeats, echoes, mouths, or paraphrases", fallback)
        self.assertTrue(
            helpers["_h3_ref2va_reference_contract_satisfied"](
                fallback, references
            )
        )
        self.assertTrue(
            helpers["_h3_ref2va_dialogue_binding_contract_satisfied"](
                prompt, fallback, references
            )
        )

        bad = fallback.replace(
            "(S1) <d>[English] Master Yoda, how powerful is Maestro?</d>",
            "(S2) <d>[English] Master Yoda, how powerful is Maestro?</d>",
        ).replace(
            "(S2) <d>[English] Powerful, it has become.</d>",
            "(S1) <d>[English] Powerful, it has become.</d>",
        )
        self.assertFalse(
            helpers["_h3_ref2va_dialogue_binding_contract_satisfied"](
                prompt, bad, references
            )
        )
        repaired = helpers["_canonicalize_h3_ref2va_dialogue_speakers"](
            bad, prompt, references
        )
        self.assertTrue(
            helpers["_h3_ref2va_dialogue_binding_contract_satisfied"](
                prompt, repaired, references
            )
        )

    def test_frame_aligner_preserves_h3_and_legacy_grids(self):
        align = _load_frame_aligner()
        h3 = {
            "frames_minimum": 124,
            "frames_maximum": 345,
            "frame_alignment_modulus": 17,
            "frame_alignment_remainder": 5,
            "frame_alignment_mode": "ceil",
            "latent_size": 17,
        }
        self.assertEqual([align(value, h3) for value in (1, 120, 124, 125, 345, 999)], [124, 124, 124, 141, 345, 345])
        self.assertEqual(align(346, h3, clamp_maximum=False), 362)
        legacy = {"latent_size": 4, "frames_steps": 4}
        self.assertEqual(align(120, legacy), 117)
        self.assertEqual(align(120, legacy, for_generation=True), 121)


class TestMiniMaxH3RuntimeSource(unittest.TestCase):
    def test_runtime_uses_the_official_dual_scheduler_and_audio_output(self):
        main = _read(_MAIN_PATH)
        self.assertIn('shift=3.0 if self.viggle else float(model_def.get("minimax_h3_video_shift", 12.0))', main)
        self.assertIn("solver=self.sample_solver", main)
        self.assertIn('MiniMaxH3Scheduler(shift=float(model_def.get("minimax_h3_audio_shift", 3.0)))', main)
        self.assertIn('"audio_sampling_rate": MINIMAX_H3_AUDIO_SAMPLE_RATE', main)
        self.assertIn("MINIMAX_H3_KEYFRAME_ENCODE_SEED", main)
        self.assertIn("prepare_keyframe_image", main)

    def test_h3_runtime_uses_previous_window_motion_and_audio(self):
        main = _read(_MAIN_PATH)
        wgp = _read(_WGP_PATH)
        store = _read(_STORE_PATH)
        self.assertIn("def _split_continuation_video", main)
        self.assertIn("input_video=None", main)
        self.assertIn("input_waveform=None", main)
        self.assertIn("prefix_frames_count: int = 0", main)
        self.assertIn('"anchor": "history"', main)
        self.assertIn('"keep_all_latents": True', main)
        self.assertIn("_encode_continuation_audio", main)
        self.assertIn("continuation_picture", main)
        self.assertIn("compile_ref2va_prompt_handoff(", main)
        handoff = _read(_APP / "models" / "minimax_h3" / "reference_handoff.py")
        self.assertIn("runtime_prompt = add_ref2va_continuation_context(runtime_prompt)", handoff)
        self.assertIn("keyframe_anchors=anchors", main)
        self.assertIn("audio_condition_anchors=audio_anchors", main)
        self.assertIn("pre_audio_guide_sample_rate", wgp)
        self.assertIn('model_def.get("audio_guide_window_slicing", False)', wgp)
        self.assertIn("_normalizeSlidingWindowOverlap", store)
        self.assertIn('"sliding_window_audio_history": md.get(', _read(_LAUNCH_PATH))
        self.assertNotIn(
            "params.sliding_window_overlap = swDefaults?.overlap_default",
            store,
        )
        self.assertIn('"sliding_window_trim_to_requested"', wgp)
        self.assertIn('"sliding_window_end_image_at_final"', wgp)

    def test_studio_extend_keeps_source_and_requested_new_duration(self):
        handler = _read(_HANDLER_PATH)
        wgp = _read(_WGP_PATH)
        store = _read(_STORE_PATH)
        joined_target = _load_source_function(
            _WGP_PATH,
            "_joined_output_frame_target",
        )

        # A 209-frame source, 18-frame continuation context, and 260-frame
        # continuation timeline publish as 209 source + 242 new frames.
        self.assertEqual(joined_target(260, 209, 18), 451)
        self.assertEqual(joined_target(260, 0, 0), 260)
        self.assertIn('"image_prompt_types_allowed": "" if omni_reference else "TSEV"', handler)
        self.assertIn("[MiniMax H3 Extend] Preserving", wgp)
        self.assertIn("joined_output_frame_target", wgp)
        self.assertIn("params.video_source = state.continueVideoPath", store)
        self.assertNotIn(
            "params.video_length = currentFrames - overlapFrames",
            store,
        )
        duration_planning = _read(
            _ROOT / "ui" / "src" / "lib" / "durationPlanning.ts"
        )
        duration_control = _read(
            _ROOT
            / "ui"
            / "src"
            / "components"
            / "Sidebar"
            / "DurationPresetControl.tsx"
        )
        duration_slider = _read(_DURATION_SLIDER_PATH)
        self.assertIn("continuationFirstWindowSeconds", duration_planning)
        self.assertIn("Math.round(overlapFrames || 0) - 1", duration_planning)
        self.assertIn("effectiveFirstWindow", duration_control)
        self.assertIn("firstWindowSeconds={firstWindowSeconds}", duration_slider)
        self.assertIn("studioVideoWorkflow === 'extend'", duration_slider)

    def test_h3_runtime_exposes_native_media_source_conditioning(self):
        main = _read(_MAIN_PATH)
        handler = _read(_HANDLER_PATH)
        launch = _read(_LAUNCH_PATH)
        inputs = _read(
            _ROOT / "ui" / "src" / "components" / "Sidebar" / "InputsPanel.tsx"
        )
        utils = _read(_APP / "shared" / "utils" / "utils.py")
        self.assertIn("def _build_frozen_control_video", main)
        self.assertIn("def _encode_target_audio_condition", main)
        self.assertIn("target_condition_audio_latents=", main)
        self.assertIn("target_condition_video_frames=", main)
        self.assertIn("generated_audio_local_indices", main)
        self.assertIn('or "D" in audio_prompt_type', main)
        self.assertIn('or "D" in audio_prompt_type', _read(_WGP_PATH))
        self.assertIn("minimax_h3_runtime_references", _read(_WGP_PATH))
        self.assertIn("split_exact_drive_audio_reference", launch)
        self.assertIn("Music / Performance timeline locked", launch)
        self.assertIn("apply_exact_drive_audio_prompt_contract", main)
        self.assertIn("transformer quantization:", main)
        self.assertIn("Exact target audio window", _read(_WGP_PATH))
        self.assertIn('"audio_prompt_type_sources"', handler)
        self.assertIn('"output_audio_is_input_audio": True', handler)
        self.assertIn('"minimax_h3_media_sources"', launch)
        self.assertIn("h3MediaSources", inputs)
        self.assertIn("The source pictures remain unchanged", inputs)
        self.assertIn("frame_offset = 1", utils)
        self.assertIn('frame_alignment_remainder", 1', _read(_WGP_PATH))

    def test_h3_runtime_exposes_native_video_to_video_editing(self):
        main = _read(_MAIN_PATH)
        handler = _read(_HANDLER_PATH)
        launch = _read(_LAUNCH_PATH)
        inputs = _read(_INPUTS_PANEL_PATH)
        advanced = _read(_ADVANCED_SETTINGS_PATH)
        types = _read(_TYPES_PATH)
        store = _read(_STORE_PATH)
        provenance = _read(_APP / "models" / "minimax_h3" / "UPSTREAM.md")

        self.assertIn("def _resize_video_mask", main)
        self.assertIn("def _reinject_video_source", main)
        self.assertIn("video_to_video_mode", main)
        self.assertIn("source_posterior.mode()", main)
        self.assertIn('"video_to_video_inpaint": True', handler)
        self.assertIn('"mask_preprocessing"', handler)
        self.assertIn('"video_to_video_inpaint": md.get(', launch)
        self.assertIn('"mask_preprocessing": extract_choice', launch)
        self.assertIn("h3ControlVisualMode", inputs)
        self.assertIn("Edit inside a white mask", inputs)
        self.assertIn("Mask protection duration", inputs)
        self.assertIn("!modelOptions?.minimax_h3_media_sources", advanced)
        self.assertIn("minimax_h3_control_visual_mode", types)
        self.assertIn("'video_mask'", store)
        self.assertIn("Phase 6 adapts WanGP v12.44", provenance)

    def test_h3_timed_frame_injection_reaches_the_native_runtime(self):
        resolve = _load_source_function(
            _MAIN_PATH,
            "_resolve_h3_injected_frame_conditions",
        )
        images = ["overlap", "first-fresh", "last"]
        self.assertEqual(
            resolve(
                images,
                [0, 18, 344],
                history_count=17,
                target_frame_num=328,
            ),
            [("first-fresh", 1), ("last", 327)],
        )
        with self.assertRaisesRegex(ValueError, "one injected-frame position"):
            resolve(
                images,
                [18],
                history_count=17,
                target_frame_num=328,
            )

        main = _read(_MAIN_PATH)
        wgp = _read(_WGP_PATH)
        launch = _read(_LAUNCH_PATH)
        inputs = _read(_ROOT / "ui" / "src" / "components" / "Sidebar" / "InputsPanel.tsx")
        guide = _read(_H3_ENHANCE_GUIDE_PATH)
        self.assertIn('"anchor": "frame"', main)
        self.assertIn("frames_to_inject = frames_to_inject_for_model", wgp)
        self.assertIn('"custom_frames_injection": md.get', launch)
        self.assertIn("modelOptions?.custom_frames_injection === true", inputs)
        self.assertIn("injected-frame picture is an exact visual destination", guide)

    def test_continuation_uses_streaming_vae_tiles_and_migrates_legacy_overlap(self):
        handler = _read(_HANDLER_PATH)
        video_vae = _read(_VIDEO_VAE_PATH)
        self.assertIn("settings_version < 2.58", handler)
        self.assertIn("normalize_h3_overlap_frames", handler)
        self.assertIn("_h3_vae_decode_tile_batch_size", video_vae)
        self.assertIn("new_tails.append", video_vae)
        self.assertIn("keep_all_latents", video_vae)

    def test_turbo_lora_uses_h3_specific_validation_and_step_contract(self):
        main = _read(_MAIN_PATH)
        transformer = _read(_TRANSFORMER_PATH)
        wgp = _read(_WGP_PATH)
        self.assertIn("def validate_loras", main)
        self.assertIn("h3_scheduler_grid_points", main)
        self.assertIn("video shift 12 / audio shift 3 schedules", main)
        self.assertIn("def preprocess_loras", transformer)
        self.assertIn("Adapt AdaLN width", transformer)
        self.assertIn("convert_adaln_loras", transformer)
        self.assertIn("def finalize_loras", main)
        self.assertIn("install_native_lora_forwards", main)
        self.assertIn('hasattr(wan_model, "validate_loras")', wgp)
        self.assertIn('hasattr(wan_model, "finalize_loras")', wgp)
        launch = _read(_LAUNCH_PATH)
        self.assertIn("def _lora_is_compatible_with_model", launch)
        self.assertIn("minimax_h3_full_checkpoint", launch)

    def test_turbo_metadata_detection_and_evaluation_count(self):
        turbo = _load_turbo_helpers()
        self.assertTrue(
            turbo.is_minimax_h3_turbo_lora(
                "minimax_h3_turbo_4step_ckpt500.safetensors"
            )
        )
        self.assertEqual(turbo.h3_scheduler_grid_points(8, turbo_active=False), 9)
        self.assertEqual(turbo.h3_scheduler_grid_points(8, turbo_active=True), 9)
        self.assertEqual(turbo.h3_scheduler_grid_points(30, turbo_active=False), 31)

        metadata = {
            "__metadata__": {
                "application": "W_eff = W + lora_B @ lora_A",
                "base_model": "MiniMax-H3",
                "sampler_steps": "4",
            }
        }
        raw_header = json.dumps(metadata, separators=(",", ":")).encode("utf-8")
        with tempfile.TemporaryDirectory() as temp_dir:
            renamed = Path(temp_dir) / "renamed_adapter.safetensors"
            renamed.write_bytes(struct.pack("<Q", len(raw_header)) + raw_header)
            self.assertTrue(turbo.is_minimax_h3_turbo_lora(str(renamed)))

            ordinary = Path(temp_dir) / "ordinary.safetensors"
            ordinary_header = json.dumps(
                {"__metadata__": {"base_model": "MiniMax-H3"}}
            ).encode("utf-8")
            ordinary.write_bytes(
                struct.pack("<Q", len(ordinary_header)) + ordinary_header
            )
            self.assertFalse(turbo.is_minimax_h3_turbo_lora(str(ordinary)))

    def test_managed_turbo_mode_defaults_to_the_pinned_pdd_recipe(self):
        turbo = _load_turbo_helpers()
        body = {
            "minimax_h3_turbo_mode": True,
            "num_inference_steps": 20,
            "activated_loras": [
                "cinematic_style.safetensors",
                "minimax_h3_turbo_4step_ema_ckpt500.safetensors",
                r"loras\minimax_h3\minimax_h3_turbo_4step_ckpt500.safetensors",
            ],
            "loras_multipliers": "1.15 1.05 0.65",
        }

        self.assertTrue(
            turbo.normalize_minimax_h3_turbo_request(
                body,
                full_checkpoint=True,
            )
        )
        self.assertEqual(body["num_inference_steps"], 8)
        self.assertEqual(
            body["activated_loras"],
            [
                "cinematic_style.safetensors",
                turbo.MINIMAX_H3_TURBO_LORA_FILENAME,
            ],
        )
        self.assertEqual(body["loras_multipliers"], "1.15 1.00")
        self.assertEqual(
            turbo.MINIMAX_H3_TURBO_LORA_SHA256,
            "0b29be7042d883970eb0c20774a9ba03d95669ed80a721bb4d21be8ea0d0a196",
        )

        candidate = {
            "minimax_h3_turbo_mode": True,
            "minimax_h3_turbo_preset": "v4-step600-ema",
            "activated_loras": [
                turbo.MINIMAX_H3_TURBO_LORA_FILENAME,
                "minimax_h3_turbo_v4_step600_ema.safetensors",
            ],
            "loras_multipliers": "0.50 0.70",
        }
        self.assertTrue(
            turbo.normalize_minimax_h3_turbo_request(
                candidate,
                full_checkpoint=True,
            )
        )
        self.assertEqual(candidate["minimax_h3_turbo_preset"], "v4-step600-ema")
        self.assertEqual(
            candidate["activated_loras"],
            ["minimax_h3_turbo_v4_step600_ema.safetensors"],
        )
        self.assertEqual(candidate["loras_multipliers"], "0.70")
        self.assertEqual(candidate["num_inference_steps"], 6)

        disabled = {"minimax_h3_turbo_mode": False, "num_inference_steps": 20}
        self.assertFalse(
            turbo.normalize_minimax_h3_turbo_request(
                disabled,
                full_checkpoint=False,
            )
        )
        self.assertEqual(disabled["num_inference_steps"], 20)

        missing_selection = {
            "minimax_h3_turbo_mode": True,
            "activated_loras": [],
            "loras_multipliers": "",
        }
        self.assertTrue(
            turbo.normalize_minimax_h3_turbo_request(
                missing_selection,
                full_checkpoint=True,
            )
        )
        self.assertEqual(missing_selection["loras_multipliers"], "1.00")

        pruned = {"minimax_h3_turbo_mode": True}
        self.assertTrue(
            turbo.normalize_minimax_h3_turbo_request(
                pruned,
                full_checkpoint=False,
            )
        )
        self.assertEqual(pruned["num_inference_steps"], 8)
        self.assertEqual(pruned["loras_multipliers"], "1.00")

    def test_managed_turbo_choice_is_discoverable_for_full_and_pruned(self):
        launch = _read(_LAUNCH_PATH)
        optimizations = _read(_H3_OPTIMIZATIONS_PATH)
        sidebar = _read(_SIDEBAR_PATH)
        advanced = _read(_ADVANCED_SETTINGS_PATH)
        types_source = _read(_TYPES_PATH)

        self.assertIn("def _minimax_h3_turbo_option", launch)
        self.assertIn('preset["filename"] for preset in turbo_option.get("presets", [])', launch)
        self.assertIn("for _turbo_preset in MINIMAX_H3_TURBO_PRESETS", launch)
        self.assertIn('"minimax_h3_turbo": _minimax_h3_turbo_option(md)', launch)
        self.assertIn('"minimax_h3_runtime_advisory":', launch)
        self.assertIn("_minimax_h3_runtime_advisory", launch)
        self.assertIn("normalize_minimax_h3_turbo_request", launch)
        self.assertIn("<MiniMaxH3Optimizations />", advanced)
        self.assertIn("H3 Optimizations", optimizations)
        self.assertIn("aria-expanded={expanded}", optimizations)
        self.assertIn("setExpanded(value => !value)", optimizations)
        self.assertIn("Experimental", optimizations)
        self.assertIn("setParam('num_inference_steps', selectedTurboPreset.steps)", optimizations)
        self.assertIn("handleTurboPresetChange", optimizations)
        self.assertIn("Turbo checkpoint", optimizations)
        self.assertIn("const defaultTurboPreset", optimizations)
        self.assertIn("const selectedTurboPreset = turboEnabled", optimizations)
        self.assertIn("selectedTurboPreset.filename", optimizations)
        self.assertIn("selectedTurboPreset.weight", optimizations)
        self.assertIn("Use Pruned Turbo", optimizations)
        self.assertIn("recommended_model_type", optimizations)
        self.assertIn("Sol Engine", optimizations)
        self.assertIn("First Block Cache", optimizations)
        self.assertIn("'skip_steps_cache_type', checked ? 'first_block' : ''", optimizations)
        self.assertIn("First Block Cache Tuning", advanced)
        self.assertIn("disabled={h3TurboMode || !!qwenTurboProfile}", advanced)
        self.assertIn("minimax_h3_turbo_mode?: boolean", types_source)
        self.assertIn("minimax_h3_turbo_preset?: string", types_source)
        self.assertIn("minimax_h3_runtime_advisory?:", types_source)

        option = _load_source_function(_LAUNCH_PATH, "_minimax_h3_turbo_option")
        sys.path.insert(0, str(_APP))
        try:
            pruned = option({
                "architecture": "minimax_h3",
                "minimax_h3_full_checkpoint": False,
            })
            full = option({
                "architecture": "minimax_h3_full",
                "minimax_h3_full_checkpoint": True,
            })
        finally:
            if sys.path and sys.path[0] == str(_APP):
                sys.path.pop(0)
        self.assertEqual(pruned["steps"], 8)
        self.assertEqual(pruned["weight"], 1.0)
        self.assertEqual(full["steps"], 8)
        self.assertEqual(full["weight"], 1.0)
        self.assertTrue(full["experimental"])
        self.assertEqual(
            full["preset_id"],
            "alibaba-pai-fl2va-pdd-8step",
        )
        self.assertIn("taomate-fl2va-3step-rank19", {preset["id"] for preset in full["presets"]})
        current_option = next(
            preset for preset in full["presets"]
            if preset["id"] == "alibaba-pai-fl2va-pdd-8step"
        )
        self.assertEqual(current_option["status"], "official")
        self.assertEqual(current_option["weight"], 1.0)
        manifest = json.loads(_read(_TURBO_MANIFEST_PATH))
        self.assertEqual(
            manifest["default_preset_id"],
            "alibaba-pai-fl2va-pdd-8step",
        )
        self.assertEqual(
            current_option["revision"],
            "78db175437ee05df7ec492ee366f01b68b8d20e6",
        )
        fl_pdd = next(
            preset for preset in full["presets"]
            if preset["id"] == "alibaba-pai-fl2va-pdd-8step"
        )
        self.assertEqual(fl_pdd["steps"], 8)
        self.assertEqual(fl_pdd["workflow"], "fl2va")
        self.assertEqual(fl_pdd["runtime"], "pdd")

        option = _load_source_function(_LAUNCH_PATH, "_minimax_h3_turbo_option")
        sys.path.insert(0, str(_APP))
        try:
            pruned_ref = option({
                "architecture": "minimax_h3_ref2va",
                "omni_reference": True,
                "minimax_h3_full_checkpoint": False,
            })
            full_ref = option({
                "architecture": "minimax_h3_ref2va_full",
                "omni_reference": True,
                "minimax_h3_full_checkpoint": True,
            })
        finally:
            if sys.path and sys.path[0] == str(_APP):
                sys.path.pop(0)
        pruned_preset_ids = {preset["id"] for preset in pruned_ref["presets"]}
        full_preset_ids = {preset["id"] for preset in full_ref["presets"]}
        self.assertEqual(
            pruned_ref["preset_id"],
            "alibaba-pai-ref2va-pdd-8step",
        )
        self.assertEqual(
            full_ref["preset_id"],
            "alibaba-pai-ref2va-pdd-8step",
        )
        self.assertEqual(pruned_ref["steps"], 8)
        self.assertEqual(full_ref["steps"], 8)
        self.assertIn("alibaba-pai-ref2va-pdd-8step", pruned_preset_ids)
        self.assertIn("alibaba-pai-ref2va-pdd-8step", full_preset_ids)
        self.assertNotIn("alibaba-pai-fl2va-pdd-8step", full_preset_ids)

        compatible_lora = _load_source_function(
            _LAUNCH_PATH,
            "_lora_is_compatible_with_model",
        )
        ref_pdd_path = "MiniMax-H3-Ref2VA-Acc-8Step.safetensors"
        sys.path.insert(0, str(_APP))
        try:
            self.assertTrue(
                compatible_lora(
                    {
                        "architecture": "minimax_h3_ref2va",
                        "omni_reference": True,
                        "minimax_h3_full_checkpoint": False,
                    },
                    ref_pdd_path,
                )
            )
            self.assertTrue(
                compatible_lora(
                    {
                        "architecture": "minimax_h3_ref2va_full",
                        "omni_reference": True,
                        "minimax_h3_full_checkpoint": True,
                    },
                    ref_pdd_path,
                )
            )
        finally:
            if sys.path and sys.path[0] == str(_APP):
                sys.path.pop(0)

    def test_consumer_checkpoint_shapes_are_kept_native(self):
        transformer = _read(_TRANSFORMER_PATH)
        conditioner = _read(_CONDITIONER_PATH)
        main = _read(_MAIN_PATH)
        self.assertIn("self.qkv_proj", transformer)
        self.assertIn("self.fc1", transformer)
        self.assertIn("adaln_t_table", transformer)
        self.assertIn("curve_dim: int = 8", transformer)
        self.assertIn("TEXT_ENCODER_LAYERS = 50", conditioner)
        self.assertIn("class MiniMaxH3Int8Embedding", conditioner)
        self.assertIn("pre_quant_scale", conditioner)
        self.assertIn("self.model.norm = nn.Identity()", conditioner)
        self.assertIn("attention_mask=attention_mask,", conditioner)
        self.assertIn("native causal attention", conditioner)
        self.assertIn("dtype=torch.float32", transformer)
        self.assertIn(
            'if qkv_layout in {"grouped", "interleaved"}',
            main,
        )
        self.assertIn(
            'interleaved=qkv_layout == "interleaved"',
            main,
        )
        self.assertIn("else 'fused projection'", main)

    def test_conditioner_passes_complete_h3_prompt_without_text_truncation(self):
        conditioner = _read(_CONDITIONER_PATH)

        self.assertNotIn("max_text_tokens", conditioner)
        self.assertNotIn("truncation=True", conditioner)
        self.assertNotIn("max_length=", conditioner)

    def test_h3_long_prompt_is_not_blocked_by_generation_api_or_ui(self):
        launch = _read(_LAUNCH_PATH)
        prompt_input = _read(_PROMPT_INPUT_PATH)

        self.assertNotIn("validate_h3_base_prompt", launch)
        self.assertNotIn("H3_BASE_TEXT_TOKEN_LIMIT", launch)
        self.assertNotIn("H3_TEXT_TOKEN_LIMIT", prompt_input)
        self.assertNotIn("would cut off the ending", prompt_input)

    def test_compact_vae_adapters_and_nvfp4_awq_scale_are_present(self):
        checkpoint = _read(_CHECKPOINT_PATH)
        nvfp4 = _read(_NVFP4_PATH)
        self.assertIn("_reorder_interleaved_qkv", checkpoint)
        self.assertIn("weight_g", checkpoint)
        self.assertIn("weight_v", checkpoint)
        self.assertIn('qmodule.register_buffer(\n                "pre_quant_scale"', nvfp4)
        self.assertIn("input = input * pre_quant_scale.to", nvfp4)

    def test_full_h3_convrot_quantization_handler_is_registered(self):
        wgp = _read(_WGP_PATH)
        convrot = _read(_INT8_CONVROT_PATH)
        self.assertIn('"shared.qtypes.int8_convrot"', wgp)
        self.assertIn('HANDLER_NAME = "int8_convrot"', convrot)
        self.assertIn("class QLinearInt8ConvRot", convrot)
        self.assertIn('split_handlers={"weight._scale": _split_scale}', convrot)
        self.assertNotIn('"weight._data": _split_weight_data', convrot)

    def test_conditioner_loader_preserves_mixed_quantization_contract(self):
        main = _read(_MAIN_PATH)
        conditioner = _read(_CONDITIONER_PATH)
        checkpoint = _read(_CHECKPOINT_PATH)
        self.assertIn("_normalize_conditioner_checkpoint_namespaces", main)
        self.assertIn("def _preprocess_conditioner_checkpoint(", main)
        self.assertNotIn('if variant == "nvfp4_awq" or distilled:', main)
        self.assertIn("variant=variant,", main)
        self.assertIn("state_dict = preprocess_conditioner_state_dict(state_dict)", main)
        self.assertIn("preprocess_sd=preprocess_checkpoint", main)
        self.assertIn('consumer_quantized=variant == "nvfp4_awq"', main)
        self.assertIn("        if consumer_quantized:\n            source_embedding = self.model.embed_tokens", conditioner)
        self.assertNotIn("if consumer_quantized or distilled:", conditioner)
        self.assertIn("qwen.model._model_dtype = dtype", main)
        self.assertIn("qwen.visual._model_dtype = dtype", main)
        self.assertIn('gguf_vision_autocast=variant.startswith("gguf_")', main)
        self.assertIn('torch.autocast(device_type="cuda", dtype=torch.float16)', conditioner)
        self.assertIn("image_embeds, image_deepstack = self._encode_visual(", conditioner)
        self.assertIn("video_embeds, video_deepstack = self._encode_visual(", conditioner)
        self.assertIn("image_embeds, deepstack = self._encode_visual(", conditioner)
        self.assertIn("with init_empty_weights(include_buffers=False):", main)
        self.assertIn('descriptor.get("format") != "int8_tensorwise"', checkpoint)
        self.assertIn('state_dict.pop(f"{prefix}.comfy_quant", None)', checkpoint)

    def test_h3_loaders_materialize_nonpersistent_runtime_buffers(self):
        main = _read(_MAIN_PATH)
        video_loader = main.split("def _load_video_vae", 1)[1].split("def _load_audio_vae", 1)[0]
        audio_loader = main.split("def _load_audio_vae", 1)[1].split("class MiniMaxH3Model", 1)[0]
        self.assertIn("init_empty_weights(include_buffers=False)", video_loader)
        self.assertIn("init_empty_weights(include_buffers=False)", audio_loader)

    def test_upstream_provenance_is_recorded(self):
        provenance = _read(_APP / "models" / "minimax_h3" / "UPSTREAM.md")
        self.assertIn("abc5e9bf71fd38f53cd471bc3acaa84bc5ecbfdc", provenance)
        self.assertIn("5d9b308a59ab12e67147f191e184baf704185bd1", provenance)
        self.assertIn("0543966fbdce5ba05709a8f2031c94bdba629b4a", provenance)
        self.assertIn("fec7846aef352e58a1cfb699455e3d104281e68b", provenance)
        self.assertIn("4ed4c744a396e43294f851f35cab769e11a89f2d", provenance)
        self.assertIn("b382d0940cdbab29cff5d33301b34b337ad5517e", provenance)
        self.assertIn("5c8b4ac3c5e15135b6510d9b6d4d57002e4bb5e4", provenance)
        self.assertIn("639ee1351e5b57c5992903690199719607c3700e", provenance)
        self.assertIn("Apache-2.0", provenance)


class TestMiniMaxH3LoraBrowserRouting(unittest.TestCase):
    def test_civitai_filter_and_base_mapping_target_shared_h3_directory(self):
        from app.services.civitai_catalog import adapter_architectures, model_filters
        from app.services.checkpoint_compatibility import checkpoint_targets_for_base

        hf_map = _literal_assignment(_LAUNCH_PATH, "HF_BASE_TO_LOCAL_DIR")
        filters = model_filters(checkpoint_targets_for_base)

        self.assertEqual(adapter_architectures("MiniMax H3"), ("minimax_h3",))
        self.assertEqual(hf_map["MiniMaxAI/MiniMax-H3"], "minimax_h3")
        self.assertEqual(hf_map["Comfy-Org/MiniMax-H3"], "minimax_h3")
        self.assertIn(
            {
                "label": "MiniMax H3",
                "civitai_base": "MiniMax H3",
                "default_dir": "minimax_h3",
            },
            [{key: item[key] for key in ("label", "civitai_base", "default_dir")} for item in filters],
        )

    def test_h3_identity_detection_accepts_current_metadata_variants_only(self):
        helpers = _load_minimax_h3_lora_routing_helpers()
        is_h3 = helpers["_is_minimax_h3_identity"]
        civit_arch = helpers["_civitai_lora_arch"]

        for value in (
            "MiniMax H3",
            "MiniMaxAI/MiniMax-H3",
            "base_model:adapter:Comfy-Org/MiniMax-H3",
            "minimax-h3",
            "minimax_h3",
        ):
            with self.subTest(value=value):
                self.assertTrue(is_h3(value))
                self.assertEqual(civit_arch(value), "minimax_h3")

        for value in ("H3", "MiniMax M3", "Hunyuan Video", "LTX-2.3"):
            with self.subTest(value=value):
                self.assertFalse(is_h3(value))
        self.assertEqual(civit_arch("LTXV 2.3"), "ltx2_22B")
        self.assertEqual(civit_arch("MiniMax H3 Image"), "h3_image")

    def test_browser_and_pasted_url_flows_use_canonical_h3_routing(self):
        launch = _read(_LAUNCH_PATH)
        self.assertIn('version["localArch"] = _civitai_lora_arch(base)', launch)
        self.assertIn("adapter_targets = adapter_architectures(base_model)", launch)
        self.assertIn("target_arch = _civitai_lora_arch(base_model)", launch)
        self.assertIn("if _is_minimax_h3_identity(_identity_blob):", launch)
        self.assertIn('hf_base_label = "MiniMax H3 (detected from repo name/tags)"', launch)


_RUNTIME_AVAILABLE = all(
    importlib.util.find_spec(name) is not None
    for name in ("torch", "diffusers", "transformers")
)


@unittest.skipUnless(_RUNTIME_AVAILABLE, "MiniMax H3 runtime dependencies are not installed")
class TestMiniMaxH3RuntimeMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(_APP))
        import torch

        cls.torch = torch

    @classmethod
    def tearDownClass(cls):
        if sys.path and sys.path[0] == str(_APP):
            sys.path.pop(0)

    def test_int8_convrot_video_vae_qkv_preserves_module_descriptors(self):
        from models.minimax_h3.checkpoint import (
            VIDEO_VAE_HEAD_DIM,
            VIDEO_VAE_HEADS,
            preprocess_video_vae_state_dict,
        )

        rows = VIDEO_VAE_HEADS * 3 * VIDEO_VAE_HEAD_DIM
        weight = self.torch.arange(rows, dtype=self.torch.int32).reshape(rows, 1)
        scale = self.torch.arange(rows, dtype=self.torch.float32).reshape(rows, 1)
        descriptor = self.torch.tensor(
            list(
                json.dumps(
                    {
                        "format": "int8_tensorwise",
                        "convrot": True,
                        "convrot_groupsize": 256,
                    }
                ).encode("utf-8")
            ),
            dtype=self.torch.uint8,
        )
        prefix = "decoder.transformer_blocks.0.attn.to_qkv"
        processed = preprocess_video_vae_state_dict(
            {
                f"{prefix}.weight": weight,
                f"{prefix}.weight_scale": scale,
                f"{prefix}.comfy_quant": descriptor,
            }
        )

        grouped_weight = weight.reshape(VIDEO_VAE_HEADS, 3, VIDEO_VAE_HEAD_DIM, 1)
        grouped_scale = scale.reshape(VIDEO_VAE_HEADS, 3, VIDEO_VAE_HEAD_DIM, 1)
        pointers = []
        for index, name in enumerate(("to_q", "to_k", "to_v")):
            target = f"decoder.transformer_blocks.0.attn.{name}"
            expected_weight = grouped_weight[:, index].reshape(-1, 1)
            expected_scale = grouped_scale[:, index].reshape(-1, 1)
            self.assertTrue(self.torch.equal(processed[f"{target}.weight"], expected_weight))
            self.assertTrue(self.torch.equal(processed[f"{target}.weight_scale"], expected_scale))
            self.assertTrue(self.torch.equal(processed[f"{target}.comfy_quant"], descriptor))
            pointers.append(processed[f"{target}.weight"].data_ptr())

        self.assertEqual(len(set(pointers)), 3)

    def test_int8_convrot_video_vae_feed_forward_descriptor_is_not_reordered(self):
        from models.minimax_h3.checkpoint import preprocess_video_vae_state_dict

        descriptor = self.torch.tensor(
            list(
                json.dumps(
                    {
                        "format": "int8_tensorwise",
                        "convrot": True,
                        "convrot_groupsize": 256,
                    }
                ).encode("utf-8")
            ),
            dtype=self.torch.uint8,
        )
        weight = self.torch.arange(8, dtype=self.torch.int8).reshape(8, 1)
        processed = preprocess_video_vae_state_dict(
            {
                "decoder.transformer_blocks.0.ff.w1.weight": weight,
                "decoder.transformer_blocks.0.ff.w1.comfy_quant": descriptor,
            }
        )

        target = "decoder.transformer_blocks.0.ff.net.0.proj"
        self.assertTrue(
            self.torch.equal(
                processed[f"{target}.weight"],
                self.torch.cat((weight[4:], weight[:4]), dim=0),
            )
        )
        self.assertTrue(self.torch.equal(processed[f"{target}.comfy_quant"], descriptor))

    def test_plain_conditioner_keeps_more_than_512_text_tokens(self):
        from models.minimax_h3.conditioner import MiniMaxH3Conditioner

        class RecordingTokenizer:
            def __init__(self, torch_module):
                self.torch = torch_module
                self.kwargs = None

            def __call__(self, _prompt, **kwargs):
                self.kwargs = kwargs
                return {
                    "input_ids": self.torch.arange(700).unsqueeze(0),
                    "attention_mask": self.torch.ones((1, 700), dtype=self.torch.long),
                }

        tokenizer = RecordingTokenizer(self.torch)
        conditioner = MiniMaxH3Conditioner(
            types.SimpleNamespace(),
            tokenizer=tokenizer,
            processor=None,
        )

        input_ids, attention_mask, _, _ = conditioner._plain_inputs(
            "long H3 prompt",
            self.torch.device("cpu"),
        )

        self.assertEqual(tuple(input_ids.shape), (1, 700))
        self.assertEqual(tuple(attention_mask.shape), (1, 700))
        self.assertNotIn("truncation", tokenizer.kwargs)
        self.assertNotIn("max_length", tokenizer.kwargs)

    def test_visual_conditioner_has_no_combined_text_media_cutoff(self):
        from models.minimax_h3.conditioner import MiniMaxH3Conditioner

        class ProcessorBatch(dict):
            def to(self, _device):
                return self

        class RecordingProcessor:
            def __init__(self, torch_module):
                self.torch = torch_module
                self.kwargs = None

            def __call__(self, **kwargs):
                self.kwargs = kwargs
                return ProcessorBatch({
                    "input_ids": self.torch.arange(5000).unsqueeze(0),
                    "attention_mask": self.torch.ones((1, 5000), dtype=self.torch.long),
                })

        processor = RecordingProcessor(self.torch)
        conditioner = MiniMaxH3Conditioner(
            types.SimpleNamespace(),
            tokenizer=None,
            processor=processor,
        )

        input_ids, attention_mask, _, _ = conditioner._vision_inputs(
            "long H3 prompt",
            [object()],
            self.torch.device("cpu"),
        )

        self.assertEqual(tuple(input_ids.shape), (1, 5000))
        self.assertEqual(tuple(attention_mask.shape), (1, 5000))
        self.assertNotIn("truncation", processor.kwargs)
        self.assertNotIn("max_length", processor.kwargs)

    def test_gguf_vision_forward_uses_cuda_fp16_autocast(self):
        from models.minimax_h3.conditioner import MiniMaxH3Conditioner

        visual = mock.Mock(return_value=("image embeds", ["deepstack"]))
        qwen = types.SimpleNamespace(visual=visual)
        conditioner = MiniMaxH3Conditioner(
            qwen,
            tokenizer=None,
            processor=None,
            gguf_vision_autocast=True,
        )
        pixels = mock.Mock()
        pixels.to.return_value = pixels
        grid = mock.Mock()
        grid.to.return_value = grid
        device = self.torch.device("cuda")

        with mock.patch(
            "models.minimax_h3.conditioner.torch.autocast",
            return_value=nullcontext(),
        ) as autocast:
            result = conditioner._encode_visual(pixels, grid, device)

        autocast.assert_called_once_with(
            device_type="cuda",
            dtype=self.torch.float16,
        )
        pixels.to.assert_called_once_with(
            device=device,
            dtype=self.torch.float32,
        )
        grid.to.assert_called_once_with(device)
        visual.assert_called_once_with(pixels, grid_thw=grid)
        self.assertEqual(result, ("image embeds", ["deepstack"]))

    def test_non_gguf_vision_forward_keeps_existing_precision_path(self):
        from models.minimax_h3.conditioner import MiniMaxH3Conditioner

        visual = mock.Mock(return_value=("image embeds", []))
        conditioner = MiniMaxH3Conditioner(
            types.SimpleNamespace(visual=visual),
            tokenizer=None,
            processor=None,
            gguf_vision_autocast=False,
        )
        pixels = mock.Mock()
        pixels.to.return_value = pixels
        grid = mock.Mock()
        grid.to.return_value = grid

        with mock.patch(
            "models.minimax_h3.conditioner.torch.autocast",
        ) as autocast:
            result = conditioner._encode_visual(
                pixels,
                grid,
                self.torch.device("cuda"),
            )

        autocast.assert_not_called()
        visual.assert_called_once_with(pixels, grid_thw=grid)
        self.assertEqual(result, ("image embeds", []))

    def test_audio_resampling_stays_on_cpu_with_a_non_cpu_default_device(self):
        from models.minimax_h3.minimax_h3_main import _prepare_stereo_waveform

        # MMGP changes the default device to CUDA. Use meta to expose implicit
        # helper allocations without reserving VRAM or requiring a GPU.
        waveform = self.torch.stack([
            self.torch.linspace(-0.5, 0.5, 960, device="cpu"),
            self.torch.linspace(0.75, -0.25, 960, device="cpu"),
        ], dim=1)
        for sample_rate in (44100, 48000):
            with self.subTest(sample_rate=sample_rate):
                expected = _prepare_stereo_waveform(waveform, sample_rate, 720)
                with self.torch.device("meta"):
                    actual = _prepare_stereo_waveform(waveform, sample_rate, 720)
                    self.assertEqual(self.torch.empty(0).device.type, "meta")
                self.assertEqual(actual.device.type, "cpu")
                self.assertEqual(tuple(actual.shape), (2, 720))
                self.assertTrue(self.torch.equal(actual, expected))
                self.assertFalse(self.torch.equal(actual[0], actual[1]))

    def test_fl2va_overlap_splits_motion_history_and_boundary_frame(self):
        from models.minimax_h3.minimax_h3_main import (
            _build_frozen_control_video,
            _prepare_stereo_waveform,
            _split_continuation_video,
        )

        video = self.torch.arange(3 * 35 * 2 * 2).reshape(3, 35, 2, 2)
        history, boundary, count = _split_continuation_video(video, 20)
        self.assertEqual(count, 18)
        self.assertEqual(tuple(history.shape), (3, 17, 2, 2))
        self.assertTrue(self.torch.equal(history, video[:, -18:-1]))
        self.assertTrue(self.torch.equal(boundary, video[:, -1:]))

        no_history = _split_continuation_video(video, 0)
        self.assertEqual(no_history, (None, None, 0))
        explicit = _split_continuation_video(
            video,
            18,
            has_explicit_start=True,
        )
        self.assertEqual(explicit, (None, None, 0))

        sample_major = self.torch.stack(
            [self.torch.arange(100), self.torch.arange(100) + 100],
            dim=1,
        ).float()
        stereo = _prepare_stereo_waveform(sample_major, 32000, 120)
        self.assertEqual(tuple(stereo.shape), (2, 120))
        self.assertTrue(self.torch.equal(stereo[0, :100], sample_major[:, 0]))
        self.assertTrue(self.torch.equal(stereo[1, :100], sample_major[:, 1]))
        self.assertEqual(float(stereo[:, 100:].abs().sum()), 0.0)
        unpadded = _prepare_stereo_waveform(
            sample_major,
            32000,
            120,
            pad=False,
        )
        self.assertEqual(tuple(unpadded.shape), (2, 100))

        prefix = self.torch.full((3, 3, 2, 2), -0.5)
        control = self.torch.arange(3 * 5 * 2 * 2).reshape(3, 5, 2, 2)
        control = control.float().div(control.max()).mul(2).sub(1)
        frozen = _build_frozen_control_video(
            control,
            prefix,
            frame_num=9,
            prefix_frames_count=2,
            height=2,
            width=2,
        )
        self.assertEqual(tuple(frozen.shape), (3, 9, 2, 2))
        self.assertTrue(self.torch.equal(frozen[:, :2], prefix[:, -2:]))
        self.assertTrue(self.torch.equal(frozen[:, 2:7], control))
        self.assertTrue(
            self.torch.equal(
                frozen[:, 7:],
                control[:, -1:].repeat(1, 2, 1, 1),
            )
        )
        combined_guide = self.torch.cat([prefix[:, -2:], control], dim=1)
        deduplicated = _build_frozen_control_video(
            combined_guide,
            prefix,
            frame_num=7,
            prefix_frames_count=2,
            height=2,
            width=2,
        )
        self.assertTrue(self.torch.equal(deduplicated, combined_guide))

    def test_video_to_video_mask_mapping_and_source_reinjection(self):
        from models.minimax_h3.minimax_h3_main import (
            _reinject_video_source,
            _resize_video_mask,
        )

        mask = self.torch.zeros((1, 5, 4, 4), dtype=self.torch.float32)
        mask[:, :2] = 1.0
        latent_mask = _resize_video_mask(
            mask,
            latent_shape=(3, 2, 2),
            clip_length=17,
            temporal_ratio=4,
        )
        self.assertEqual(tuple(latent_mask.shape), (1, 1, 3, 2, 2))
        self.assertTrue(self.torch.all(latent_mask[:, :, 0] == 1))
        self.assertTrue(self.torch.all(latent_mask[:, :, 1] == 1))
        self.assertTrue(self.torch.all(latent_mask[:, :, 2] == 0))

        video_rows = self.torch.zeros((2, 1), dtype=self.torch.float32)
        source_rows = self.torch.zeros_like(video_rows)
        source_noise = self.torch.ones_like(video_rows)
        editable = self.torch.tensor([[1.0], [0.0]])
        buffer = self.torch.empty_like(video_rows)
        _reinject_video_source(
            video_rows,
            source_rows,
            source_noise,
            editable,
            0.5,
            buffer,
        )
        self.assertEqual(float(video_rows[0]), 0.0)
        self.assertEqual(float(video_rows[1]), 0.5)

    def test_packed_sequence_places_visual_and_audio_history_before_target(self):
        from models.minimax_h3.packing import (
            MINIMAX_H3_AUDIO_TAG,
            MINIMAX_H3_VIDEO_TAG,
            build_packed_sequence,
            build_row_timesteps,
        )

        layout = build_packed_sequence(
            self.torch.tensor([1, 1]),
            num_latent_frames=7,
            latent_height=4,
            latent_width=4,
            num_audio_latents=4,
            patch_size=(1, 2, 2),
            keyframe_anchors=(("history", 5), ("first", 1)),
            audio_condition_anchors=(("history", 27), ("first", 2)),
        )
        self.assertEqual(layout.sequence_length, 120)
        self.assertEqual(layout.num_condition_video_rows, 24)
        self.assertEqual(layout.num_condition_audio_rows, 58)
        self.assertEqual(int(layout.video_indices[0]), 2)
        self.assertEqual(int(layout.video_indices[24]), 92)
        self.assertEqual(int(layout.audio_indices[0]), 26)
        self.assertEqual(int(layout.audio_indices[58]), 84)
        self.assertTrue(
            self.torch.all(
                layout.token_tags[layout.video_indices] == MINIMAX_H3_VIDEO_TAG
            )
        )
        self.assertTrue(
            self.torch.all(
                layout.token_tags[layout.audio_indices] == MINIMAX_H3_AUDIO_TAG
            )
        )
        target_origin = layout.position_ids[92, 0]
        self.assertAlmostEqual(
            float(layout.position_ids[84, 0]),
            float(target_origin),
        )
        self.assertGreater(float(target_origin), 2.0)

        unique, inverse = build_row_timesteps(
            layout,
            video_timestep=0.5,
            audio_timestep=0.25,
            condition_video_timestep=0.999,
            condition_audio_timestep=1.0,
        )
        self.assertTrue(
            self.torch.allclose(
                unique,
                self.torch.tensor([0.25, 0.5, 0.999, 1.0]),
            )
        )
        self.assertEqual(inverse.shape[0], layout.sequence_length)

        frozen_layout = build_packed_sequence(
            self.torch.tensor([1, 1]),
            num_latent_frames=7,
            latent_height=4,
            latent_width=4,
            num_audio_latents=4,
            patch_size=(1, 2, 2),
            target_condition_audio_latents=2,
            target_condition_video_frames=7,
        )
        frozen_unique, frozen_inverse = build_row_timesteps(
            frozen_layout,
            video_timestep=0.5,
            audio_timestep=0.25,
            condition_video_timestep=0.999,
            condition_audio_timestep=1.0,
        )
        frozen_rows = frozen_unique[frozen_inverse]
        target_audio = frozen_layout.audio_indices
        self.assertTrue(self.torch.all(frozen_rows[target_audio[:2]] == 1.0))
        self.assertTrue(self.torch.all(frozen_rows[target_audio[4:6]] == 1.0))
        self.assertTrue(
            self.torch.all(frozen_rows[frozen_layout.video_indices] == 1.0)
        )

    def test_ref2va_manifest_limits_and_visual_reference_requirement(self):
        from models.minimax_h3.ref2va import validate_reference_manifest
        from models.minimax_h3.reference_manifest import (
            apply_exact_drive_audio_prompt_contract,
            split_exact_drive_audio_reference,
        )

        manifest = validate_reference_manifest(
            [
                {"type": "image", "path": "portrait.png", "role": "Lead actor"},
                {"type": "audio", "path": "voice.wav", "role": "Lead voice"},
                {
                    "type": "video",
                    "path": "movement.mp4",
                    "audio_path": "replacement-voice.wav",
                    "include_audio": True,
                    "role": "Movement reference",
                },
            ],
            require_files=False,
        )
        self.assertEqual([item["type"] for item in manifest], ["image", "audio", "video"])
        self.assertEqual(manifest[0]["role"], "Lead actor")
        self.assertEqual(manifest[0]["image_intent"], "identity")
        self.assertFalse(manifest[0]["remove_background"])
        self.assertEqual(manifest[1]["audio_intent"], "voice")
        self.assertTrue(manifest[2]["include_audio"])
        self.assertEqual(manifest[2]["audio_path"], "replacement-voice.wav")

        with self.assertRaisesRegex(ValueError, "cannot be used alone"):
            validate_reference_manifest(
                [{"type": "audio", "path": "voice.wav"}],
                require_files=False,
            )
        with self.assertRaisesRegex(ValueError, "at most 9 image"):
            validate_reference_manifest(
                [{"type": "image", "path": f"portrait-{index}.png"} for index in range(10)],
                require_files=False,
            )
        with self.assertRaisesRegex(ValueError, "invalid audio intent"):
            validate_reference_manifest(
                [
                    {"type": "image", "path": "portrait.png"},
                    {"type": "audio", "path": "voice.wav", "audio_intent": "mystery"},
                ],
                require_files=False,
            )
        with self.assertRaisesRegex(ValueError, "invalid image intent"):
            validate_reference_manifest(
                [
                    {
                        "type": "image",
                        "path": "portrait.png",
                        "image_intent": "mystery",
                    },
                ],
                require_files=False,
            )

        isolated_character = validate_reference_manifest(
            [
                {
                    "type": "image",
                    "path": "portrait.png",
                    "image_intent": "identity",
                    "library_character_id": "saved-lead",
                },
                {
                    "type": "image",
                    "path": "room.png",
                    "image_intent": "scene",
                    "remove_background": True,
                },
            ],
            require_files=False,
        )
        self.assertFalse(isolated_character[0]["remove_background"])
        self.assertFalse(isolated_character[1]["remove_background"])
        explicitly_isolated = validate_reference_manifest(
            [
                {
                    "type": "image",
                    "path": "portrait.png",
                    "image_intent": "identity",
                    "library_character_id": "saved-lead",
                    "remove_background": True,
                },
            ],
            require_files=False,
        )
        self.assertTrue(explicitly_isolated[0]["remove_background"])
        with self.assertRaisesRegex(ValueError, "remove_background must be true or false"):
            validate_reference_manifest(
                [
                    {
                        "type": "image",
                        "path": "portrait.png",
                        "remove_background": "yes",
                    },
                ],
                require_files=False,
            )

        with self.assertRaisesRegex(ValueError, "one Music / performance timeline"):
            validate_reference_manifest(
                [
                    {"type": "image", "path": "portrait.png"},
                    {"type": "audio", "path": "song-a.wav", "audio_intent": "drive"},
                    {"type": "audio", "path": "song-b.wav", "audio_intent": "drive"},
                ],
                require_files=False,
            )

        runtime, drive_path, drive_ordinal = split_exact_drive_audio_reference(
            [
                {
                    "type": "video",
                    "path": "motion.mp4",
                    "audio_path": "motion.wav",
                    "include_audio": True,
                },
                {"type": "image", "path": "portrait.png"},
                {"type": "audio", "path": "song.wav", "audio_intent": "drive"},
                {"type": "audio", "path": "voice.wav", "audio_intent": "voice"},
            ]
        )
        self.assertEqual(drive_path, "song.wav")
        self.assertEqual(drive_ordinal, 2)
        self.assertEqual(
            [item.get("path") for item in runtime],
            ["motion.mp4", "portrait.png", "voice.wav"],
        )
        repaired = apply_exact_drive_audio_prompt_contract(
            "<Audio 2> drives the song; <Audio 3> defines the voice. "
            "non_diegetic_music: Audio 2",
            drive_ordinal,
        )
        self.assertIn("EXACT TARGET SOUNDTRACK", repaired)
        self.assertNotIn("<Audio 2> drives", repaired)
        self.assertIn("<Audio 2> defines the voice", repaired)
        self.assertIn("non_diegetic_music: the exact target soundtrack", repaired)

    def test_ref2va_isolates_only_opted_in_identity_portraits(self):
        from PIL import Image

        from models.minimax_h3.ref2va import prepare_references

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = []
            for name, color in (
                ("character.png", "red"),
                ("plain.png", "green"),
                ("scene.png", "blue"),
            ):
                path = root / name
                Image.new("RGB", (32, 32), color).save(path)
                paths.append(path)

            isolated = Image.new("RGB", (32, 32), "white")
            with mock.patch(
                "models.minimax_h3.ref2va.isolate_reference_image_background",
                return_value=isolated,
            ) as isolate:
                references = prepare_references(
                    [
                        {
                            "type": "image",
                            "path": str(paths[0]),
                            "image_intent": "identity",
                            "remove_background": True,
                        },
                        {
                            "type": "image",
                            "path": str(paths[1]),
                            "image_intent": "identity",
                        },
                        {
                            "type": "image",
                            "path": str(paths[2]),
                            "image_intent": "scene",
                            "remove_background": True,
                        },
                    ],
                    num_frames=24,
                    target_height=32,
                    target_width=32,
                )

        isolate.assert_called_once_with(str(paths[0]))
        self.assertEqual(references[0].image.getpixel((0, 0)), (255, 255, 255))
        self.assertEqual(references[1].image.getpixel((0, 0)), (0, 128, 0))
        self.assertEqual(references[2].image.getpixel((0, 0)), (0, 0, 255))

    def test_ref2va_music_references_advance_while_voice_reuses_its_start(self):
        from PIL import Image

        from models.minimax_h3.ref2va import prepare_references

        waveform = self.torch.arange(60, dtype=self.torch.float32).reshape(1, -1)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            image_path = root / "person.png"
            Image.new("RGB", (32, 32), "white").save(image_path)
            audio_paths = []
            for name in ("timeline.wav", "style.wav", "voice.wav"):
                path = root / name
                path.write_bytes(b"reference")
                audio_paths.append(path)

            with mock.patch(
                "models.minimax_h3.ref2va.decode_reference_audio",
                return_value=(waveform, 10),
            ), mock.patch(
                "models.minimax_h3.ref2va._decode_timeline_audio_window",
                side_effect=lambda _path, start, duration: (
                    waveform[:, round(start * 10):round((start + duration) * 10)], 10,
                ),
            ), mock.patch(
                "models.minimax_h3.ref2va.extract_reference_audio_window",
                side_effect=lambda path, *_args, **_kwargs: path,
            ):
                references = prepare_references(
                    [
                        {"type": "image", "path": str(image_path)},
                        {
                            "type": "audio",
                            "path": str(audio_paths[0]),
                            "audio_intent": "drive",
                            "effective_duration_seconds": 5.0,
                        },
                        {
                            "type": "audio",
                            "path": str(audio_paths[1]),
                            "audio_intent": "style",
                            "effective_duration_seconds": 5.0,
                        },
                        {
                            "type": "audio",
                            "path": str(audio_paths[2]),
                            "audio_intent": "voice",
                            "effective_duration_seconds": 5.0,
                        },
                    ],
                    num_frames=24,
                    target_height=32,
                    target_width=32,
                    audio_sample_rate=10,
                    timeline_start_frame=48,
                )

        expected_timeline = self.torch.arange(20, 30, dtype=self.torch.float32)
        expected_voice = self.torch.arange(0, 10, dtype=self.torch.float32)
        self.assertTrue(self.torch.equal(references[1].waveform[0], expected_timeline))
        self.assertTrue(self.torch.equal(references[2].waveform[0], expected_timeline))
        self.assertTrue(self.torch.equal(references[3].waveform[0], expected_voice))
        self.assertTrue(self.torch.equal(references[1].waveform[0], references[1].waveform[1]))

    def test_ref2va_music_timeline_does_not_restart_after_reference_ends(self):
        from models.minimax_h3.ref2va import prepare_reference_waveform

        waveform = self.torch.arange(25, dtype=self.torch.float32).reshape(1, -1)
        segment = prepare_reference_waveform(
            waveform,
            sample_rate=10,
            target_sample_rate=10,
            max_duration=1.0,
            start_time=2.0,
            pad_to_duration=True,
        )
        self.assertEqual(tuple(segment.shape), (2, 10))
        self.assertTrue(
            self.torch.equal(
                segment[0],
                self.torch.tensor([20, 21, 22, 23, 24, 0, 0, 0, 0, 0], dtype=self.torch.float32),
            )
        )

    def test_ref2va_raw_prompt_gets_explicit_audio_semantics(self):
        from models.minimax_h3.ref2va import ensure_ref2va_prompt_relationships

        prompt = 'Blaine says, "Snap this." while fighting a villain.'
        voice = ensure_ref2va_prompt_relationships(
            prompt,
            [
                {"type": "image", "path": "blaine.png", "role": "Blaine"},
                {
                    "type": "audio",
                    "path": "blaine.wav",
                    "role": "Blaine",
                    "audio_intent": "voice",
                },
            ],
            duration_seconds=10,
        )
        self.assertIn("<Picture 1>", voice)
        self.assertIn("<Audio 1>", voice)
        self.assertIn("voice-timbre", voice)
        self.assertIn("without reusing the recording's words or timing", voice)
        self.assertIn("Scene-appropriate stereo ambience", voice)
        self.assertIn("subject_definitions:", voice)
        self.assertIn("detailed_description:", voice)
        self.assertIn("<d>[English] Snap this.</d>", voice)
        self.assertNotIn('"Snap this."', voice)
        self.assertIn("source background, framing, composition, and pose", voice)
        self.assertIn(
            "detailed_description: The target video maintains the requested visual style",
            voice,
        )
        self.assertIn("<Subject 1> (S1) in the voice referenced from <Audio 1>", voice)
        self.assertIn("fit naturally within the 10.00-second scene", voice)

        visible_text = ensure_ref2va_prompt_relationships(
            'A neon sign reading "OPEN ALL NIGHT" glows behind Blaine.',
            [{"type": "image", "path": "blaine.png", "role": "Blaine"}],
        )
        self.assertIn('sign reading "OPEN ALL NIGHT"', visible_text)
        self.assertNotIn("<d>[English] OPEN ALL NIGHT</d>", visible_text)

        drive = ensure_ref2va_prompt_relationships(
            "A singer performs.",
            [
                {"type": "image", "path": "singer.png"},
                {"type": "audio", "path": "song.wav", "audio_intent": "drive"},
            ],
        )
        self.assertIn("performance-driving audio timeline", drive)
        self.assertIn("reuse its audible content", drive)

        director_images = ensure_ref2va_prompt_relationships(
            "Two characters cross the room.",
            [
                {
                    "type": "image",
                    "path": "shot.png",
                    "role": "the planned shot",
                    "image_intent": "composition",
                },
                {
                    "type": "image",
                    "path": "room.png",
                    "role": "the dojo",
                    "image_intent": "scene",
                },
            ],
        )
        self.assertIn("soft composition and cast-layout reference", director_images)
        self.assertIn("environment and location", director_images)
        self.assertIn("rather than copying the picture as a frozen first frame", director_images)

        saved_video_character = ensure_ref2va_prompt_relationships(
            "Blaine walks into a new restaurant and speaks.",
            [
                {
                    "type": "audio",
                    "path": "blaine.wav",
                    "role": "Blaine",
                    "audio_intent": "voice",
                    "library_character_id": "saved-blaine",
                    "character_name": "Blaine",
                },
                {
                    "type": "video",
                    "path": "blaine.mp4",
                    "role": "Blaine",
                    "video_intent": "character",
                    "include_audio": False,
                    "library_character_id": "saved-blaine",
                    "character_name": "Blaine",
                },
            ],
        )
        self.assertIn("<Subject 1> is Blaine from <Video 1>", saved_video_character)
        self.assertIn("<Audio 1> is the voice-timbre reference for <Subject 1>", saved_video_character)
        self.assertIn("newly described target scene and action", saved_video_character)

        tagged = "<Picture 1> defines <Subject 1>."
        tagged_compiled = ensure_ref2va_prompt_relationships(
            tagged,
            [{"type": "image", "path": "singer.png"}],
        )
        self.assertTrue(tagged_compiled.startswith(tagged))
        self.assertIn("Identity references define subject appearance", tagged_compiled)

    def test_ref2va_scopes_saved_voices_to_each_window(self):
        from models.minimax_h3.ref2va import (
            ensure_ref2va_prompt_relationships,
            select_ref2va_window_voice_references,
        )

        references = []
        for name in ("Thanos", "Yoda", "Blaine"):
            key = name.casefold()
            references.extend(
                [
                    {
                        "type": "image",
                        "path": f"{key}.png",
                        "role": name,
                        "image_intent": "identity",
                        "library_character_id": f"saved-{key}",
                        "character_name": name,
                    },
                    {
                        "type": "audio",
                        "path": f"{key}.wav",
                        "role": f"{name} voice",
                        "audio_intent": "voice",
                        "library_character_id": f"saved-{key}",
                        "character_name": name,
                    },
                ]
            )
        structured = (
            "subject_definitions: <Subject 1> is Thanos, defined by <Picture 1>; "
            "<Audio 1> is Thanos voice. <Subject 2> is Yoda, defined by <Picture 2>; "
            "<Audio 2> is Yoda voice. <Subject 3> is Blaine, defined by <Picture 3>; "
            "<Audio 3> is Blaine voice.\n"
            "summary: A conversation.\n"
            "retention_analysis: <Audio 1>: reference. <Audio 2>: reference. "
            "<Audio 3>: reference.\n"
            "detailed_description: Thanos (S1) says <d>[English] Kneel.</d> "
            "Yoda (S2) replies <d>[English] No.</d>\n"
            "overall_soundscape: Swamp ambience.\nnon_diegetic_music: N/A"
        )

        scoped_prompt, scoped_refs, diagnostics = select_ref2va_window_voice_references(
            structured,
            references,
        )
        self.assertEqual(diagnostics["kept_roles"], ["Thanos", "Yoda"])
        self.assertEqual(diagnostics["omitted_roles"], ["Blaine"])
        self.assertEqual(len([item for item in scoped_refs if item["type"] == "image"]), 3)
        self.assertEqual(len([item for item in scoped_refs if item["type"] == "audio"]), 2)
        self.assertNotIn("<Audio 3>", scoped_prompt)
        for header in (
            "subject_definitions",
            "summary",
            "retention_analysis",
            "detailed_description",
            "overall_soundscape",
            "non_diegetic_music",
        ):
            self.assertRegex(scoped_prompt, rf"(?m)^{header}:")
        compiled = ensure_ref2va_prompt_relationships(scoped_prompt, scoped_refs)
        self.assertIn("Identity references define subject appearance", compiled)
        for header in (
            "subject_definitions",
            "summary",
            "retention_analysis",
            "detailed_description",
            "overall_soundscape",
            "non_diegetic_music",
        ):
            self.assertRegex(compiled, rf"(?m)^{header}:")

        blaine_window = structured.replace(
            "Thanos (S1) says <d>[English] Kneel.</d> Yoda (S2) replies <d>[English] No.</d>",
            "Blaine (S1) says <d>[English] Maestro is ready.</d>",
        )
        blaine_prompt, blaine_refs, blaine_diagnostics = (
            select_ref2va_window_voice_references(blaine_window, references)
        )
        self.assertEqual(blaine_diagnostics["kept_roles"], ["Blaine"])
        self.assertEqual(len([item for item in blaine_refs if item["type"] == "audio"]), 1)
        self.assertIn("<Audio 1> is Blaine voice", blaine_prompt)
        self.assertNotIn("<Audio 2>", blaine_prompt)
        self.assertNotIn("<Audio 3>", blaine_prompt)

        silent_prompt, silent_refs, silent_diagnostics = (
            select_ref2va_window_voice_references(
                "Yoda and Blaine silently cross the swamp with their mouths closed.",
                references,
            )
        )
        self.assertEqual(silent_diagnostics["voice_kept"], 0)
        self.assertEqual(len([item for item in silent_refs if item["type"] == "audio"]), 0)
        self.assertNotIn("<Audio", silent_prompt)

    def test_ref2va_repairs_legacy_collapsed_context_ir_boundaries(self):
        from models.minimax_h3.ref2va import ensure_ref2va_prompt_relationships

        references = [
            {
                "type": "image",
                "path": "thanos.png",
                "role": "Thanos",
                "image_intent": "identity",
                "library_character_id": "saved-thanos",
                "character_name": "Thanos",
            },
            {
                "type": "audio",
                "path": "thanos.wav",
                "role": "Thanos voice",
                "audio_intent": "voice",
                "library_character_id": "saved-thanos",
                "character_name": "Thanos",
            },
        ]
        collapsed = (
            "subject_definitions: <Subject 1> is Thanos, whose identity comes "
            "from <Picture 1>. summary: Thanos speaks in a swamp.\n\n"
            "retention_analysis: <Picture 1>: fully_preserved; <Audio 1>: "
            "reference. detailed_description: Thanos (S1) speaks: "
            "<d>[English] Tell me what you know.</d>\n\n"
            "overall_soundscape: Swamp ambience.\n\n"
            "non_diegetic_music: N/A"
        )

        compiled = ensure_ref2va_prompt_relationships(collapsed, references)

        offsets = []
        for header in (
            "subject_definitions",
            "summary",
            "retention_analysis",
            "detailed_description",
            "overall_soundscape",
            "non_diegetic_music",
        ):
            match = re.search(rf"(?m)^{header}:", compiled)
            self.assertIsNotNone(match)
            offsets.append(match.start())
        self.assertEqual(offsets, sorted(offsets))
        self.assertNotIn(". summary:", compiled)
        self.assertNotIn(". detailed_description:", compiled)

    def test_ref2va_strips_legacy_narration_controls_at_runtime(self):
        from models.minimax_h3.ref2va import ensure_ref2va_prompt_relationships

        references = [
            {
                "type": "image",
                "path": "thanos.png",
                "role": "Thanos",
                "image_intent": "identity",
                "library_character_id": "saved-thanos",
                "character_name": "Thanos",
            },
            {
                "type": "image",
                "path": "blaine.png",
                "role": "Blaine",
                "image_intent": "identity",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
            {
                "type": "audio",
                "path": "thanos.wav",
                "role": "Thanos",
                "audio_intent": "voice",
                "library_character_id": "saved-thanos",
                "character_name": "Thanos",
            },
            {
                "type": "audio",
                "path": "blaine.wav",
                "role": "Blaine",
                "audio_intent": "voice",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
        ]
        legacy = (
            "subject_definitions: Thanos wears armor. Blaine wears a black shirt "
            "<Subject 1> is Thanos from <Picture 1>. "
            "<Audio 1> is the voice-timbre reference for <Subject 1>. "
            "<Subject 2> is Blaine from <Picture 2>. "
            "<Audio 2> is the voice-timbre reference for <Subject 2>.\n\n"
            "summary: Thanos visibly delivers the assigned dialogue line. Then Blaine waves.\n\n"
            "retention_analysis: <Picture 1>: fully_preserved; <Picture 2>: fully_preserved.\n\n"
            "detailed_description: Visual direction only, never spoken narration: "
            "The scene is a swamp. Thanos (S1) speaks, only Thanos's mouth moves "
            "while every other visible mouth stays closed: "
            "<d>[English] Tell me what you know.</d>. Immediately after the line, "
            "the speaker closes their mouth. Blaine (S2) replies, only Blaine's "
            "mouth moves while every other visible mouth stays closed: "
            "<d>[English] I created Maestro.</d>. Only the tagged words are spoken "
            "once in order. Outside those lines, there are no additional spoken "
            "words, muttering, or gibberish.\n\n"
            "overall_soundscape: Swamp ambience.\n\nnon_diegetic_music: N/A"
        )

        compiled = ensure_ref2va_prompt_relationships(legacy, references)

        subject_block = compiled.split("\n\nsummary:", 1)[0]
        self.assertNotIn("Thanos wears armor", subject_block)
        self.assertTrue(subject_block.startswith("subject_definitions: <Subject 1>"))
        self.assertNotIn("never spoken narration", compiled)
        self.assertNotIn("only Thanos's mouth moves", compiled)
        self.assertNotIn("every other visible mouth", compiled)
        self.assertNotIn("visibly delivers the assigned dialogue line", compiled)
        self.assertIn("<Subject 1> (S1)", compiled)
        self.assertIn("<Subject 2> (S2)", compiled)
        self.assertIn("<Audio 1>", compiled)
        self.assertIn("<Audio 2>", compiled)

    def test_ref2va_manual_dialogue_follows_saved_character_names_not_quote_order(self):
        from models.minimax_h3.ref2va import ensure_ref2va_prompt_relationships

        references = [
            {
                "type": "image",
                "path": "blaine.png",
                "role": "Blaine",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
            {
                "type": "audio",
                "path": "blaine.wav",
                "role": "Blaine voice",
                "audio_intent": "voice",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
            {
                "type": "image",
                "path": "yoda.png",
                "role": "Yoda",
                "library_character_id": "saved-yoda",
                "character_name": "Yoda",
            },
            {
                "type": "audio",
                "path": "yoda.wav",
                "role": "Yoda voice",
                "audio_intent": "voice",
                "library_character_id": "saved-yoda",
                "character_name": "Yoda",
            },
        ]
        compiled = ensure_ref2va_prompt_relationships(
            'Yoda says, "Do or do not." Blaine replies, "I understand."',
            references,
            duration_seconds=10,
        )

        self.assertIn("<Subject 1> is Blaine", compiled)
        self.assertIn("<Subject 2> is Yoda", compiled)
        self.assertIn("<Audio 1> is the voice-timbre reference for <Subject 1>", compiled)
        self.assertIn("<Audio 2> is the voice-timbre reference for <Subject 2>", compiled)
        self.assertIn(
            "Yoda says, <Subject 2> (S1) in the voice referenced from <Audio 2>, "
            "<d>[English] Do or do not.</d>",
            compiled,
        )
        self.assertIn(
            "Blaine replies, <Subject 1> (S2) in the voice referenced from <Audio 1>, "
            "<d>[English] I understand.</d>",
            compiled,
        )
        self.assertNotIn("No other subject repeats, echoes, mouths, or paraphrases", compiled)
        self.assertIn("target environment", compiled)

        object_cue = ensure_ref2va_prompt_relationships(
            'Blaine turns to Yoda and says, "Stay behind me."',
            references,
        )
        self.assertIn(
            "Blaine turns to Yoda and says, <Subject 1> (S1) "
            "in the voice referenced from <Audio 1>, "
            "<d>[English] Stay behind me.</d>",
            object_cue,
        )

        postposed = ensure_ref2va_prompt_relationships(
            '"Patience," replies Yoda.',
            references,
        )
        self.assertIn(
            "<Subject 2> (S1) in the voice referenced from <Audio 2>, "
            "<d>[English] Patience,</d> replies Yoda",
            postposed,
        )

        manually_tagged = ensure_ref2va_prompt_relationships(
            "Blaine shows Maestro to Yoda. Yoda nods thoughtfully. "
            "<d>Saved characters, an Editor, and push notifications, Maestro has. "
            "Powerful, your creation tools have become.</d>",
            references,
        )
        self.assertIn(
            "Yoda nods thoughtfully. <Subject 2> (S1) in the voice referenced "
            "from <Audio 2>, <d>Saved characters",
            manually_tagged,
        )

        pronoun_continuation = ensure_ref2va_prompt_relationships(
            "Yoda studies the interface beside Blaine. He pauses before answering. "
            "<d>Useful, this will be.</d>",
            references,
        )
        self.assertIn(
            "<Subject 2> (S1) in the voice referenced from <Audio 2>, "
            "<d>Useful, this will be.</d>",
            pronoun_continuation,
        )

    def test_ref2va_runtime_repairs_structured_speakers_and_rejects_ambiguity(self):
        from models.minimax_h3.ref2va import ensure_ref2va_prompt_relationships

        references = [
            {
                "type": "image",
                "path": "blaine.png",
                "role": "Blaine",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
            {
                "type": "image",
                "path": "yoda.png",
                "role": "Yoda",
                "library_character_id": "saved-yoda",
                "character_name": "Yoda",
            },
        ]
        structured = (
            "subject_definitions: <Picture 1> defines <Subject 1>; "
            "<Picture 2> defines <Subject 2>.\n\n"
            "detailed_description: Yoda (S1) speaks: "
            "<d>[English] Ready, you are.</d>. Blaine (S2) replies: "
            "<d>[English] Ready.</d>"
        )
        repaired = ensure_ref2va_prompt_relationships(structured, references)
        self.assertIn("Yoda <Subject 2> (S1) speaks", repaired)
        self.assertIn("Blaine <Subject 1> (S2) replies", repaired)

        guest = ensure_ref2va_prompt_relationships(
            'Someone says, "Hello there."',
            references,
        )
        self.assertIn('Someone says, (S1) <d>[English] Hello there.</d>', guest)
        self.assertNotIn('Someone <Subject', guest)

    def test_ref2va_keeps_structured_reference_ordinals_stable(self):
        from models.minimax_h3.ref2va import (
            align_ref2va_voice_reference_order,
            ensure_ref2va_prompt_relationships,
        )

        references = [
            {
                "type": "image",
                "path": "yoda.png",
                "role": "Yoda",
                "library_character_id": "saved-yoda",
                "character_name": "Yoda",
            },
            {
                "type": "audio",
                "path": "yoda.wav",
                "role": "Yoda",
                "audio_intent": "voice",
                "library_character_id": "saved-yoda",
                "character_name": "Yoda",
            },
            {
                "type": "image",
                "path": "blaine.png",
                "role": "Blaine",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
            {
                "type": "audio",
                "path": "blaine.wav",
                "role": "Blaine",
                "audio_intent": "voice",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
        ]
        structured = (
            'subject_definitions: <Subject 1> (S2) is the stable character "Yoda". '
            '<Picture 1> defines this Subject. <Audio 1> is Yoda voice. '
            '<Subject 2> (S1) is the stable character "Blaine". '
            '<Picture 2> defines this Subject. <Audio 2> is Blaine voice.\n'
            'summary: A conversation.\n'
            'retention_analysis: <Audio 1>: reference. <Audio 2>: reference.\n'
            'detailed_description: Blaine says, (S1) '
            '<d>[English] Master Yoda, how powerful is Maestro?</d> '
            'Yoda replies, (S2) <d>[English] Powerful, it has become.</d>\n'
            'overall_soundscape: Swamp ambience.\nnon_diegetic_music: N/A'
        )

        aligned_prompt, aligned_references, remap = (
            align_ref2va_voice_reference_order(structured, references)
        )

        self.assertEqual(remap, {})
        self.assertEqual(aligned_prompt, structured)
        self.assertEqual(
            [entry["character_name"] for entry in aligned_references],
            ["Yoda", "Blaine", "Yoda", "Blaine"],
        )

        compiled = ensure_ref2va_prompt_relationships(
            aligned_prompt,
            aligned_references,
        )
        self.assertIn(
            "Blaine says, <Subject 2> (S1) in the voice referenced from <Audio 2>, "
            "<d>[English] Master Yoda, how powerful is Maestro?</d>",
            compiled,
        )
        self.assertIn(
            "Yoda replies, <Subject 1> (S2) in the voice referenced from <Audio 1>, "
            "<d>[English] Powerful, it has become.</d>",
            compiled,
        )

        with self.assertRaisesRegex(ValueError, "could not determine which referenced character"):
            ensure_ref2va_prompt_relationships(
                "Blaine and Yoda study the interface together. They answer in unison. "
                "<d>Ready.</d>",
                references,
            )

        with self.assertRaisesRegex(ValueError, "could not determine which referenced character"):
            ensure_ref2va_prompt_relationships(
                "subject_definitions: <Picture 1> and <Picture 2>.\n\n"
                "detailed_description: (S3) <d>[English] Hello there.</d>",
                references,
            )

        repaired_marker = ensure_ref2va_prompt_relationships(
            "subject_definitions: <Picture 1> and <Picture 2>.\n\n"
            "detailed_description: Yoda (S3) speaks: "
            "<d>[English] Hello there.</d>",
            references,
        )
        self.assertIn("Yoda <Subject 1> (S1)", repaired_marker)
        self.assertNotIn("Yoda (S3)", repaired_marker)

    def test_ref2va_does_not_bind_named_guest_speakers_to_the_only_saved_character(self):
        from models.minimax_h3.ref2va import (
            ensure_ref2va_prompt_relationships,
            select_ref2va_window_voice_references,
        )

        references = [
            {
                "type": "image",
                "path": "blaine.png",
                "role": "Blaine",
                "image_intent": "identity",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
            {
                "type": "audio",
                "path": "blaine.wav",
                "role": "Blaine voice",
                "audio_intent": "voice",
                "library_character_id": "saved-blaine",
                "character_name": "Blaine",
            },
        ]
        guest_window = (
            "subject_definitions: <Subject 1> is Blaine from <Picture 1>; "
            "<Audio 1> is Blaine's voice.\n\n"
            "summary: Rachel questions Blaine.\n\n"
            "retention_analysis: <Picture 1>: fully_preserved; <Audio 1>: reference.\n\n"
            "detailed_description: Rachel (S1) asks, "
            "<d>[English] Uh, can we help you?</d>\n\n"
            "overall_soundscape: Coffee shop ambience.\n\n"
            "non_diegetic_music: N/A"
        )

        scoped_prompt, scoped_refs, diagnostics = select_ref2va_window_voice_references(
            guest_window,
            references,
        )

        self.assertEqual(diagnostics["voice_kept"], 0)
        self.assertEqual([item["type"] for item in scoped_refs], ["image"])
        self.assertNotIn("<Audio", scoped_prompt)
        compiled_guest = ensure_ref2va_prompt_relationships(scoped_prompt, scoped_refs)
        self.assertIn("Rachel (S1) asks", compiled_guest)
        self.assertNotIn("Rachel <Subject 1>", compiled_guest)

        mixed = ensure_ref2va_prompt_relationships(
            'Rachel asks, "Uh, can we help you?" Blaine responds, "Glad you asked."',
            references,
        )
        self.assertIn("Rachel asks, (S1) <d>[English] Uh, can we help you?</d>", mixed)
        self.assertIn(
            "Blaine responds, <Subject 1> (S2) in the voice referenced from <Audio 1>, "
            "<d>[English] Glad you asked.</d>",
            mixed,
        )

    def test_ref2va_manual_tagged_dialogue_aligns_the_addressed_character_correctly(self):
        from models.minimax_h3.ref2va import (
            align_ref2va_voice_reference_order,
            ensure_ref2va_prompt_relationships,
        )

        references = [
            {
                "type": "image",
                "path": "yoda.png",
                "role": "Yoda",
                "library_character_id": "saved-yoda",
                "character_name": "Yoda",
            },
            {
                "type": "audio",
                "path": "yoda.wav",
                "role": "Yoda",
                "audio_intent": "voice",
                "library_character_id": "saved-yoda",
                "character_name": "Yoda",
            },
            {
                "type": "image",
                "path": "thanos.png",
                "role": "Thanos",
                "library_character_id": "saved-thanos",
                "character_name": "Thanos",
            },
            {
                "type": "audio",
                "path": "thanos.wav",
                "role": "Thanos",
                "audio_intent": "voice",
                "library_character_id": "saved-thanos",
                "character_name": "Thanos",
            },
        ]
        manual_prompt = (
            "Yoda is in Dagobah, a remote swamp-covered planet. "
            "Thanos is standing in the swamp and says to Yoda, "
            "<d>small green creature, tell me about Maestro version two.</d>"
            "Yoda waves his hand slowly while saying, "
            "<d>Powerful, Maestro has become.</d> "
            "Thanos responds <d>as all things should be.</d>"
        )

        aligned_prompt, aligned_references, remap = (
            align_ref2va_voice_reference_order(manual_prompt, references)
        )

        self.assertEqual(remap, {})
        self.assertEqual(
            [entry["character_name"] for entry in aligned_references],
            ["Yoda", "Thanos", "Yoda", "Thanos"],
        )

        compiled = ensure_ref2va_prompt_relationships(
            aligned_prompt,
            aligned_references,
            duration_seconds=14.38,
        )
        self.assertIn("<Subject 1> is Yoda", compiled)
        self.assertIn("<Subject 2> is Thanos", compiled)
        self.assertIn(
            "Thanos is standing in the swamp and says to Yoda, "
            "<Subject 2> (S1) in the voice referenced from <Audio 2>, "
            "<d>small green creature, tell me about Maestro version two.</d>",
            compiled,
        )
        self.assertIn(
            "Yoda waves his hand slowly while saying, <Subject 1> (S2) "
            "in the voice referenced from <Audio 1>, "
            "<d>Powerful, Maestro has become.</d>",
            compiled,
        )
        self.assertIn(
            "Thanos responds <Subject 2> (S1) in the voice referenced from <Audio 2>, "
            "<d>as all things should be.</d>",
            compiled,
        )

    def test_ref2va_reference_detail_policy_is_bounded_and_grid_aligned(self):
        from models.minimax_h3.ref2va import (
            resolve_reference_image_size,
            resolve_reference_video_size,
        )

        matched = resolve_reference_image_size(
            900,
            1600,
            detail="match",
            target_height=480,
            target_width=864,
        )
        maximum = resolve_reference_image_size(
            900,
            1600,
            detail="max",
            target_height=480,
            target_width=864,
        )
        self.assertEqual(matched, (864, 480))
        self.assertEqual(maximum, (3648, 2048))
        self.assertTrue(all(size % 32 == 0 for size in matched + maximum))

        matched_video = resolve_reference_video_size(
            1272,
            720,
            detail="match",
            target_height=544,
            target_width=960,
        )
        maximum_video = resolve_reference_video_size(
            1272,
            720,
            detail="max",
            target_height=544,
            target_width=960,
        )
        self.assertEqual(matched_video, (544, 960))
        self.assertEqual(maximum_video, (768, 1344))
        self.assertLessEqual(
            matched_video[0] * matched_video[1],
            544 * 960,
        )

    def test_transformer_supports_full_and_pruned_modulation_and_split_qkv(self):
        from models.minimax_h3.transformer import (
            MiniMaxH3Transformer,
            get_linear_split_map,
        )

        common = {
            "hidden_size": 32,
            "num_layers": 1,
            "token_refiner_layers": 1,
            "num_attention_heads": 2,
            "attention_head_dim": 8,
            "ffn_dim": 64,
            "video_channels": 4,
            "audio_channels": 4,
            "text_dim": 16,
            "timestep_input_dim": 8,
            "time_embed_hidden_size": 32,
            "rope_freq_dim": 2,
            "dtype": self.torch.float32,
        }
        pruned = MiniMaxH3Transformer(curve_grid=17, curve_dim=8, **common)
        full = MiniMaxH3Transformer(curve_grid=None, curve_dim=32, **common)
        self.assertTrue(pruned.use_adaln_curves)
        self.assertTrue(hasattr(pruned, "adaln_t_table"))
        self.assertFalse(hasattr(pruned, "time_embedder"))
        self.assertFalse(full.use_adaln_curves)
        self.assertTrue(hasattr(full, "time_embedder"))
        self.assertFalse(hasattr(full, "adaln_t_table"))

        contiguous = get_linear_split_map(4)
        contiguous_handler = contiguous["qkv_proj"]["split_handlers"]["weight"]
        contiguous_source = self.torch.arange(12, dtype=self.torch.float32).view(12, 1)
        contiguous_parts = contiguous_handler(
            contiguous_source,
            0,
            [4, 4, 4],
            {"info": contiguous["qkv_proj"]},
        )
        self.assertEqual(
            [part.flatten().tolist() for part in contiguous_parts],
            [[0.0, 1.0, 2.0, 3.0], [4.0, 5.0, 6.0, 7.0], [8.0, 9.0, 10.0, 11.0]],
        )
        self.assertEqual(
            len({part.untyped_storage().data_ptr() for part in contiguous_parts}),
            3,
        )
        self.assertNotEqual(
            contiguous_parts[0].untyped_storage().data_ptr(),
            contiguous_source.untyped_storage().data_ptr(),
        )
        interleaved = get_linear_split_map(
            4,
            interleaved=True,
            num_attention_heads=2,
            attention_head_dim=2,
        )
        handler = interleaved["qkv_proj"]["split_handlers"]["weight"]
        source = self.torch.arange(12, dtype=self.torch.float32).view(12, 1)
        query, key, value = handler(
            source,
            0,
            [4, 4, 4],
            {"info": interleaved["qkv_proj"]},
        )
        self.assertEqual(query.flatten().tolist(), [0.0, 1.0, 6.0, 7.0])
        self.assertEqual(key.flatten().tolist(), [2.0, 3.0, 8.0, 9.0])
        self.assertEqual(value.flatten().tolist(), [4.0, 5.0, 10.0, 11.0])
        self.assertEqual(
            len({part.untyped_storage().data_ptr() for part in (query, key, value)}),
            3,
        )

    def test_ref2va_presentation_labels_follow_manifest_order(self):
        from models.minimax_h3.ref2va import (
            MiniMaxH3PreparedReference,
            build_ref2va_presentation,
        )

        class RecordingTokenizer:
            def __init__(self):
                self.segments = []

            def __call__(self, value, add_special_tokens=False):
                self.segments.append(value)
                return {"input_ids": [1000 + len(self.segments)]}

            @staticmethod
            def convert_tokens_to_ids(value):
                return {
                    "<|vision_start|>": 10,
                    "<|vision_end|>": 11,
                    "<|image_pad|>": 12,
                    "<|video_pad|>": 13,
                }[value]

        tokenizer = RecordingTokenizer()
        references = [
            MiniMaxH3PreparedReference(kind="image"),
            MiniMaxH3PreparedReference(
                kind="video",
                has_audio=True,
                block_timestamps=[0.25, 0.75],
            ),
            MiniMaxH3PreparedReference(kind="audio", has_audio=True),
        ]
        token_ids, token_tags = build_ref2va_presentation(
            tokenizer,
            "A finished scene.",
            references,
            image_token_counts=[2],
            video_block_token_counts=[3],
        )
        self.assertEqual(
            tokenizer.segments,
            [
                "<Picture 1>: ",
                "<Audio 1>: ",
                "<Video 1>: ",
                "<0.2 seconds>",
                "<0.8 seconds>",
                "<Audio 2>: ",
                "A finished scene.",
            ],
        )
        self.assertEqual(len(token_ids), len(token_tags))
        self.assertGreater(token_tags.count(0), 0)

    def test_ref2va_layout_keeps_ordered_condition_rows_before_targets(self):
        from models.minimax_h3.ref2va import (
            MiniMaxH3PreparedReference,
            build_ref2va_packed_sequence,
        )

        references = [
            MiniMaxH3PreparedReference(
                kind="image",
                num_latent_frames=1,
                latent_height=4,
                latent_width=4,
            ),
            MiniMaxH3PreparedReference(kind="audio", has_audio=True, num_audio_latents=3),
            MiniMaxH3PreparedReference(
                kind="video",
                has_audio=True,
                num_latent_frames=2,
                latent_height=4,
                latent_width=4,
                num_audio_latents=2,
            ),
        ]
        packed = build_ref2va_packed_sequence(
            self.torch.tensor([1, 1]),
            references,
            num_latent_frames=2,
            latent_height=4,
            latent_width=4,
            num_audio_latents=3,
            patch_size=(1, 2, 2),
        )
        self.assertEqual(packed.sequence_length, 38)
        self.assertEqual(packed.num_condition_video_rows, 12)
        self.assertEqual(packed.num_condition_audio_rows, 10)
        self.assertEqual(packed.text_indices.tolist(), [0, 1])
        self.assertEqual(packed.video_indices.tolist(), list(range(2, 6)) + list(range(16, 24)) + list(range(30, 38)))
        self.assertEqual(packed.audio_indices.tolist(), list(range(6, 16)) + list(range(24, 30)))
        self.assertEqual(packed.token_tags[packed.video_indices].unique().tolist(), [0])
        self.assertEqual(packed.token_tags[packed.audio_indices].unique().tolist(), [2])

    def test_ref2va_layout_packs_continuation_before_canonical_references(self):
        from models.minimax_h3.ref2va import (
            MiniMaxH3PreparedReference,
            build_ref2va_packed_sequence,
        )

        references = [
            MiniMaxH3PreparedReference(
                kind="image",
                num_latent_frames=1,
                latent_height=4,
                latent_width=4,
            ),
        ]
        packed = build_ref2va_packed_sequence(
            self.torch.tensor([1, 1]),
            references,
            num_latent_frames=7,
            latent_height=4,
            latent_width=4,
            num_audio_latents=4,
            patch_size=(1, 2, 2),
            keyframe_anchors=(("history", 5), ("first", 1)),
            audio_condition_anchors=(("history", 27), ("first", 2)),
        )
        self.assertEqual(packed.sequence_length, 124)
        self.assertEqual(packed.num_condition_video_rows, 28)
        self.assertEqual(packed.num_condition_audio_rows, 58)
        self.assertEqual(int(packed.video_indices[0]), 2)
        self.assertEqual(int(packed.video_indices[24]), 84)
        self.assertEqual(int(packed.video_indices[28]), 96)
        self.assertEqual(int(packed.audio_indices[0]), 26)
        self.assertEqual(int(packed.audio_indices[58]), 88)
        # Canonical-reference rotary time comes first; carried history then
        # advances the target origin while remaining physically packed ahead
        # of those reference rows for the model's video/audio token arrays.
        self.assertLess(
            float(packed.position_ids[84, 0]),
            float(packed.position_ids[2, 0]),
        )
        self.assertLess(
            float(packed.position_ids[2, 0]),
            float(packed.position_ids[96, 0]),
        )

    def test_ref2va_continuation_reserves_picture_one_without_renumbering_audio(self):
        from models.minimax_h3.ref2va import add_ref2va_continuation_context

        prompt = (
            "subject_definitions: <Picture 1> defines Alex and <Audio 1> defines the voice.\n"
            "summary: Alex continues running.\n"
            "retention_analysis: <Picture 1>: identity; <Audio 1>: reference\n"
            "detailed_description: <Picture 1> remains Alex.\n"
            "overall_soundscape: Street ambience.\n"
            "non_diegetic_music: N/A"
        )
        shifted = add_ref2va_continuation_context(prompt)
        self.assertIn("<Picture 1> is the exact final frame", shifted)
        self.assertIn("<Picture 2> defines Alex", shifted)
        self.assertIn("<Picture 2>: identity", shifted)
        self.assertEqual(shifted.count("<Audio 1>"), 2)
        self.assertNotIn("<Audio 2>", shifted)

    def test_video_patch_round_trip_and_scheduler_length(self):
        from models.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
        from models.minimax_h3.scheduler import MiniMaxH3Scheduler

        source = self.torch.arange(1 * 2 * 3 * 4 * 6, dtype=self.torch.float32).reshape(1, 2, 3, 4, 6)
        rows = patchify_video_latents(source, (1, 2, 2))
        restored = unpatchify_video_tokens(rows, 3, 4, 6, 2, (1, 2, 2))
        self.assertTrue(self.torch.equal(source, restored))

        scheduler = MiniMaxH3Scheduler(shift=12.0)
        scheduler.set_timesteps(20, device="cpu")
        self.assertEqual(len(scheduler.sigmas), 20)
        self.assertEqual(len(scheduler.timesteps), 19)
        self.assertEqual(float(scheduler.timesteps[0]), 0.0)
        self.assertEqual(float(scheduler.sigmas[-1]), 0.0)

    def test_keyframe_normalization_stays_on_cpu_with_non_cpu_default_device(self):
        from models.minimax_h3.minimax_h3_main import _keyframe_latent_stats_cpu

        previous_device = self.torch.get_default_device()
        try:
            # Maestro runs with a CUDA default device. ``meta`` reproduces the
            # constructor-routing behavior without requiring a GPU in CI.
            self.torch.set_default_device("meta")
            means, stds = _keyframe_latent_stats_cpu()
        finally:
            self.torch.set_default_device(previous_device)

        self.assertEqual(means.device.type, "cpu")
        self.assertEqual(stds.device.type, "cpu")
        self.assertEqual(tuple(means.shape), (1, 24, 1, 1, 1))
        self.assertEqual(tuple(stds.shape), (1, 24, 1, 1, 1))
        self.assertEqual(means.dtype, self.torch.float32)
        self.assertEqual(stds.dtype, self.torch.float32)

    def test_tiny_joint_transformer_forward(self):
        from models.minimax_h3.transformer import MiniMaxH3Transformer

        model = MiniMaxH3Transformer(
            hidden_size=8,
            num_layers=1,
            token_refiner_layers=1,
            num_attention_heads=1,
            attention_head_dim=8,
            ffn_dim=12,
            video_channels=2,
            audio_channels=3,
            patch_size=(1, 1, 1),
            text_dim=6,
            curve_grid=4,
            curve_dim=2,
            rope_freq_dim=1,
            dtype=self.torch.float32,
        ).eval()
        # Production weights replace this table from the checkpoint.  The
        # tiny model has no checkpoint, so initialize its empty placeholder
        # to keep the numerical smoke test deterministic.
        model.adaln_t_table.data.zero_()
        self.assertEqual(model.video_patch_proj._lock_dtype, self.torch.float32)
        self.assertEqual(model.audio_patch_proj._lock_dtype, self.torch.float32)
        self.assertEqual(model.blocks[0].adaln_proj.linear._lock_dtype, self.torch.float16)
        self.assertEqual(model.final_layer.adaln_proj.linear._lock_dtype, self.torch.float16)
        self.assertEqual(model.final_layer.video_out._lock_dtype, self.torch.float32)
        self.assertEqual(model.final_layer.audio_out._lock_dtype, self.torch.float32)
        video_rows = self.torch.randn(1, 3, 2)
        audio_rows = self.torch.randn(1, 4, 3)
        text_rows = self.torch.randn(1, 2, 6)
        position_ids = self.torch.zeros(9, 3, dtype=self.torch.float64)
        token_tags = self.torch.tensor([1, 1, 2, 2, 2, 2, 0, 0, 0])
        timestep_indices = self.torch.tensor([0, 0, 1, 1, 1, 1, 0, 0, 0])
        video, audio = model(
            hidden_states=video_rows,
            audio_hidden_states=audio_rows,
            encoder_hidden_states=text_rows,
            timestep=self.torch.tensor([0.1, 0.4]),
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=position_ids,
            video_indices=self.torch.tensor([6, 7, 8]),
            audio_indices=self.torch.tensor([2, 3, 4, 5]),
            text_indices=self.torch.tensor([0, 1]),
            return_dict=False,
        )
        self.assertEqual(tuple(video.shape), (1, 3, 2))
        self.assertEqual(tuple(audio.shape), (1, 4, 3))
        self.assertTrue(self.torch.isfinite(video).all())
        self.assertTrue(self.torch.isfinite(audio).all())

    def test_chunked_h3_projections_match_unchunked_math(self):
        import models.minimax_h3.transformer as h3_transformer

        attention = h3_transformer.MiniMaxH3Attention(8, 1, 8, 1e-5, self.torch.float32).eval()
        mlp = h3_transformer.MiniMaxH3MLP(8, 12, self.torch.float32).eval()
        hidden = self.torch.randn(1, 7, 8)
        positions = self.torch.zeros(7, 3)
        rotary = h3_transformer.MiniMaxH3RotaryEmbedding(1)(positions)

        previous = h3_transformer.MINIMAX_H3_ACTIVATION_CHUNK_TOKENS
        try:
            with self.torch.inference_mode():
                h3_transformer.MINIMAX_H3_ACTIVATION_CHUNK_TOKENS = 64
                expected_attention = attention(hidden, rotary)
                expected_mlp = mlp(hidden.clone())
                h3_transformer.MINIMAX_H3_ACTIVATION_CHUNK_TOKENS = 2
                actual_attention = attention(hidden, rotary)
                chunked_mlp_input = hidden.clone()
                actual_mlp = mlp(chunked_mlp_input)
        finally:
            h3_transformer.MINIMAX_H3_ACTIVATION_CHUNK_TOKENS = previous

        self.assertTrue(self.torch.allclose(actual_attention, expected_attention, atol=1e-5, rtol=1e-5))
        self.assertTrue(self.torch.allclose(actual_mlp, expected_mlp, atol=1e-5, rtol=1e-5))
        self.assertEqual(actual_mlp.data_ptr(), chunked_mlp_input.data_ptr())

    def test_h3_projection_chunks_expand_only_below_large_sequence_guard(self):
        from models.minimax_h3.transformer import _activation_chunk_tokens

        qkv_chunk = _activation_chunk_tokens(48_000, 5_376, 21_504)
        mlp_chunk = _activation_chunk_tokens(48_000, 5_376, 28_672)
        self.assertGreater(qkv_chunk, 8_192)
        self.assertGreater(mlp_chunk, 8_192)
        self.assertLessEqual(qkv_chunk, 32_768)
        self.assertLessEqual(mlp_chunk, 32_768)
        self.assertEqual(qkv_chunk % 256, 0)
        self.assertEqual(mlp_chunk % 256, 0)
        self.assertEqual(
            _activation_chunk_tokens(54_203, 5_376, 7_168),
            8_192,
        )
        self.assertEqual(
            _activation_chunk_tokens(91_278, 5_376, 21_504),
            8_192,
        )
        self.assertEqual(
            _activation_chunk_tokens(91_278, 5_376, 28_672),
            8_192,
        )

    def test_h3_first_block_cache_reuses_only_after_warmup(self):
        from models.minimax_h3.first_block_cache import MiniMaxH3FirstBlockCache

        config = types.SimpleNamespace(
            threshold=0.08,
            start_step=1,
            skipped_steps=0,
        )
        cache = MiniMaxH3FirstBlockCache(config)
        signature = self.torch.tensor([1.0, 2.0])
        cache.begin_step(0)
        self.assertTrue(cache.should_compute(signature.clone()))
        head = self.torch.tensor([[1.0, 2.0]])
        captured = cache.capture_head_output(head)
        cache.store_tail_residual(
            self.torch.tensor([[4.0, 6.0]]),
            captured,
        )

        cache.begin_step(1)
        self.assertFalse(cache.should_compute(signature.clone()))
        reused = self.torch.tensor([[10.0, 10.0]])
        cache.apply_tail_residual(reused)
        self.assertTrue(
            self.torch.equal(reused, self.torch.tensor([[13.0, 14.0]]))
        )
        self.assertEqual(config.skipped_steps, 1)

    def test_h3_attention_accepts_owned_input_and_releases_the_holder(self):
        from models.minimax_h3.transformer import MiniMaxH3Attention

        attention = MiniMaxH3Attention(8, 1, 8, 1e-5, self.torch.float32).eval()
        owned = [self.torch.randn(1, 4, 8)]
        with self.torch.inference_mode():
            output = attention(owned)
        self.assertEqual(owned, [])
        self.assertEqual(tuple(output.shape), (1, 4, 8))

    def test_dense_sage2_recovers_from_missing_sm86_compiler(self):
        from shared import attention

        device = self.torch.device("cuda:0")
        runtime = types.ModuleType("triton.runtime")
        driver = mock.Mock()
        driver.active.get_current_device.side_effect = RuntimeError("Failed to find C compiler")
        runtime.driver = driver
        attention._sage2_runtime_ready.cache_clear()
        self.addCleanup(attention._sage2_runtime_ready.cache_clear)

        with mock.patch.dict(sys.modules, {"triton.runtime": runtime}), mock.patch.object(
            attention, "_cuda_capability", return_value=(8, 6)
        ):
            self.assertFalse(attention._sage2_runtime_ready(device))
            self.assertFalse(attention._sage2_runtime_ready(device))
            self.assertIsNone(attention.sage2_staged_settings(device, "sage2"))
        driver.active.get_current_device.assert_called_once()

    def test_curve_adaln_uses_fp32_math_with_compact_fp16_storage(self):
        from models.minimax_h3.transformer import MiniMaxH3AdaLNProjection

        projection = MiniMaxH3AdaLNProjection(2, 2, 2, 1, self.torch.float16).eval()
        projection.linear.weight.data.copy_(
            self.torch.tensor(
                [[0.3333, -1.777], [2.125, 0.03125], [-0.8125, 1.333], [3.141, -2.718]],
                dtype=self.torch.float16,
            )
        )
        projection.linear.bias.data.copy_(
            self.torch.tensor([0.125, -0.25, 0.375, -0.5], dtype=self.torch.float16)
        )
        curve = self.torch.tensor([[0.12345, -0.98765]], dtype=self.torch.float32)
        chunks = projection(curve)
        actual = self.torch.cat(chunks, dim=-1)
        expected = self.torch.nn.functional.linear(
            curve,
            projection.linear.weight.float(),
            projection.linear.bias.float(),
        )

        self.assertEqual(projection.linear.weight.dtype, self.torch.float16)
        self.assertEqual(actual.dtype, self.torch.float32)
        self.assertTrue(self.torch.equal(actual, expected))

    def test_full_adaln_uses_linear_module_forward_for_convrot_contract(self):
        from models.minimax_h3.transformer import MiniMaxH3AdaLNProjection

        torch = self.torch

        class ProbeLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(
                    torch.tensor(
                        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
                        dtype=torch.float32,
                    )
                )
                self.bias = torch.nn.Parameter(torch.zeros(4, dtype=torch.float32))
                self.calls = 0

            def forward(self, rows):
                self.calls += 1
                # A visible sentinel makes this fail if AdaLN bypasses the
                # module and invokes F.linear on its raw weight instead.
                return torch.nn.functional.linear(rows, self.weight, self.bias) + 17.0

        projection = MiniMaxH3AdaLNProjection(
            2,
            2,
            2,
            1,
            torch.float32,
            apply_silu=True,
        ).eval()
        probe = ProbeLinear()
        projection.linear = probe
        curve = torch.tensor([[0.25, -0.5]], dtype=torch.float32)

        actual = torch.cat(projection(curve), dim=-1)
        expected = torch.nn.functional.linear(
            torch.nn.functional.silu(curve),
            probe.weight,
            probe.bias,
        ) + 17.0

        self.assertEqual(probe.calls, 1)
        self.assertTrue(torch.equal(actual, expected))

    def test_nvfp4_pre_quant_scale_loads_and_affects_forward(self):
        from models.minimax_h3.conditioner import MiniMaxH3PreScaledLinear
        from shared.qtypes.nvfp4 import QLinearNVFP4, _NVFP4_QTYPE

        source = MiniMaxH3PreScaledLinear(3, 2, bias=True, dtype=self.torch.float32)
        qmodule = QLinearNVFP4.qcreate(source, _NVFP4_QTYPE, device="cpu")
        qmodule.weight = self.torch.nn.Parameter(
            self.torch.tensor([[1.0, 2.0, 3.0], [-1.0, 0.5, 2.0]])
        )
        qmodule.bias = self.torch.nn.Parameter(self.torch.tensor([0.25, -0.5]))

        scale = self.torch.tensor([2.0, 3.0, 4.0])
        missing_keys, unexpected_keys, error_messages = [], [], []
        state_dict = {"pre_quant_scale": scale.clone()}
        qmodule._load_from_state_dict(
            state_dict,
            "",
            {},
            False,
            missing_keys,
            unexpected_keys,
            error_messages,
        )
        self.assertTrue(self.torch.equal(qmodule.pre_quant_scale, scale))
        self.assertNotIn("pre_quant_scale", state_dict)

        input_rows = self.torch.tensor([[1.0, 1.0, 1.0]])
        expected = self.torch.nn.functional.linear(
            input_rows * scale,
            qmodule.weight,
            qmodule.bias,
        )
        self.assertTrue(self.torch.equal(qmodule(input_rows), expected))

        # MMGP's quant router transfers ordinary handler attributes but omits
        # registered buffers. Simulate that transfer and prove the mirrored
        # scale still governs the routed forward path.
        self.assertTrue(self.torch.equal(qmodule._nvfp4_pre_quant_scale, scale))
        del qmodule._buffers["pre_quant_scale"]
        self.assertFalse(hasattr(qmodule, "pre_quant_scale"))
        self.assertTrue(self.torch.equal(qmodule(input_rows), expected))

    def test_nvfp4_fallback_matches_official_combined_scale_order(self):
        from shared.qtypes.nvfp4 import (
            _NVFP4_LAYOUT_TENSORCORE,
            _dequantize_nvfp4_weight,
        )

        # TensorCore scale tiles require 128 output rows and 64 input
        # channels at minimum.  0xFF decodes to two -6.0 FP4 values.
        packed_weight = self.torch.full((128, 32), 0xFF, dtype=self.torch.uint8)
        block_scale = self.torch.full(
            (128, 4),
            0.00099945068359375,
            dtype=self.torch.bfloat16,
        )
        tensor_scale = self.torch.tensor(0.0030059814453125, dtype=self.torch.float32)
        actual = _dequantize_nvfp4_weight(
            packed_weight,
            block_scale,
            self.torch.ones((), dtype=self.torch.float32),
            tensor_scale,
            self.torch.bfloat16,
            self.torch.device("cpu"),
            layout=_NVFP4_LAYOUT_TENSORCORE,
        )
        expected_value = self.torch.tensor(-6.0, dtype=self.torch.bfloat16) * (
            block_scale[0, 0] * tensor_scale.to(self.torch.bfloat16)
        )
        old_order_value = (
            self.torch.tensor(-6.0, dtype=self.torch.bfloat16) * block_scale[0, 0]
        ) * tensor_scale.to(self.torch.bfloat16)

        self.assertTrue(self.torch.equal(actual, self.torch.full_like(actual, expected_value)))
        self.assertNotEqual(expected_value.item(), old_order_value.item())

    def test_full_h3_convrot_checkpoint_loads_as_executable_quantized_linear(self):
        from mmgp import offload, quant_router
        from shared.qtypes import int8_convrot

        quant_router.register_handler("shared.qtypes.int8_convrot")
        descriptor = self.torch.tensor(
            list(
                json.dumps(
                    {
                        "format": "int8_tensorwise",
                        "convrot": True,
                        "convrot_groupsize": 4,
                    }
                ).encode("utf-8")
            ),
            dtype=self.torch.uint8,
        )
        weight = self.torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=self.torch.int8,
        )
        scales = self.torch.tensor([1.0, 1.0], dtype=self.torch.float32)
        state_dict = {
            "linear.weight": weight,
            "linear.weight_scale": scales,
            "linear.comfy_quant": descriptor,
        }
        model = self.torch.nn.Module()
        model.linear = self.torch.nn.Linear(4, 2, bias=False, dtype=self.torch.float32)

        offload.load_model_data(
            model,
            (state_dict, None),
            default_dtype=self.torch.float32,
            verboseLevel=0,
        )

        input_rows = self.torch.tensor([[1.0, 2.0, 4.0, 8.0]])
        dequantized = weight.float() * scales[:, None]
        expected = self.torch.nn.functional.linear(
            int8_convrot._rotate_activation(input_rows, 4),
            dequantized,
        )
        actual = model.linear(input_rows)
        self.assertEqual(type(model.linear.weight).__name__, "Int8ConvRotWeightTensor")
        self.assertEqual(model.linear._convrot_group_size, 4)
        self.assertTrue(self.torch.allclose(actual, expected))

    def test_dwd_convrot_overrides_scaled_fp8_and_dense_base_projections(self):
        from mmgp import offload, quant_router
        from models.minimax_h3.minimax_h3_main import _resolve_dwd_weight_overrides

        torch = self.torch
        quant_router.register_handler("shared.qtypes.scaled_fp8")
        quant_router.register_handler("shared.qtypes.int8_convrot")
        marker = torch.tensor(list(json.dumps({
            "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 64,
        }).encode()), dtype=torch.uint8)
        for base_dtype in (torch.float8_e4m3fn, torch.bfloat16):
            with self.subTest(base_dtype=base_dtype):
                model = torch.nn.Module()
                model.proj = torch.nn.Linear(64, 2, bias=False)
                model.other = torch.nn.Linear(64, 2, bias=False)
                model.requires_grad_(False)
                base = {
                    "proj.weight": torch.zeros((2, 64), dtype=base_dtype),
                    "other.weight": torch.full((2, 64), 2.0),
                }
                if base_dtype == torch.float8_e4m3fn:
                    base["proj.weight_scale"] = torch.tensor(0.1)
                    base["proj.input_scale"] = torch.tensor(1.)
                    base["proj.comfy_quant"] = torch.tensor(list(b'{"format":"float8_e4m3fn"}'), dtype=torch.uint8)
                replacement = torch.eye(2, 64, dtype=torch.int8)
                head = {
                    "proj.weight": replacement,
                    "proj.weight_scale": torch.ones((2, 1)),
                    "proj.comfy_quant": marker,
                }
                offload.load_model_data(
                    model, [(base, None), (head, None)], default_dtype=torch.bfloat16,
                    postprocess_sd=_resolve_dwd_weight_overrides, verboseLevel=0,
                )
                self.assertTrue(torch.equal(model.proj.weight._data, replacement))
                self.assertEqual(model.proj._convrot_group_size, 64)
                self.assertTrue(torch.all(model.other.weight == 2))
                self.assertEqual(model.other.weight.dtype, torch.bfloat16)

    def test_dwd_incomplete_override_cannot_silently_use_the_base(self):
        from models.minimax_h3.minimax_h3_main import _resolve_dwd_weight_overrides

        with self.assertRaisesRegex(ValueError, "Incomplete.*proj"):
            _resolve_dwd_weight_overrides(
                {"proj.weight": self.torch.zeros(2, 2)},
                {"proj": {"weights": "qint8_convrot"}}, {},
            )

    def test_distilled_qwen3_vl_loads_convrot_embedding_and_decodes_rows(self):
        from mmgp import offload, quant_router
        from models.minimax_h3 import conditioner as h3_conditioner
        from models.minimax_h3.minimax_h3_main import (
            _preprocess_conditioner_checkpoint,
        )
        from shared.qtypes import int8_convrot

        quant_router.register_handler("shared.qtypes.int8_convrot")
        torch_module = self.torch

        class TinyTextModel(torch_module.nn.Module):
            def __init__(self, _config):
                super().__init__()
                self.embed_tokens = torch_module.nn.Embedding(
                    4, 64, dtype=torch_module.bfloat16
                )

        config = types.SimpleNamespace(
            vision_config=object(),
            text_config=types.SimpleNamespace(hidden_size=4),
        )
        with (
            mock.patch.object(
                h3_conditioner.Qwen3VLVisionModel,
                "_from_config",
                return_value=self.torch.nn.Identity(),
            ),
            mock.patch.object(
                h3_conditioner, "Qwen3VLTextModel", TinyTextModel
            ),
        ):
            qwen = h3_conditioner.MiniMaxH3Qwen3VL(
                config,
                dtype=self.torch.bfloat16,
                consumer_quantized=False,
                distilled=True,
            )

        self.assertIsInstance(qwen.model.embed_tokens, self.torch.nn.Embedding)
        self.assertNotIsInstance(
            qwen.model.embed_tokens, h3_conditioner.MiniMaxH3Int8Embedding
        )
        expected_rows = self.torch.zeros((4, 64), dtype=self.torch.bfloat16)
        expected_rows[0, 0] = 1
        expected_rows[1, 1] = 2
        expected_rows[2, 2] = -3
        expected_rows[3, 3] = 4
        with self.torch.no_grad():
            qwen.model.embed_tokens.weight.copy_(expected_rows)

        rotated_rows = int8_convrot._rotate_activation(
            expected_rows.float(), 64
        )
        row_scales = self.torch.full((4, 1), 0.125, dtype=self.torch.float32)
        quantized_rows = self.torch.round(
            rotated_rows / row_scales
        ).to(self.torch.int8)
        marker = self.torch.tensor(
            list(
                json.dumps(
                    {
                        "format": "int8_tensorwise",
                        "convrot": True,
                        "convrot_groupsize": 64,
                    }
                ).encode("utf-8")
            ),
            dtype=self.torch.uint8,
        )
        state_dict = {
            name: tensor.detach().clone()
            for name, tensor in qwen.state_dict().items()
            if name != "model.embed_tokens.weight"
        }
        state_dict.update(
            {
                "model.embed_tokens.weight": quantized_rows,
                "model.embed_tokens.weight_scale": row_scales,
                "model.embed_tokens.comfy_quant": marker,
            }
        )
        state_dict, _, _ = _preprocess_conditioner_checkpoint(
            state_dict,
            variant="distilled_4b",
        )
        self.assertIn("model.embed_tokens.comfy_quant", state_dict)

        # Keep strict loading enabled: this exercises MMGP's ConvRot embedding
        # handler and catches the old missing embed_tokens keys failure.
        offload.load_model_data(
            qwen,
            (state_dict, None),
            default_dtype=self.torch.bfloat16,
            verboseLevel=0,
        )

        input_ids = self.torch.tensor([[0, 1, 2, 3]])
        actual_rows = qwen.model.embed_tokens(input_ids)
        self.assertEqual(qwen.model.embed_tokens._convrot_group_size, 64)
        self.assertTrue(self.torch.isfinite(actual_rows).all())
        self.assertTrue(
            self.torch.equal(actual_rows, expected_rows[input_ids])
        )
        row_scale_only = (
            self.torch.nn.functional.embedding(input_ids, quantized_rows).float()
            * row_scales[input_ids]
        )
        self.assertFalse(
            self.torch.equal(row_scale_only.to(self.torch.bfloat16), actual_rows)
        )

    def test_mmgp_dtype_mismatch_diagnostic_names_model_module_and_parameter(self):
        from mmgp import offload

        module = self.torch.nn.Linear(4, 4, dtype=self.torch.float16)
        with self.assertRaises(AssertionError) as raised:
            offload._assert_model_parameter_dtype(
                "transformer",
                "dwd_head.refiner.feature_expand",
                module,
                "weight",
                self.torch.float16,
                self.torch.bfloat16,
            )

        message = str(raised.exception)
        self.assertIn("model='transformer'", message)
        self.assertIn("module='dwd_head.refiner.feature_expand'", message)
        self.assertIn(
            "parameter='dwd_head.refiner.feature_expand.weight'", message
        )
        self.assertIn("expected=torch.float16", message)
        self.assertIn("actual=torch.bfloat16", message)
        self.assertIsNone(
            offload._assert_model_parameter_dtype(
                "transformer",
                "dwd_head.refiner.feature_expand",
                module,
                "weight",
                self.torch.float16,
                self.torch.float16,
            )
        )

    def test_full_h3_convrot_lora_keeps_native_rotation_and_uses_raw_input(self):
        from mmgp import offload, quant_router
        from shared.qtypes import int8_convrot

        quant_router.register_handler("shared.qtypes.int8_convrot")
        descriptor = self.torch.tensor(
            list(
                json.dumps(
                    {
                        "format": "int8_tensorwise",
                        "convrot": True,
                        "convrot_groupsize": 4,
                    }
                ).encode("utf-8")
            ),
            dtype=self.torch.uint8,
        )
        weight = self.torch.tensor(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=self.torch.int8,
        )
        scales = self.torch.tensor([1.0, 1.0], dtype=self.torch.float32)
        model = self.torch.nn.Module()
        model.linear = self.torch.nn.Linear(4, 2, bias=False, dtype=self.torch.float32)
        offload.load_model_data(
            model,
            (
                {
                    "linear.weight": weight,
                    "linear.weight_scale": scales,
                    "linear.comfy_quant": descriptor,
                },
                None,
            ),
            default_dtype=self.torch.float32,
            verboseLevel=0,
        )

        class Manager:
            @staticmethod
            def _get_lora_scaling(_scalings, _model, _adapter):
                return 1.0

        module = model.linear
        lora_a = self.torch.tensor([[1.0, 0.0, -1.0, 0.5]])
        lora_b = self.torch.tensor([[0.25], [-0.75]])
        module._mm_lora_old_forward = module.forward
        module._mm_lora_model = model
        module._mm_lora_data = {
            "turbo_GPU": [lora_a, lora_b, None, None, 1.0, {"type": "lora"}]
        }
        module._mm_manager = Manager()
        model._loras_active_adapters = ["turbo"]
        model._loras_scaling = {}
        self.assertEqual(int8_convrot.install_native_lora_forwards(model), 1)

        input_rows = self.torch.tensor([[1.0, 2.0, 4.0, 8.0]])
        dequantized = weight.float() * scales[:, None]
        base = self.torch.nn.functional.linear(
            int8_convrot._rotate_activation(input_rows, 4),
            dequantized,
        )
        update = self.torch.nn.functional.linear(
            self.torch.nn.functional.linear(input_rows, lora_a),
            lora_b,
        )
        actual = model.linear(input_rows)
        wrong_unrotated_base = self.torch.nn.functional.linear(
            input_rows,
            dequantized,
        ) + update
        self.assertTrue(self.torch.allclose(actual, base + update))
        self.assertFalse(self.torch.allclose(actual, wrong_unrotated_base))

    def test_full_h3_convrot_grouped_qkv_rows_and_scales_split_contiguously(self):
        from mmgp import offload, quant_router
        from models.minimax_h3.transformer import get_linear_split_map

        quant_router.register_handler("shared.qtypes.int8_convrot")
        split_map = get_linear_split_map(
            4,
            interleaved=True,
            num_attention_heads=2,
            attention_head_dim=2,
        )
        model = self.torch.nn.Module()
        model.attn = self.torch.nn.Module()
        model.attn.qkv_proj = self.torch.nn.Linear(
            4,
            12,
            bias=False,
            dtype=self.torch.float32,
        )
        offload.split_linear_modules(model, split_map)

        weight = (
            self.torch.arange(48, dtype=self.torch.int16)
            .reshape(12, 4)
            .sub(24)
            .to(self.torch.int8)
        )
        scales = self.torch.arange(1, 13, dtype=self.torch.float32)
        descriptor = self.torch.tensor(
            list(
                json.dumps(
                    {
                        "format": "int8_tensorwise",
                        "convrot": True,
                        "convrot_groupsize": 4,
                    }
                ).encode("utf-8")
            ),
            dtype=self.torch.uint8,
        )
        offload.load_model_data(
            model,
            (
                {
                    "attn.qkv_proj.weight": weight,
                    "attn.qkv_proj.weight_scale": scales,
                    "attn.qkv_proj.comfy_quant": descriptor,
                },
                None,
            ),
            default_dtype=self.torch.float32,
            fused_split_map=split_map,
            verboseLevel=0,
        )

        expected_rows = {
            "q_proj": [0, 1, 2, 3],
            "k_proj": [4, 5, 6, 7],
            "v_proj": [8, 9, 10, 11],
        }
        for name, rows in expected_rows.items():
            module = getattr(model.attn, name)
            self.assertTrue(self.torch.equal(module.weight._data, weight[rows]))
            self.assertTrue(
                self.torch.equal(module.weight._scale[:, 0], scales[rows])
            )

    def test_full_h3_lora_qkv_rows_stay_logically_grouped_for_mmgp_split(self):
        from models.minimax_h3.transformer import MiniMaxH3Transformer

        grouped = self.torch.arange(24, dtype=self.torch.float32).reshape(12, 2)
        stub = types.SimpleNamespace(
            h3_qkv_layout="interleaved",
            use_adaln_curves=False,
            config=types.SimpleNamespace(
                num_attention_heads=2,
                attention_head_dim=2,
            ),
        )
        lora_a = self.torch.ones(2, 4)
        state_dict = {
            "blocks.0.attn.qkv_proj.lora_A.weight": lora_a,
            "blocks.0.attn.qkv_proj.lora_B.weight": grouped,
        }
        processed = MiniMaxH3Transformer.preprocess_loras(
            stub,
            "minimax_h3_full",
            state_dict,
        )
        self.assertIs(
            processed["blocks.0.attn.qkv_proj.lora_B.weight"],
            grouped,
        )
        self.assertIs(
            processed["blocks.0.attn.qkv_proj.lora_A.weight"],
            lora_a,
        )

    def test_full_h3_adaln_lora_is_converted_for_pruned_checkpoint(self):
        from models.minimax_h3 import lora_affine

        canonical_table = self.torch.randn(32, 8)
        canonical_affine = self.torch.zeros(9, 2688)
        canonical_affine[:8, :8] = self.torch.eye(8)
        down = self.torch.randn(2, 2688)
        up = self.torch.randn(4, 2)
        prefix = "blocks.0.adaln_proj.linear"
        state_dict = {
            f"{prefix}.lora_A.weight": down,
            f"{prefix}.lora_B.weight": up,
        }

        with mock.patch.object(
            lora_affine,
            "_load_affine_package",
            return_value=(canonical_table, canonical_affine),
        ):
            count, architecture, source_width, target_width = (
                lora_affine.convert_adaln_loras(
                    "minimax_h3",
                    state_dict,
                    canonical_table.clone(),
                )
            )

        self.assertEqual((count, architecture), (1, "fl2va"))
        self.assertEqual((source_width, target_width), (2688, 8))
        self.assertEqual(
            state_dict[f"{prefix}.lora_A.weight"].shape,
            (2, 8),
        )
        self.assertEqual(state_dict[f"{prefix}.diff_b"].shape, (4,))

    def test_turbo_lora_is_validated_for_full_and_pruned_before_load(self):
        from models.minimax_h3.minimax_h3_main import MiniMaxH3Model

        turbo_path = "minimax_h3_turbo_4step.safetensors"
        full = types.SimpleNamespace(
            transformer=types.SimpleNamespace(use_adaln_curves=False),
            release_special_loras=lambda: None,
            omni_reference=False,
            model_def={},
            dwd_steps=None,
        )
        MiniMaxH3Model.validate_loras(full, [turbo_path])
        self.assertTrue(full._turbo_lora_active)

        MiniMaxH3Model.validate_loras(full, [])
        self.assertFalse(full._turbo_lora_active)

        pruned = types.SimpleNamespace(
            transformer=types.SimpleNamespace(use_adaln_curves=True),
            release_special_loras=lambda: None,
            omni_reference=False,
            model_def={},
            dwd_steps=None,
        )
        MiniMaxH3Model.validate_loras(pruned, [turbo_path])
        self.assertTrue(pruned._turbo_lora_active)

    def test_row_scaled_int8_embedding_loads_and_dequantizes_selected_rows(self):
        from models.minimax_h3.conditioner import MiniMaxH3Int8Embedding
        from models.minimax_h3.minimax_h3_main import (
            _preprocess_conditioner_checkpoint,
        )

        weight = self.torch.tensor(
            [[1, -2, 3], [4, 5, -6], [-7, 8, 9], [10, -11, 12]],
            dtype=self.torch.int8,
        )
        scales = self.torch.tensor([0.5, 0.25, 2.0, 0.125], dtype=self.torch.float32)
        marker = self.torch.tensor(
            list(b'{"format":"int8_tensorwise"}'),
            dtype=self.torch.uint8,
        )
        state_dict = {
            "model.embed_tokens.comfy_quant": marker,
            "model.embed_tokens.weight": weight.clone(),
            "model.embed_tokens.weight_scale": scales.clone(),
        }
        processed, _, _ = _preprocess_conditioner_checkpoint(
            state_dict,
            variant="nvfp4_awq",
        )
        self.assertNotIn("model.embed_tokens.comfy_quant", processed)
        self.assertEqual(tuple(processed["model.embed_tokens.weight_scale"].shape), (4, 1))

        embedding = MiniMaxH3Int8Embedding(4, 3, None, self.torch.float32)
        embedding.load_state_dict(
            {
                "weight": processed["model.embed_tokens.weight"],
                "weight_scale": processed["model.embed_tokens.weight_scale"],
            },
            assign=True,
        )
        input_ids = self.torch.tensor([[3, 0, 2, 3]])
        expected = weight[input_ids].float() * scales[input_ids].unsqueeze(-1)
        self.assertTrue(self.torch.equal(embedding(input_ids), expected))
        self.assertFalse(embedding.weight.requires_grad)
        self.assertEqual(embedding._lock_dtype, self.torch.float32)


if __name__ == "__main__":
    unittest.main()
