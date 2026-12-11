"""Maestro family handler for the optional official LingBot-Map 2 streaming model."""

from __future__ import annotations

import os
from pathlib import Path

from .settings import ARCH, CONFIG_FILE, DEFAULTS, DEEPY_INFOS, INFOS, SETTINGS, SPECIALITY
from .prepare_checkpoint import prepare

REPO = "robbyant/lingbot-map-v2-base-streaming"
REVISION = "49d6f80be737cdedfb59240b2739fdd71d1cda0a0"
SOURCE_SHA256 = "d3ae62a09d3caaeb0947c4372f6fb23a4c0e85304867fa9702948ba030310e27"

PROMPT_INFOS = """Capture at least eight overlapping views of one static scene, in camera order. Add separate photos in the order you want them used, then optionally add a reference video whose frames are sampled evenly. Slow camera movement and clear texture help camera tracking. Scene scale is relative.

The output includes a 3D Gaussian splat, a coloured point cloud, and camera poses. Enable per-view depth and confidence to add an NPZ archive. Before generation, confirm that you will use the model only under its CC BY-NC 4.0 terms. See the model license and third-party notices beside this port."""


class family_handler:
    @staticmethod
    def query_supported_types():
        return [ARCH]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "recon3d"

    @staticmethod
    def query_family_infos():
        return {"recon3d": (1174, "Scene Reconstruction")}

    @staticmethod
    def get_lora_dir(base_model_type, args=None, lora_root="loras"):
        return os.path.join(lora_root, base_model_type)

    @staticmethod
    def query_model_def(base_model_type, model_def=None):
        return {
            "image_outputs": True,
            "scene_reconstruction": True,
            "mesh_outputs": True,
            "mesh_navigation": "walk",
            "mesh_postprocessing": False,
            "device_explicit": True,
            "no_model_swap": True,
            "no_background_removal": True,
            "fit_into_canvas_image_refs": 0,
            "prompt_description": "Asset Name / Description (optional, used for file names)",
            "prompt_optional": True,
            "no_negative_prompt": True,
            "embedded_guidance": False,
            "inference_steps": False,
            "lock_inference_steps": True,
            "image_batch_size_max": 1,
            "dtype": "bf16",
            "profiles_dir": [ARCH],
            "custom_settings": [setting.copy() for setting in SETTINGS],
            "runtime_custom_settings": ["acknowledge_lingbot_noncommercial"],
            "prompt_enhancer_def": {"selection": [], "labels": {}, "default": ""},
            "infos": INFOS,
            "prompt_infos": PROMPT_INFOS,
            "deepy_infos": DEEPY_INFOS,
            "deepy_prompt_infos": PROMPT_INFOS,
            "specialities": [SPECIALITY],
            "image_ref_choices": {"choices": [("Photos", "I"), ("No Photos", "")], "letters_filter": "I", "default": "I"},
            "guide_custom_choices": {"choices": [("No Video", ""), ("Reference Video", "V")], "letters_filter": "V", "default": "", "label": "Video"},
            "reference_video_enabled": True,
            "skip_video_guide_preprocess": True,
            "video_guide_label": "Reference Video",
            "capability_overrides": {"text_to_3d": False},
            "minimum_system_ram_gib": 16,
            "minimum_vram_gib": 8,
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return [{
            "repoId": REPO,
            "revision": REVISION,
            "sourceFolderList": [""],
            "targetFolderList": [ARCH],
            "fileList": [["config.json"]],
        }]

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        custom = inputs.get("custom_settings") or {}
        if custom.get("acknowledge_lingbot_noncommercial") is not True:
            return "Confirm that you will use LingBot-Map 2.0 only under the CC BY-NC 4.0 terms before generating."
        video_type = str(inputs.get("video_prompt_type") or "")
        images = inputs.get("image_refs") or []
        has_video = inputs.get("video_guide") is not None
        if "V" in video_type and not has_video:
            return "Add a reference video to use the video input option."
        if has_video and "V" not in video_type:
            return "Select Reference Video to include the video in this reconstruction."
        if not has_video and ("I" not in video_type or len(images) < 8):
            return "LingBot-Map 2.0 needs at least eight ordered photos or a reference video with eight or more frames."
        return None

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, save_quantized=False, **kwargs):
        from shared.utils import files_locator as fl
        from .pipeline import Pipeline

        checkpoint = model_filename[0] if isinstance(model_filename, (list, tuple)) else model_filename
        if not checkpoint:
            raise FileNotFoundError("The official LingBot-Map 2.0 checkpoint is not installed.")
        checkpoint = Path(checkpoint)
        if checkpoint.suffix.lower() == ".pt":
            config = fl.locate_file(f"{ARCH}/config.json")
            output_root = Path(fl.get_download_location(f"{ARCH}_bf16.safetensors")).parent
            checkpoint = prepare(checkpoint, output_root, config_path=config)
        model = Pipeline(str(checkpoint), model_type, save_quantized=False)
        return model, {"transformer": model.transformer}

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update({
            "image_mode": 1,
            "video_prompt_type": "I",
            "batch_size": 1,
            "num_inference_steps": 1,
            "remove_background_images_ref": 0,
            "custom_settings": DEFAULTS.copy(),
        })
