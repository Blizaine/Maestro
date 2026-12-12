"""Register the native Ideogram 4.6 Dev runtime with Maestro."""

from __future__ import annotations

import os

MODEL_TYPE = "ideogram46_dev_fp8"
BUNDLE_RELATIVE_PATH = os.path.join("ideogram46", MODEL_TYPE)
MAX_IMAGE_REFS = 10  # UI ceiling; official runtime enforces the 20,480-token budget.
PROMPT_HELP = (
    "Describe the image or edit in plain language, or provide an Ideogram 4.6 JSON caption. "
    "With references, image 1 is the image being edited; later images provide additional guidance."
)

_RESOLUTION_PRESETS = {
    "1k": {"label": "1K", "values": {
        "21:9": "1344x576", "16:9": "1280x720", "9:16": "720x1280",
        "1:1": "1024x1024", "4:3": "1152x864", "3:4": "864x1152",
    }},
    "2k": {"label": "2K", "values": {
        "21:9": "2016x864", "16:9": "2048x1152", "9:16": "1152x2048",
        "1:1": "2048x2048", "4:3": "2048x1536", "3:4": "1536x2048",
    }},
    "4k": {"label": "4K", "values": {
        "21:9": "3840x1632", "16:9": "3840x2160", "9:16": "2160x3840",
        "1:1": "4096x4096", "4:3": "4096x3072", "3:4": "3072x4096",
    }},
}


def _setting_bool(value, default=False):
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "enabled"}
    return bool(value)


class family_handler:
    @staticmethod
    def query_supported_types():
        return [MODEL_TYPE]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "ideogram46"

    @staticmethod
    def query_family_infos():
        return {"ideogram46": (1141, "Ideogram 4.6")}

    @staticmethod
    def query_model_def(base_model_type, model_def):
        return {
            "ideogram46": True,
            "image_outputs": True,
            "instruction_image_edit": True,
            "device_explicit": True,
            "dtype": "bf16",
            "auto_quantize": False,
            "compile": False,
            "loras_disabled": True,
            "lock_inference_steps": True,
            "guidance_max_phases": 0,
            "inference_steps": True,
            "no_negative_prompt": True,
            "skip_prompt_template": True,
            "no_background_removal": True,
            "resolution_budget": "4096x4096",
            "resolutions_categories": ["<=4k"],
            "resolution_presets": _RESOLUTION_PRESETS,
            "resolution_preset_order": list(_RESOLUTION_PRESETS),
            "default_resolution_preset": "1k",
            "supports_auto_aspect": False,
            "max_width": 8192,
            "max_height": 8192,
            "max_image_pixels": 16777216,
            "max_image_refs": MAX_IMAGE_REFS,
            "preserve_image_ref_native_size": True,
            "max_reference_tokens": 20480,
            "vae_block_size": 16,
            "runtime_custom_settings": [
                "ideogram46_snapback",
                "ideogram46_match_source",
            ],
            "image_ref_choices": {
                "choices": [("Generate without references", ""), ("Use reference images", "I")],
                "letters_filter": "I",
                "default": "",
                "label": "Reference Images",
            },
            "at_least_one_image_ref_needed": False,
            "specialities": [
                {"name": "typography"},
                {"name": "posters"},
                {"name": "graphic design"},
                {"name": "multi-reference edits"},
            ],
            "prompt_infos": PROMPT_HELP,
            "license_name": "Ideogram 4.6 Non-Commercial Model Agreement",
            "license_url": "https://ideogram.ai/legal/non-commercial-model-agreement/",
            "runtime_license_name": "Apache-2.0",
            "runtime_license_file": "app/models/ideogram46/UPSTREAM_SOURCE.md",
            "model_repo": "ideogram-ai/Ideogram-4.6-dev-fp8",
            "model_revision": "ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72",
            "model_bundle_path": BUNDLE_RELATIVE_PATH,
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        # The full Diffusers-layout bundle is managed atomically by bundle.py.
        # Do not pass its sharded files through Maestro's single-file downloader.
        return []

    @staticmethod
    def get_rgb_factors(base_model_type):
        from shared.RGB_factors import get_rgb_factors

        return get_rgb_factors("flux", sub_family="flux2")

    @staticmethod
    def get_lora_dir(base_model_type, args, lora_root):
        return os.path.join(lora_root, "ideogram46")

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, **kwargs):
        from .runtime import model_factory, get_bundle_path

        root = kwargs.get("ideogram46_bundle_path") or get_bundle_path()
        runtime_kwargs = {
            "device": kwargs.get("device") or "cuda",
            "dtype": kwargs.get("dtype"),
            "vae_dtype": kwargs.get("VAE_dtype"),
        }
        if model_def.get("ideogram46_int8"):
            runtime_kwargs["int8"] = True
        runtime = model_factory.from_pretrained(
            root,
            **runtime_kwargs,
        )
        runtime.model_type = model_type
        return runtime, {
            "pipe": {
                "transformer": runtime.transformer,
                "text_encoder": runtime.pipeline.text_encoder,
                "vae": runtime.pipeline.autoencoder,
            },
        }

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update(
            image_mode=1,
            video_prompt_type="",
            batch_size=1,
            model_mode=None,
            num_inference_steps=12,
            guidance_phases=0,
            resolution="1024x1024",
            multi_prompts_gen_type=2,
        )

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        from PIL import Image

        from .runtime import check_sizes, verify_native

        refs = inputs.get("image_refs") or []
        if len(refs) > MAX_IMAGE_REFS:
            return f"Ideogram 4.6 accepts up to {MAX_IMAGE_REFS} references in Maestro; the model also enforces a 20,480 reference-token limit."
        settings = inputs.get("custom_settings")
        settings = settings if isinstance(settings, dict) else {}
        match_source = _setting_bool(settings.get("ideogram46_match_source"), default=False)
        mask = inputs.get("image_mask")
        if (match_source or mask is not None) and not refs:
            return "Ideogram 4.6 source matching and region masks require a base reference image."
        mode = "edit" if refs else "generate"
        error = verify_native(inputs.get("prompt", ""), mode=mode)
        if error:
            return error

        # REST requests may still contain path strings at admission time. Only
        # inspect already-decoded PIL images here; never open caller paths.
        pil_refs = all(isinstance(ref, Image.Image) for ref in refs)
        try:
            if match_source and refs and pil_refs:
                check_sizes([refs], height=None, width=None)
            else:
                resolution = inputs.get("resolution") or "1024x1024"
                width, height = map(int, str(resolution).lower().split("x"))
                check_sizes([refs] if refs and pil_refs else None, height=height, width=width)
        except (TypeError, ValueError) as error:
            return str(error)
        return None
