"""Register Ideogram 4.0 with Maestro's native image engine."""

import os

from .prompting import prepare_ideogram4_prompt


MODEL_TYPE = "ideogram4_fp8"
ENCODER_FOLDER = "Qwen3-VL-8B-Instruct"
ENCODER_REPO = "DeepBeepMeep/Ideogram4"
ENCODER_REVISION = "a531af16b9cb570479356dae9e3f4a721adc3b7f"
ENCODER_FILES = ["config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
ENCODER_WEIGHTS = [
    "Qwen3-VL-8B-Instruct_bf16.safetensors",
    "Qwen3-VL-8B-Instruct_int8_convrot.safetensors",
]
VAE_FILENAME = "flux2_vae.safetensors"

PROMPT_HELP = (
    "Describe one image. Maestro automatically formats your description as an Ideogram caption. "
    'Use wording like title it "NIGHT WATCH" to specify exact text. Enhance Now builds a more detailed '
    "editable layout. You can also paste your own Ideogram JSON caption."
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
}


def validate_canvas(width: int, height: int) -> None:
    if min(width, height) < 256 or max(width, height) > 2048:
        raise ValueError("Ideogram 4.0 requires each side to be between 256 and 2048 pixels.")
    if width % 16 or height % 16:
        raise ValueError("Ideogram 4.0 requires width and height in multiples of 16 pixels.")
    if max(width, height) > 6 * min(width, height):
        raise ValueError("Ideogram 4.0 supports aspect ratios up to 6:1.")


class family_handler:
    @staticmethod
    def query_supported_types():
        return [MODEL_TYPE]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "ideogram4"

    @staticmethod
    def query_family_infos():
        return {"ideogram4": (1140, "Ideogram")}

    @staticmethod
    def query_model_def(base_model_type, model_def):
        return {
            "ideogram4": True,
            "image_outputs": True,
            "device_explicit": True,
            "dtype": "bf16",
            "auto_quantize": False,
            "compile": False,
            "guidance_max_phases": 3,
            "inference_steps": True,
            "sample_solvers": [("Euler", "euler"), ("RES 2M", "res_2m"), ("RES 2S", "res_2s")],
            "flow_shift": True,
            "no_negative_prompt": True,
            "no_background_removal": True,
            "loras_disabled": False,
            "skip_prompt_template": True,
            "vae_block_size": 16,
            "resolution_budget": "2048x2048",
            "resolutions_categories": ["<=2k"],
            "resolution_presets": _RESOLUTION_PRESETS,
            "resolution_preset_order": list(_RESOLUTION_PRESETS),
            "default_resolution_preset": "1k",
            "text_encoder_folder": ENCODER_FOLDER,
            "text_encoder_URLs": [
                f"https://huggingface.co/{ENCODER_REPO}/resolve/{ENCODER_REVISION}/{ENCODER_FOLDER}/{name}"
                for name in ENCODER_WEIGHTS
            ],
            "required_model_assets": [
                VAE_FILENAME,
                *(f"{ENCODER_FOLDER}/{name}" for name in ENCODER_FILES),
            ],
            "required_model_asset_groups": [[f"{ENCODER_FOLDER}/{name}" for name in ENCODER_WEIGHTS]],
            "specialities": [{"name": name} for name in ("typography", "posters", "graphic design", "layout control")],
            "prompt_infos": PROMPT_HELP,
        }

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return [
            {"repoId": "DeepBeepMeep/Flux2", "sourceFolderList": [""], "fileList": [[VAE_FILENAME]]},
            {"repoId": ENCODER_REPO, "revision": ENCODER_REVISION,
             "sourceFolderList": [ENCODER_FOLDER], "fileList": [ENCODER_FILES]},
        ]

    @staticmethod
    def get_rgb_factors(base_model_type):
        from shared.RGB_factors import get_rgb_factors

        return get_rgb_factors("flux", sub_family="flux2")

    @staticmethod
    def get_lora_dir(base_model_type, args, lora_root):
        return os.path.join(lora_root, "ideogram4")

    @staticmethod
    def load_model(model_filename, model_type, base_model_type, model_def, **kwargs):
        from .ideogram4_main import model_factory

        runtime = model_factory(
            model_filename=model_filename,
            text_encoder_filename=kwargs.get("text_encoder_filename"),
            VAE_dtype=kwargs["VAE_dtype"],
        )
        return runtime, {
            "pipe": {
                "transformer": runtime.conditional_transformer,
                "transformer2": runtime.unconditional_transformer,
                "text_encoder": runtime.text_encoder,
                "vae": runtime.autoencoder,
            },
            "coTenantsMap": {"transformer": ["transformer2"], "transformer2": ["transformer"]},
        }

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update(
            image_mode=1, video_prompt_type="", batch_size=1, model_mode=None,
            num_inference_steps=20, guidance_phases=2, guidance_scale=7.0,
            guidance2_scale=3.0, switch_threshold=211, sample_solver="euler",
            flow_shift=1.0, resolution="1024x1024", multi_prompts_gen_type=2,
        )

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        if (inputs.get("image_mode", 1) not in (1, "1") or inputs.get("video_prompt_type")
                or inputs.get("image_refs") or inputs.get("image_mask") is not None
                or inputs.get("image_guide")):
            return "Ideogram 4.0 supports text-to-image. Choose Image Generate and remove source images or masks."
        resolution = inputs.get("resolution") or "1024x1024"
        try:
            width, height = map(int, str(resolution).lower().split("x"))
        except ValueError:
            return "Choose an explicit Ideogram 4.0 image size."
        try:
            validate_canvas(width, height)
            prepare_ideogram4_prompt(inputs.get("prompt", ""))
        except ValueError as error:
            return str(error)
        return None
