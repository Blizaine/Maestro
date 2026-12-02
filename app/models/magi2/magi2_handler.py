"""Maestro handler for the experimental MAGI-2 Preview Frames backend."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path
from typing import Any


ARCHITECTURE = "magi2"
FAMILY = "magi"
MODEL_REPOSITORY = "DeepBeepMeep/Magi_2"
MODEL_REVISION = "32cc21d197100a7f19eecc160c7cbd2898fbcd1c"
MODEL_FILENAME = "magi2_preview_nvfp4.safetensors"
MODEL_SIZE_BYTES = 71_829_599_560
MODEL_SHA256 = "7ab1f8107d1a1bffd7b12cf01cf42c06f9f22eb4d61c24d4a621ef7ee06dfd68"
MODEL_URL = (
    f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/"
    f"{MODEL_FILENAME}"
)

TEXT_ENCODER_FOLDER = "Qwen3.5-27B"
TEXT_ENCODER_FILENAME = "qwen3_5_27b_text_int8_convrot.safetensors"
TEXT_ENCODER_SIZE_BYTES = 26_914_519_100
TEXT_ENCODER_SHA256 = "371e560c3d2404c4888ecd2b3c1a8699a28dd42a0fe6c28f6848a9c406998ee5"
TEXT_ENCODER_URL = (
    f"https://huggingface.co/{MODEL_REPOSITORY}/resolve/{MODEL_REVISION}/"
    f"{TEXT_ENCODER_FOLDER}/{TEXT_ENCODER_FILENAME}"
)

MAGI_HUMAN_REPOSITORY = "DeepBeepMeep/MagiHuman"
MAGI_HUMAN_REVISION = "56bb2218605603870da8fb698fe9ffb4b55158e4"
AUDIO_VAE_FOLDER = "stable-audio-open-1.0"
AUDIO_VAE_FILENAME = "model.safetensors"
AUDIO_VAE_CONFIG = "model_config.json"
AUDIO_VAE_SIZE_BYTES = 4_853_889_016
AUDIO_VAE_SHA256 = "7b20458a071231aaf32613b6fbc7945f28f34dbba4f295bb49bad56f5f66b57e"

WAN_VAE_REPOSITORY = "DeepBeepMeep/Wan2.2"
WAN_VAE_REVISION = "c3308829fe5145559c1dbd48e5ef1f23c367d4bc"
WAN_VAE_FILENAME = "Wan2.2_VAE.safetensors"
WAN_VAE_SIZE_BYTES = 2_818_780_191
WAN_VAE_SHA256 = "bb6e5e515ca6af2cb2b7bbf8bfc790b8c306832c34e0a76193507c3739ebf54a"

VIDEO_FPS = 12.5
VIDEO_FRAMES = 125
VIDEO_STEPS = 100
ALLOWED_RESOLUTIONS = {(512, 896), (896, 512)}
RESOLUTION_PRESETS = {
    "540p": {
        "label": "Preview",
        "values": {"16:9": "896x512", "9:16": "512x896"},
    }
}


def _caption_instructions(with_image: bool) -> str:
    path = Path(__file__).resolve().parent / "prompts" / "caption_t2v.md"
    instructions = path.read_text(encoding="utf-8")
    if with_image:
        image_rules = (
            "The clip starts from the given image: its first frame is that image. "
            "Describe the visible subjects and setting faithfully, keep the image's "
            "framing at 00:00.0, and let the action start from what the image shows.\n"
        )
        instructions = instructions.replace("\nRules:\n", "\n" + image_rules + "\nRules:\n", 1)
    return instructions


def _enhancer_instructions(filename: str) -> str:
    path = Path(__file__).resolve().parent / "prompts" / filename
    text = path.read_text(encoding="utf-8")
    return re.sub(r"=+\nInput Variables\n=+\n.*?(?==+\n)", "", text, flags=re.S)


def _integer(value: Any, name: str, *, default: int, minimum: int, maximum: int) -> int:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"MAGI-2 {name} must be an integer.")
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"MAGI-2 {name} must be an integer.") from error
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"MAGI-2 {name} must be an integer.")
    if isinstance(value, str) and str(parsed) != value.strip():
        raise ValueError(f"MAGI-2 {name} must be an integer.")
    if not minimum <= parsed <= maximum:
        raise ValueError(f"MAGI-2 {name} must be between {minimum} and {maximum}.")
    return parsed


def _number(value: Any, name: str, *, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"MAGI-2 {name} must be a finite number.")
    try:
        parsed = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"MAGI-2 {name} must be a finite number.") from error
    if not math.isfinite(parsed) or parsed < 0:
        raise ValueError(f"MAGI-2 {name} must be a finite non-negative number.")
    return parsed


def normalize_generation_request(kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep the external worker boundary to the Preview model's explicit inputs."""
    frame_num = _integer(kwargs.get("frame_num"), "frame count", default=VIDEO_FRAMES, minimum=1, maximum=VIDEO_FRAMES)
    if frame_num != VIDEO_FRAMES:
        raise ValueError("MAGI-2 Preview generates exactly 125 frames (10 seconds at 12.5 fps).")
    height = _integer(kwargs.get("height"), "height", default=512, minimum=16, maximum=4096)
    width = _integer(kwargs.get("width"), "width", default=896, minimum=16, maximum=4096)
    if (height, width) not in ALLOWED_RESOLUTIONS:
        raise ValueError("MAGI-2 Preview supports 896x512 landscape or 512x896 portrait output.")
    try:
        batch_size = _integer(kwargs.get("batch_size"), "batch size", default=1, minimum=1, maximum=1)
    except ValueError:
        raise ValueError("MAGI-2 Preview supports a batch size of one.") from None
    if batch_size != 1:
        raise ValueError("MAGI-2 Preview supports a batch size of one.")
    steps = _integer(kwargs.get("sampling_steps"), "sampling steps", default=VIDEO_STEPS, minimum=1, maximum=VIDEO_STEPS)
    seed = _integer(kwargs.get("seed"), "seed", default=-1, minimum=-1, maximum=2**32 - 1)
    prompt = kwargs.get("input_prompt", "")
    negative_prompt = kwargs.get("n_prompt", "")
    if not isinstance(prompt, str) or not isinstance(negative_prompt, str):
        raise ValueError("MAGI-2 prompts must be text.")

    request = {
        "seed": seed,
        "input_prompt": prompt,
        "n_prompt": negative_prompt,
        "sampling_steps": steps,
        "frame_num": frame_num,
        "height": height,
        "width": width,
        "guide_scale": _number(kwargs.get("guide_scale"), "guidance", default=5.0),
        "audio_cfg_scale": _number(kwargs.get("audio_cfg_scale"), "audio guidance", default=7.0),
        "shift": _number(kwargs.get("shift"), "flow shift", default=7.0),
        "joint_pass": bool(kwargs.get("joint_pass", True)),
    }
    if kwargs.get("VAE_tile_size") is not None:
        request["VAE_tile_size"] = _integer(
            kwargs["VAE_tile_size"], "VAE tile size", default=0, minimum=0, maximum=4096
        )
    if kwargs.get("image_start") is not None:
        request["image_start"] = kwargs["image_start"]
    return request


class Magi2OffloadAdapter:
    """Bridge Maestro's generic offload lifecycle to the isolated worker."""

    def __init__(self, proxy: Any) -> None:
        self.proxy = proxy

    def unload_all(self) -> None:
        self.proxy.unload_all()

    def release(self) -> None:
        self.proxy.release()


class family_handler:
    @staticmethod
    def query_supported_types():
        return [ARCHITECTURE]

    @staticmethod
    def query_family_maps():
        return {}, {ARCHITECTURE: [ARCHITECTURE]}

    @staticmethod
    def query_model_family():
        return FAMILY

    @staticmethod
    def query_family_infos():
        return {FAMILY: (150, "MAGI")}

    @staticmethod
    def get_lora_dir(base_model_type, args=None, lora_root="loras"):
        return os.path.join(lora_root, ARCHITECTURE)

    @staticmethod
    def query_model_def(base_model_type, model_def=None):
        definition = {
            "architecture": ARCHITECTURE,
            "group": FAMILY,
            "experimental": True,
            "minimum_system_ram_gib": 96,
            "minimum_vram_gib": 8,
            "t2v_class": True,
            "i2v_class": True,
            "is_t2v": True,
            "is_i2v": True,
            "video_outputs": True,
            "image_outputs": False,
            "returns_audio": True,
            "multimedia_generation": True,
            "audio_guidance": True,
            "fps": VIDEO_FPS,
            "video_length_locked": VIDEO_FRAMES,
            "frames_maximum": VIDEO_FRAMES,
            "frames_minimum": VIDEO_FRAMES,
            "frames_steps": 4,
            "resolutions": ["896x512", "512x896"],
            "resolution_preset_order": ["540p"],
            "default_resolution_preset": "540p",
            "resolution_presets": RESOLUTION_PRESETS,
            "fixed_resolution_presets": True,
            "sliding_window": False,
            "image_prompt_types_allowed": "TS",
            "max_image_refs": 1,
            "fit_into_canvas_image_refs": 1,
            "at_least_one_image_ref_needed": False,
            "no_background_removal": True,
            "no_negative_prompt": False,
            "sample_solvers": [("UniPC", "unipc")],
            "guidance_max_phases": 1,
            "vae_block_size": 16,
            "profiles_dir": [ARCHITECTURE],
            "compile": False,
            "cuda_graphs": False,
            "auto_quantize": False,
            "loras_disabled": True,
            "external_runtime": True,
            "text_encoder_folder": TEXT_ENCODER_FOLDER,
            "text_encoder_URLs": [TEXT_ENCODER_URL],
            "required_model_assets": [
                f"{TEXT_ENCODER_FOLDER}/config.json",
                f"{TEXT_ENCODER_FOLDER}/tokenizer.json",
                f"{TEXT_ENCODER_FOLDER}/tokenizer_config.json",
                f"{AUDIO_VAE_FOLDER}/{AUDIO_VAE_CONFIG}",
                f"{AUDIO_VAE_FOLDER}/{AUDIO_VAE_FILENAME}",
                WAN_VAE_FILENAME,
            ],
            "required_model_asset_groups": [[
                f"{TEXT_ENCODER_FOLDER}/config.json",
                f"{TEXT_ENCODER_FOLDER}/tokenizer.json",
                f"{TEXT_ENCODER_FOLDER}/tokenizer_config.json",
            ]],
            "video_decoder": "wan",
            "text_prompt_enhancer_instructions": _caption_instructions(False),
            "video_prompt_enhancer_instructions": _caption_instructions(True),
            "text_prompt_enhancer_instructions1": _enhancer_instructions("t2v.md"),
            "video_prompt_enhancer_instructions1": _enhancer_instructions("i2v.md"),
            "text_prompt_enhancer_max_tokens": 2048,
            "video_prompt_enhancer_max_tokens": 2048,
            "text_prompt_enhancer_max_tokens1": 4096,
            "video_prompt_enhancer_max_tokens1": 4096,
            "prompt_enhancer_def": {
                "selection": ["T", "TI", "T1", "TI1"],
                "default": "",
                "labels": {
                    "T": "A MAGI-2 Caption with Timed Dialogue",
                    "TI": "A MAGI-2 Caption with Timed Dialogue using the start image",
                    "T1": "A Structured JSON Caption",
                    "TI1": "A Structured JSON Caption using the start image",
                },
            },
            "infos": (
                "MAGI-2 Preview generates a 10-second video with synchronized audio, "
                "from text or text plus one start image. It produces 125 frames at "
                "12.5 fps, normally 896x512 or 512x896. The released setting is "
                "100 steps, guidance 5, audio guidance 7, and flow shift 7. This "
                "114B MoE uses the pinned NVFP4 expert-streaming runtime and needs "
                "at least 96 GiB system RAM and 8 GiB VRAM."
            ),
            "prompt_infos": (
                "Use a structured 10-second caption with persistent subject identities, "
                "clear actions and timing, camera behavior, and a separate audio plan. "
                "The MAGI caption enhancer can create the model's preferred layout. "
                "For image-to-video, describe the visible starting image faithfully "
                "and begin the action from that state."
            ),
            "deepy_infos": (
                "Frames mode, text-to-video or image-to-video. Fixed duration: "
                "125 frames at 12.5 fps (10 seconds). Preview size: 896x512 or "
                "512x896. Defaults: 100 sampling steps, video guidance 5, audio "
                "guidance 7, UniPC, flow shift 7. Hardware floor: 96 GiB system "
                "RAM and 8 GiB VRAM."
            ),
        }
        definition.update(model_def or {})
        # These are admission and protocol invariants; model metadata cannot lower them.
        definition.update(
            {
                "architecture": ARCHITECTURE,
                "minimum_system_ram_gib": 96,
                "minimum_vram_gib": 8,
                "external_runtime": True,
                "video_length_locked": VIDEO_FRAMES,
                "frames_minimum": VIDEO_FRAMES,
                "frames_steps": 4,
                "sliding_window": False,
                "video_decoder": "wan",
            }
        )
        return definition

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None):
        return [
            {
                "repoId": MODEL_REPOSITORY,
                "revision": MODEL_REVISION,
                "sourceFolderList": [TEXT_ENCODER_FOLDER],
                "fileList": [["config.json", "tokenizer.json", "tokenizer_config.json"]],
            },
            {
                "repoId": MAGI_HUMAN_REPOSITORY,
                "revision": MAGI_HUMAN_REVISION,
                "sourceFolderList": [AUDIO_VAE_FOLDER],
                "fileList": [[AUDIO_VAE_CONFIG, AUDIO_VAE_FILENAME]],
            },
            {
                "repoId": WAN_VAE_REPOSITORY,
                "revision": WAN_VAE_REVISION,
                "sourceFolderList": [""],
                "fileList": [[WAN_VAE_FILENAME]],
            },
        ]

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        ui_defaults.update(
            {
                "num_inference_steps": VIDEO_STEPS,
                "guidance_scale": 5.0,
                "audio_guidance_scale": 7.0,
                "flow_shift": 7.0,
                "sample_solver": "unipc",
                "video_length": VIDEO_FRAMES,
                "resolution": "896x512",
                "image_prompt_type": "",
            }
        )

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        ui_defaults.update(
            {
                "num_inference_steps": min(VIDEO_STEPS, max(1, int(ui_defaults.get("num_inference_steps", VIDEO_STEPS)))),
                "video_length": VIDEO_FRAMES,
                "force_fps": "",
                "sample_solver": "unipc",
            }
        )

    @staticmethod
    def load_model(
        model_filename,
        model_type=None,
        base_model_type=None,
        model_def=None,
        quantizeTransformer=False,
        text_encoder_quantization=None,
        dtype=None,
        VAE_dtype=None,
        mixed_precision_transformer=False,
        save_quantized=False,
        submodel_no_list=None,
        text_encoder_filename=None,
        **kwargs,
    ):
        from .magi2_runtime import Magi2Cancelled, Magi2Runtime, Magi2Proxy

        check_cancelled = kwargs.get("check_cancelled")
        if callable(check_cancelled) and check_cancelled():
            raise Magi2Cancelled("MAGI-2 model loading was cancelled before setup.")

        definition = family_handler.query_model_def(base_model_type or ARCHITECTURE, model_def)
        if definition.get("video_decoder") != "wan":
            raise ValueError("This MAGI-2 Preview port uses the pinned Wan 2.2 VAE decoder.")
        # Maestro's generic loader supplies global quantization and mixed
        # precision toggles for every model. MAGI Preview already uses pinned
        # NVFP4 experts and INT8 ConvRot text weights, so those toggles are
        # intentionally ignored instead of being applied or saved.
        if isinstance(model_filename, (list, tuple)):
            if len(model_filename) != 1:
                raise ValueError("MAGI-2 Preview requires exactly one preview checkpoint.")
            model_filename = model_filename[0]
        if not model_filename:
            raise FileNotFoundError("MAGI-2 Preview checkpoint path was not supplied.")
        if not text_encoder_filename:
            raise FileNotFoundError("MAGI-2 Qwen3.5 text encoder path was not supplied.")

        from shared.utils import files_locator as fl

        model_path = Path(model_filename).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(f"MAGI-2 Preview checkpoint was not found: {model_path}")
        text_path = Path(text_encoder_filename).expanduser().resolve()
        if not text_path.is_file():
            raise FileNotFoundError(f"MAGI-2 text encoder was not found: {text_path}")
        checkpoint_roots = list(dict.fromkeys(
            str(Path(root).expanduser().resolve()) for root in fl.get_checkpoints_paths()
        ))
        support_roots = _support_asset_roots(checkpoint_roots, model_path, text_path)
        checkpoint_roots.extend(
            str(root) for root in support_roots if str(root) not in checkpoint_roots
        )

        tokenizer_folder = _locate_folder(
            fl,
            TEXT_ENCODER_FOLDER,
            required_files=("config.json", "tokenizer.json", "tokenizer_config.json"),
            extra_roots=support_roots,
        ) or text_path.parent
        if not all((tokenizer_folder / name).is_file() for name in ("config.json", "tokenizer.json", "tokenizer_config.json")):
            raise FileNotFoundError(
                f"MAGI-2 Qwen tokenizer assets are incomplete in {tokenizer_folder}. "
                "Download the pinned MAGI-2 support files and retry."
            )
        audio_folder = _locate_folder(fl, AUDIO_VAE_FOLDER, extra_roots=support_roots)
        video_vae = _locate_file(fl, WAN_VAE_FILENAME, extra_roots=support_roots)
        if audio_folder is None or video_vae is None:
            missing = []
            if audio_folder is None:
                missing.append(AUDIO_VAE_FOLDER)
            if video_vae is None:
                missing.append(WAN_VAE_FILENAME)
            raise FileNotFoundError(
                "MAGI-2 VAE assets were not found in the configured checkpoint roots: "
                + ", ".join(missing)
            )
        audio_weights = audio_folder / AUDIO_VAE_FILENAME
        audio_config = audio_folder / AUDIO_VAE_CONFIG
        missing = [str(path) for path in (audio_weights, audio_config, video_vae) if not path.is_file()]
        if missing:
            raise FileNotFoundError("MAGI-2 VAE assets are missing: " + ", ".join(missing))

        checkpoint_roots.extend(
            str(path.parent)
            for path in (model_path, text_path, audio_weights, video_vae)
            if str(path.parent) not in checkpoint_roots
        )
        runtime = Magi2Runtime(
            model_path=model_path,
            text_encoder_path=text_path,
            tokenizer_folder=tokenizer_folder,
            audio_vae_folder=audio_folder,
            video_vae_path=video_vae,
            checkpoint_roots=checkpoint_roots,
            cache_root=None,
            vae_dtype="float32" if VAE_dtype is None else str(VAE_dtype).replace("torch.", ""),
            check_cancelled=check_cancelled,
            set_progress_status=kwargs.get("set_progress_status"),
        )
        proxy = Magi2Proxy(runtime)
        return proxy, {"external_runtime": True, "offload_adapter": Magi2OffloadAdapter}


def _support_asset_roots(checkpoint_roots, model_path: Path, text_path: Path) -> list[Path]:
    candidates = [Path(root).expanduser().resolve() for root in checkpoint_roots]
    anchors = [model_path.parent, text_path.parent]
    anchors.extend(Path(root).expanduser().resolve() for root in checkpoint_roots)
    for anchor in anchors:
        candidates.append(anchor)
        candidates.append(anchor / "magi2-assets")

    result = []
    seen = set()
    for root in candidates:
        root = root.resolve()
        if root in seen or not root.is_dir():
            continue
        seen.add(root)
        has_support = any(
            (root / name).exists()
            for name in (TEXT_ENCODER_FOLDER, AUDIO_VAE_FOLDER, WAN_VAE_FILENAME)
        )
        if has_support:
            result.append(root)
    return result


def _locate_folder(fl, name: str, *, required_files=(), extra_roots=()) -> Path | None:
    found = fl.locate_folder(name, error_if_none=False, required_files=list(required_files) or None)
    if found:
        path = Path(found).expanduser().resolve()
        if path.is_dir():
            return path
    for root in extra_roots:
        path = Path(root) / name
        if not path.is_dir():
            continue
        if all((path / required).is_file() for required in required_files):
            return path.resolve()
    return None


def _locate_file(fl, name: str, *, extra_roots=()) -> Path | None:
    found = fl.locate_file(name, error_if_none=False)
    if found:
        path = Path(found).expanduser().resolve()
        if path.is_file():
            return path
    for root in extra_roots:
        path = Path(root) / name
        if path.is_file():
            return path.resolve()
    return None

