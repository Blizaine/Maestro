"""Maestro adapter for the official local Ideogram 4.6 Dev runtime.

The model source is vendored under .vendor from the Apache-2.0 upstream repository.
Large checkpoints are resolved and loaded only from the explicit pinned local bundle.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

from PIL import Image, ImageChops

from .bundle import (
    get_bundle_path,
    is_bundle_ready,
)


# Official sampler preset V4_6_TURBO_12.
NUM_STEPS = 12
SCHEDULE_MU = 1.25
SCHEDULE_STD = 2.25
SCHEDULE_ALPHA = 0.25
MAX_REFERENCE_TOKENS = 20_480
MAX_IMAGE_PIXELS = 4096 * 4096
MAX_IMAGE_SIDE = 8192
MIN_IMAGE_SIDE = 256
MAX_ASPECT_RATIO = 6.0
PATCH_PIXELS = 16
REFERENCE_PATCH_PIXELS = 32


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on", "enabled"}
    return bool(value)


def verify_native(prompt: str, mode: str = "generate") -> str | None:
    """Return a validation message for malformed/mismatched upstream JSON, else None.

    Natural-language prompts pass through unchanged. Generate JSON must use the
    official Generate caption schema; Edit JSON must use instruction_caption.
    """
    if not isinstance(prompt, str):
        return "Ideogram 4.6 prompt must be text."
    text = prompt.strip()
    if not text:
        return "Ideogram 4.6 prompt cannot be empty."
    if not text.startswith("{"):
        return None

    normalized_mode = str(mode or "").strip().lower()
    if normalized_mode not in {"generate", "edit"}:
        return "Ideogram 4.6 caption mode must be 'generate' or 'edit'."
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as error:
        return f"Ideogram 4.6 caption is not valid JSON: {error}"
    if not isinstance(parsed, dict):
        return "Ideogram 4.6 JSON caption must be an object."
    is_edit_caption = "instruction_caption" in parsed
    if normalized_mode == "edit" and not is_edit_caption:
        return "Edit JSON must use the upstream top-level 'instruction_caption' schema."
    if normalized_mode == "generate" and is_edit_caption:
        return "Generate JSON must use the upstream Generate caption schema, not 'instruction_caption'."

    from .vendor.caption_verifier import CaptionVerifier

    issues = CaptionVerifier().verify_raw(text)
    if issues:
        return "Ideogram 4.6 caption validation failed:\n" + "\n".join(issues)
    return None


def clean_prompt(
    prompt: str,
    mode: str = "generate",
    references: Sequence[Image.Image] | None = None,
) -> str:
    """Validate an upstream JSON caption and otherwise preserve the user's text."""
    error = verify_native(prompt, mode=mode)
    if error:
        raise ValueError(error)
    return prompt


def _masked_removal_caption(prompt: str, mask: Image.Image) -> str | None:
    """Direct a short removal command at each distinct area of a combined mask."""
    if prompt.strip(" \t\r\n.!?").casefold() not in {
        "delete", "erase", "remove", "remove all", "remove it", "remove this", "remove these", "remove them",
        "remove selected", "remove selection", "remove the selection",
    }:
        return None

    import cv2
    import numpy as np

    selected = (np.asarray(mask.convert("L")) >= 128).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(selected, connectivity=8)
    positions = sorted(
        (x, y)
        for (x, y), stat in zip(centers[1:], stats[1:])
        if stat[cv2.CC_STAT_AREA] >= 8
    )
    if len(positions) < 2:
        return None

    width, height = mask.size
    instructions = []
    # Keep the full selection in scope even when a brush mask has many fragments.
    if len(positions) <= 16:
        for x, y in positions:
            instructions.append({
                "type": "object_remove",
                "desc": (
                    f"Remove the selected object centered near {round(100 * x / width)}% from the left "
                    f"and {round(100 * y / height)}% from the top in image 1. Completely remove this object, "
                    "then continue the visible background naturally through the cleared area."
                ),
            })
    caption = {
        "instruction_caption": {
            "high_level_instruction": (
                f"Remove all {len(positions)} selected objects from the first image "
                "and seamlessly fill each area with the surrounding background."
            ),
            "content_change_instructions": instructions,
            "content_that_stay_the_same": [{
                "type": "preserve",
                "desc": (
                    "Keep the first image's foreground subject, framing, lighting, "
                    "and everything outside the selected regions intact."
                ),
            }],
            "style_change_instructions": [],
            "style_that_stay_the_same": [],
        },
    }
    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))


def _masked_edit_caption(
    prompt: str, bounds: tuple[int, int, int, int], size: tuple[int, int],
) -> str:
    """Guide plain-language edits using the size and location of the selection."""
    if prompt.lstrip().startswith(("{", "```")):
        return prompt
    left, top, right, bottom = bounds
    width, height = size
    narrow = (right - left) < 0.60 * width
    short = (bottom - top) < 0.60 * height
    if not narrow and not short:
        caption = {
            "instruction_caption": {
                "high_level_instruction": (
                    "Apply the requested change to the complete visible target in the selected "
                    f"region of the first image. Requested result: {prompt}."
                ),
                "content_change_instructions": [{
                    "type": "object_edit",
                    "desc": (
                        "When replacing or recoloring an existing object, apply the requested "
                        "appearance consistently across the object's front-facing surfaces, edges "
                        "and all visible connected parts. Follow any narrower scope in the request."
                    ),
                }],
                "content_that_stay_the_same": [{
                    "type": "preserve",
                    "desc": "Keep unrelated items, background, and subject details unchanged.",
                }],
                "style_change_instructions": [{
                    "type": "material",
                    "desc": (
                        "If a material is specified, make its characteristic texture and highlights "
                        f"clearly visible across all surfaces of the edited target. Requested appearance: {prompt}."
                    ),
                }],
                "style_that_stay_the_same": [],
            },
        }
        return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
    column = 3 * (left + right) // (2 * width)
    row = 3 * (top + bottom) // (2 * height)
    horizontal = ("left", "", "right")[column] if narrow else ""
    vertical = ("upper", "", "lower")[row] if short else ""
    area = "-".join(part for part in (vertical, horizontal) if part)
    if not area:
        area = "central" if narrow and short else "selected"
    return (
        f"Edit the {area} area of the first image. Apply the requested change naturally "
        f"in that area and preserve the rest of the image. Requested change: {prompt}"
    )


def _snap_reference_size(size: tuple[int, int]) -> tuple[int, int]:
    width, height = size
    max_pixels = MAX_IMAGE_PIXELS
    scale = min(1.0, math.sqrt(max_pixels / float(width * height)))
    return (
        max(REFERENCE_PATCH_PIXELS, int(width * scale) // REFERENCE_PATCH_PIXELS * REFERENCE_PATCH_PIXELS),
        max(REFERENCE_PATCH_PIXELS, int(height * scale) // REFERENCE_PATCH_PIXELS * REFERENCE_PATCH_PIXELS),
    )


def _check_image_size(name: str, width: int, height: int) -> None:
    if (
        min(width, height) < MIN_IMAGE_SIDE
        or max(width, height) > MAX_IMAGE_SIDE
        or width * height > MAX_IMAGE_PIXELS
        or max(width, height) > MAX_ASPECT_RATIO * min(width, height)
    ):
        raise ValueError(
            f"{name} is {width}x{height} (width x height), outside the Ideogram 4.6 limits: "
            f"each side {MIN_IMAGE_SIDE}–{MAX_IMAGE_SIDE}, at most {MAX_IMAGE_PIXELS} pixels, "
            f"aspect ratio at most {MAX_ASPECT_RATIO:g}:1."
        )


def check_sizes(
    reference_images: Sequence[Sequence[Image.Image]] | None = None,
    *,
    height: int | None = None,
    width: int | None = None,
) -> tuple[int, int]:
    """Validate official output/reference geometry without loading the backend."""
    per_prompt = [list(images) for images in (reference_images or [])]
    if (height is None) != (width is None):
        raise ValueError("Pass both Ideogram 4.6 height and width, or neither.")
    if height is None:
        if not per_prompt or not all(per_prompt):
            raise ValueError("Width and height are required without reference images.")
        first_sizes = {images[0].size for images in per_prompt}
        if len(first_sizes) != 1:
            raise ValueError("Omit width and height only when each prompt has a same-size first reference.")
        width, height = _snap_reference_size(first_sizes.pop())

    width = int(width)
    height = int(height)
    if width % PATCH_PIXELS or height % PATCH_PIXELS:
        raise ValueError(f"Ideogram 4.6 output width and height must be multiples of 16; got {width}x{height}.")
    _check_image_size("output image", width, height)

    for images in per_prompt:
        total_tokens = 0
        for index, image in enumerate(images):
            if not isinstance(image, Image.Image):
                raise TypeError(f"Reference {index + 1} must be a PIL image.")
            ref_width, ref_height = _snap_reference_size(image.size)
            _check_image_size(f"reference image {index + 1}", ref_width, ref_height)
            total_tokens += (ref_width // REFERENCE_PATCH_PIXELS) * (ref_height // REFERENCE_PATCH_PIXELS)
        if total_tokens > MAX_REFERENCE_TOKENS:
            raise ValueError(
                f"References require {total_tokens} tokens; Ideogram 4.6 allows at most {MAX_REFERENCE_TOKENS:,}."
            )
    return width, height


def apply_region_mask(
    generated: Image.Image,
    base: Image.Image,
    mask: Image.Image,
) -> Image.Image:
    """Composite a generated image over the original base; white mask pixels are editable."""
    if not isinstance(generated, Image.Image) or not isinstance(base, Image.Image):
        raise TypeError("Ideogram 4.6 region compositing requires PIL images.")
    if not isinstance(mask, Image.Image):
        raise TypeError("Ideogram 4.6 region mask must be a PIL image.")
    if mask.size != base.size:
        raise ValueError(f"Region mask size {mask.size} must match base image size {base.size}.")
    if generated.size != base.size:
        raise ValueError(
            f"Region generation size {generated.size} must match base image size {base.size}; "
            "enable source-size matching for masked edits."
        )
    editable = mask.convert("L")
    if editable.getbbox() is None:
        raise ValueError("Region mask is empty; paint at least one editable pixel.")
    overlay = generated.convert("RGBA")
    overlay.putalpha(editable)
    result = base.convert("RGBA")
    result.alpha_composite(overlay)
    return result if "A" in base.getbands() else result.convert("RGB")


def _as_pil_image(value: Any) -> Image.Image:
    if isinstance(value, Image.Image):
        return value.copy()
    if isinstance(value, (tuple, list)) and value:
        for item in value:
            if isinstance(item, Image.Image):
                return item.copy()
    if isinstance(value, (str, os.PathLike)):
        with Image.open(value) as image:
            return image.copy()
    try:
        import torch

        if torch.is_tensor(value):
            tensor = value.detach().to("cpu")
            while tensor.ndim > 3:
                tensor = tensor[0]
            if tensor.ndim == 2:
                tensor = tensor.unsqueeze(0)
            if tensor.ndim != 3:
                raise ValueError(f"Unsupported image tensor shape {tuple(tensor.shape)}.")
            if tensor.shape[0] in (1, 3, 4):
                tensor = tensor.permute(1, 2, 0)
            tensor = tensor.contiguous()
            if tensor.is_floating_point():
                low = float(tensor.min()) if tensor.numel() else 0.0
                high = float(tensor.max()) if tensor.numel() else 0.0
                if low < 0.0:
                    tensor = tensor.add(1.0).mul(127.5)
                elif high <= 1.0:
                    tensor = tensor.mul(255.0)
            array = tensor.clamp(0, 255).to(torch.uint8).numpy()
            return Image.fromarray(array)
    except ImportError:
        pass
    raise TypeError(f"Unsupported Ideogram 4.6 reference image type: {type(value).__name__}.")


def _normalize_references(references: Any) -> list[Image.Image]:
    if references is None:
        return []
    if isinstance(references, Image.Image):
        return [references.copy()]
    if isinstance(references, (str, os.PathLike)):
        return [_as_pil_image(references)]
    if not isinstance(references, (list, tuple)):
        return [_as_pil_image(references)]
    images = []
    for reference in references:
        images.append(_as_pil_image(reference))
    return images


def _reset_transformer_rotary(transformer, torch) -> None:
    config = transformer.config
    head_dim = config.emb_dim // config.num_heads
    transformer.rotary_emb.inv_freq = 1.0 / (
        config.rope_theta
        ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
    )


def _load_indexed_component(model, root: Path, index_relative: str, dtype, *, text_encoder=False):
    import torch
    from safetensors.torch import load_file

    from .vendor.quantized_loading import FP8_SCALE_SUFFIX, FP8_WEIGHT_DTYPE, swap_linears_to_fp8

    index_path = root.joinpath(*index_relative.split("/"))
    with index_path.open("r", encoding="utf-8") as handle:
        weight_map = json.load(handle).get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"Invalid safetensors index: {index_path}")
    is_fp8 = any(str(key).endswith(FP8_SCALE_SUFFIX) for key in weight_map)
    if is_fp8:
        if not text_encoder and any(".attention.to_q.weight" in str(key) for key in weight_map):
            raise ValueError("The FP8 transformer must use the fused attention checkpoint layout.")
        # Only key membership is needed to prepare Fp8Linear modules.
        fp8_keys = _normalize_text_state_dict({key: None for key in weight_map}) if text_encoder else {key: None for key in weight_map}
        swap_linears_to_fp8(model, fp8_keys, compute_dtype=dtype)

    shard_names = sorted(set(weight_map.values()))
    loaded: set[str] = set()
    for shard_name in shard_names:
        shard_relative = str(Path(index_relative).parent / shard_name).replace("\\", "/")
        shard_path = root.joinpath(*shard_relative.split("/"))
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing Ideogram 4.6 checkpoint shard: {shard_path}")
        state_dict = load_file(str(shard_path), device="cpu")
        if text_encoder:
            state_dict = _normalize_text_state_dict(state_dict)
        elif any(".attention.to_q.weight" in key for key in state_dict):
            from .vendor.pipeline_ideogram4_6 import _fuse_diffusers_attention_keys

            state_dict = _fuse_diffusers_attention_keys(state_dict)
        prepared = {}
        for key, tensor in state_dict.items():
            if tensor.dtype == FP8_WEIGHT_DTYPE or key.endswith(FP8_SCALE_SUFFIX):
                prepared[key] = tensor
            elif tensor.is_floating_point():
                prepared[key] = tensor.to(dtype=dtype)
            else:
                prepared[key] = tensor
        incompatible = model.load_state_dict(prepared, strict=False, assign=True)
        unexpected = [
            key for key in incompatible.unexpected_keys
            if not text_encoder or not _is_ignored_text_key(key)
        ]
        if unexpected:
            raise RuntimeError(f"Unexpected keys in {shard_path}: {unexpected[:8]}")
        loaded.update(prepared.keys())

    missing_parameters = [
        name for name, parameter in model.named_parameters()
        if parameter.device.type == "meta"
    ]
    if missing_parameters:
        raise RuntimeError(
            f"Ideogram 4.6 checkpoint did not load {len(missing_parameters)} parameters; "
            f"first missing keys: {missing_parameters[:8]}"
        )
    if is_fp8:
        # FP8 scales and weights keep their checkpoint dtypes; all other
        # parameters were cast as shards were assigned.
        pass
    return model.eval().requires_grad_(False)


def _load_int8_transformer(model, checkpoint: Path, dtype):
    """Load the pinned INT8 ConvRot transformer through Maestro's MMGP adapter."""

    from mmgp import offload, quant_router

    # The application normally registers this handler in app/wgp.py. Register
    # lazily as well so direct runtime users and focused CPU checks use the same
    # checkpoint adapter.
    quant_router.register_handler("shared.qtypes.int8_convrot")
    offload.load_model_data(
        model,
        str(checkpoint),
        writable_tensors=False,
        default_dtype=dtype,
    )
    return model.eval().requires_grad_(False)


def _is_ignored_text_key(key: str) -> bool:
    lowered = key.lower()
    return "visual." in lowered or "vision_tower." in lowered or "vision_model." in lowered


def _normalize_text_state_dict(state_dict: dict[str, Any]) -> dict[str, Any]:
    normalized = {}
    for key, value in state_dict.items():
        lowered = key.lower()
        if "visual." in lowered or "vision_tower." in lowered or "vision_model." in lowered:
            continue
        if key.startswith("model.language_model."):
            key = key[len("model."):]
        elif key.startswith("model."):
            key = "language_model." + key[len("model."):]
        elif not key.startswith("language_model."):
            key = "language_model." + key
        normalized[key] = value
    return normalized


class _QwenTextEncoder:
    """Thin module wrapper matching the official Qwen3-VL encoder state-dict prefix."""

    def __new__(cls, config, model_class, torch):
        module = torch.nn.Module()
        # Compact text can have no attention mask. Keep Ideogram 4.6's text
        # conditioning on SDPA even when Studio selects an approximate backend.
        config.text_config.force_attention = "sdpa"
        module.language_model = model_class(config.text_config)
        return module


class Ideogram46Runtime:
    """Single-image adapter around the upstream CFG-free Ideogram 4.6 pipeline."""

    def __init__(self, pipeline, *, model_type="ideogram46_dev_fp8"):
        self.pipeline = pipeline
        self.model_type = model_type

    @classmethod
    def from_pretrained(
        cls,
        root=None,
        *,
        device="cuda",
        dtype=None,
        vae_dtype=None,
        int8=False,
    ):
        """Load the pinned local bundle to CPU; MMGP owns residency during inference."""
        bundle = get_bundle_path(root)
        if not is_bundle_ready(bundle, int8=int8):
            raise FileNotFoundError(
                f"Ideogram 4.6 {'INT8' if int8 else 'FP8'} assets are incomplete in {bundle}. "
                "Use Maestro's model download action after Hugging Face access is approved."
            )

        import torch
        from accelerate import init_empty_weights
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        from models.ideogram4.qwen3_vl_configuration import Qwen3VLConfig, register_qwen3_vl_config
        from models.ideogram4.qwen3_vl_transformers import Qwen3VLTextModel
        from .vendor.autoencoder import AutoEncoder, AutoEncoderParams, convert_diffusers_state_dict
        from .vendor.modeling_ideogram4_6 import Ideogram4_6Config, Ideogram4_6Transformer
        from .vendor.pipeline_ideogram4_6 import Ideogram4_6Pipeline, Ideogram4_6PipelineConfig
        from .vendor.latent_norm import get_latent_norm
        if int8:
            from .bundle import verify_int8_checkpoint

        device = torch.device(device)
        dtype = dtype or torch.bfloat16
        vae_dtype = vae_dtype or dtype
        cpu = torch.device("cpu")

        transformer_config = Ideogram4_6Config(split_qkv=bool(int8))
        with init_empty_weights(include_buffers=True):
            transformer = Ideogram4_6Transformer(transformer_config)
        _reset_transformer_rotary(transformer, torch)
        if int8:
            transformer = _load_int8_transformer(
                transformer,
                verify_int8_checkpoint(bundle),
                dtype,
            )
        else:
            transformer = _load_indexed_component(
                transformer,
                bundle,
                "transformer/diffusion_pytorch_model.safetensors.index.json",
                dtype,
            )

        register_qwen3_vl_config()
        encoder_config = Qwen3VLConfig.from_json_file(str(bundle / "text_encoder" / "config.json"))
        with init_empty_weights(include_buffers=True):
            text_encoder = _QwenTextEncoder(encoder_config, Qwen3VLTextModel, torch)
        text_encoder.language_model.rotary_emb.reset_inv_freq()
        text_encoder = _load_indexed_component(
            text_encoder,
            bundle,
            "text_encoder/model.safetensors.index.json",
            dtype,
            text_encoder=True,
        )

        tokenizer = AutoTokenizer.from_pretrained(
            str(bundle / "tokenizer"),
            local_files_only=True,
            extra_special_tokens={},
        )

        if int8:
            from models.flux.modules.autoencoder_flux2 import AutoencoderKLFlux2, AutoEncoderParamsFlux2

            # Reuse Flux2's memory-bounded normalization and convolutions.
            # Both implementations use the same official VAE weights.
            autoencoder = AutoencoderKLFlux2(AutoEncoderParamsFlux2())
        else:
            autoencoder = AutoEncoder(AutoEncoderParams())
        vae_state = load_file(str(bundle / "vae" / "diffusion_pytorch_model.safetensors"), device="cpu")
        vae_state = convert_diffusers_state_dict(vae_state)
        autoencoder.load_state_dict(vae_state, strict=True, assign=True)
        del vae_state
        autoencoder.to(device=cpu, dtype=vae_dtype)
        autoencoder.eval().requires_grad_(False)

        config = Ideogram4_6PipelineConfig(weights_repo=str(bundle))
        pipeline = Ideogram4_6Pipeline(
            conditional_transformer=transformer,
            text_encoder=text_encoder,
            text_tokenizer=tokenizer,
            autoencoder=autoencoder,
            config=config,
            device=device,
            dtype=dtype,
        )
        pipeline._interrupt = False
        shift, scale = get_latent_norm()
        pipeline.latent_shift = shift.to(device)
        pipeline.latent_scale = scale.to(device)
        return cls(
            pipeline,
            model_type="ideogram46_dev_int8" if int8 else "ideogram46_dev_fp8",
        )

    @property
    def _interrupt(self) -> bool:
        return bool(getattr(self.pipeline, "_interrupt", False))

    @_interrupt.setter
    def _interrupt(self, value: bool) -> None:
        if hasattr(self, "pipeline"):
            self.pipeline._interrupt = bool(value)
            text_encoder = getattr(self.pipeline, "text_encoder", None)
            language_model = getattr(text_encoder, "language_model", None)
            if language_model is not None:
                language_model._interrupt = bool(value)

    def generate(
        self,
        *,
        prompt: str,
        references: Sequence[Image.Image] | None,
        width: int | None,
        height: int | None,
        seed: int | None,
        mode: str = "generate",
        snapback: bool = True,
        region_mask: Image.Image | None = None,
        match_source: bool = False,
        callback=None,
    ) -> Image.Image | None:
        refs = _normalize_references(references)
        mode = str(mode or "").strip().lower()
        if mode not in {"generate", "edit"}:
            raise ValueError("Ideogram 4.6 mode must be 'generate' or 'edit'.")
        if match_source and not refs:
            raise ValueError("Source-size matching requires a base reference image.")
        region_bounds = None
        if region_mask is not None:
            if not refs:
                raise ValueError("Region editing requires a base reference image.")
            if not isinstance(region_mask, Image.Image):
                raise TypeError("Region mask must be a PIL image.")
            if region_mask.size != refs[0].size:
                raise ValueError(
                    f"Region mask size {region_mask.size} must match base image size {refs[0].size}."
                )
            region_bounds = region_mask.convert("L").getbbox()
            if region_bounds is None:
                raise ValueError("Region mask is empty; paint at least one editable pixel.")
            if not match_source and width is not None and height is not None:
                if (int(width), int(height)) != refs[0].size:
                    raise ValueError(
                        "Region generation must match the base image dimensions; enable source-size matching."
                    )
        if match_source and refs:
            width = height = None
        check_sizes([refs] if refs else None, width=width, height=height)
        caption = clean_prompt(prompt, mode=mode, references=refs)
        if region_mask is not None and region_bounds is not None:
            caption = (
                _masked_removal_caption(caption, region_mask)
                or _masked_edit_caption(caption, region_bounds, refs[0].size)
            )
        result = self.pipeline(
            caption,
            reference_images=[refs] if refs else None,
            height=height,
            width=width,
            num_steps=NUM_STEPS,
            mu=SCHEDULE_MU,
            std=SCHEDULE_STD,
            alpha=SCHEDULE_ALPHA,
            seed=seed,
            snapback=bool(snapback),
            callback=callback,
        )
        if result is None:
            return None
        image = result[0]
        if region_mask is not None:
            image = apply_region_mask(image, refs[0], region_mask)
            difference = ImageChops.difference(image, refs[0].convert(image.mode))
            if difference.getbbox(alpha_only=False) is None:
                raise ValueError(
                    "Ideogram made no change in the selected area. Describe the change "
                    "and where it belongs, then try again."
                )
        return image


def _to_wgp_tensor(images: Sequence[Image.Image]):
    import numpy as np
    import torch

    if not images:
        return None
    arrays = [np.asarray(image.convert("RGBA" if "A" in image.getbands() else "RGB"), dtype=np.uint8) for image in images]
    stacked = torch.from_numpy(np.stack(arrays, axis=0))
    return stacked.permute(3, 0, 1, 2).contiguous()


class model_factory:
    """WGP-facing wrapper retained for native-family compatibility."""

    def __init__(self, runtime: Ideogram46Runtime):
        self.runtime = runtime
        self.pipeline = runtime.pipeline

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls(Ideogram46Runtime.from_pretrained(*args, **kwargs))

    @property
    def transformer(self):
        return self.pipeline.conditional_transformer

    @property
    def _interrupt(self):
        return self.runtime._interrupt

    @_interrupt.setter
    def _interrupt(self, value):
        self.runtime._interrupt = value

    def generate(
        self,
        seed=None,
        input_prompt="",
        width=1024,
        height=1024,
        batch_size=1,
        input_ref_images=None,
        original_input_ref_images=None,
        image_start=None,
        custom_settings=None,
        ideogram46_region_mask=None,
        callback=None,
        **kwargs,
    ):
        settings = custom_settings if isinstance(custom_settings, dict) else {}
        references = _normalize_references(original_input_ref_images)
        if not references:
            references = _normalize_references(input_ref_images)
        if not references and image_start is not None:
            references = [_as_pil_image(image_start)]
        mask = ideogram46_region_mask
        match_source = _as_bool(settings.get("ideogram46_match_source"), default=False)
        if (match_source or mask is not None) and not references:
            raise ValueError("Source-size matching and region masks require a base reference image.")
        mode = "edit" if references else "generate"
        snapback = _as_bool(settings.get("ideogram46_snapback"), default=True)
        batch_size = max(1, int(batch_size or 1))
        images = []
        num_steps = NUM_STEPS

        def progress_for(sample_index):
            if callback is None:
                return None

            def _callback(step_index, preview=None, is_start=False, **event):
                if is_start:
                    callback(-1, None, True, override_num_inference_steps=num_steps * batch_size)
                else:
                    callback(sample_index * num_steps + int(step_index), None, False)

            return _callback

        for index in range(batch_size):
            if self._interrupt:
                return None
            sample_seed = None if seed is None else int(seed) + index
            image = self.runtime.generate(
                prompt=input_prompt,
                references=references,
                width=width,
                height=height,
                seed=sample_seed,
                mode=mode,
                snapback=snapback,
                region_mask=mask,
                match_source=match_source,
                callback=progress_for(index),
            )
            if image is None:
                return None
            images.append(image)
        return {"x": _to_wgp_tensor(images)}
