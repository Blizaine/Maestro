"""Compatibility gates for user-imported CivitAI checkpoints.

Maestro can reuse a downloaded checkpoint only when its transformer matches a
pipeline architecture that Maestro already implements.  CivitAI's generic
``Checkpoint`` type also contains SDXL and many other model families that
Maestro cannot load through the WanGP finetune mechanism.  This module keeps
that distinction explicit and validates SafeTensor shapes without loading any
weights into RAM or VRAM.

The code deliberately uses only Python's standard library so it can run before
WanGP (and therefore torch) is imported during startup.
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import os
import re
import struct
from typing import Iterable


class CheckpointCompatibilityError(ValueError):
    """Raised when a checkpoint cannot be loaded by the selected pipeline."""


@dataclass(frozen=True)
class CheckpointTarget:
    architecture: str
    template_model_type: str
    name: str
    target_id: str | None = None

    def as_dict(self, family: str = "") -> dict:
        return {
            "architecture": self.architecture,
            "template_model_type": self.template_model_type,
            "name": self.name,
            "family": family,
            "target_id": self.target_id or self.architecture,
        }


# This is intentionally an allowlist.  A CivitAI base that is absent here is
# not silently treated as the first model in Maestro's architecture list.
# Additional families can be enabled once their checkpoint layout is verified
# against Maestro's loader.
_CHECKPOINT_TARGETS: dict[str, tuple[CheckpointTarget, ...]] = {
    "minimax h3": (
        CheckpointTarget("minimax_h3", "minimax_h3", "H3 Frames — Pruned"),
        CheckpointTarget("minimax_h3_ref2va", "minimax_h3_ref2va", "H3 References — Pruned"),
        CheckpointTarget("minimax_h3_full", "minimax_h3_full", "H3 Frames — Full"),
        CheckpointTarget("minimax_h3_ref2va_full", "minimax_h3_ref2va_full", "H3 References — Full"),
    ),
    "minimax h3 image": (
        CheckpointTarget("h3_image", "h3_image", "MiniMax H3 Image"),
    ),
    "ming image design 0.1": (
        CheckpointTarget(
            "ming_image_0_1_design",
            "ming_image_0_1_design",
            "Ming Image 0.1 Design",
        ),
    ),
    "ming image design 0.2": (
        CheckpointTarget(
            "ming_image_0_1_design",
            "ming_image_0_2_design",
            "Ming Image 0.2 Design",
            target_id="ming_image_0_2_design",
        ),
    ),
    "ideogram 4.0": (
        CheckpointTarget("ideogram4_fp8", "ideogram4_fp8", "Ideogram 4.0"),
    ),
    "flux.1 d": (
        CheckpointTarget("flux", "flux", "Flux 1 Dev"),
    ),
    "flux.1 s": (
        CheckpointTarget("flux_schnell", "flux_schnell", "Flux 1 Schnell"),
    ),
    "flux.1 krea": (
        CheckpointTarget("flux", "flux_krea", "Flux 1 Krea"),
    ),
    "flux.1 kontext": (
        CheckpointTarget(
            "flux_dev_kontext", "flux_dev_kontext", "Flux 1 Kontext"
        ),
    ),
    "flux.2 d": (
        CheckpointTarget("flux2_dev", "flux2_dev", "Flux 2 Dev"),
    ),
    "flux.2 klein 4b": (
        CheckpointTarget(
            "flux2_klein_4b", "flux2_klein_4b", "Flux 2 Klein 4B"
        ),
    ),
    "flux.2 klein 4b-base": (
        CheckpointTarget(
            "flux2_klein_4b", "flux2_klein_base_4b", "Flux 2 Klein Base 4B"
        ),
    ),
    "flux.2 klein 9b": (
        CheckpointTarget(
            "flux2_klein_9b", "flux2_klein_9b", "Flux 2 Klein 9B"
        ),
    ),
    "flux.2 klein 9b-base": (
        CheckpointTarget(
            "flux2_klein_9b", "flux2_klein_base_9b", "Flux 2 Klein Base 9B"
        ),
    ),
    # CivitAI calls LTX-2.0 ``LTXV2`` and LTX-2.3 ``LTXV 2.3``.  They are
    # different Maestro architectures despite the nearly identical labels.
    "ltxv2": (
        CheckpointTarget("ltx2_19B", "ltx2_19B", "LTX-2.0 19B"),
    ),
    "ltxv 2.3": (
        CheckpointTarget("ltx2_22B", "ltx2_22B", "LTX-2.3 22B"),
    ),
    # Distilled and Dev use one transformer architecture with different
    # schedules and companion assets. Their target IDs preserve that choice
    # through checkpoint registration.
    "ltxv 2.5": (
        CheckpointTarget("ltx2_25", "ltx2_25", "LTX-2.5 Distilled"),
        CheckpointTarget(
            "ltx2_25",
            "ltx2_25_dev",
            "LTX-2.5 Dev",
            target_id="ltx2_25_dev",
        ),
    ),
    # Older uploads use the generic label for both recipes. Their tensor
    # layout alone cannot distinguish RAW from Turbo, so keep that choice.
    "krea 2": (
        CheckpointTarget("krea2_raw", "krea2_raw", "Krea 2 RAW"),
        CheckpointTarget("krea2_turbo", "krea2_turbo", "Krea 2 Turbo"),
    ),
    # CivitAI now also supplies an explicit Turbo label. Use its own recipe
    # while retaining the normal tensor-layout validation before registration.
    "krea 2 turbo": (
        CheckpointTarget("krea2_turbo", "krea2_turbo", "Krea 2 Turbo"),
    ),
    "qwen": (
        CheckpointTarget("qwen_image_20B", "qwen_image_20B", "Qwen Image 20B"),
    ),
    "zimageturbo": (
        CheckpointTarget("z_image", "z_image", "Z-Image Turbo"),
    ),
}


def _base_key(base_model: str) -> str:
    return " ".join(str(base_model or "").strip().casefold().split())


def checkpoint_targets_for_base(base_model: str) -> tuple[CheckpointTarget, ...]:
    """Return only the verified Maestro targets for a CivitAI base label."""

    return _CHECKPOINT_TARGETS.get(_base_key(base_model), ())


def suggested_checkpoint_architecture(base_model: str) -> str | None:
    """Auto-select only when CivitAI maps to exactly one verified target."""

    targets = checkpoint_targets_for_base(base_model)
    return targets[0].architecture if len(targets) == 1 else None


def checkpoint_template_model_type(
    base_model: str,
    target_architecture: str,
    target_id: str | None = None,
) -> str | None:
    """Resolve the exact defaults template for an allowed target choice.

    ``target_id`` distinguishes runtime variants that intentionally share an
    architecture, such as Ming Design 0.1/0.2 or LTX-2.5 Dev/Distilled. When it
    is omitted, retain the old behavior and resolve only an unambiguous match.
    """

    matches = [
        target.template_model_type
        for target in checkpoint_targets_for_base(base_model)
        if target.architecture == target_architecture
        and (target_id is None or (target.target_id or target.architecture) == target_id)
    ]
    return matches[0] if len(matches) == 1 else None


def unsupported_checkpoint_reason(base_model: str) -> str:
    label = str(base_model or "").strip()
    if not label:
        return (
            "CivitAI did not identify this checkpoint's base model, so Maestro "
            "cannot safely choose a compatible pipeline."
        )
    if label.casefold().startswith("sdxl") or "stable diffusion xl" in label.casefold():
        return (
            f"{label} checkpoints are not supported by Maestro's current image "
            "pipelines. Use a verified Flux, Krea 2, Qwen Image, or Z-Image "
            "checkpoint instead."
        )
    return (
        f"Maestro does not yet have a verified checkpoint-import pipeline for "
        f"CivitAI base '{label}'. The file was not assigned to another model "
        "family because that would fail during generation."
    )


def ensure_allowed_checkpoint_target(base_model: str, target_architecture: str) -> None:
    targets = checkpoint_targets_for_base(base_model)
    if not targets:
        raise CheckpointCompatibilityError(unsupported_checkpoint_reason(base_model))
    allowed = {target.architecture for target in targets}
    if target_architecture not in allowed:
        expected = ", ".join(sorted(allowed))
        raise CheckpointCompatibilityError(
            f"CivitAI identifies this checkpoint as '{base_model}', which is "
            f"compatible with {expected}, not '{target_architecture}'."
        )


def _selected_checkpoint_target(
    base_model: str, target_architecture: str, target_id: str | None
) -> CheckpointTarget:
    targets = [
        target
        for target in checkpoint_targets_for_base(base_model)
        if target.architecture == target_architecture
    ]
    if target_id is not None:
        targets = [
            target
            for target in targets
            if (target.target_id or target.architecture) == str(target_id)
        ]
    if len(targets) == 1:
        return targets[0]
    if len(targets) > 1:
        raise CheckpointCompatibilityError(
            f"CivitAI base '{base_model}' has more than one '{target_architecture}' "
            "target. Select the exact model variant before importing it."
        )
    if target_id is not None:
        raise CheckpointCompatibilityError(
            f"CivitAI target '{target_id}' is not a verified choice for base "
            f"'{base_model}' and architecture '{target_architecture}'."
        )
    raise CheckpointCompatibilityError(
        f"No verified CivitAI target maps base '{base_model}' to "
        f"'{target_architecture}'."
    )


def read_safetensors_header(path: str) -> dict:
    """Read only a SafeTensor's JSON header; tensor payloads stay untouched."""

    try:
        file_size = os.path.getsize(path)
        with open(path, "rb") as handle:
            raw_length = handle.read(8)
            if len(raw_length) != 8:
                raise CheckpointCompatibilityError("SafeTensor header is truncated")
            header_length = struct.unpack("<Q", raw_length)[0]
            # A legitimate header is tiny relative to multi-GB weights.  Keep a
            # hard ceiling so a corrupt first 8 bytes cannot allocate gigabytes.
            if header_length < 2 or header_length > min(256 * 1024 * 1024, file_size - 8):
                raise CheckpointCompatibilityError(
                    f"invalid SafeTensor header length ({header_length} bytes)"
                )
            header = json.loads(handle.read(header_length))
    except CheckpointCompatibilityError:
        raise
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise CheckpointCompatibilityError(f"could not read SafeTensor header: {exc}") from exc
    if not isinstance(header, dict):
        raise CheckpointCompatibilityError("SafeTensor header is not a tensor index")
    payload_size = file_size - 8 - header_length
    for key, value in header.items():
        if key == "__metadata__":
            continue
        if not isinstance(value, dict):
            raise CheckpointCompatibilityError(
                f"SafeTensor entry {key!r} is not a tensor descriptor"
            )
        offsets = value.get("data_offsets")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(offset, int) for offset in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > payload_size
        ):
            raise CheckpointCompatibilityError(
                f"SafeTensor entry {key!r} points outside the downloaded payload"
            )
    return header


_PREFIXES = (
    "_orig_mod.",
    "model.diffusion_model.",
    "diffusion_model.",
    "model.transformer.",
    "transformer.",
    "model.",
    "module.",
)


def _canonical_tensor_key(key: str) -> str:
    canonical = str(key)
    changed = True
    while changed:
        changed = False
        for prefix in _PREFIXES:
            if canonical.startswith(prefix):
                canonical = canonical[len(prefix):]
                changed = True
                break
    if canonical.endswith("._data"):
        canonical = canonical[:-6]
    return canonical


_KREA2_NVFP4_WEIGHT_KEYS = frozenset({
    "first.weight",
    "blocks.0.attn.wq.weight",
    "blocks.0.attn.wk.weight",
})


def _positive_shape(value: object, rank: int) -> tuple[int, ...] | None:
    if (
        not isinstance(value, list)
        or len(value) != rank
        or not all(type(dim) is int and dim > 0 for dim in value)
    ):
        return None
    return tuple(value)


def _krea2_nvfp4_logical_shape(
    raw_key: str, value: dict, header: dict
) -> tuple[int, int] | None:
    """Return the logical shape for a verified Krea TensorCore NVFP4 weight.

    Krea's TensorCore NVFP4 SafeTensors store two FP4 values per U8 byte.  The
    eager dequantizer reshapes the block scales in 128-row by 64-column tiles,
    so the packed input width must encode a K divisible by 64 and the scale
    dimensions must exactly match the output rows and K/16 groups.
    """

    if not raw_key.endswith(".weight"):
        return None
    canonical = _canonical_tensor_key(raw_key)
    if canonical not in _KREA2_NVFP4_WEIGHT_KEYS or value.get("dtype") != "U8":
        return None
    packed_shape = _positive_shape(value.get("shape"), 2)
    if packed_shape is None:
        return None
    rows, packed_columns = packed_shape
    logical_columns = packed_columns * 2
    if rows % 128 != 0 or logical_columns % 64 != 0:
        return None

    raw_base = raw_key[:-len("weight")]
    weight_scale = header.get(raw_base + "weight_scale")
    weight_scale_2 = header.get(raw_base + "weight_scale_2")
    if not isinstance(weight_scale, dict) or not isinstance(weight_scale_2, dict):
        return None
    if weight_scale.get("dtype") != "F8_E4M3":
        return None
    scale_shape = _positive_shape(weight_scale.get("shape"), 2)
    if scale_shape != (rows, logical_columns // 16):
        return None
    if weight_scale_2.get("dtype") != "F32" or weight_scale_2.get("shape") != []:
        return None
    return rows, logical_columns


def _tensor_shapes(header: dict) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {}
    priorities: dict[str, int] = {}
    for raw_key, value in header.items():
        if raw_key == "__metadata__" or not isinstance(value, dict):
            continue
        if raw_key.endswith(("._scale", ".input_scale", ".output_scale")):
            continue
        canonical = _canonical_tensor_key(raw_key)
        is_krea_nvfp4_anchor = (
            isinstance(raw_key, str)
            and raw_key.endswith(".weight")
            and canonical in _KREA2_NVFP4_WEIGHT_KEYS
            and value.get("dtype") == "U8"
        )
        if is_krea_nvfp4_anchor:
            shape = _krea2_nvfp4_logical_shape(raw_key, value, header)
            # Never treat a raw U8 extent as a logical model shape. Only the
            # exact TensorCore NVFP4 sidecar schema above can identify it.
            if shape is None:
                continue
        else:
            shape = value.get("shape")
            if not isinstance(shape, list) or not all(isinstance(dim, int) for dim in shape):
                continue
        priority = 2 if raw_key.endswith("._data") else 1
        if priority >= priorities.get(canonical, -1):
            priorities[canonical] = priority
            shapes[canonical] = tuple(shape)
    return shapes


# Each rule is (alternative key suffixes, expected shape).  Multiple anchors
# prevent unrelated models with one coincidentally matching projection from
# passing.  Key suffix matching supports common CivitAI wrappers such as
# ``model.diffusion_model.`` and Quanto's ``weight._data`` representation.
_SIGNATURES: dict[str, tuple[tuple[tuple[str, ...], tuple[int, ...]], ...]] = {
    "flux": (
        (("img_in.weight",), (3072, 64)),
        (("txt_in.weight",), (3072, 4096)),
        (("double_blocks.0.img_attn.qkv.weight",), (9216, 3072)),
    ),
    "flux_schnell": (
        (("img_in.weight",), (3072, 64)),
        (("txt_in.weight",), (3072, 4096)),
        (("double_blocks.0.img_attn.qkv.weight",), (9216, 3072)),
    ),
    "flux_dev_kontext": (
        (("img_in.weight",), (3072, 64)),
        (("txt_in.weight",), (3072, 4096)),
        (("double_blocks.0.img_attn.qkv.weight",), (9216, 3072)),
    ),
    "flux2_dev": (
        (("img_in.weight",), (6144, 128)),
        (("txt_in.weight",), (6144, 15360)),
        (("double_blocks.0.img_attn.qkv.weight",), (18432, 6144)),
    ),
    "flux2_klein_4b": (
        (("img_in.weight",), (3072, 128)),
        (("txt_in.weight",), (3072, 7680)),
        (("double_blocks.0.img_attn.qkv.weight",), (9216, 3072)),
    ),
    "flux2_klein_9b": (
        (("img_in.weight",), (4096, 128)),
        (("txt_in.weight",), (4096, 12288)),
        (("double_blocks.0.img_attn.qkv.weight",), (12288, 4096)),
    ),
    "ltx2_19B": (
        (("patchify_proj.weight",), (4096, 128)),
        (("transformer_blocks.0.attn1.to_q.weight",), (4096, 4096)),
        (("adaln_single.emb.timestep_embedder.linear_1.weight",), (4096, 256)),
    ),
    "ltx2_22B": (
        (("patchify_proj.weight",), (4096, 128)),
        (("transformer_blocks.0.attn1.to_q.weight",), (4096, 4096)),
        (("adaln_single.emb.timestep_embedder.linear_1.weight",), (4096, 256)),
    ),
    "krea2_raw": (
        (("first.weight",), (6144, 64)),
        (("blocks.0.attn.wq.weight",), (6144, 6144)),
        (("blocks.0.attn.wk.weight",), (1536, 6144)),
    ),
    "krea2_turbo": (
        (("first.weight",), (6144, 64)),
        (("blocks.0.attn.wq.weight",), (6144, 6144)),
        (("blocks.0.attn.wk.weight",), (1536, 6144)),
    ),
    "qwen_image_20B": (
        (("img_in.weight",), (3072, 64)),
        (("transformer_blocks.0.attn.to_q.weight",), (3072, 3072)),
    ),
    "z_image": (
        (("x_embedder.weight", "all_x_embedder.2-1.weight"), (3840, 64)),
        (("cap_embedder.1.weight",), (3840, 2560)),
        (("x_pad_token",), (1, 3840)),
        (("cap_pad_token",), (1, 3840)),
    ),
    "h3_image": (
        (("video_patch_proj.weight",), (5376, 96)),
        (("condition_proj.weight",), (5376, 5120)),
        # MiniMax's native H3 attention uses a 4x hidden projection here.
        # The released H3 Image INT8 ConvRot transformer has [21504, 5376].
        (("blocks.0.attn.qkv_proj.weight",), (21504, 5376)),
        (("final_layer.video_out.weight",), (576, 5376)),
    ),
    # Design releases share this native loader signature. CivitAI's exact
    # base-model label and the target ID select the release-specific template.
    "ming_image_0_1_design": (
        (("layers.0.attention.to_q.weight",), (3840, 3840)),
        (("layers.0.feed_forward.w1.weight",), (10240, 3840)),
        (("all_final_layer.2-1.linear.weight",), (64, 3840)),
    ),
    "ideogram4_fp8": (
        (("input_proj.weight",), (4608, 128)),
        (("layers.0.attention.qkv.weight",), (13824, 4608)),
        (("layers.0.feed_forward.w1.weight",), (12288, 4608)),
        (("final_layer.linear.weight",), (128, 4608)),
    ),
}


def _find_shape(
    shapes: dict[str, tuple[int, ...]], alternatives: Iterable[str]
) -> tuple[str | None, tuple[int, ...] | None]:
    for expected_key in alternatives:
        for key, shape in shapes.items():
            if key == expected_key or key.endswith("." + expected_key):
                return key, shape
    return None, None


def detect_checkpoint_architectures(path: str, header: dict | None = None) -> list[str]:
    """Return every verified architecture signature matched by ``path``."""

    shapes = _tensor_shapes(header if header is not None else read_safetensors_header(path))
    matches: list[str] = []
    for architecture, rules in _SIGNATURES.items():
        if all(_find_shape(shapes, keys)[1] == expected for keys, expected in rules):
            matches.append(architecture)
    return matches


_SAFE_IMAGE_DTYPES = {"F16", "BF16", "F32"}
_FP8_IMAGE_DTYPES = {"F8_E4M3"}
_INT8_IMAGE_DTYPES = {"I8"}
_MAX_QUANT_MARKER_BYTES = 4096
_SHARD_FILENAME = re.compile(r"(?:^|[._-])(\d{5})-of-(\d{5})(?:[._-]|$)", re.IGNORECASE)
_MINIMAX_H3_IMAGE_SIGMAS = (
    1.0,
    0.9675236940383911,
    0.8875485062599182,
    0.75,
    0.5327739119529724,
    0.23200887441635132,
    0.0,
)


def _reject_sharded_image_checkpoint(filename: str | None, path: str) -> None:
    """Reject a single CivitAI shard even when it happens to contain anchors."""

    for candidate in {os.path.basename(str(filename or "")), os.path.basename(path)}:
        match = _SHARD_FILENAME.search(candidate)
        if match and int(match.group(2)) > 1:
            raise CheckpointCompatibilityError(
                "This native image pipeline requires one complete transformer file; "
                "sharded SafeTensor files cannot be imported individually."
            )


def _header_metadata(header: dict) -> dict:
    metadata = header.get("__metadata__")
    return metadata if isinstance(metadata, dict) else {}


def _metadata_json_object(value: object, label: str) -> dict:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except (TypeError, ValueError, json.JSONDecodeError) as exc:
            raise CheckpointCompatibilityError(f"SafeTensor {label} metadata is not valid JSON") from exc
        if isinstance(parsed, dict):
            return parsed
    raise CheckpointCompatibilityError(f"SafeTensor {label} metadata must be an object")


def _small_comfy_quant_markers(path: str, header: dict) -> dict[str, dict]:
    """Read only bounded JSON quantization markers, never weight payloads."""

    marker_descriptors = [
        (key, value)
        for key, value in header.items()
        if isinstance(key, str) and key.endswith(".comfy_quant")
    ]
    if not marker_descriptors:
        return {}
    try:
        with open(path, "rb") as handle:
            raw_length = handle.read(8)
            if len(raw_length) != 8:
                raise CheckpointCompatibilityError("SafeTensor header is truncated")
            header_length = struct.unpack("<Q", raw_length)[0]
            payload_start = 8 + header_length
            markers = {}
            for key, descriptor in marker_descriptors:
                offsets = descriptor.get("data_offsets") if isinstance(descriptor, dict) else None
                if (
                    descriptor.get("dtype") != "U8"
                    or not isinstance(offsets, list)
                    or len(offsets) != 2
                    or not all(type(value) is int for value in offsets)
                ):
                    raise CheckpointCompatibilityError(
                        f"SafeTensor quantization marker {key!r} has an unsupported descriptor"
                    )
                start, end = offsets
                size = end - start
                if size < 2 or size > _MAX_QUANT_MARKER_BYTES:
                    raise CheckpointCompatibilityError(
                        f"SafeTensor quantization marker {key!r} exceeds the supported metadata size"
                    )
                handle.seek(payload_start + start)
                raw = handle.read(size)
                if len(raw) != size:
                    raise CheckpointCompatibilityError(
                        f"SafeTensor quantization marker {key!r} is truncated"
                    )
                try:
                    value = json.loads(raw.decode("utf-8").rstrip("\0"))
                except (UnicodeDecodeError, ValueError, json.JSONDecodeError) as exc:
                    raise CheckpointCompatibilityError(
                        f"SafeTensor quantization marker {key!r} is not valid JSON"
                    ) from exc
                if not isinstance(value, dict):
                    raise CheckpointCompatibilityError(
                        f"SafeTensor quantization marker {key!r} must be an object"
                    )
                markers[key] = value
    except CheckpointCompatibilityError:
        raise
    except OSError as exc:
        raise CheckpointCompatibilityError(f"could not read SafeTensor quantization markers: {exc}") from exc
    return markers


def _image_model_config(header: dict) -> tuple[dict, dict]:
    metadata = _header_metadata(header)
    raw_config = metadata.get("config")
    if raw_config is None:
        return metadata, {}
    config = _metadata_json_object(raw_config, "config")
    transformer = config.get("transformer", config)
    if not isinstance(transformer, dict):
        raise CheckpointCompatibilityError("SafeTensor transformer config metadata must be an object")
    return metadata, transformer


def _validate_int8_convrot_image_weights(path: str, header: dict, family: str) -> None:
    """Verify the direct INT8 ConvRot storage accepted by the native loaders."""

    metadata, _ = _image_model_config(header)
    declared_format = str(metadata.get("quantization_format") or "").casefold().replace("-", "_")
    marker_format = str(metadata.get("convrot_format") or "").casefold()
    file_level_convrot = (
        declared_format in {"int8_convrot", "int8_tensorwise"}
        and marker_format == "comfy_quant_v1"
    )
    markers = _small_comfy_quant_markers(path, header)
    raw_markers = {
        _canonical_tensor_key(key[: -len(".comfy_quant")]): value
        for key, value in markers.items()
    }
    int8_weights = {
        _canonical_tensor_key(key[: -len(".weight")]): value
        for key, value in header.items()
        if isinstance(key, str)
        and key.endswith(".weight")
        and isinstance(value, dict)
        and str(value.get("dtype", "")).upper() in _INT8_IMAGE_DTYPES
    }
    if not int8_weights:
        raise CheckpointCompatibilityError(
            f"{family} declares INT8 ConvRot but contains no direct INT8 transformer weights."
        )
    for base, weight in int8_weights.items():
        shape = _positive_shape(weight.get("shape"), 2)
        raw_base = next(
            key[: -len(".weight")]
            for key, value in header.items()
            if isinstance(key, str)
            and key.endswith(".weight")
            and _canonical_tensor_key(key[: -len(".weight")]) == base
            and value is weight
        )
        scale = header.get(raw_base + ".weight_scale")
        if (
            shape is None
            or not isinstance(scale, dict)
            or str(scale.get("dtype", "")).upper() != "F32"
            or scale.get("shape") not in ([shape[0]], [shape[0], 1])
        ):
            raise CheckpointCompatibilityError(
                f"{family} INT8 ConvRot weights need a rank-2 int8 matrix and one FP32 scale per row."
            )
        marker = raw_markers.get(base)
        if marker is not None:
            quant_format = str(marker.get("format") or "").casefold().replace("-", "_")
            convrot = marker.get("convrot") is True
            group_size = next(
                (marker.get(name) for name in ("convrot_groupsize", "convrot_group_size", "group_size") if name in marker),
                None,
            )
            valid_marker = (
                quant_format in {"int8_convrot", "int8_tensorwise"}
                and convrot
                and type(group_size) is int
                and group_size in {64, 256}
            )
        else:
            valid_marker = file_level_convrot
            group_size = metadata.get("convrot_groupsize", metadata.get("convrot_group_size", 256))
            if type(group_size) is not int or group_size not in {64, 256}:
                valid_marker = False
        if not valid_marker or shape[1] % group_size:
            raise CheckpointCompatibilityError(
                f"{family} contains an INT8 weight without a supported ConvRot marker and group size."
            )


def _validate_supported_image_precision(path: str, header: dict, architecture: str) -> str:
    """Return the native precision label or reject unsupported packed layouts."""

    metadata, _ = _image_model_config(header)
    declared_format = str(metadata.get("quantization_format") or "").casefold().replace("-", "_")
    descriptors = [
        (key, value)
        for key, value in header.items()
        if key != "__metadata__" and isinstance(key, str) and isinstance(value, dict)
    ]
    dtypes = {str(value.get("dtype", "")).upper() for _, value in descriptors}
    has_int8 = any(
        key.endswith(".weight") and str(value.get("dtype", "")).upper() in _INT8_IMAGE_DTYPES
        for key, value in descriptors
    )
    has_packed_weight = any(
        key.endswith(".weight._data") or key.endswith(".weight._scale")
        for key, _ in descriptors
    )
    if has_packed_weight:
        raise CheckpointCompatibilityError(
            "Packed or block-quantized weights are not supported by this native image checkpoint importer."
        )
    if has_int8:
        if architecture == "ideogram4_fp8":
            raise CheckpointCompatibilityError(
                "Ideogram 4.0's native transformer supports dense and scaled FP8 SafeTensors, not INT8 ConvRot."
            )
        if declared_format not in {"", "int8_convrot", "int8_tensorwise"}:
            raise CheckpointCompatibilityError(
                f"{architecture} does not support SafeTensor quantization format '{declared_format}'."
            )
        _validate_int8_convrot_image_weights(path, header, architecture)
        return "int8_convrot"
    if any(
        key.endswith((".weight", ".weight._data"))
        and str(value.get("dtype", "")).upper() in {"I8", "U8"}
        for key, value in descriptors
    ):
        raise CheckpointCompatibilityError(
            "Packed integer image weights require an explicitly supported INT8 ConvRot layout."
        )
    has_fp8 = "F8_E4M3" in dtypes
    if has_fp8:
        if architecture == "ming_image_0_1_design":
            raise CheckpointCompatibilityError(
                "Ming Design imports support BF16/FP16 and INT8 ConvRot transformer files, not FP8 weights."
            )
        if declared_format not in {"", "scaled_fp8", "fp8_scaled"}:
            raise CheckpointCompatibilityError(
                f"{architecture} does not support SafeTensor quantization format '{declared_format}'."
            )
        missing_scales = []
        for key, value in descriptors:
            if not key.endswith(".weight") or str(value.get("dtype", "")).upper() != "F8_E4M3":
                continue
            shape = _positive_shape(value.get("shape"), 2)
            base = key[: -len(".weight")]
            scale = header.get(base + ".scale_weight") or header.get(base + ".weight_scale")
            if (
                shape is None
                or not isinstance(scale, dict)
                or str(scale.get("dtype", "")).upper() != "F32"
                or scale.get("shape") not in ([], [1], [shape[0]], [shape[0], 1])
            ):
                missing_scales.append(key)
        if missing_scales:
            raise CheckpointCompatibilityError(
                "Scaled FP8 transformer weights need a supported FP32 scale for every FP8 matrix."
            )
        return "scaled_fp8"
    if declared_format not in {"", "none", "bf16", "fp16", "float16", "float32"}:
        raise CheckpointCompatibilityError(
            f"{architecture} does not support SafeTensor quantization format '{declared_format}'."
        )
    if any(dtype not in _SAFE_IMAGE_DTYPES | {"U32", "I32", "I64", "BOOL"} for dtype in dtypes):
        raise CheckpointCompatibilityError(
            "This native image pipeline supports floating-point transformer tensors only."
        )
    return "dense"


def _validate_h3_image_metadata(header: dict) -> None:
    metadata, transformer = _image_model_config(header)
    try:
        steps = int(transformer["pdd_steps"])
        sigmas = tuple(float(value) for value in transformer["pdd_sigmas"])
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise CheckpointCompatibilityError(
            "MiniMax H3 Image checkpoint metadata must declare its native pdd_steps and pdd_sigmas."
        ) from exc
    if steps != 6 or sigmas != _MINIMAX_H3_IMAGE_SIGMAS:
        raise CheckpointCompatibilityError(
            "MiniMax H3 Image checkpoint PDD schedule does not match its native six-step grid."
        )
    declared_layout = str(
        transformer.get("qkv_layout") or metadata.get("qkv_layout") or ""
    ).strip().casefold().replace("-", "_")
    if declared_layout and declared_layout not in {"grouped", "grouped_qkv"}:
        raise CheckpointCompatibilityError(
            "MiniMax H3 Image requires grouped QKV rows; this checkpoint declares "
            f"'{declared_layout}'."
        )
    for key, descriptor in header.items():
        canonical = _canonical_tensor_key(key) if isinstance(key, str) else ""
        if canonical.startswith(("audio_out.", "audio_patch_proj.", "audio_embedder.")):
            raise CheckpointCompatibilityError(
                "This file contains H3 audio transformer weights; MiniMax H3 Image requires the audio-free image transformer."
            )
    output_weight = next(
        (value for key, value in header.items() if isinstance(key, str) and _canonical_tensor_key(key) == "final_layer.video_out.weight"),
        None,
    )
    output_bias = next(
        (value for key, value in header.items() if isinstance(key, str) and _canonical_tensor_key(key) == "final_layer.video_out.bias"),
        None,
    )
    if (
        not isinstance(output_weight, dict)
        or not isinstance(output_bias, dict)
        or str(output_weight.get("dtype", "")).upper() != "F32"
        or str(output_bias.get("dtype", "")).upper() != "F32"
        or output_bias.get("shape") != [576]
    ):
        raise CheckpointCompatibilityError(
            "MiniMax H3 Image requires its six-head FP32 output projection and bias."
        )


def _validate_native_image_checkpoint(
    path: str,
    base_model: str,
    architecture: str,
    header: dict,
    filename: str | None,
) -> str:
    _reject_sharded_image_checkpoint(filename, path)
    precision = _validate_supported_image_precision(path, header, architecture)
    if architecture == "h3_image":
        _validate_h3_image_metadata(header)
    elif architecture == "ming_image_0_1_design":
        shapes = _tensor_shapes(header)
        if any(key in shapes for key in ("x_pad_token", "cap_pad_token")):
            raise CheckpointCompatibilityError(
                "Ming Design-Layer checkpoints cannot be imported as Ming Design."
            )
        metadata, config = _image_model_config(header)
        profile = str(config.get("inference_profile") or metadata.get("inference_profile") or "").casefold()
        padding = str(config.get("alignment_padding_mode") or "").casefold()
        if profile in {"layer_decompose", "layer-decompose"} or padding == "learned":
            raise CheckpointCompatibilityError(
                "Ming Design-Layer checkpoints cannot be imported as Ming Design."
            )
    elif architecture == "ideogram4_fp8":
        branch = str(
            _header_metadata(header).get("branch")
            or _header_metadata(header).get("model_type")
            or ""
        ).casefold()
        if "unconditional" in os.path.basename(str(filename or path)).casefold() or "unconditional" in branch:
            raise CheckpointCompatibilityError(
                "Ideogram 4.0 imports require the conditional transformer file."
            )
    return precision


def validate_checkpoint_file(
    path: str,
    base_model: str,
    target_architecture: str,
    *,
    filename: str | None = None,
    target_id: str | None = None,
    source: dict | None = None,
    sampling_profile: str = "auto",
    native_workflow: str = "auto",
    qkv_layout: str = "auto",
) -> dict:
    """Validate metadata mapping and transformer tensor layout.

    Returns a small serializable receipt that can be stored in the sidecar and
    finetune definition.  Raises before registration on any mismatch.
    """

    ensure_allowed_checkpoint_target(base_model, target_architecture)
    selected_target = _selected_checkpoint_target(
        base_model, target_architecture, target_id
    )
    extension = os.path.splitext(filename or path)[1].casefold()
    is_h3 = _base_key(base_model) == "minimax h3"
    if extension not in ({".safetensors", ".sft", ".gguf"} if is_h3 else {".safetensors", ".sft"}):
        raise CheckpointCompatibilityError(
            "Maestro checkpoint import currently supports SafeTensor files only."
        )

    if is_h3:
        from services.civitai_checkpoints import inspect_local_h3
        try:
            profile = inspect_local_h3(path, source or {}, sampling_profile=sampling_profile,
                                       native_workflow=native_workflow, qkv_layout=qkv_layout)
        except ValueError as exc:
            raise CheckpointCompatibilityError(str(exc)) from exc
        if profile.get("status") != "verified":
            raise CheckpointCompatibilityError(
                "Choose the requested H3 workflow, sampling recipe or creator's QKV row order in the model browser before importing it."
            )
        if target_architecture not in profile.get("architectures", []):
            raise CheckpointCompatibilityError(
                f"This H3 checkpoint supports {', '.join(profile.get('architectures', []))}, not {target_architecture}."
            )
        return {"status": "verified", "architecture": target_architecture,
                "base_model": str(base_model), "signature_version": 2,
                "matched_layouts": profile["architectures"], "h3_profile": profile,
                "target_id": selected_target.target_id or selected_target.architecture}

    if target_architecture == "ltx2_25":
        from services.civitai_ltx25 import validate_ltx25_header

        try:
            quantization_format = validate_ltx25_header(read_safetensors_header(path))
        except ValueError as exc:
            raise CheckpointCompatibilityError(str(exc)) from exc
        return {
            "status": "verified",
            "architecture": target_architecture,
            "base_model": str(base_model or ""),
            "matched_layouts": [target_architecture],
            "signature_version": 2,
            "quantization_format": quantization_format,
            "target_id": selected_target.target_id or selected_target.architecture,
        }

    image_architectures = {"h3_image", "ming_image_0_1_design", "ideogram4_fp8"}
    if target_architecture in image_architectures:
        header = read_safetensors_header(path)
        matches = detect_checkpoint_architectures(path, header)
        if target_architecture not in matches:
            if matches:
                detected = ", ".join(sorted(matches))
                raise CheckpointCompatibilityError(
                    f"Checkpoint tensor layout matches {detected}, not the selected "
                    f"{target_architecture} pipeline. It cannot be registered."
                )
            raise CheckpointCompatibilityError(
                f"Checkpoint tensors do not match Maestro's verified "
                f"{target_architecture} native transformer layout. It may be "
                "sharded, quantized in an unsupported format, or from a different family."
            )
        quantization_format = _validate_native_image_checkpoint(
            path, base_model, target_architecture, header, filename
        )
        return {
            "status": "verified",
            "architecture": target_architecture,
            "base_model": str(base_model or ""),
            "matched_layouts": sorted(matches),
            "signature_version": 2,
            "quantization_format": quantization_format,
            "target_id": selected_target.target_id or selected_target.architecture,
        }

    matches = detect_checkpoint_architectures(path)
    if target_architecture not in matches:
        if matches:
            detected = ", ".join(sorted(matches))
            raise CheckpointCompatibilityError(
                f"Checkpoint tensor layout matches {detected}, not the selected "
                f"{target_architecture} pipeline. It cannot be registered."
            )
        raise CheckpointCompatibilityError(
            f"Checkpoint tensors do not match Maestro's verified "
            f"{target_architecture} layout. It may be a full Diffusers bundle, "
            "an unsupported architecture, or a mislabeled upload. It cannot be registered."
        )
    return {
        "status": "verified",
        "architecture": target_architecture,
        "base_model": str(base_model or ""),
        "matched_layouts": sorted(matches),
        "signature_version": 1,
        "target_id": selected_target.target_id or selected_target.architecture,
    }


_QUARANTINE_KEY = "maestro_checkpoint_quarantine"


def _definition_compatibility(
    model: dict, checkpoint_root: str
) -> tuple[bool, str, bool]:
    civitai = model.get("civitai")
    if not isinstance(civitai, dict) or civitai.get("modelType") != "Checkpoint":
        return True, "", False
    base_model = str(civitai.get("baseModel") or "")
    architecture = str(model.get("architecture") or "")
    compatibility = civitai.get("compatibility")
    compatibility = compatibility if isinstance(compatibility, dict) else {}
    target_id = civitai.get("target_id") or compatibility.get("target_id")
    try:
        ensure_allowed_checkpoint_target(base_model, architecture)
        _selected_checkpoint_target(base_model, architecture, target_id)
        filename = os.path.basename(str(civitai.get("filename") or ""))
        candidate = os.path.join(checkpoint_root, filename) if filename else ""
        # Re-validate legacy SafeTensor registrations. Older GGUF/custom
        # imports cannot be shape-inspected with this reader, so preserve them
        # when their CivitAI base-to-pipeline mapping itself is valid.
        if candidate and os.path.isfile(candidate):
            if os.path.splitext(filename)[1].casefold() in {
                ".safetensors",
                ".sft",
            } or (_base_key(base_model) == "minimax h3" and filename.casefold().endswith(".gguf")):
                profile = (civitai.get("compatibility") or {}).get("h3_profile") or {}
                validate_checkpoint_file(candidate, base_model, architecture, target_id=target_id, source=civitai,
                                         sampling_profile=profile.get("sampling_profile", "auto"),
                                         native_workflow=profile.get("native_workflow", "auto"),
                                         qkv_layout=profile.get("qkv_layout_selection", "auto"))
            return True, "", True
    except CheckpointCompatibilityError as exc:
        return False, str(exc), True
    return True, "", False


def quarantine_incompatible_checkpoint_definitions(app_dir: str) -> list[dict]:
    """Hide unsafe legacy CivitAI imports before WanGP builds its model list.

    The checkpoint itself is never deleted.  A marker records the prior
    visibility so a future Maestro update that adds verified support can safely
    restore it.  Valid definitions are left untouched.
    """

    finetunes_dir = os.path.join(app_dir, "finetunes")
    checkpoint_root = os.path.join(app_dir, "ckpts")
    changes: list[dict] = []
    for path in glob.glob(os.path.join(finetunes_dir, "*.json")):
        try:
            with open(path, "r", encoding="utf-8") as handle:
                definition = json.load(handle)
        except Exception:
            continue
        model = definition.get("model")
        if not isinstance(model, dict):
            continue
        civitai = model.get("civitai")
        if not isinstance(civitai, dict) or civitai.get("modelType") != "Checkpoint":
            continue

        compatible, reason, verified = _definition_compatibility(
            model, checkpoint_root
        )
        marker = model.get(_QUARANTINE_KEY)
        changed = False
        if not compatible:
            if isinstance(marker, dict):
                marker = dict(marker)
            else:
                marker = {
                    "previous_visible": bool(model.get("visible", True)),
                }
            marker["reason"] = reason
            marker["signature_version"] = 1
            if model.get(_QUARANTINE_KEY) != marker:
                model[_QUARANTINE_KEY] = marker
                changed = True
            if model.get("visible", True) is not False:
                model["visible"] = False
                changed = True
            if civitai.get("compatibility_status") != "blocked":
                civitai["compatibility_status"] = "blocked"
                changed = True
            if civitai.get("compatibility_reason") != reason:
                civitai["compatibility_reason"] = reason
                changed = True
        elif isinstance(marker, dict) and verified:
            previous_visible = bool(marker.get("previous_visible", True))
            model["visible"] = previous_visible
            model.pop(_QUARANTINE_KEY, None)
            civitai.pop("compatibility_status", None)
            civitai.pop("compatibility_reason", None)
            changed = True

        if not changed:
            continue
        temporary = f"{path}.maestro-{os.getpid()}.tmp"
        try:
            with open(temporary, "w", encoding="utf-8") as handle:
                json.dump(definition, handle, indent=4)
            os.replace(temporary, path)
            changes.append({
                "model_type": os.path.basename(path)[:-5],
                "compatible": compatible,
                "applied": True,
                "reason": reason,
            })
        except OSError as exc:
            changes.append({
                "model_type": os.path.basename(path)[:-5],
                "compatible": compatible,
                "applied": False,
                "reason": reason,
                "error": str(exc),
            })
        finally:
            if os.path.isfile(temporary):
                try:
                    os.remove(temporary)
                except OSError:
                    pass
    return changes
