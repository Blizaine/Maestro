"""CPU-only discovery for native Krea Identity Edit. Inspect the local assets used by derived backend routes."""
import hashlib
import json
import re
import struct
from functools import lru_cache
from math import isfinite, prod
from pathlib import Path

from models.krea2.checkpoint_names import normalize_transformer_keys
from services.checkpoint_compatibility import (
    CheckpointCompatibilityError,
    _small_comfy_quant_markers,
    detect_checkpoint_architectures,
    read_safetensors_header,
)

# Only successful native image jobs in this backend session supply tokens.
verified_selections = {}

ADAPTERS = {
    "v1_2": "krea2_identity_edit_v1_2.safetensors",
    "v2_r128": "krea2_identity_edit_v2_r128.safetensors",
    # Lars Bouaraba's community adapter; LICENSE_V2.md, LICENSE.pdf and NOTICE:
    # https://huggingface.co/conradlocke/krea2-identity-edit/tree/f33b26291c640e8ec50b0da420bfee3c9a660daa
    "v2_full": "krea2_identity_edit_v2.safetensors",
}
FLOAT = {"BF16", "F16", "F32"}


def variant_id(source, version):
    # The digest preserves differences in case, punctuation and Unicode without
    # putting an imported identifier into a Windows filename or URL segment.
    key = json.dumps([source, version], ensure_ascii=True).encode("ascii")
    return "krea_identity_" + hashlib.sha256(key).hexdigest()[:32]


def discover_variants(definitions):
    """Build a fresh snapshot from definitions present in this discovery pass."""
    occupied = {key.casefold() for key in definitions}
    return {
        source: tuple({
            "variant_id": variant_id(source, version),
            "source_model_type": source,
            "edit_architecture": definition["architecture"] + "_edit",
            "adapter_version": version,
        } for version in ADAPTERS if variant_id(source, version).casefold() not in occupied)
        for source, definition in definitions.items()
        if definition.get("architecture") in ("krea2_raw", "krea2_turbo")
    }


def _shape(tensor):
    shape = tensor.get("shape")
    if not isinstance(shape, list) or any(type(n) is not int or n <= 0 for n in shape):
        raise CheckpointCompatibilityError("Invalid tensor dimensions")
    return shape


def _check_extent(tensor, key):
    widths = {"BF16": 2, "F16": 2, "F32": 4, "I8": 1, "U8": 1, "F8_E4M3": 1}
    width = widths.get(tensor.get("dtype"))
    shape = tensor.get("shape")
    if (not width or not isinstance(shape, list)
            or any(type(n) is not int or n <= 0 for n in shape)):
        raise CheckpointCompatibilityError(f"Unsupported descriptor for {key}")
    start, end = tensor["data_offsets"]
    if end - start != prod(shape) * width:
        raise CheckpointCompatibilityError(f"Tensor byte count disagrees with shape for {key}")


def _quantization_map_path(checkpoint):
    path = Path(checkpoint)
    return path.with_name(path.stem + "_map.json")


def _e4m3_format(handle, header, module, marker, payload_start):
    marker_key = module + ".comfy_quant"
    scale_keys = [module + suffix for suffix in (".weight_scale", ".scale_weight")
                  if module + suffix in header]
    if marker is None and not scale_keys:
        return "fp8_e4m3_plain"
    if (marker is None or marker.get("format") != "float8_e4m3fn"
            or marker.keys() - {"format", "full_precision_matrix_mult"}
            or type(marker.get("full_precision_matrix_mult", False)) is not bool):
        raise CheckpointCompatibilityError(f"Unsupported E4M3 marker for {module}")
    _check_extent(header[marker_key], marker_key)
    if len(scale_keys) != 1:
        raise CheckpointCompatibilityError(f"Expected exactly one E4M3 weight scale for {module}")
    key = scale_keys[0]
    scale = header[key]
    if scale.get("dtype") != "F32" or scale.get("shape") != []:
        raise CheckpointCompatibilityError(f"Unsupported E4M3 scale descriptor for {module}")
    _check_extent(scale, key)
    handle.seek(payload_start + scale["data_offsets"][0])
    data = handle.read(4)
    if len(data) != 4:
        raise CheckpointCompatibilityError(f"Truncated E4M3 scale for {module}")
    value, = struct.unpack("<f", data)
    if not isfinite(value) or value <= 0:
        raise CheckpointCompatibilityError(f"E4M3 scale must be finite and positive for {module}")
    return "fp8_e4m3_scaled"


def _projection_formats(path, header):
    normalized = normalize_transformer_keys(header)
    markers = _small_comfy_quant_markers(path, normalized)
    # The Krea factory loads the text/vision encoders and VAE separately.
    # AIO bundles can contain those payloads alongside the transformer.
    if normalized is not header:
        normalized = {key: value for key, value in normalized.items()
                      if not key.startswith(("text_encoders.", "vae."))}
    header = normalized
    has_e4m3 = any(key.endswith((".weight", ".weight._data")) and tensor.get("dtype") == "F8_E4M3"
                    for key, tensor in header.items() if key != "__metadata__")
    payload_start = 0
    if has_e4m3:
        metadata = header.get("__metadata__", {})
        if not isinstance(metadata, dict) or metadata.keys() & {
            "quantization_map", "quantization_map_base64", "_quantization_metadata",
            "tied_weights_map", "tied_weights_map_base64",
        } or _quantization_map_path(path).exists():
            raise CheckpointCompatibilityError("E4M3 checkpoint has an unverified quantization override")
    with open(path, "rb") as handle:
        if has_e4m3:
            payload_start = 8 + int.from_bytes(handle.read(8), "little")
        return _classify_projections(header, markers, handle, payload_start)


def _classify_projections(header, markers, handle, payload_start):
    formats = {}
    for key, tensor in header.items():
        packed = key.endswith(".weight._data")
        if not (packed or key.endswith(".weight")):
            continue
        module = key.removesuffix("._data").removesuffix(".weight")
        _check_extent(tensor, key)
        shape = _shape(tensor)
        dtype = tensor.get("dtype")
        marker = markers.get(module + ".comfy_quant")
        if dtype in FLOAT and not packed and marker is None:
            fmt = dtype
        elif dtype == "F8_E4M3" and not packed and len(shape) == 2:
            fmt = _e4m3_format(handle, header, module, marker, payload_start)
        elif dtype == "I8" and len(shape) == 2:
            scale_key = module + (".weight._scale" if packed else ".weight_scale")
            scale = header.get(scale_key, {})
            if scale.get("dtype") not in FLOAT or scale.get("shape") != [shape[0], 1]:
                raise CheckpointCompatibilityError(f"Unsupported INT8 scale for {module}")
            _check_extent(scale, scale_key)
            if packed and marker is None:
                fmt = "quanto_int8"
            elif (not packed and marker and marker.get("format") == "int8_tensorwise"
                  and marker.get("convrot") is True and marker.get("per_row") is True
                  and scale.get("dtype") == "F32"
                  and marker.get("convrot_groupsize") == 256 and shape[1] % 256 == 0):
                fmt = "int8_convrot"
            else:
                raise CheckpointCompatibilityError(f"Unsupported INT8 layout for {module}")
        else:
            raise CheckpointCompatibilityError(f"Unsupported weight format {dtype} for {module}")
        if module in formats:
            raise CheckpointCompatibilityError(f"Ambiguous weight layout for {module}")
        formats[module] = (shape, fmt)
    return formats


def _check_pair(architecture, checkpoint, adapter):
    header = read_safetensors_header(checkpoint)
    if architecture not in detect_checkpoint_architectures(checkpoint, header):
        raise CheckpointCompatibilityError("Checkpoint does not match the Krea 2 architecture signature")
    projections = _projection_formats(checkpoint, header)
    factors = read_safetensors_header(adapter)
    targets = set()
    for key, tensor in factors.items():
        if key == "__metadata__":
            continue
        _check_extent(tensor, key)
        if key.endswith(".alpha"):
            if (key[:-6] + ".lora_A.weight" not in factors or tensor.get("shape") not in ([], [1])
                    or tensor.get("dtype") not in FLOAT):
                raise CheckpointCompatibilityError(f"Invalid adapter alpha {key}")
            continue
        prefix, suffix, side = key.rpartition(".lora_")
        if not suffix or side not in ("A.weight", "B.weight") or tensor.get("dtype") not in FLOAT:
            raise CheckpointCompatibilityError(f"Unsupported adapter tensor {key}")
        targets.add(prefix)
    if not targets:
        raise CheckpointCompatibilityError("No LoRA factor pairs found")
    formats = set()
    for prefix in sorted(targets):
        module = prefix.removeprefix("diffusion_model.")
        a = _shape(factors.get(prefix + ".lora_A.weight", {}))
        b = _shape(factors.get(prefix + ".lora_B.weight", {}))
        if module not in projections:
            raise CheckpointCompatibilityError(f"Missing target {module}")
        shape, fmt = projections[module]
        if len(a) != 2 or len(b) != 2 or a[0] != b[1] or shape != [b[0], a[1]]:
            raise CheckpointCompatibilityError(f"{module}: checkpoint {shape}, adapter A {a}, B {b}")
        formats.add(fmt)
    return len(targets), tuple(sorted(formats))


def _identity(path):
    path = Path(path).resolve()
    stat = path.stat()
    return str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@lru_cache(maxsize=128)
def _inspect(architecture, checkpoint, adapter, _has_quantization_override):
    # Include the presence of MMGP's sidecar in the cache key.
    try:
        count, formats = _check_pair(architecture, checkpoint[0], adapter[0])
        return "structurally_compatible", count, formats, None
    except (CheckpointCompatibilityError, ValueError, OSError) as exc:
        return "unsupported", 0, (), str(exc)


def inspect_variant(variant, checkpoint, adapter, vision):
    missing = [label for label, path in (("checkpoint", checkpoint), ("adapter", adapter),
                                          ("vision_encoder", vision)) if not path or not Path(path).is_file()]
    result = dict(variant, missing_components=missing, generation_verification="unverified")
    if "adapter" in missing or "checkpoint" in missing:
        return dict(result, structural_status="unavailable")
    try:
        status, count, formats, reason = _inspect(variant["edit_architecture"].removesuffix("_edit"),
                                                 _identity(checkpoint), _identity(adapter),
                                                 _quantization_map_path(checkpoint).exists())
    except OSError as exc:
        return dict(result, structural_status="unavailable", reason=str(exc))
    return dict(result, structural_status=status, matched_targets=count,
                target_formats=list(formats), reason=reason)


def build_edit_definition(variant, explicit, edit_defaults, edit_settings, source_loras, multipliers):
    """Apply the checkpoint's declared loader overrides to native edit defaults."""
    from copy import deepcopy

    definition = deepcopy(edit_defaults)
    definition.update(deepcopy(explicit))
    definition.pop("path", None)
    definition.pop("civitai", None)  # The imported file belongs to the source entry.
    source = variant["source_model_type"]
    count = len(source_loras)
    definition.update(
        architecture=variant["edit_architecture"],
        name=f"{explicit.get('name', source)} Identity Edit {variant['adapter_version']}",
        URLs=source,
        description=explicit.get("description", "Krea 2 Identity Edit"),
        visible=False,
        krea_identity_variant=variant,
        settings=deepcopy(edit_settings),
        loras=[*source_loras, ADAPTERS[variant["adapter_version"]]],
        loras_multipliers=(list(multipliers) + [1] * count)[:count] + [1],
    )
    return definition


@lru_cache(maxsize=32)
def _same_contents(left, right):
    # Only equal-sized, distinct files reach this fallback (a renamed copy).
    with open(left[0], "rb") as a, open(right[0], "rb") as b:
        while True:
            block = a.read(1024 * 1024)
            if block != b.read(1024 * 1024):
                return False
            if not block:
                return True


def validate_adapter_stack(selection, managed_paths, expected):
    """One engine-owned adapter, including across links and renamed copies."""
    remaining = list(selection)
    try:
        remaining.remove(expected)
    except ValueError as error:
        raise ValueError("The managed Identity Edit adapter is absent from the load list") from error
    managed = [_identity(path) for path in managed_paths if Path(path).is_file()]
    for path in remaining:
        file = Path(path)
        conflict = re.fullmatch(r"krea2_identity_edit_v[0-9]+(?:[._][0-9]+)*(?:_r[0-9]+)?\.safetensors",
                                file.name, re.IGNORECASE) is not None
        if not conflict and file.is_file():
            candidate = _identity(file)
            conflict = any(candidate[1] == other[1] and (
                file.samefile(other[0]) or _same_contents(candidate, other)
            ) for other in managed)
        if conflict:
            raise ValueError(f"Identity Edit already owns its adapter; remove {file.name}")


def preflight(variant, definition, checkpoint, paths, vision, selected, resolve, precision=()):
    """Return a serializable selection token. Check the effective files before starting the loader."""
    adapter = paths[variant["adapter_version"]]
    result = inspect_variant(variant, checkpoint, adapter, vision)
    if result["missing_components"]:
        raise ValueError("Identity Edit is missing " + ", ".join(result["missing_components"]))
    if result["structural_status"] != "structurally_compatible":
        raise ValueError("Identity Edit is incompatible: " + str(result.get("reason")))
    if not isinstance(selected, (list, tuple)):
        raise ValueError("Identity Edit expects a list of user LoRAs")
    names = [*definition["loras"], *selected]
    if any(not isinstance(name, str) for name in names):
        raise ValueError("Invalid Identity Edit LoRA selection")
    validate_adapter_stack([resolve(name) for name in names], paths.values(), adapter)
    token = [definition, precision, *(_identity(path) for path in (checkpoint, adapter, vision))]
    return hashlib.sha256(json.dumps(token, sort_keys=True).encode()).hexdigest()


def load_identity_pipeline(offload, loader, *args, **kwargs):
    """Recover a partial MMGP profile that never reached the engine's offloadobj."""
    previous = getattr(offload, "last_offload_obj", None)
    try:
        return loader(*args, **kwargs)
    except BaseException:
        partial = getattr(offload, "last_offload_obj", None)
        if partial is not None and partial is not previous:
            try:
                partial.release()
            except Exception as error:
                print(f"[Identity Edit] Partial profile cleanup failed: {error}")
            finally:
                offload.last_offload_obj = previous
        raise
