"""Safe native import checks for Civitai audio adapters."""
from __future__ import annotations

import json
import math
from pathlib import Path
import re
import stat
import struct
import tempfile
import threading
import uuid
import zipfile


_ACE_ARCHITECTURES = {"ace_step_v1", "ace_step_v1_5", "ace_step_v1_5_xl"}
_MAX_HEADER_BYTES = 16 * 1024 * 1024
_MAX_BUNDLE_BYTES = 2 * 1024**3 + 1024**2
_MAX_STYLE_MANIFEST_BYTES = 64 * 1024
_MAX_STYLE_WEIGHT_BYTES = 1024**3
_STYLE_MEMBERS = {"style.json", "ar.safetensors", "nar.safetensors"}
_STYLE_IMPORT_LOCK = threading.RLock()

_FLOAT_DTYPE_BYTES = {
    "F64": 8,
    "F32": 4,
    "F16": 2,
    "BF16": 2,
    "F8_E4M3": 1,
    "F8_E4M3FN": 1,
    "F8_E5M2": 1,
    "F8_E4M3FNUZ": 1,
    "F8_E5M2FNUZ": 1,
}


class _BeforeInstallCallbackError(Exception):
    def __init__(self, original: Exception):
        super().__init__(str(original))
        self.original = original

_LORA_SUFFIXES = (
    (".lora_A.default.weight", "A"),
    (".lora_B.default.weight", "B"),
    (".lora_A.weight", "A"),
    (".lora_B.weight", "B"),
    (".lora_down.default.weight", "A"),
    (".lora_up.default.weight", "B"),
    (".lora_down.weight", "A"),
    (".lora_up.weight", "B"),
    (".lora.down.weight", "A"),
    (".lora.up.weight", "B"),
)


def _json_object_without_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Safetensors header contains duplicate keys")
        result[key] = value
    return result


def _read_safetensors_header(path: Path) -> dict[str, tuple[int, ...]]:
    """Read and validate the safetensors header without opening tensor data."""
    try:
        file_size = path.stat().st_size
        with path.open("rb") as stream:
            prefix = stream.read(8)
            if len(prefix) != 8:
                raise ValueError("The ACE-Step adapter has no safetensors header")
            header_size = struct.unpack("<Q", prefix)[0]
            if not 1 <= header_size <= _MAX_HEADER_BYTES or header_size > file_size - 8:
                raise ValueError("The ACE-Step safetensors header is invalid or too large")
            raw_header = stream.read(header_size)
            if len(raw_header) != header_size:
                raise ValueError("The ACE-Step safetensors header is truncated")
    except OSError as error:
        raise ValueError("The ACE-Step adapter could not be read") from error

    try:
        header = json.loads(raw_header.decode("utf-8"), object_pairs_hook=_json_object_without_duplicates)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ValueError("The ACE-Step safetensors header is malformed") from error
    if not isinstance(header, dict) or not header:
        raise ValueError("The ACE-Step adapter contains no tensors")

    metadata = header.pop("__metadata__", None)
    if metadata is not None and (
        not isinstance(metadata, dict)
        or any(not isinstance(key, str) or not isinstance(value, str) for key, value in metadata.items())
    ):
        raise ValueError("The ACE-Step safetensors metadata is invalid")

    data_size = file_size - 8 - header_size
    tensors: dict[str, tuple[int, ...]] = {}
    ranges = []
    for key, entry in header.items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            raise ValueError("The ACE-Step safetensors header contains an invalid tensor")
        if set(entry) != {"dtype", "shape", "data_offsets"}:
            raise ValueError("The ACE-Step safetensors header contains an unsupported tensor description")
        dtype = entry.get("dtype")
        if not isinstance(dtype, str) or dtype not in _FLOAT_DTYPE_BYTES:
            raise ValueError("ACE-Step LoRAs must use floating-point tensors")
        shape = entry.get("shape")
        offsets = entry.get("data_offsets")
        if (
            not isinstance(shape, list)
            or len(shape) > 2
            or any(isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0 or dim > data_size for dim in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(offset, bool) or not isinstance(offset, int) for offset in offsets)
        ):
            raise ValueError("The ACE-Step safetensors header contains an invalid tensor shape")
        start, end = offsets
        elements = math.prod(shape) if shape else 1
        expected_size = elements * _FLOAT_DTYPE_BYTES[dtype]
        if start < 0 or end <= start or end > data_size or end - start != expected_size:
            raise ValueError("The ACE-Step safetensors tensor offsets are invalid")
        tensors[key] = tuple(shape)
        ranges.append((start, end))

    if not tensors:
        raise ValueError("The ACE-Step adapter contains no tensors")
    expected_offset = 0
    for start, end in sorted(ranges):
        if start != expected_offset:
            raise ValueError("The ACE-Step safetensors tensor data is incomplete")
        expected_offset = end
    if expected_offset != data_size:
        raise ValueError("The ACE-Step safetensors tensor data is incomplete")
    return tensors


def _strip_ace_prefix(key: str) -> str:
    # Match the prefixes recognized by AceStepConditionGenerationModel and the
    # Diffusers/PEFT adapter loader. Only one native wrapper is removed.
    for prefix in ("base_model.model.", "base_model.", "model.", "diffusion_model.", "transformer."):
        if key.startswith(prefix):
            return key[len(prefix):]
    return key


def _ace_module_shape(architecture: str, module_name: str) -> tuple[int, int] | None:
    """Return (out_features, in_features) for supported native attention modules."""
    if architecture == "ace_step_v1":
        match = re.fullmatch(
            r"transformer_blocks\.(\d+)\.(?:attn|cross_attn)\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj)",
            module_name,
        )
        if not match or int(match.group(1)) >= 24:
            return None
        # app/models/TTS/ace_step/models/config.json sets 20 heads x 128 dim.
        return 2560, 2560

    config = {
        "ace_step_v1_5": {"layers": 24, "hidden": 2048, "intermediate": 6144, "query": 2048},
        "ace_step_v1_5_xl": {"layers": 32, "hidden": 2560, "intermediate": 9728, "query": 4096},
    }[architecture]
    layer_prefix = r"(?:decoder\.)?layers\.(\d+)\."
    attention = re.fullmatch(layer_prefix + r"(?:self_attn|cross_attn)\.(q_proj|k_proj|v_proj|o_proj)", module_name)
    mlp = re.fullmatch(layer_prefix + r"mlp\.(gate_proj|up_proj|down_proj)", module_name)
    match = attention or mlp
    if not match or int(match.group(1)) >= config["layers"]:
        return None
    hidden, query, intermediate = config["hidden"], config["query"], config["intermediate"]
    projection = match.group(2) if attention else "mlp." + match.group(2)
    if projection == "q_proj":
        return query, hidden
    if projection in {"k_proj", "v_proj"}:
        # Both native 1.5 configs use 8 KV heads with a 128-wide head.
        return 1024, hidden
    if projection == "o_proj":
        return hidden, query
    if projection in {"mlp.gate_proj", "mlp.up_proj"}:
        return intermediate, hidden
    if projection == "mlp.down_proj":
        return hidden, intermediate
    return None


def validate_ace_step_adapter(path, architecture):
    """Validate a native ACE-Step LoRA from its safetensors header only.

    `architecture` must be one of the three local Maestro ACE-Step targets.
    PEFT DoRA magnitude vectors are rejected because the native ACE-Step loader
    path does not map them into its supported adapter representation.
    """
    if not isinstance(architecture, str) or architecture not in _ACE_ARCHITECTURES:
        raise ValueError("Choose ACE-Step 1.x, 1.5, or 1.5 XL as the adapter target")
    try:
        adapter_path = Path(path)
    except TypeError as error:
        raise ValueError("Choose a safetensors ACE-Step LoRA adapter") from error
    if not adapter_path.is_file() or adapter_path.suffix.lower() not in {".safetensors", ".sft"}:
        raise ValueError("Choose a safetensors ACE-Step LoRA adapter")

    tensors = _read_safetensors_header(adapter_path)
    lowered_keys = tuple(key.casefold() for key in tensors)
    if any("lora_magnitude_vector" in key or key.endswith(".dora_scale") for key in lowered_keys):
        raise ValueError("ACE-Step DoRA adapters are not supported by the native LoRA loader")

    pairs: dict[str, dict[str, tuple[int, ...]]] = {}
    alphas: dict[str, tuple[int, ...]] = {}
    for key, shape in tensors.items():
        normalized = _strip_ace_prefix(key)
        if normalized.endswith(".alpha"):
            module_name = normalized[:-len(".alpha")]
            if shape not in {(), (1,)} or not module_name or module_name in alphas:
                raise ValueError("The ACE-Step LoRA alpha tensor is invalid")
            alphas[module_name] = shape
            continue
        suffix = next(((ending, part) for ending, part in _LORA_SUFFIXES if normalized.endswith(ending)), None)
        if suffix is None:
            raise ValueError("The ACE-Step adapter uses an unsupported LoRA scheme")
        ending, part = suffix
        module_name = normalized[:-len(ending)]
        if not module_name:
            raise ValueError("The ACE-Step adapter contains an invalid LoRA target")
        slot = pairs.setdefault(module_name, {})
        if part in slot:
            raise ValueError("The ACE-Step adapter contains duplicate LoRA weights")
        slot[part] = shape

    if not pairs:
        raise ValueError("The ACE-Step adapter contains no supported LoRA weights")
    if set(alphas) - set(pairs):
        raise ValueError("The ACE-Step adapter alpha metadata does not match its LoRA weights")

    for module_name, parts in pairs.items():
        if set(parts) != {"A", "B"}:
            raise ValueError("Each ACE-Step LoRA target needs a matching A/B weight pair")
        a_shape, b_shape = parts["A"], parts["B"]
        expected = _ace_module_shape(architecture, module_name)
        if expected is None:
            raise ValueError("The ACE-Step adapter targets a module the native loader does not expose")
        out_features, in_features = expected
        if len(a_shape) != 2 or len(b_shape) != 2 or a_shape[1] != in_features or b_shape[0] != out_features or b_shape[1] != a_shape[0]:
            raise ValueError("The ACE-Step adapter dimensions do not match the selected architecture")


def _copy_zip_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, destination: Path, limit: int) -> None:
    total = 0
    with archive.open(info, "r") as source, destination.open("wb") as output:
        while True:
            block = source.read(1024 * 1024)
            if not block:
                break
            total += len(block)
            if total > limit:
                raise ValueError("The YuE2 artist bundle exceeds the supported size")
            output.write(block)
    if total != info.file_size:
        raise ValueError("A YuE2 artist bundle member is truncated")


def install_yue2_artist_bundle(path, *, root=None, before_install=None):
    """Validate and atomically install a native YuE2 style ZIP bundle.

    Accepted archives are the existing Maestro music-style format only:
    `style.json`, `ar.safetensors`, and `nar.safetensors`. A new style ID is
    assigned so retries never overwrite a user's existing style.
    """
    from . import music_styles
    from .music_styles import load_style, style_directory

    try:
        bundle_path = Path(path)
    except TypeError as error:
        raise ValueError("Choose a native YuE2 music-style ZIP bundle") from error
    library_root = Path(root or music_styles.STYLE_ROOT).resolve()
    if before_install is not None and not callable(before_install):
        raise ValueError("The YuE2 artist bundle install callback must be callable")
    if bundle_path.suffix.lower() != ".zip" or not bundle_path.is_file():
        raise ValueError("Choose a native YuE2 music-style ZIP bundle")
    try:
        file_size = bundle_path.stat().st_size
    except OSError as error:
        raise ValueError("The YuE2 artist bundle could not be read") from error
    if file_size < 1 or file_size > _MAX_BUNDLE_BYTES:
        raise ValueError("The YuE2 artist bundle exceeds the supported size")

    try:
        library_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".yue2-import-", dir=library_root) as temporary_name:
            workspace = Path(temporary_name)
            style_id = uuid.uuid4().hex[:16]
            staged_style = style_directory(style_id, workspace)
            staged_style.mkdir()
            with zipfile.ZipFile(bundle_path, "r") as archive:
                entries = archive.infolist()
                names = [entry.filename for entry in entries]
                if len(entries) != 3 or set(names) != _STYLE_MEMBERS or len(set(names)) != 3:
                    raise ValueError("A YuE2 music-style bundle must contain only its manifest and AR/NAR weights")
                for entry in entries:
                    kind = stat.S_IFMT((entry.external_attr >> 16) & 0xFFFF)
                    if (
                        entry.is_dir()
                        or (entry.flag_bits & 0x1)
                        or entry.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                        or kind not in {0, stat.S_IFREG}
                    ):
                        raise ValueError("The YuE2 music-style bundle contains an unsupported archive member")
                    limit = _MAX_STYLE_MANIFEST_BYTES if entry.filename == "style.json" else _MAX_STYLE_WEIGHT_BYTES
                    if entry.file_size < 1 or entry.file_size > limit:
                        raise ValueError("The YuE2 artist bundle exceeds the supported size")
                    _copy_zip_member(archive, entry, staged_style / entry.filename, limit)

            # The loader verifies the bundle's revision, tokenizers, exact file
            # names, metadata contract, and SHA-256 values before publication.
            manifest = load_style(style_id, root=workspace, verify=True)
            is_joint = manifest.get("adapter_mode") == "joint"
            from models.TTS.yue2.artist_adapter import read_upstream_adapter

            try:
                ar_tensors = read_upstream_adapter(staged_style / "ar.safetensors", "ar")
                del ar_tensors
                nar_tensors = read_upstream_adapter(staged_style / "nar.safetensors", "nar", require_io=not is_joint)
                del nar_tensors
            except ValueError:
                raise
            except Exception as error:
                # Safetensors' parser reports malformed data through its own
                # exception type; all native import failures use ValueError.
                raise ValueError("The YuE2 artist adapter weights are invalid") from error

            # A fresh ID makes re-imports independent and prevents overwriting
            # an installed style whose metadata happens to use the same ID.
            manifest["id"] = style_id
            temporary_manifest = staged_style / ".style.json.tmp"
            temporary_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            temporary_manifest.replace(staged_style / "style.json")

            destination = style_directory(style_id, library_root)
            if destination.exists():
                raise ValueError("Could not allocate a unique YuE2 artist style ID; retry the import")
            if before_install is not None:
                try:
                    before_install()
                except Exception as error:
                    # A caller's cancellation/error is control flow, not a
                    # malformed bundle. Preserve its original exception type.
                    raise _BeforeInstallCallbackError(error) from error
            with _STYLE_IMPORT_LOCK:
                if destination.exists():
                    raise ValueError("Could not allocate a unique YuE2 artist style ID; retry the import")
                staged_style.rename(destination)
            return manifest
    except _BeforeInstallCallbackError as error:
        raise error.original
    except ValueError:
        raise
    except (OSError, RuntimeError, EOFError, zipfile.BadZipFile, zipfile.LargeZipFile) as error:
        raise ValueError("The YuE2 artist bundle is invalid or could not be installed") from error
