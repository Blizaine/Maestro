# Copyright (c) 2026 DeepBeepMeep - part of WanGP, WanGP Community License 2.0 (see LICENSE.txt)
"""CodecOPSD reference pruning for Maestro's native MiniMax H3 Ref2VA path.

The encoder mask follows WanGP's pinned CodecOPSD adapter integration. Packed
sequence compaction is adapted for Maestro's interleaved Ref2VA audio/video
rows: only visual reference rows are removed, and every surviving rotary
coordinate stays exactly where the native packer put it.
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import hashlib
import os
from functools import lru_cache
from typing import Literal

import numpy as np


H3_REFERENCE_COMPRESSION_SETTING = "h3_reference_compression"
H3_REFERENCE_COMPRESSION_DROP = 0.7
H3_REFERENCE_LORA_FILE = "minimax_h3_ref2va_codecopsd_lora_bf16.safetensors"
H3_REFERENCE_LORA_SHA256 = "0bb3138ac324537860e97f3aeac856235c2d7ca3b5b9e7d430e5e3541f67d09f"
H3_REFERENCE_LORA_SIZE = 1_310_268_488
H3_REFERENCE_LORA_URL = (
    "https://huggingface.co/DeepBeepMeep/MiniMax-H3/resolve/"
    "7386996f6ea73c92db05018cff76fb173c29df55/loras/"
    f"{H3_REFERENCE_LORA_FILE}"
)
H3_REFERENCE_LORA_REPO = "DeepBeepMeep/MiniMax-H3"
H3_REFERENCE_LORA_REVISION = "7386996f6ea73c92db05018cff76fb173c29df55"
H3_REFERENCE_LORA_REPO_PATH = f"loras/{H3_REFERENCE_LORA_FILE}"

# These H3 attention paths either consume the original reference geometry or
# bypass the ordinary MMGP linear hooks used by the row-scoped adapter.
H3_REFERENCE_COMPRESSION_BLOCKED_ATTENTION = frozenset(
    {"sol", "sol3", "sla", "veda", "vsa-h3"}
)

_MASK_POOL: ThreadPoolExecutor | None = None


def normalize_h3_reference_compression(value) -> Literal["off", "on"]:
    """Normalize the public H3 compression value or custom-settings mapping."""

    if isinstance(value, Mapping):
        value = value.get(H3_REFERENCE_COMPRESSION_SETTING, "off")
    if value is None:
        return "off"
    if isinstance(value, bool):
        return "on" if value else "off"
    if isinstance(value, (int, float)) and value in (0, 1):
        return "on" if value else "off"
    normalized = str(value).strip().lower()
    if normalized in {"", "off", "false", "0", "disabled", "none"}:
        return "off"
    if normalized in {"on", "true", "1", "enabled"}:
        return "on"
    raise ValueError(
        "H3 reference compression must be Off or On."
    )


def _row_scoped_lora_available() -> bool:
    """Check the imported MMGP implementation without importing it at module load."""

    try:
        from mmgp import offload as mmgp_offload
    except Exception:
        return False
    capability = getattr(mmgp_offload, "supports_row_scoped_loras", None)
    if callable(capability):
        try:
            return bool(capability())
        except Exception:
            return False
    return bool(getattr(mmgp_offload, "SUPPORTS_ROW_SCOPED_LORAS", False))


def h3_reference_compression_capability(
    model_type,
    model_def,
    *,
    mode="video",
) -> tuple[bool, str | None]:
    """Return whether the exact Full Ref2VA model can run reference pruning."""

    if model_type != "minimax_h3_ref2va_full":
        return False, "CodecOPSD is qualified only for MiniMax H3 Ref2VA Full."
    definition = model_def if isinstance(model_def, Mapping) else {}
    if (
        definition.get("minimax_h3_full_checkpoint") is not True
        or definition.get("omni_reference") is not True
    ):
        return False, "The selected model definition is not a full H3 Omni/Ref2VA architecture."
    if str(mode or "").strip().lower() != "video":
        return False, "CodecOPSD currently supports video and image references only."
    if not _row_scoped_lora_available():
        return False, "The active MMGP backend does not provide row-scoped LoRA hooks."
    return True, None


@lru_cache(maxsize=8)
def _verify_reference_lora(path: str, size: int, modified_ns: int) -> str:
    del modified_ns
    if size != H3_REFERENCE_LORA_SIZE:
        raise ValueError(
            "The pinned H3 CodecOPSD LoRA has an unexpected file size "
            f"({size:,}; expected {H3_REFERENCE_LORA_SIZE:,})."
        )
    digest = hashlib.sha256()
    with open(path, "rb") as adapter:
        for chunk in iter(lambda: adapter.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != H3_REFERENCE_LORA_SHA256:
        raise ValueError(
            "The pinned H3 CodecOPSD LoRA failed SHA-256 verification "
            f"(got {actual}; expected {H3_REFERENCE_LORA_SHA256})."
        )
    return path


def resolve_h3_reference_lora() -> str:
    """Locate or fetch the dedicated pinned adapter, then verify its digest."""

    from shared.utils import files_locator as fl

    path = fl.locate_file(H3_REFERENCE_LORA_FILE, error_if_none=False)
    if not path:
        path = fl.locate_file(H3_REFERENCE_LORA_REPO_PATH, error_if_none=False)
    if not path:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            repo_id=H3_REFERENCE_LORA_REPO,
            filename=H3_REFERENCE_LORA_REPO_PATH,
            revision=H3_REFERENCE_LORA_REVISION,
            local_dir=fl.get_download_location(),
        )
    path = os.path.abspath(os.fspath(path))
    stat = os.stat(path)
    return _verify_reference_lora(path, int(stat.st_size), int(stat.st_mtime_ns))


def validate_h3_reference_compression_request(
    body,
    model_def,
    *,
    model_type,
) -> Literal["off", "on"]:
    """Normalize and validate an explicit compression request before queuing."""

    request = body if isinstance(body, Mapping) else {}
    settings = request.get("custom_settings")
    settings = settings if isinstance(settings, Mapping) else {}
    # H3 runtime custom settings are the canonical knob. The top-level alias
    # remains useful to direct callers and older saved jobs.
    raw = settings.get(
        H3_REFERENCE_COMPRESSION_SETTING,
        request.get(H3_REFERENCE_COMPRESSION_SETTING),
    )
    enabled = normalize_h3_reference_compression(raw)
    if enabled == "off":
        return enabled

    available, reason = h3_reference_compression_capability(
        model_type,
        model_def,
        mode="video",
    )
    if not available:
        raise ValueError(reason or "H3 reference compression is unavailable.")

    def _enabled(value):
        if value is None or value is False:
            return False
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return value != 0
        if isinstance(value, str):
            return value.strip().lower() not in {"", "off", "false", "0", "disabled", "none"}
        return bool(value)

    generation_mode = request.get("generation_mode", request.get("mode"))
    if generation_mode not in (None, "") and str(generation_mode).strip().lower() != "video":
        raise ValueError("H3 reference compression is available only for video generation.")

    definition = model_def if isinstance(model_def, Mapping) else {}
    if any(
        _enabled(definition.get(key))
        for key in (
            "minimax_h3_fasth3",
            "minimax_h3_fasth3_omniref",
            "minimax_h3_ptd_refasymopd",
            "minimax_h3_fused_turbo",
            "minimax_h3_hyperflow_flash",
            "minimax_h3_pika_flex",
            "minimax_h3_singularity",
            "minimax_h3_dasiwa",
            "minimax_h3_baked_turbo",
            "minimax_h3_regenerate_ic",
            "minimax_h3_import_profile",
            "minimax_h3_viggle",
            "minimax_h3_viggle_remake",
            "minimax_h3_audio_only",
            "vdn",
            "dwd",
            "minimax_h3_dwd_steps",
            "minimax_h3_two_pass_enabled",
        )
    ):
        raise ValueError(
            "H3 reference compression requires the ordinary Full Ref2VA model without a fixed accelerator recipe."
        )

    lora_paths = request.get("loras_selected") or request.get("activated_loras") or ()
    if _enabled(request.get("minimax_h3_turbo_mode")) or _enabled(
        request.get("_turbo_lora_active")
    ) or _enabled(request.get("_pdd_lora_active")):
        raise ValueError(
            "H3 reference compression cannot be combined with H3 Turbo or PDD acceleration."
        )
    if isinstance(lora_paths, str):
        lora_paths = (lora_paths,)
    try:
        from .ptd import is_ptd_refasymopd_adapter
        from .turbo import find_minimax_h3_accelerators

        if any(is_ptd_refasymopd_adapter(path) for path in lora_paths):
            raise ValueError("H3 reference compression cannot be combined with PTD RefAsymOPD LoRAs.")
        if find_minimax_h3_accelerators(lora_paths):
            raise ValueError("H3 reference compression cannot be combined with H3 Turbo or PDD accelerator LoRAs.")
    except ImportError:
        # The native runtime imports this module before all optional H3
        # adapter helpers are loaded. If those helpers are unavailable, keep
        # the safe behavior by refusing an explicit adapter selection.
        if lora_paths:
            raise ValueError("H3 reference compression cannot verify the selected H3 accelerator LoRAs.")

    attention = str(
        request.get("override_attention")
        or request.get("attention_mode")
        or request.get("_attention")
        or ""
    ).strip().lower()
    attention = attention.split("/", 1)[0].strip()
    if not attention:
        try:
            from mmgp import offload as mmgp_offload

            attention = str(mmgp_offload.shared_state.get("_attention", ""))
            attention = attention.strip().lower().split("/", 1)[0].strip()
        except Exception:
            attention = ""
    if attention in H3_REFERENCE_COMPRESSION_BLOCKED_ATTENTION:
        raise ValueError(
            f"H3 reference compression is unavailable with {attention} attention."
        )
    if _enabled(request.get("skip_steps_cache_type")):
        raise ValueError("Disable step skipping and caching when using H3 reference compression.")
    if any(_enabled(settings.get(key)) for key in ("first_block_cache", "spectrum_cache")):
        raise ValueError(
            "H3 reference compression requires the ordinary full-step, single-pass H3 path."
        )

    two_pass_setting = settings.get(
        "h3_two_pass_enabled",
        settings.get("minimax_h3_two_pass_enabled"),
    )
    if _enabled(two_pass_setting) or _enabled(definition.get("minimax_h3_two_pass_enabled")):
        raise ValueError("H3 reference compression cannot be combined with H3 Two-Pass.")

    def _present(value):
        if value is None:
            return False
        if isinstance(value, str):
            return bool(value.strip())
        if isinstance(value, Mapping):
            return bool(value)
        if isinstance(value, (list, tuple, set, frozenset)):
            return bool(value)
        numel = getattr(value, "numel", None)
        if callable(numel):
            try:
                return int(numel()) > 0
            except Exception:
                return True
        size = getattr(value, "size", None)
        if isinstance(size, int):
            return size > 0
        try:
            return bool(value)
        except (TypeError, ValueError):
            return True

    if any(
        _present(request.get(key))
        for key in ("input_masks", "mask", "outpainting_dims", "outpainting")
    ):
        raise ValueError("H3 reference compression does not support masked edits or outpainting.")
    try:
        trusted_history_window = (
            float(request.get("window_start_frame_no", 0) or 0) > 0
            and int(request.get("prefix_frames_count", 0) or 0) > 0
        )
    except (TypeError, ValueError):
        trusted_history_window = False
    if any(_present(request.get(key)) for key in ("image_start", "image_end")) or (
        any(_present(request.get(key)) for key in ("input_video", "input_frames", "source_video"))
        and not trusted_history_window
    ):
        raise ValueError("H3 reference compression does not support source-video or image editing inputs.")
    if request.get("active_transformer_cache") is not None:
        raise ValueError("H3 reference compression requires step skipping and transformer caches to be disabled.")
    try:
        full_denoising = float(request.get("denoising_strength", 1.0) or 0.0) == 1.0
    except (TypeError, ValueError):
        full_denoising = False
    if not full_denoising:
        raise ValueError("H3 reference compression requires full denoising.")
    return enabled


def _sequence_keep_mask(layout, reference_video_keep, keyframe_video_rows: int):
    """Build a packed-sequence mask while retaining every non-reference row."""

    import torch

    keep = torch.as_tensor(reference_video_keep, dtype=torch.bool).reshape(-1)
    keyframe_rows = int(keyframe_video_rows)
    condition_video_rows = int(layout.num_condition_video_rows)
    reference_rows = condition_video_rows - keyframe_rows
    if keyframe_rows < 0 or reference_rows < 0:
        raise ValueError("Ref2VA keyframe/reference video row counts are inconsistent.")
    if keep.numel() != reference_rows:
        raise ValueError(
            "CodecOPSD mask row count does not match the packed Ref2VA visual references "
            f"({keep.numel()} versus {reference_rows})."
        )
    video_indices = layout.video_indices.to(dtype=torch.long)
    if video_indices.numel() < condition_video_rows:
        raise ValueError("Ref2VA layout is missing its declared visual condition rows.")
    device = layout.position_ids.device
    keep = keep.to(device=device)
    sequence_keep = torch.ones(
        int(layout.sequence_length), dtype=torch.bool, device=device
    )
    reference_sequence_indices = video_indices[
        keyframe_rows:condition_video_rows
    ].to(device=device)
    if reference_sequence_indices.numel() != keep.numel():
        raise ValueError("Ref2VA visual reference indices do not match the CodecOPSD mask.")
    if reference_sequence_indices.numel():
        sequence_keep[reference_sequence_indices[~keep]] = False
    return sequence_keep, reference_sequence_indices[keep]


def compact_ref2va_packed_layout(
    layout,
    reference_video_keep,
    *,
    keyframe_video_rows: int,
):
    """Compact only dropped visual reference rows, preserving all row positions.

    Returns ``(new_layout, kept_reference_sequence_indices)``. Audio, text,
    keyframes, target video/audio, token roles, and original rotary positions
    are retained exactly. The returned indices address the compacted sequence
    and are the only rows the reference CodecOPSD LoRA may modify.
    """

    import torch

    sequence_keep, kept_reference_indices = _sequence_keep_mask(
        layout,
        reference_video_keep,
        keyframe_video_rows,
    )
    if bool(sequence_keep.all()):
        return layout, kept_reference_indices

    old_to_new = sequence_keep.to(torch.long).cumsum(0) - 1

    def remap(indices):
        indices = indices.to(device=sequence_keep.device, dtype=torch.long)
        return old_to_new.index_select(0, indices[sequence_keep.index_select(0, indices)])

    new_layout = replace(
        layout,
        sequence_length=int(sequence_keep.sum().item()),
        position_ids=layout.position_ids[sequence_keep],
        token_tags=layout.token_tags[sequence_keep.to(layout.token_tags.device)],
        video_indices=remap(layout.video_indices),
        audio_indices=remap(layout.audio_indices),
        text_indices=remap(layout.text_indices),
        num_condition_video_rows=int(keyframe_video_rows)
        + int(torch.as_tensor(reference_video_keep, dtype=torch.bool).sum().item()),
    )
    return new_layout, old_to_new.index_select(0, kept_reference_indices)


def submit_reference_masks(reference, *, drop: float = H3_REFERENCE_COMPRESSION_DROP):
    """Start H.264 pruning while this request VAE-encodes its same reference."""

    global _MASK_POOL
    from shared import codec_pruning

    if _MASK_POOL is None:
        _MASK_POOL = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="h3-reference-masks",
        )
    kind = str(reference.kind)
    if kind == "image":
        pixels = np.asarray(reference.image, dtype=np.uint8)
        if pixels.ndim != 3 or pixels.shape[-1] != 3:
            raise ValueError("CodecOPSD image references must be RGB pixels.")
        frames = np.ascontiguousarray(pixels.transpose(2, 0, 1)[:, None])
    elif kind == "video":
        pixels = np.asarray(reference.frames, dtype=np.uint8)
        if pixels.ndim != 4 or pixels.shape[-1] != 3:
            raise ValueError("CodecOPSD video references must be RGB frames.")
        from .ref2va import trim_reference_num_frames

        pixels = pixels[: trim_reference_num_frames(pixels.shape[0])]
        frames = np.ascontiguousarray(pixels.transpose(3, 0, 1, 2))
    else:
        raise ValueError(f"CodecOPSD cannot prune {kind!r} references.")
    return codec_pruning.submit(
        _MASK_POOL,
        frames,
        kind,
        drop=drop if kind == "video" else None,
        select="exact",
    )


def kept_reference_tokens(future, latents=None, *, latent_shape=None):
    """Validate and flatten one upstream mask in native VAE patch row order."""

    import torch

    mask = future.result().keep
    shape = tuple(latent_shape) if latent_shape is not None else tuple(latents.shape)
    if len(shape) == 5:
        temporal, height, width = int(shape[2]), int(shape[-2]), int(shape[-1])
    elif len(shape) == 3:
        temporal, height, width = (int(value) for value in shape)
    else:
        raise ValueError("CodecOPSD expected a five-dimensional latent or (T,H,W) geometry.")
    expected = (temporal, height // 2, width // 2)
    if tuple(mask.shape) != expected:
        raise ValueError(
            "CodecOPSD mask geometry does not match the encoded H3 reference: "
            f"{tuple(mask.shape)} versus {expected}."
        )
    keep = torch.as_tensor(mask, dtype=torch.bool).reshape(-1)
    if not bool(keep.any()):
        raise ValueError("CodecOPSD produced an empty visual reference mask.")
    return keep


__all__ = [
    "H3_REFERENCE_COMPRESSION_SETTING",
    "H3_REFERENCE_COMPRESSION_DROP",
    "H3_REFERENCE_LORA_FILE",
    "H3_REFERENCE_LORA_SHA256",
    "H3_REFERENCE_LORA_SIZE",
    "H3_REFERENCE_LORA_URL",
    "H3_REFERENCE_LORA_REPO",
    "H3_REFERENCE_LORA_REVISION",
    "H3_REFERENCE_COMPRESSION_BLOCKED_ATTENTION",
    "normalize_h3_reference_compression",
    "h3_reference_compression_capability",
    "resolve_h3_reference_lora",
    "validate_h3_reference_compression_request",
    "compact_ref2va_packed_layout",
    "submit_reference_masks",
    "kept_reference_tokens",
]
