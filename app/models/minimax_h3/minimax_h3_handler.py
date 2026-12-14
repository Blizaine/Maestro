"""Maestro family handler for MiniMax H3 Base FL2VA and Ref2VA."""

from __future__ import annotations

import os

from shared.utils import files_locator as fl
from services.h3_duration_recommendations import (
    attach_h3_duration_recommendations,
    h3_duration_recommendations_enabled,
    load_h3_duration_recommendations,
    match_h3_duration_recommendation,
)

_MODEL_TYPE = "minimax_h3"
_REF2VA_MODEL_TYPE = "minimax_h3_ref2va"
_FULL_MODEL_TYPE = "minimax_h3_full"
_REF2VA_FULL_MODEL_TYPE = "minimax_h3_ref2va_full"
_TTS_MODEL_TYPE = "minimax_h3_voice_audio"
_COMFY_REPO = "Comfy-Org/MiniMax-H3"
_COMFY_REVISION = "0543966fbdce5ba05709a8f2031c94bdba629b4a"
_OFFICIAL_REPO = "MiniMaxAI/MiniMax-H3"
_OFFICIAL_REVISION = "5d9b308a59ab12e67147f191e184baf704185bd1"
_DEEPBEEP_REPO = "DeepBeepMeep/MiniMax-H3"
_DEEPBEEP_REVISION = "fec7846aef352e58a1cfb699455e3d104281e68b"
_EXPERIMENTAL_VAE_REPO = "Kijai/MiniMax-H3-experimental"
_EXPERIMENTAL_VAE_REVISION = "a3e7d8da4ae7ba8df0779094cf5ab9d6ee855fe4"
_FUSED_MODEL_REPO = "MATLOWAI/minimax-h3-fused-turbo-int8-convrot"
_FUSED_MODEL_REVISION = "3b51096a1bf67608d98131116558202208fcf195"
_SINGULARITY_MODEL_ID = "minimax_h3_ref2va_singularity"
_SINGULARITY_FRAMES_MODEL_ID = "minimax_h3_singularity"
_SINGULARITY_DEFAULT_TURBO_PRESET = "lightx2v-ref2va-turbo4-v0.1-comfy-bf16"
_SINGULARITY_CHECKPOINT_REQUIREMENTS = {
    "compressed_modulation": True,
    "adaln_curve_grid": 1025,
    "time_embed_dim": 8,
    "quantization_format": "int8_tensorwise",
    "convrot": True,
    "convrot_group_size": 256,
    "qkv_layout": "grouped",
}
_ASSETS_ROOT = "minimax_h3"

_TRANSFORMER = "minimax_h3_fl2va_pruned_fp8_scaled.safetensors"
_REF2VA_TRANSFORMER = "minimax_h3_ref2va_pruned_fp8_scaled.safetensors"
_TEXT_ENCODER = "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
_TEXT_ENCODER_BF16 = "Qwen3-VL-32B-Instruct-layer50_bf16.safetensors"
_TEXT_ENCODER_INT8 = "Qwen3-VL-32B-Instruct-layer50_quanto_bf16_int8.safetensors"
_TEXT_ENCODER_GGUF_Q2 = "qwen3vl-32B-MiniMax-H3-Q2_K.gguf"
_TEXT_ENCODER_GGUF_Q4 = "qwen3vl-32B-MiniMax-H3-Q4_K_M.gguf"
_DISTILLED_ENCODER_REVISION = "4e6c06ff7dd1c781b3265c16fcacc5f8efbf1e51"
_DISTILLED_ENCODER_FOLDER = "P-H3-Image-Qwen3-VL-4B"
_DISTILLED_ENCODER_FILE = "P-H3-Image-Qwen3-VL-4B_int8_convrot.safetensors"
_AUDIO_VAE = "minimax_h3_audio_vae_fp32.safetensors"
try:
    from .vae_upsampler import (
        X2_VAE_FILE,
        X2_VAE_LICENSE_FILE,
        X2_VAE_NOTICE_FILE,
        X2_VAE_REPO,
        X2_VAE_REPO_SUBFOLDER,
        X2_VAE_REVISION,
        X2_VAE_VALUE,
        x2_vae_asset_candidates,
    )
except ImportError:
    # Model-discovery fixtures may load this file directly outside its package.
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
try:
    from .video_vae_assets import (
        LIGHT_VIDEO_VAE_FILES,
        VIDEO_VAE_FULL_FILE,
        VIDEO_VAE_FULL_INT8_FILE,
        VIDEO_VAE_LIGHT_REVISION,
        VIDEO_VAE_VARIANT_FILENAMES,
        get_video_vae_variant_choices,
    )
except ImportError:
    from models.minimax_h3.video_vae_assets import (
        LIGHT_VIDEO_VAE_FILES,
        VIDEO_VAE_FULL_FILE,
        VIDEO_VAE_FULL_INT8_FILE,
        VIDEO_VAE_LIGHT_REVISION,
        VIDEO_VAE_VARIANT_FILENAMES,
        get_video_vae_variant_choices,
    )
_VIDEO_VAE = VIDEO_VAE_FULL_FILE
_VIDEO_VAE_INT8_CONVROT = VIDEO_VAE_FULL_INT8_FILE
_WANGP_TEXT_ENCODER_FOLDER = "Qwen3-VL-32B-Instruct"
_WANGP_FL2VA_PRUNED_TRANSFORMER = (
    "MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors"
)
_WANGP_REF2VA_PRUNED_TRANSFORMER = (
    "MiniMax-H3-Ref2VA-pruned_rank8_int8_convrot.safetensors"
)
_WANGP_FL2VA_PRUNED_BF16_TRANSFORMER = (
    "MiniMax-H3-FL2VA-pruned_rank8_bf16.safetensors"
)
_WANGP_REF2VA_PRUNED_BF16_TRANSFORMER = (
    "MiniMax-H3-Ref2VA-pruned_rank8_bf16.safetensors"
)

# H3 packs video, audio, and text into one unusually long transformer
# sequence.  At 480p / 10 seconds the token-wise activations alone need
# several gigabytes, so MMGP must not treat its model-weight safety cap as
# the entire available VRAM budget.  ``workingVRAM`` reserves this amount
# independently of the user's card size; MMGP streams more transformer
# blocks on smaller cards instead of starving the first denoising step.
_TRANSFORMER_WORKING_VRAM_MB = 10 * 1024

# H3's video VAE accepts 17*n+5 pixel frames. 345 is the final valid
# frame count at or below the official 15-second limit (14.375s at 24fps).
# First/Last may continue beyond that duration, but every individual model
# pass remains inside this native limit. Continuation uses a 17*n+1 overlap:
# complete 17-frame chunks carry motion history and the final frame is the
# ordinary FL2VA boundary anchor.
_H3_MIN_FRAMES = 124
_H3_MAX_FRAMES = 345
_H3_FUSED_RECOMMENDED_FRAMES = 243
_H3_FUSED_DEFAULT_EVALUATIONS = 4
_H3_FUSED_MIN_EVALUATIONS = 4
_H3_FUSED_MAX_EVALUATIONS = 12
_H3_FRAME_STEP = 17
_H3_OVERLAP_DEFAULT = 18
_H3_OVERLAP_MAX = 103
# Ref2VA appends its ordered reference context to the target sequence. Keep
# Auto sequence clips one legal H3 frame step below the ordinary FL2VA pass
# recommendation so reference conditioning has a small activation cushion.
# Expert users can lock Sequence Window Length to reclaim the native ceiling.
_H3_OMNI_REFERENCE_MARGIN_STEPS = 1
_H3_SLIDING_WINDOW_DEFAULTS = {
    "window_min": _H3_MIN_FRAMES,
    "window_max": _H3_MAX_FRAMES,
    "window_step": _H3_FRAME_STEP,
    "window_default": _H3_MAX_FRAMES,
    "overlap_min": 1,
    "overlap_max": _H3_OVERLAP_MAX,
    "overlap_step": _H3_FRAME_STEP,
    "overlap_offset": 1,
    "overlap_default": _H3_OVERLAP_DEFAULT,
    "discard_last_frames": 0,
}

# Opt-in diagnostics for investigating very long FL2VA continuations. These
# live in ``custom_settings`` so they remain out of the ordinary H3 workflow,
# survive presets/metadata, and can be removed without expanding the shared
# WanGP generation signature. None of them changes the default pipeline.
_H3_LONG_SEQUENCE_RUNTIME_SETTINGS = (
    "h3_long_sequence_clean_tail",
    "h3_long_sequence_single_frame_after_three",
    "h3_long_sequence_vary_seed",
    "h3_long_sequence_periodic_reset",
    "h3_long_sequence_diagnostics",
)
_H3_LONG_SEQUENCE_CLEAN_TAIL_FRAMES = _H3_FRAME_STEP
_H3_LONG_SEQUENCE_SEED_STRIDE = 1_000_003


def _normalize_h3_fused_steps(value) -> int:
    """Mirror the standalone fused-request boundary without package imports.

    Model handlers are also loaded directly by WanGP's model discovery and
    asset-sharing tools, where relative imports are unavailable.
    """

    if value in (None, ""):
        return _H3_FUSED_DEFAULT_EVALUATIONS
    if isinstance(value, bool):
        raise ValueError("H3 Fused Turbo total steps must be a whole number.")
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "H3 Fused Turbo total steps must be a whole number."
        ) from error
    if not numeric.is_integer():
        raise ValueError("H3 Fused Turbo total steps must be a whole number.")
    steps = int(numeric)
    if not _H3_FUSED_MIN_EVALUATIONS <= steps <= _H3_FUSED_MAX_EVALUATIONS:
        raise ValueError(
            f"H3 Fused Turbo supports {_H3_FUSED_MIN_EVALUATIONS}-{_H3_FUSED_MAX_EVALUATIONS} total denoising steps; "
            f"received {steps}. Four is the published default."
        )
    return steps


def _normalize_h3_fused_attention(value) -> str:
    """Keep explicit supported overrides while defaulting Fused to SLA."""

    attention = str(value or "").strip().lower()
    return attention if attention in {"sla", "veda", "sdpa"} else "sla"


def resolve_h3_long_sequence_discard_frames(
    custom_settings,
    *,
    enabled: bool,
) -> int:
    """Return the opt-in clean-tail discard for a rolling FL2VA sequence."""

    settings = custom_settings if isinstance(custom_settings, dict) else {}
    if enabled and settings.get("h3_long_sequence_clean_tail") is True:
        return _H3_LONG_SEQUENCE_CLEAN_TAIL_FRAMES
    return 0


def resolve_h3_long_sequence_window_policy(
    window_no: int,
    overlap_frames: int,
    seed,
    custom_settings,
):
    """Resolve one experimental FL2VA continuation handoff.

    The scheduler's output stride remains based on ``overlap_frames``. A
    one-frame handoff therefore uses the remaining overlap as generated
    warm-up that the outer assembler trims, preserving the exact requested
    total duration while removing recursive multi-frame history.
    """

    settings = custom_settings if isinstance(custom_settings, dict) else {}
    window = max(1, int(window_no or 1))
    overlap = max(0, int(overlap_frames or 0))
    is_continuation = window > 1 and overlap > 0
    persistent_single_frame = (
        is_continuation
        and window >= 4
        and settings.get(
            "h3_long_sequence_single_frame_after_three"
        ) is True
    )
    periodic_reset = (
        is_continuation
        and (window - 1) % 3 == 0
        and settings.get("h3_long_sequence_periodic_reset") is True
    )
    conditioning_frames = (
        1
        if persistent_single_frame or periodic_reset
        else overlap
    )
    effective_seed = seed
    if (
        settings.get("h3_long_sequence_vary_seed") is True
        and window > 1
        and seed is not None
    ):
        effective_seed = (
            int(seed) + (window - 1) * _H3_LONG_SEQUENCE_SEED_STRIDE
        ) % 2_147_483_647
    return {
        "conditioning_frames": conditioning_frames,
        "output_trim_frames": overlap,
        "seed": effective_seed,
        "persistent_single_frame": persistent_single_frame,
        "periodic_reset": periodic_reset,
        "diagnostics": settings.get(
            "h3_long_sequence_diagnostics"
        ) is True,
    }


def align_h3_num_frames(num_frames: int) -> int:
    """Snap a request to the next ``17 * n + 5`` H3 frame count."""

    if num_frames < 1:
        raise ValueError(f"`num_frames` must be positive, got {num_frames}.")
    while num_frames % _H3_FRAME_STEP != 5:
        num_frames += 1
    return num_frames


def normalize_h3_clip_frame_count(
    value,
    *,
    minimum_frames: int = _H3_MIN_FRAMES,
    maximum_frames: int = _H3_MAX_FRAMES,
    frame_step: int = _H3_FRAME_STEP,
) -> int:
    """Repair one bounded H3 clip onto its native frame lattice.

    Uploaded media and legacy Director metadata commonly describe duration in
    ordinary seconds. At H3's 24 fps, an exact five-second clip becomes 120
    frames even though the model's first legal duration is 124 frames. Round
    upward so source audio/video is never shortened merely to satisfy the
    lattice, and clamp to the model's published one-pass bounds.
    """

    minimum = max(1, int(minimum_frames or _H3_MIN_FRAMES))
    step = max(1, int(frame_step or _H3_FRAME_STEP))
    maximum = max(minimum, int(maximum_frames or _H3_MAX_FRAMES))
    # A hardware/profile ceiling may be expressed as an ordinary frame count.
    # Keep the returned value legal even when that ceiling is not itself one
    # of H3's ``minimum + n * step`` values.
    maximum = minimum + ((maximum - minimum) // step) * step
    try:
        requested = int(round(float(value)))
    except (TypeError, ValueError, OverflowError):
        requested = minimum
    if requested <= minimum:
        return minimum
    lattice_steps = (requested - minimum + step - 1) // step
    return min(maximum, minimum + lattice_steps * step)


def normalize_h3_clip_frame_schedule(
    values,
    *,
    minimum_frames: int = _H3_MIN_FRAMES,
    maximum_frames: int = _H3_MAX_FRAMES,
    frame_step: int = _H3_FRAME_STEP,
) -> list[int]:
    """Repair an H3 clip schedule while preserving cumulative media timing.

    A single clip rounds upward so it cannot lose source content. For a series
    of audio/video-derived clips, carry each rounding residual into the next
    choice instead; this prevents a small lattice adjustment from accumulating
    into visible A/V drift across a long sequence.
    """

    minimum = max(1, int(minimum_frames or _H3_MIN_FRAMES))
    step = max(1, int(frame_step or _H3_FRAME_STEP))
    maximum = max(minimum, int(maximum_frames or _H3_MAX_FRAMES))
    maximum = minimum + ((maximum - minimum) // step) * step
    valid = list(range(minimum, maximum + 1, step))
    residual = 0.0
    schedule: list[int] = []
    for value in (values or []):
        try:
            requested = int(round(float(value)))
        except (TypeError, ValueError, OverflowError):
            requested = minimum
        target = max(1.0, float(requested)) + residual
        chosen = min(valid, key=lambda candidate: (abs(candidate - target), candidate))
        residual = target - chosen
        schedule.append(chosen)
    return schedule


def normalize_h3_overlap_frames(value, *, window_frames=None) -> int:
    """Round and safely cap an FL2VA overlap on the 17*n+1 lattice."""

    try:
        value = int(value)
    except (TypeError, ValueError):
        value = _H3_OVERLAP_DEFAULT
    if value <= 0:
        value = 1
    value = (
        ((value - 1 + _H3_FRAME_STEP // 2) // _H3_FRAME_STEP)
        * _H3_FRAME_STEP
        + 1
    )
    maximum = _H3_OVERLAP_MAX
    if window_frames is not None:
        available = max(1, int(window_frames) - _H3_FRAME_STEP)
        maximum = min(
            maximum,
            ((available - 1) // _H3_FRAME_STEP) * _H3_FRAME_STEP + 1,
        )
    return max(1, min(maximum, value))


def normalize_h3_window_geometry(inputs: dict, model_def: dict) -> None:
    """Share FL2VA timing between enhancement, submission and execution.

    Only a native pass follows H3's frame lattice. A joined rolling timeline
    does not: three 124-frame passes with 18-frame overlap total 336 frames.
    Rounding that total to 345 silently adds a fourth window.
    """

    model_def = model_def or {}
    if model_def.get("minimax_h3_pika_flex"):
        from .pika_flex import pika_flex_sequence_enabled

        minimum = int(model_def.get("frames_minimum") or _H3_MIN_FRAMES)
        maximum = int(model_def.get("frames_maximum") or _H3_MAX_FRAMES)
        step = int(model_def.get("frames_steps") or _H3_FRAME_STEP)
        reference = bool(model_def.get("omni_reference"))
        sequence_enabled = pika_flex_sequence_enabled(
            inputs,
            reference=reference,
        )
        if sequence_enabled:
            try:
                total = max(minimum, int(inputs.get("video_length", minimum)))
            except (TypeError, ValueError, OverflowError):
                total = minimum
            window = normalize_h3_clip_frame_count(
                inputs.get("sliding_window_size", minimum),
                minimum_frames=minimum,
                maximum_frames=maximum,
                frame_step=step,
            )
            overlap_value = inputs.get(
                "sliding_window_overlap",
                _H3_OVERLAP_DEFAULT,
            )
            inputs["sliding_window_overlap"] = normalize_h3_overlap_frames(
                overlap_value,
                window_frames=window,
            )
            inputs["sliding_window_size"] = window
        else:
            total = normalize_h3_clip_frame_count(
                inputs.get("video_length", minimum),
                minimum_frames=minimum,
                maximum_frames=maximum,
                frame_step=step,
            )
            # Single-pass requests ignore stale legacy window fields. They can
            # still use the full 362-frame native endpoint.
            inputs["sliding_window_size"] = total
            inputs["sliding_window_overlap"] = 0

        # The joined Flex timeline is exact; only individual native passes
        # follow the 17*n+5 grid.
        inputs["video_length"] = total
        inputs["sliding_window_discard_last_frames"] = 0
        inputs["minimax_h3_multi_window"] = sequence_enabled and not reference
        inputs["minimax_h3_reference_sequence"] = sequence_enabled and reference
        return
    if any(model_def.get(key) for key in (
        "omni_reference", "audio_only", "minimax_h3_viggle",
    )):
        return  # These workflows own their separate timing rules.
    maximum = int(model_def.get("frames_maximum") or _H3_MAX_FRAMES)
    window = normalize_h3_clip_frame_count(
        inputs.get("sliding_window_size", maximum), maximum_frames=maximum,
    )
    try:
        total = int(inputs.get("video_length", _H3_MIN_FRAMES))
    except (TypeError, ValueError, OverflowError):
        total = _H3_MIN_FRAMES
    multi_window = inputs.get("minimax_h3_multi_window") is True
    outpaint = str(inputs.get("video_guide_outpainting") or "").strip()
    joined_timeline = multi_window and (
        total > window or bool(inputs.get("h3_window_prompts"))
        or (bool(outpaint) and not outpaint.startswith("#"))
    )
    total = (
        max(_H3_MIN_FRAMES, total) if joined_timeline
        else normalize_h3_clip_frame_count(total, maximum_frames=maximum)
    )
    if not multi_window:
        total = min(total, window)
    inputs["video_length"] = total
    inputs["sliding_window_size"] = window
    inputs["sliding_window_overlap"] = normalize_h3_overlap_frames(
        inputs.get("sliding_window_overlap", _H3_OVERLAP_DEFAULT),
        window_frames=window,
    )
    inputs["sliding_window_discard_last_frames"] = resolve_h3_long_sequence_discard_frames(
        inputs.get("custom_settings"), enabled=multi_window and total > window,
    )


def validate_pika_flex_single_pass_request(inputs: dict, model_def: dict) -> None:
    """Validate single-pass or explicit rolling Pika Flex geometry."""

    model_def = model_def or {}
    if not model_def.get("minimax_h3_pika_flex"):
        return

    if inputs.get("minimax_h3_extended_duration") is True:
        raise ValueError("Pika H3 Flex does not support extended duration.")

    from .pika_flex import pika_flex_sequence_enabled, validate_pika_flex_request

    reference = bool(model_def.get("omni_reference"))
    sequence_enabled = pika_flex_sequence_enabled(
        inputs,
        reference=reference,
    )

    multi_prompts_type = inputs.get("multi_prompts_gen_type", 0)
    try:
        requests_multi_clip = int(multi_prompts_type or 0) == 3
    except (TypeError, ValueError, OverflowError):
        requests_multi_clip = False
    if (
        inputs.get("minimax_h3_multi_window") is True
        or inputs.get("minimax_h3_reference_sequence") is True
        or requests_multi_clip
        or bool(inputs.get("per_clip_frames"))
    ):
        if requests_multi_clip or bool(inputs.get("per_clip_frames")):
            raise ValueError(
                "Pika H3 Flex does not support independent multi-clip generation."
            )

    if (
        reference
        and sequence_enabled
        and inputs.get("minimax_h3_sequence_continuity") is False
    ):
        raise ValueError(
            "Pika H3 Flex References requires native motion/audio continuation."
        )

    validate_pika_flex_request(
        inputs,
        allow_frames=not reference,
        allow_references=reference,
        allow_continuation=sequence_enabled,
        allow_exact_drive_audio=reference,
    )

    try:
        requested_frames = float(inputs.get("video_length", 124))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Pika H3 Flex video_length must be a whole frame count.") from error
    if not requested_frames.is_integer():
        raise ValueError("Pika H3 Flex video_length must be a whole frame count.")

    minimum = int(model_def.get("frames_minimum") or _H3_MIN_FRAMES)
    maximum = int(model_def.get("frames_maximum") or _H3_MAX_FRAMES)
    step = int(model_def.get("frames_steps") or _H3_FRAME_STEP)
    total_frames = int(requested_frames)
    if total_frames < minimum:
        raise ValueError(
            f"Pika H3 Flex requires at least {minimum} frames per native pass."
        )
    if not sequence_enabled:
        if total_frames > maximum:
            raise ValueError(
                f"Pika H3 Flex supports at most {maximum} frames per native pass."
            )
        if (total_frames - 5) % step:
            raise ValueError(
                "Pika H3 Flex requires native passes on the 17*n+5 frame grid."
            )
        return

    try:
        window_frames = int(
            inputs.get("sliding_window_size", min(maximum, total_frames))
        )
        overlap_frames = int(
            inputs.get("sliding_window_overlap", _H3_OVERLAP_DEFAULT)
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Pika H3 Flex sequence window geometry must use whole frames.") from error
    if (
        window_frames < minimum
        or window_frames > maximum
        or (window_frames - 5) % step
    ):
        raise ValueError(
            f"Pika H3 Flex sequence windows must use {minimum}–{maximum} frames "
            "on the 17*n+5 grid."
        )
    if (
        overlap_frames < 1
        or overlap_frames > window_frames - step
        or (overlap_frames - 1) % step
    ):
        raise ValueError(
            "Pika H3 Flex sequence overlap must use the 17*n+1 frame grid and "
            "leave a legal native target."
        )


# First Block Cache is intentionally opt-in. It compares a compact signature
# from block one and can reuse the remaining 49-block residual when adjacent
# scheduler steps are sufficiently similar. These are the thresholds exposed
# by WanGP's current H3 runtime; larger values skip more work with a greater
# chance of changing motion or fine detail.
_FIRST_BLOCK_CACHE_THRESHOLDS = (0.06, 0.08, 0.10, 0.12, 0.14)
_LEGACY_FIRST_BLOCK_CACHE_THRESHOLDS = {
    1.5: 0.06,
    1.75: 0.08,
    2.0: 0.10,
    2.25: 0.12,
    2.5: 0.14,
}
_FIRST_BLOCK_CACHE_STRENGTHS = [
    ("Low (0.06)", 0.06),
    ("Balanced (0.08)", 0.08),
    ("High (0.10)", 0.10),
    ("Very High (0.12)", 0.12),
    ("Maximum (0.14)", 0.14),
]


def _hf_url(repo_id: str, revision: str, *parts: str) -> str:
    path = "/".join(part.strip("/\\") for part in parts if part)
    return f"https://huggingface.co/{repo_id}/resolve/{revision}/{path}"


def _text_encoder_variants() -> dict[str, dict]:
    deepbeep_folder = "Qwen3-VL-32B-Instruct"
    return {
        "nvfp4_awq": {
            "name": "NVFP4 AWQ (Recommended)",
            "size_hint": (
                "~15.7 GB download · native acceleration requires an RTX 50-series "
                "GPU; RTX 40 and older use Maestro's proven compatibility fallback"
            ),
            "URLs": [
                _hf_url(
                    _COMFY_REPO,
                    _COMFY_REVISION,
                    "text_encoders",
                    _TEXT_ENCODER,
                )
            ],
        },
        "gguf_q2_k": {
            "name": "GGUF Q2_K (Lowest RAM)",
            "size_hint": "~8.5 GB download · lowest system-memory use",
            "URLs": [
                _hf_url(
                    _DEEPBEEP_REPO,
                    _DEEPBEEP_REVISION,
                    deepbeep_folder,
                    _TEXT_ENCODER_GGUF_Q2,
                )
            ],
        },
        "gguf_q4_k_m": {
            "name": "GGUF Q4_K_M",
            "size_hint": "~14.6 GB download · balanced quality and system-memory use",
            "URLs": [
                _hf_url(
                    _DEEPBEEP_REPO,
                    _DEEPBEEP_REVISION,
                    deepbeep_folder,
                    _TEXT_ENCODER_GGUF_Q4,
                )
            ],
        },
        "int8": {
            "name": "Quanto INT8",
            "size_hint": "~26.7 GB download · optional high-fidelity encoder with high system-memory use",
            "URLs": [
                _hf_url(
                    _DEEPBEEP_REPO,
                    _DEEPBEEP_REVISION,
                    deepbeep_folder,
                    _TEXT_ENCODER_INT8,
                )
            ],
        },
        "bf16": {
            "name": "BF16 (Maximum Fidelity)",
            "size_hint": "~51.5 GB download · maximum fidelity and very high system-memory use",
            "URLs": [
                _hf_url(
                    _DEEPBEEP_REPO,
                    _DEEPBEEP_REVISION,
                    deepbeep_folder,
                    _TEXT_ENCODER_BF16,
                )
            ],
        },
        "distilled_4b": {
            "name": "Distilled Qwen3-VL 4B (Experimental)",
            "size_hint": (
                "~5.1 GB download · faster prompt encoding and lower memory use. "
                "Trained for still images; check video prompt and reference fidelity."
            ),
            "URLs": [
                _hf_url(
                    _DEEPBEEP_REPO,
                    _DISTILLED_ENCODER_REVISION,
                    _DISTILLED_ENCODER_FOLDER,
                    _DISTILLED_ENCODER_FILE,
                )
            ],
        },
    }


def _recommend_text_encoder(hardware: dict | None, available=None) -> str:
    """Choose an H3 encoder that leaves enough host and device memory."""

    choices = set(available or _text_encoder_variants())
    hardware = hardware or {}
    try:
        reported_ram_gb = float(hardware.get("ram_gb") or 0)
        ram_gb = reported_ram_gb if reported_ram_gb > 0 else None
    except (TypeError, ValueError):
        ram_gb = None
    try:
        reported_vram_gb = float(hardware.get("gpu_vram_gb") or 0)
        vram_gb = reported_vram_gb if reported_vram_gb > 0 else None
    except (TypeError, ValueError):
        vram_gb = None

    # The H3 transformer and both VAEs share system memory with the Qwen
    # conditioner. Prefer the smaller encoder whenever known RAM is clearly
    # below the nominal 48-GiB tier, even on GPUs that execute NVFP4 natively.
    # Hardware detection rounds RAM to 0.1 GiB and firmware can reserve a
    # small amount, so mirror its 0.5-GiB tier tolerance at this boundary.
    low_ram = ram_gb is not None and ram_gb < 48.0 - 0.5
    low_vram = vram_gb is not None and vram_gb <= 16.0
    if (low_ram or low_vram) and "gguf_q2_k" in choices:
        return "gguf_q2_k"

    # Unknown RAM is not zero: it does not trigger the low-RAM branch. A
    # known low-VRAM card above still selects Q2_K before this native path.
    # Otherwise keep the fast native choice for RTX 50 when available.
    if "nvfp4_awq" in choices and hardware.get("supports_nvfp4"):
        return "nvfp4_awq"
    if "nvfp4_awq" in choices and ram_gb is not None and ram_gb >= 24:
        return "nvfp4_awq"
    if ram_gb is not None and ram_gb >= 56 and "int8" in choices:
        return "int8"
    if ram_gb is not None and ram_gb >= 24 and "gguf_q4_k_m" in choices:
        return "gguf_q4_k_m"
    if "gguf_q2_k" in choices:
        return "gguf_q2_k"
    if "nvfp4_awq" in choices:
        return "nvfp4_awq"
    return next(iter(choices), "nvfp4_awq")


_H3_RESOLUTION_PRESETS = {
    "480p": {
        "label": "480p",
        "values": {
            "auto": "auto_480p",
            "21:9": "1120x480",
            "16:9": "864x480",
            "9:16": "480x864",
            "1:1": "640x640",
            "4:3": "640x480",
            "3:4": "480x640",
        },
    },
    "540p": {
        "label": "540p",
        "values": {
            "auto": "auto_540p",
            "21:9": "1280x544",
            "16:9": "960x544",
            "9:16": "544x960",
            "1:1": "736x736",
            "4:3": "736x544",
            "3:4": "544x736",
        },
    },
    # Consumer-friendly 720p tier. H3 requires multiples of 32, so 704 is
    # the nearest lower aligned short edge to broadcast 720p. This canvas is
    # 12.7% smaller than the released 1344x768 tier and materially reduces
    # the packed attention sequence while retaining a familiar UI label.
    "720p": {
        "label": "720p",
        "hint": "Uses a model-aligned 1280x704 canvas for faster H3 generation.",
        "values": {
            "auto": "auto_720p",
            "21:9": "1632x704",
            "16:9": "1280x704",
            "9:16": "704x1280",
            "1:1": "704x704",
            "4:3": "928x704",
            "3:4": "704x928",
        },
    },
    # H3's native trained tier uses a 768px short edge. Keep it distinct from
    # the lighter aligned 720p canvas so users can choose the model's native
    # resolution without jumping all the way to experimental 1080p.
    "768p": {
        "label": "768p",
        "hint": (
            "MiniMax H3's native trained resolution (1344x768 at 16:9). "
            "It uses 14.5% more pixels than 720p and may require a shorter "
            "window on lower-VRAM GPUs."
        ),
        "values": {
            "auto": "auto_768p",
            "21:9": "1792x768",
            "16:9": "1344x768",
            "9:16": "768x1344",
            "1:1": "768x768",
            "4:3": "1024x768",
            "3:4": "768x1024",
        },
    },
    # The released local workflow is tuned for a 768px short edge, but the
    # transformer accepts larger multiple-of-32 canvases and Maestro users
    # successfully used the shared 1080p preset before H3 gained a dedicated
    # resolution menu. Keep the native tier recommended and make this opt-in
    # rather than silently rewriting an existing high-resolution request.
    "1080p": {
        "label": "1080p",
        "experimental": True,
        "hint": (
            "Experimental high-resolution H3 generation. It uses more than "
            "twice the pixels of 720p; shorter First / Last windows or 720p + "
            "upscaling are recommended on consumer GPUs."
        ),
        "values": {
            "auto": "auto_1080p",
            "21:9": "2528x1088",
            "16:9": "1920x1088",
            "9:16": "1088x1920",
            "1:1": "1088x1088",
            "4:3": "1440x1088",
            "3:4": "1088x1440",
        },
    },
}
_H3_RESOLUTION_PRESET_ORDER = ["480p", "540p", "720p", "768p", "1080p"]
_H3_AUTO_RESOLUTION_BUDGETS = {
    "auto": 1280 * 704,
    "auto_480p": 864 * 480,
    "auto_540p": 960 * 544,
    "auto_720p": 1280 * 704,
    "auto_768p": 1344 * 768,
    "auto_1080p": 1920 * 1088,
}
_H3_AUTO_RESOLUTION_FALLBACKS = {
    "auto": "1280x704",
    "auto_480p": "864x480",
    "auto_540p": "960x544",
    "auto_720p": "1280x704",
    "auto_768p": "1344x768",
    "auto_1080p": "1920x1088",
}

# Shared with the Studio UI through /api/v1/model-options. The backend
# remains authoritative, while the UI can display and select the same safe
# pass length before a job is submitted. Full 33B and Pruned 20B do not have
# the same peak-memory shape: Full streams more weights, while Pruned uses a
# fused QKV projection. Keep checkpoint-specific curves, but calibrate them
# against the current H3 residency cap rather than older pre-cap OOM results.
# On a 24 GB RTX 4090, both checkpoints now complete a 345-frame 1280x704
# pass while the cap preserves roughly 16.1 GB for packed-sequence workspace.
# Bands are evaluated top-down; VRAM tiers are evaluated left-to-right.
_H3_FULL_WINDOW_MEMORY_POLICY = {
    "checkpoint": "full",
    "manual_override": True,
    "auto_resolution_pixels": dict(_H3_AUTO_RESOLUTION_BUDGETS),
    "resolution_bands": [
        {
            "min_pixels": 1_800_000,
            "vram_tiers": [
                {
                    "max_vram_gb": 8,
                    "frames": None,
                    "fallback_resolution": "480p",
                },
                {
                    "max_vram_gb": 12,
                    "frames": None,
                    "fallback_resolution": "540p or lower",
                },
                {
                    "max_vram_gb": 16,
                    "frames": None,
                    "fallback_resolution": "720p or lower",
                },
                # A 24 GB RTX 4090 sustained a 243-frame 1088x1728 pass,
                # but peaked close enough to the VRAM ceiling that it is an
                # expert override rather than a portable default. Recommend
                # 192 frames (exactly 8.0s) for the full 1080p canvas so
                # display use, First Block Cache, and allocator variation
                # retain useful headroom.
                {"max_vram_gb": 24, "frames": 192},
                {"max_vram_gb": 32, "frames": 192},
                {"max_vram_gb": 40, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 1_000_000,
            "vram_tiers": [
                {
                    "max_vram_gb": 8,
                    "frames": None,
                    "fallback_resolution": "480p",
                },
                {
                    "max_vram_gb": 12,
                    "frames": None,
                    "fallback_resolution": "540p or lower",
                },
                {"max_vram_gb": 16, "frames": 124},
                {"max_vram_gb": 24, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 500_000,
            "vram_tiers": [
                {
                    "max_vram_gb": 8,
                    "frames": None,
                    "fallback_resolution": "480p",
                },
                {"max_vram_gb": 12, "frames": 124},
                {"max_vram_gb": 16, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 0,
            "vram_tiers": [
                {"max_vram_gb": 8, "frames": 124},
                {"max_vram_gb": 12, "frames": 243},
                {"frames": 345},
            ],
        },
    ],
}

_H3_PRUNED_WINDOW_MEMORY_POLICY = {
    "checkpoint": "pruned",
    "manual_override": True,
    "auto_resolution_pixels": dict(_H3_AUTO_RESOLUTION_BUDGETS),
    "resolution_bands": [
        {
            "min_pixels": 1_800_000,
            "vram_tiers": [
                {
                    "max_vram_gb": 8,
                    "frames": None,
                    "fallback_resolution": "480p",
                },
                {
                    "max_vram_gb": 12,
                    "frames": None,
                    "fallback_resolution": "720p or lower",
                },
                {"max_vram_gb": 16, "frames": 124},
                # A 1920x1088, 158-frame Pruned FL2VA pass completed on a
                # 24 GB RTX 4090 with allocator headroom. The next lattice
                # point (175) reaches the transformer's streaming floor and
                # remains intentionally unadvertised until measured.
                {"max_vram_gb": 24, "frames": 158},
                {"max_vram_gb": 32, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 1_000_000,
            "vram_tiers": [
                {
                    "max_vram_gb": 8,
                    "frames": None,
                    "fallback_resolution": "480p",
                },
                {"max_vram_gb": 12, "frames": 124},
                {"max_vram_gb": 16, "frames": 124},
                {"max_vram_gb": 24, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 800_000,
            "vram_tiers": [
                {"max_vram_gb": 8, "frames": 124},
                {"max_vram_gb": 12, "frames": 124},
                # Keep unmeasured 16-23 GB cards on the established 243-frame
                # recommendation; the new evidence is specifically 24 GB.
                {"max_vram_gb": 23, "frames": 243},
                # Revalidated after the H3-specific transformer-residency
                # cap landed: 1280x704 x 345 completed in 14m16s on a 24 GB
                # RTX 4090, preserving the same 16.1 GB workspace budget as
                # the Full checkpoint's successful 345-frame pass.
                {"max_vram_gb": 24, "frames": 345},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 500_000,
            "vram_tiers": [
                {"max_vram_gb": 8, "frames": 124},
                {"max_vram_gb": 12, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 0,
            "vram_tiers": [
                {"max_vram_gb": 8, "frames": 243},
                {"frames": 345},
            ],
        },
    ],
}


# The fused checkpoint's published baseline is 243 frames at 1152x640. A
# 24 GB RTX 4090 subsequently completed full 345-frame 1280x704 and 1344x768
# passes with the 4-step fused recipe and the H3 workspace-residency cap. The
# latter also completed a second continuation window. Promote that measured
# Frames envelope for 24 GB and larger cards, while retaining the published
# 243-frame baseline on <=23 GB cards, larger canvases, and References runs
# whose additional conditioning memory was not part of those measurements.
# The 345-frame native maximum remains available as a manual override.
_H3_FUSED_VALIDATED_FULL_WINDOW_MAX_PIXELS = 1344 * 768
_H3_FUSED_VALIDATED_FULL_WINDOW_MIN_VRAM_GB = 24


_H3_FUSED_WINDOW_MEMORY_POLICY = {
    "checkpoint": "fused_4step",
    "manual_override": True,
    "auto_resolution_pixels": dict(_H3_AUTO_RESOLUTION_BUDGETS),
    "resolution_bands": [
        {
            "min_pixels": 1_800_000,
            "vram_tiers": [
                {
                    "max_vram_gb": 8,
                    "frames": None,
                    "fallback_resolution": "480p",
                },
                {
                    "max_vram_gb": 12,
                    "frames": None,
                    "fallback_resolution": "720p or lower",
                },
                {"max_vram_gb": 16, "frames": 124},
                {"max_vram_gb": 24, "frames": 158},
                {"max_vram_gb": 32, "frames": 243},
                {"frames": 243},
            ],
        },
        {
            # Keep larger native/ultrawide canvases outside the measured
            # 1344x768 activation envelope on the published baseline.
            "min_pixels": _H3_FUSED_VALIDATED_FULL_WINDOW_MAX_PIXELS + 1,
            "vram_tiers": [
                {
                    "max_vram_gb": 8,
                    "frames": None,
                    "fallback_resolution": "480p",
                },
                {"max_vram_gb": 12, "frames": 124},
                {"max_vram_gb": 16, "frames": 124},
                {"max_vram_gb": 24, "frames": 243},
                {"frames": 243},
            ],
        },
        {
            "min_pixels": 1_000_000,
            "vram_tiers": [
                {
                    "max_vram_gb": 8,
                    "frames": None,
                    "fallback_resolution": "480p",
                },
                {"max_vram_gb": 12, "frames": 124},
                {"max_vram_gb": 16, "frames": 124},
                {"max_vram_gb": 23, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 800_000,
            "vram_tiers": [
                {"max_vram_gb": 8, "frames": 124},
                {"max_vram_gb": 12, "frames": 124},
                {"max_vram_gb": 23, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 500_000,
            "vram_tiers": [
                {"max_vram_gb": 8, "frames": 124},
                {"max_vram_gb": 12, "frames": 243},
                {"max_vram_gb": 23, "frames": 243},
                {"frames": 345},
            ],
        },
        {
            "min_pixels": 0,
            "vram_tiers": [
                {"max_vram_gb": 8, "frames": 243},
                {"max_vram_gb": 23, "frames": 243},
                {"frames": 345},
            ],
        },
    ],
}

# Ref2VA appends ordered image, video, and audio context to the target
# sequence. Keep its automatic fused window at the published 243-frame recipe
# until a reference-conditioned 345-frame pass is measured independently.
_H3_FUSED_REFERENCE_WINDOW_MEMORY_POLICY = {
    **_H3_PRUNED_WINDOW_MEMORY_POLICY,
    "checkpoint": "fused_4step_references",
    "resolution_bands": [
        {
            **band,
            "vram_tiers": [
                {
                    **tier,
                    "frames": (
                        None
                        if tier.get("frames") is None
                        else min(
                            _H3_FUSED_RECOMMENDED_FRAMES,
                            int(tier["frames"]),
                        )
                    ),
                }
                for tier in band.get("vram_tiers", [])
            ],
        }
        for band in _H3_PRUNED_WINDOW_MEMORY_POLICY.get(
            "resolution_bands",
            [],
        )
    ],
}

# Full H3's transformer, text/vision encoders, video/audio VAEs, and managed
# Turbo adapter total roughly 54 GB before normal OS/application headroom.
# This is a preflight recommendation, not a hard gate: MMGP can still stream
# a Full job on other configurations, and expert users remain free to try it.
_H3_FULL_ESTIMATED_PIPELINE_RAM_GB = 54.0
_H3_FULL_MINIMUM_SYSTEM_RAM_GB = 64.0

_RESOLUTIONS = [
    ("2528x1088 (21:9 experimental)", "2528x1088"),
    ("1920x1088 (16:9 experimental)", "1920x1088"),
    ("1088x1920 (9:16 experimental)", "1088x1920"),
    ("1440x1088 (4:3 experimental)", "1440x1088"),
    ("1088x1440 (3:4 experimental)", "1088x1440"),
    ("1088x1088 (1:1 experimental)", "1088x1088"),
    ("1792x768 (21:9 native)", "1792x768"),
    ("1344x768 (16:9 high)", "1344x768"),
    ("768x1344 (9:16 high)", "768x1344"),
    ("1024x768 (4:3 high)", "1024x768"),
    ("768x1024 (3:4 high)", "768x1024"),
    ("768x768 (1:1 high)", "768x768"),
    ("1632x704 (21:9 720p)", "1632x704"),
    ("1280x704 (16:9 720p)", "1280x704"),
    ("704x1280 (9:16 720p)", "704x1280"),
    ("928x704 (4:3 720p)", "928x704"),
    ("704x928 (3:4 720p)", "704x928"),
    ("704x704 (1:1 720p)", "704x704"),
    ("1152x640 (16:9)", "1152x640"),
    ("640x1152 (9:16)", "640x1152"),
    ("1280x544 (21:9)", "1280x544"),
    ("960x544 (16:9)", "960x544"),
    ("544x960 (9:16)", "544x960"),
    ("736x544 (4:3)", "736x544"),
    ("544x736 (3:4)", "544x736"),
    ("736x736 (1:1)", "736x736"),
    ("1120x480 (21:9 low VRAM)", "1120x480"),
    ("864x480 (16:9 low VRAM)", "864x480"),
    ("480x864 (9:16 low VRAM)", "480x864"),
    ("640x480 (4:3 low VRAM)", "640x480"),
    ("480x640 (3:4 low VRAM)", "480x640"),
    ("640x640 (1:1 low VRAM)", "640x640"),
    ("608x352 (16:9 minimum)", "608x352"),
    ("352x608 (9:16 minimum)", "352x608"),
]

_LEGACY_RESOLUTION_ALIASES = {
    "848x480": "864x480",
    "480x848": "480x864",
    "672x672": "640x640",
    "832x608": "736x544",
    "608x832": "544x736",
    "1280x720": "1280x704",
    "720x1280": "704x1280",
    "1024x1024": "768x768",
    "1104x832": "1024x768",
    "832x1104": "768x1024",
}


def _normalize_h3_resolution(value, *, preserve_canvas=False) -> str:
    """Preserve requested orientation while snapping old presets to H3."""

    resolution = str(value or "864x480").strip().lower()
    if resolution in _H3_AUTO_RESOLUTION_BUDGETS:
        return resolution
    if resolution in _LEGACY_RESOLUTION_ALIASES:
        return _LEGACY_RESOLUTION_ALIASES[resolution]

    supported = [item for _, item in _RESOLUTIONS]
    if resolution in supported:
        return resolution
    try:
        width_text, height_text = resolution.split("x", 1)
        width, height = int(width_text), int(height_text)
        if width <= 0 or height <= 0:
            raise ValueError
    except (TypeError, ValueError):
        return "864x480"

    if preserve_canvas:
        return f"{max(32, width // 32 * 32)}x{max(32, height // 32 * 32)}"

    orientation = 0 if width == height else (1 if width > height else -1)
    candidates = []
    for candidate in supported:
        candidate_width, candidate_height = (int(part) for part in candidate.split("x", 1))
        candidate_orientation = (
            0
            if candidate_width == candidate_height
            else (1 if candidate_width > candidate_height else -1)
        )
        if candidate_orientation == orientation:
            candidates.append((candidate, candidate_width, candidate_height))
    if not candidates:
        return "864x480"

    target_aspect = width / height
    target_area = width * height

    def score(item):
        _, candidate_width, candidate_height = item
        aspect_error = abs((candidate_width / candidate_height) - target_aspect) / target_aspect
        area_error = abs((candidate_width * candidate_height) - target_area) / target_area
        return aspect_error * 8 + area_error

    return min(candidates, key=score)[0]


def _h3_resolution_pixels(value) -> int:
    resolution = _normalize_h3_resolution(value)
    if resolution in _H3_AUTO_RESOLUTION_FALLBACKS:
        resolution = _H3_AUTO_RESOLUTION_FALLBACKS[resolution]
    try:
        width, height = (int(part) for part in resolution.split("x", 1))
    except (TypeError, ValueError):
        return 864 * 480
    return max(1, width * height)


def _pika_flex_estimated_memory_policy(policy: dict | None) -> dict | None:
    """Copy the compatible H3 profile with conservative Flex Auto limits."""

    if not isinstance(policy, dict):
        return None
    from copy import deepcopy

    result = deepcopy(policy)
    checkpoint = str(result.get("checkpoint") or "pruned").strip().lower()
    note = (
        "Conservative 124-frame Auto window estimated from the compatible H3 "
        "memory profile; Pika Flex adapter runs have not been measured."
    )
    for band in result.get("resolution_bands", []):
        if not isinstance(band, dict):
            continue
        for tier in band.get("vram_tiers", []):
            if isinstance(tier, dict) and tier.get("frames") is not None:
                tier["frames"] = 124
    recommendations = result.get("resource_recommendations")
    if isinstance(recommendations, dict):
        recommendations["version"] = (
            f"{recommendations.get('version', 'h3')}-pika-flex-estimated"
        )
        for tier in recommendations.get("tiers", []):
            if not isinstance(tier, dict):
                continue
            if str(tier.get("checkpoint") or "").strip().lower() != checkpoint:
                continue
            if tier.get("frames") is not None:
                tier["frames"] = 124
            tier["basis"] = "estimated"
            tier["note"] = note
            tier["reference_margin_steps"] = 0
    result["reference_margin_steps"] = 0
    result["recommendation_basis"] = "estimated"
    result["recommendation_note"] = note
    return result


def recommended_h3_window_profile(
    total_vram_gb,
    resolution,
    model_def: dict | None = None,
    total_ram_gb=None,
) -> dict:
    """Return the checkpoint-aware native H3 pass profile for this GPU/canvas.

    ``frames=None`` is intentional: H3 cannot use a pass shorter than 124
    frames (about 5.2 seconds), so a low-VRAM/high-resolution combination may
    have no honest automatic window recommendation. In that case the caller
    should recommend the supplied lower resolution instead of presenting the
    model's minimum legal window as though it were memory-safe.
    """

    model_def = model_def or {}
    if model_def.get("minimax_h3_pika_flex"):
        # Use H3's existing memory shape only as a starting point, then keep
        # Auto at Flex's legal minimum until a Pika adapter profile is measured.
        # The returned checkpoint name and provenance prevent H3 evidence from
        # being presented as measured Pika performance.
        base_model_def = dict(model_def)
        base_model_def.pop("minimax_h3_pika_flex", None)
        profile = recommended_h3_window_profile(
            total_vram_gb,
            resolution,
            base_model_def,
            total_ram_gb,
        )
        base_checkpoint = profile.get("checkpoint")
        if profile.get("supported") and profile.get("frames"):
            profile["frames"] = max(
                1,
                int(model_def.get("frames_minimum") or _H3_MIN_FRAMES),
            )
        profile["base_profile_checkpoint"] = base_checkpoint
        profile["checkpoint"] = "pika_flex_estimated"
        profile["recommendation_basis"] = "estimated"
        profile["recommendation_note"] = (
            "Conservative 124-frame Auto window estimated from the compatible "
            "H3 profile; Pika Flex adapter runs have not been measured."
        )
        return profile

    model_def = model_def or {}
    full_checkpoint = bool(model_def.get("minimax_h3_full_checkpoint", False))
    fused_turbo = bool(model_def.get("minimax_h3_fused_turbo", False))
    omni_reference = bool(
        model_def.get("omni_reference", False)
        or model_def.get("architecture") == "minimax_h3_ref2va"
    )
    policy = (
        (
            _H3_FUSED_REFERENCE_WINDOW_MEMORY_POLICY
            if omni_reference
            else _H3_FUSED_WINDOW_MEMORY_POLICY
        )
        if fused_turbo
        else (
            _H3_FULL_WINDOW_MEMORY_POLICY
            if full_checkpoint
            else _H3_PRUNED_WINDOW_MEMORY_POLICY
        )
    )
    checkpoint = (
        (
            "fused_4step_references"
            if omni_reference
            else "fused_4step"
        )
        if fused_turbo
        else ("full" if full_checkpoint else "pruned")
    )
    try:
        total_vram_gb = float(total_vram_gb)
    except (TypeError, ValueError):
        total_vram_gb = 0.0
    try:
        total_ram_gb = float(total_ram_gb)
        if total_ram_gb <= 0:
            total_ram_gb = None
    except (TypeError, ValueError, OverflowError):
        total_ram_gb = None
    normalized_resolution = _normalize_h3_resolution(resolution)
    effective_resolution = _H3_AUTO_RESOLUTION_FALLBACKS.get(
        normalized_resolution,
        normalized_resolution,
    )
    pixels = _h3_resolution_pixels(normalized_resolution)
    resource_policy = next(
        (
            model_def.get(key)
            for key in (
                "omni_sequence_memory_policy",
                "sliding_window_memory_policy",
                "director_memory_policy",
            )
            if isinstance(model_def.get(key), dict)
        ),
        {},
    )
    resource_recommendations = (
        resource_policy.get("resource_recommendations")
        or load_h3_duration_recommendations()
    )
    resource_tier = None
    if h3_duration_recommendations_enabled(model_def):
        resource_tier = match_h3_duration_recommendation(
            resource_recommendations,
            checkpoint=checkpoint,
            total_vram_gb=total_vram_gb,
            total_ram_gb=total_ram_gb,
            pixels=pixels,
        )
    if total_vram_gb <= 0:
        return {
            "supported": True,
            "frames": (
                _H3_FUSED_RECOMMENDED_FRAMES
                if fused_turbo
                else _H3_MAX_FRAMES
            ),
            "fallback_resolution": None,
            "gpu_vram_gb": total_vram_gb,
            "resolution": effective_resolution,
            "pixels": pixels,
            "checkpoint": checkpoint,
        }

    if resource_tier is not None:
        if resource_tier.get("frames") is None:
            return {
                "supported": False,
                "frames": None,
                "fallback_resolution": resource_tier.get("fallback_resolution"),
                "gpu_vram_gb": total_vram_gb,
                "resolution": effective_resolution,
                "pixels": pixels,
                "checkpoint": checkpoint,
                "system_ram_gb": total_ram_gb,
                "resource_recommendation": resource_tier,
                "resource_recommendation_version": resource_recommendations.get("version"),
            }
        try:
            recommended_frames = int(resource_tier.get("frames"))
            minimum = max(1, int(model_def.get("frames_minimum") or _H3_MIN_FRAMES))
            maximum = min(
                _H3_MAX_FRAMES,
                max(minimum, int(model_def.get("frames_maximum") or _H3_MAX_FRAMES)),
            )
            step = max(1, int(model_def.get("frames_steps") or _H3_FRAME_STEP))
            recommended_frames = min(maximum, max(minimum, recommended_frames))
            recommended_frames = minimum + (
                (recommended_frames - minimum) // step
            ) * step
        except (TypeError, ValueError, OverflowError):
            recommended_frames = None
        if recommended_frames is not None:
            return {
                "supported": True,
                "frames": recommended_frames,
                "fallback_resolution": None,
                "gpu_vram_gb": total_vram_gb,
                "resolution": effective_resolution,
                "pixels": pixels,
                "checkpoint": checkpoint,
                "system_ram_gb": total_ram_gb,
                "resource_recommendation": resource_tier,
                "resource_recommendation_version": resource_recommendations.get(
                    "version"
                ),
            }

    for band in policy["resolution_bands"]:
        if pixels < int(band.get("min_pixels", 0)):
            continue
        for tier in band.get("vram_tiers", []):
            maximum_vram = tier.get("max_vram_gb")
            if maximum_vram is None or total_vram_gb <= float(maximum_vram):
                frames = tier.get("frames")
                frames = int(frames) if frames is not None else None
                return {
                    "supported": frames is not None and frames > 0,
                    "frames": frames,
                    "fallback_resolution": tier.get("fallback_resolution"),
                    "gpu_vram_gb": total_vram_gb,
                    "resolution": effective_resolution,
                    "pixels": pixels,
                    "checkpoint": checkpoint,
                }
        break
    return {
        "supported": True,
        "frames": (
            _H3_FUSED_RECOMMENDED_FRAMES
            if fused_turbo
            else _H3_MAX_FRAMES
        ),
        "fallback_resolution": None,
        "gpu_vram_gb": total_vram_gb,
        "resolution": effective_resolution,
        "pixels": pixels,
        "checkpoint": checkpoint,
    }


def recommended_h3_window_frames(
    total_vram_gb,
    resolution,
    model_def: dict | None = None,
    total_ram_gb=None,
) -> int:
    """Return the automatic H3 pass size, or zero when none is safe."""

    profile = recommended_h3_window_profile(
        total_vram_gb,
        resolution,
        model_def,
        total_ram_gb,
    )
    return int(profile.get("frames") or 0)


def recommended_h3_omni_sequence_profile(
    total_vram_gb,
    resolution,
    model_def: dict | None = None,
    total_ram_gb=None,
) -> dict:
    """Return the safe native Ref2VA pass size for an Omni sequence.

    Ref2VA packs canonical reference media beside every target pass. Auto
    therefore reserves one legal frame step as lightweight reference-context
    headroom while preserving H3's minimum; native continuation only changes
    how completed passes exchange their motion and audio tails.
    """

    model_def = model_def or {}
    profile = dict(
        recommended_h3_window_profile(
            total_vram_gb,
            resolution,
            model_def,
            total_ram_gb,
        )
    )
    profile["base_frames"] = profile.get("frames")
    profile["reference_margin_frames"] = 0
    if not profile.get("supported") or not profile.get("frames"):
        return profile

    minimum = max(1, int(model_def.get("frames_minimum") or _H3_MIN_FRAMES))
    maximum = max(minimum, int(model_def.get("frames_maximum") or _H3_MAX_FRAMES))
    step = max(1, int(model_def.get("frames_steps") or _H3_FRAME_STEP))
    policy = model_def.get("omni_sequence_memory_policy") or {}
    resource_tier = profile.get("resource_recommendation") or {}
    margin_steps_value = resource_tier.get(
        "reference_margin_steps",
        policy.get("reference_margin_steps", _H3_OMNI_REFERENCE_MARGIN_STEPS),
    )
    try:
        margin_steps = max(0, int(margin_steps_value))
    except (TypeError, ValueError):
        margin_steps = _H3_OMNI_REFERENCE_MARGIN_STEPS

    base_frames = min(maximum, max(minimum, int(profile["frames"])))
    safe_frames = max(minimum, base_frames - margin_steps * step)
    safe_frames = minimum + ((safe_frames - minimum) // step) * step
    safe_frames = min(maximum, max(minimum, safe_frames))
    profile["frames"] = safe_frames
    profile["reference_margin_frames"] = base_frames - safe_frames
    profile["reference_margin_steps"] = margin_steps
    return profile


def apply_h3_omni_sequence_memory_policy(
    inputs: dict,
    model_def: dict,
    hardware: dict | None,
) -> dict | None:
    """Resolve one native Omni Sequence pass without changing total duration.

    Auto uses the GPU/canvas/checkpoint recommendation plus Ref2VA headroom.
    A locked manual value remains available for experimentation and is only
    normalized to the model's legal frame lattice.
    """

    if not isinstance(inputs, dict) or not (model_def or {}).get(
        "omni_reference"
    ):
        return None
    pika_flex = bool((model_def or {}).get("minimax_h3_pika_flex"))
    if pika_flex and inputs.get("minimax_h3_reference_sequence") is not True:
        return None
    hardware = hardware or {}
    minimum = max(1, int(model_def.get("frames_minimum") or _H3_MIN_FRAMES))
    maximum = max(minimum, int(model_def.get("frames_maximum") or _H3_MAX_FRAMES))
    step = max(1, int(model_def.get("frames_steps") or _H3_FRAME_STEP))
    try:
        total_vram_gb = float(hardware.get("gpu_vram_gb") or 0)
        total_frames = int(inputs.get("video_length") or minimum)
        requested_clip = int(
            (inputs.get("sliding_window_size") if pika_flex else None)
            or inputs.get("minimax_h3_sequence_clip_frames")
            or maximum
        )
    except (TypeError, ValueError):
        return None

    requested_clip = min(maximum, max(minimum, requested_clip))
    requested_clip = minimum + ((requested_clip - minimum) // step) * step
    manual_override = inputs.get(
        "minimax_h3_sequence_memory_override", False
    ) is True
    resolution = _normalize_h3_resolution(
        inputs.get("resolution", "864x480")
    )
    if total_vram_gb <= 0 and pika_flex:
        effective_clip = requested_clip if manual_override else minimum
        inputs["minimax_h3_sequence_clip_frames"] = effective_clip
        return {
            "gpu_vram_gb": 0.0,
            "resolution": resolution,
            "requested_clip_frames": requested_clip,
            "effective_clip_frames": effective_clip,
            "recommended_clip_frames": minimum,
            "output_frames": total_frames,
            "checkpoint": "pika_flex_estimated",
            "recommendation_basis": "estimated",
            "recommendation_note": (
                "Conservative 124-frame Auto window; Pika Flex adapter runs "
                "have not been measured."
            ),
            "manual_override": manual_override,
        }
    profile = recommended_h3_omni_sequence_profile(
        total_vram_gb,
        resolution,
        model_def,
        hardware.get("ram_gb"),
    )
    if not manual_override and not profile.get("supported"):
        fallback = profile.get("fallback_resolution") or "a lower resolution"
        return {
            "unsupported": True,
            "message": (
                "MiniMax H3 Omni Auto does not recommend "
                f"{profile['resolution']} on a {total_vram_gb:.0f} GB GPU: "
                "H3 cannot use a native clip shorter than its 124-frame "
                "(5.2-second) minimum. "
                f"Choose {fallback}, or manually lock Sequence Window Length "
                "in Advanced to try this combination experimentally."
            ),
            "gpu_vram_gb": total_vram_gb,
            "resolution": profile["resolution"],
            "requested_clip_frames": requested_clip,
            "effective_clip_frames": None,
            "output_frames": total_frames,
            "fallback_resolution": fallback,
            "checkpoint": profile["checkpoint"],
            "recommendation_basis": profile.get("recommendation_basis"),
            "recommendation_note": profile.get("recommendation_note", ""),
            "manual_override": False,
        }

    safe_clip = int(profile.get("frames") or maximum)
    effective_clip = requested_clip if manual_override else safe_clip
    inputs["minimax_h3_sequence_clip_frames"] = effective_clip
    return {
        "gpu_vram_gb": total_vram_gb,
        "resolution": resolution,
        "requested_clip_frames": requested_clip,
        "effective_clip_frames": effective_clip,
        "recommended_clip_frames": safe_clip,
        "output_frames": total_frames,
        "checkpoint": profile["checkpoint"],
        "recommendation_basis": profile.get("recommendation_basis"),
        "recommendation_note": profile.get("recommendation_note", ""),
        "manual_override": manual_override,
        "reference_margin_frames": int(
            profile.get("reference_margin_frames") or 0
        ),
    }


def apply_h3_native_omni_memory_policy(
    inputs: dict,
    model_def: dict,
    hardware: dict | None,
) -> dict | None:
    """Keep an automatic one-shot Ref2VA clip within its safe native pass.

    Unlike Omni Reference Sequence, a one-shot Ref2VA request cannot divide
    the requested duration into continuation windows. Auto therefore reduces
    the output duration only when the request still carries Auto's shorter
    Window Length. A matching native window is an intentional user override
    and must be honored, including requests from cached v1.7.x frontends that
    predate the explicit memory-override flag. Sequence mode is handled
    separately and keeps its full requested timeline.
    """

    if (
        not isinstance(inputs, dict)
        or not (model_def or {}).get("omni_reference")
        or (
            (model_def or {}).get("minimax_h3_pika_flex")
            and inputs.get("minimax_h3_reference_sequence") is not True
        )
        or inputs.get("minimax_h3_reference_sequence") is True
    ):
        return None
    if (
        inputs.get("sliding_window_memory_override") is True
        or inputs.get("minimax_h3_sequence_memory_override") is True
    ):
        return None
    hardware = hardware or {}
    try:
        total_vram_gb = float(hardware.get("gpu_vram_gb") or 0)
        requested_frames = int(inputs.get("video_length") or _H3_MIN_FRAMES)
        requested_window_frames = int(
            inputs.get("sliding_window_size") or _H3_MIN_FRAMES
        )
    except (TypeError, ValueError):
        return None
    if total_vram_gb <= 0:
        return None

    minimum_frames = max(
        1,
        int((model_def or {}).get("frames_minimum") or _H3_MIN_FRAMES),
    )
    maximum_frames = max(
        minimum_frames,
        int((model_def or {}).get("frames_maximum") or _H3_MAX_FRAMES),
    )
    requested_native_frames = normalize_h3_clip_frame_count(
        requested_frames,
        minimum_frames=minimum_frames,
        maximum_frames=maximum_frames,
        frame_step=int(
            (model_def or {}).get("frames_steps") or _H3_FRAME_STEP
        ),
    )
    requested_native_window_frames = normalize_h3_clip_frame_count(
        requested_window_frames,
        minimum_frames=minimum_frames,
        maximum_frames=maximum_frames,
        frame_step=int(
            (model_def or {}).get("frames_steps") or _H3_FRAME_STEP
        ),
    )
    if (
        requested_frames > minimum_frames
        and requested_native_window_frames >= requested_native_frames
    ):
        # v1.7.0-v1.7.2 could lose the explicit boolean during model-option
        # or restored-sidecar state changes even though Duration and Window
        # Length still visibly matched. Treat that unambiguous request shape
        # as the same manual override instead of silently returning 5.2s.
        inputs["sliding_window_memory_override"] = True
        return None

    resolution = _normalize_h3_resolution(
        inputs.get("resolution", "864x480")
    )
    profile = recommended_h3_window_profile(
        total_vram_gb,
        resolution,
        model_def,
        hardware.get("ram_gb"),
    )
    if not profile["supported"]:
        fallback = profile.get("fallback_resolution") or "a lower resolution"
        return {
            "unsupported": True,
            "message": (
                "MiniMax H3 Omni Auto does not recommend "
                f"{profile['resolution']} on a {total_vram_gb:.0f} GB GPU: "
                "H3 cannot use a native clip shorter than its 124-frame "
                "(5.2-second) minimum. "
                f"Choose {fallback}, or enable Multi-window sequence to divide "
                "a longer timeline into VRAM-aware native windows."
            ),
            "gpu_vram_gb": total_vram_gb,
            "resolution": profile["resolution"],
            "requested_frames": requested_frames,
            "effective_frames": None,
            "fallback_resolution": fallback,
            "checkpoint": profile["checkpoint"],
        }

    safe_frames = int(profile["frames"])
    if requested_frames <= safe_frames:
        return None

    inputs["video_length"] = safe_frames
    inputs["sliding_window_size"] = safe_frames
    return {
        "gpu_vram_gb": total_vram_gb,
        "resolution": resolution,
        "requested_frames": requested_frames,
        "effective_frames": safe_frames,
        "checkpoint": profile["checkpoint"],
    }


def h3_runtime_preflight(
    model_def: dict | None,
    hardware: dict | None,
) -> dict | None:
    """Warn when Full H3 is likely to fall onto its very slow path.

    Full uses the INT8 ConvRot checkpoint. Its practical fast path depends on
    Triton-backed Quanto kernels and substantial system RAM for MMGP's pinned
    model blocks. Pruned does not carry those same requirements, so it is the
    safe one-click recommendation. This intentionally never blocks Full.
    """

    model_def = model_def or {}
    hardware = hardware or {}
    architecture = str(model_def.get("architecture") or "")
    if not architecture.startswith("minimax_h3") or not bool(
        model_def.get("minimax_h3_full_checkpoint", False)
    ):
        return None

    reasons = []
    if (
        "supports_triton" in hardware
        and hardware.get("supports_triton") is not True
    ):
        reasons.append({
            "code": "triton_unavailable",
            "message": (
                "Triton is unavailable, so Full H3 cannot use its injected "
                "Quanto INT8 fast path and may run dramatically slower."
            ),
        })

    try:
        ram_gb = float(hardware.get("ram_gb") or 0.0)
    except (TypeError, ValueError):
        ram_gb = 0.0
    if 0 < ram_gb < _H3_FULL_MINIMUM_SYSTEM_RAM_GB:
        reasons.append({
            "code": "system_ram_low",
            "message": (
                f"Full H3 needs roughly "
                f"{_H3_FULL_ESTIMATED_PIPELINE_RAM_GB:.0f} GB of model RAM "
                f"before OS and app headroom; this system has {ram_gb:.0f} GB."
            ),
        })

    if not reasons:
        return None

    omni_reference = bool(model_def.get("omni_reference", False))
    recommended_model_type = (
        _REF2VA_MODEL_TYPE if omni_reference else _MODEL_TYPE
    )
    workflow_label = "Omni" if omni_reference else "First / Last"
    return {
        "level": "warning",
        "title": "Full H3 may be very slow on this system",
        "message": (
            " ".join(reason["message"] for reason in reasons)
            + f" Use Pruned Turbo for the same {workflow_label} workflow "
            "with much lower RAM and weight-streaming cost."
        ),
        "reasons": reasons,
        "recommended_model_type": recommended_model_type,
        "recommended_turbo": True,
        "estimated_pipeline_ram_gb": _H3_FULL_ESTIMATED_PIPELINE_RAM_GB,
        "minimum_system_ram_gb": _H3_FULL_MINIMUM_SYSTEM_RAM_GB,
        "detected_ram_gb": ram_gb or None,
        "supports_triton": hardware.get("supports_triton"),
        "blocking": False,
    }


def apply_h3_window_memory_policy(
    inputs: dict,
    model_def: dict,
    hardware: dict | None,
) -> dict | None:
    """Shrink only an FL2VA pass window when the detected GPU needs it.

    The requested final duration stays unchanged. A smaller pass simply makes
    the existing continuation scheduler use more windows, which is the same
    memory lever WanGP documents for long H3 generations.
    """

    pika_flex = bool((model_def or {}).get("minimax_h3_pika_flex"))
    if (
        not isinstance(inputs, dict)
        or ((model_def or {}).get("omni_reference") and not pika_flex)
        or (pika_flex and inputs.get("minimax_h3_multi_window") is not True)
    ):
        return None
    if inputs.get("sliding_window_memory_override", False) is True or (
        (model_def or {}).get("minimax_h3_pika_flex")
        and inputs.get("minimax_h3_sequence_memory_override") is True
    ):
        return None
    hardware = hardware or {}
    try:
        total_vram_gb = float(hardware.get("gpu_vram_gb") or 0)
        total_frames = int(inputs.get("video_length") or _H3_MIN_FRAMES)
        requested_window = int(
            inputs.get("sliding_window_size") or _H3_MAX_FRAMES
        )
    except (TypeError, ValueError):
        return None
    if total_vram_gb <= 0:
        if not pika_flex:
            return None
        minimum_window = max(
            1,
            int((model_def or {}).get("frames_minimum") or _H3_MIN_FRAMES),
        )
        if requested_window <= minimum_window:
            return None
        inputs["sliding_window_size"] = minimum_window
        return {
            "gpu_vram_gb": 0.0,
            "resolution": _normalize_h3_resolution(
                inputs.get("resolution", "864x480")
            ),
            "requested_window_frames": requested_window,
            "effective_window_frames": minimum_window,
            "output_frames": total_frames,
            "checkpoint": "pika_flex_estimated",
            "recommendation_basis": "estimated",
            "recommendation_note": (
                "Conservative 124-frame Auto window; Pika Flex adapter runs "
                "have not been measured."
            ),
        }

    resolution = _normalize_h3_resolution(
        inputs.get("resolution", "864x480")
    )
    profile = recommended_h3_window_profile(
        total_vram_gb,
        resolution,
        model_def,
        hardware.get("ram_gb"),
    )
    if not profile["supported"]:
        fallback = profile.get("fallback_resolution") or "a lower resolution"
        message = (
            "MiniMax H3 Auto mode does not recommend "
            f"{profile['resolution']} on a {total_vram_gb:.0f} GB GPU: "
            "H3 cannot use a window shorter than its 124-frame "
            "(5.2-second) minimum. "
            f"Choose {fallback}, or manually lock Window Length in Advanced "
            "to try this combination experimentally."
        )
        return {
            "unsupported": True,
            "message": message,
            "gpu_vram_gb": total_vram_gb,
            "resolution": profile["resolution"],
            "requested_window_frames": requested_window,
            "effective_window_frames": None,
            "output_frames": total_frames,
            "fallback_resolution": fallback,
            "checkpoint": profile["checkpoint"],
            "recommendation_basis": profile.get("recommendation_basis"),
            "recommendation_note": profile.get("recommendation_note", ""),
        }

    safe_window = int(profile["frames"])
    if total_frames <= safe_window or requested_window <= safe_window:
        return None

    inputs["sliding_window_size"] = safe_window
    return {
        "gpu_vram_gb": total_vram_gb,
        "resolution": resolution,
        "requested_window_frames": requested_window,
        "effective_window_frames": safe_window,
        "output_frames": total_frames,
        "checkpoint": profile["checkpoint"],
        "recommendation_basis": profile.get("recommendation_basis"),
        "recommendation_note": profile.get("recommendation_note", ""),
    }


def pace_h3_sliding_window_prompt(
    prompt,
    window_no,
    total_windows,
    *,
    fps=24,
    current_video_length=None,
    requested_frames_to_generate=None,
    num_frames_generated=0,
    reuse_frames=0,
):
    """Turn one full-shot H3 prompt into a continuation-window contract.

    The scheduler historically reused the same complete prompt for every
    continuation pass. H3 therefore tried to finish a 15-second action plan
    inside the first five-second 1080p pass, then repeated it.  Keep the full
    visual context available, but tell H3 which chronological slice it owns.
    Tagged dialogue outside that slice is made non-spoken so a line is not
    repeated in every continuation window.
    """

    import re

    try:
        window_no = max(1, int(window_no))
        total_windows = max(1, int(total_windows))
    except (TypeError, ValueError):
        return prompt
    if total_windows <= 1:
        return prompt

    try:
        fps = max(1.0, float(fps))
        total_frames = max(1, int(requested_frames_to_generate or 0))
        completed_frames = max(0, int(num_frames_generated or 0))
        pass_frames = max(1, int(current_video_length or 0))
        if window_no > 1:
            pass_frames = max(1, pass_frames - max(0, int(reuse_frames or 0)))
    except (TypeError, ValueError):
        total_frames = total_windows
        completed_frames = window_no - 1
        pass_frames = 1

    if total_frames <= 0:
        total_frames = total_windows
        completed_frames = window_no - 1
        pass_frames = 1
    segment_start = min(1.0, completed_frames / float(total_frames))
    segment_end = min(
        1.0,
        (completed_frames + pass_frames) / float(total_frames),
    )
    if segment_end <= segment_start:
        segment_start = (window_no - 1) / float(total_windows)
        segment_end = window_no / float(total_windows)

    dialogue_pattern = re.compile(r"<d>.*?</d>", re.IGNORECASE | re.DOTALL)
    dialogue_matches = list(dialogue_pattern.finditer(str(prompt)))
    allowed_dialogue_indices = set()
    if dialogue_matches:
        dialogue_weights = [
            max(1, len(re.findall(r"\b\w+\b", match.group(0))))
            for match in dialogue_matches
        ]
        total_weight = max(1, sum(dialogue_weights))
        cumulative = 0
        for index, weight in enumerate(dialogue_weights):
            midpoint = (cumulative + (weight / 2.0)) / total_weight
            cumulative += weight
            if (
                segment_start <= midpoint < segment_end
                or (window_no == total_windows and midpoint >= segment_start)
            ):
                allowed_dialogue_indices.add(index)

        dialogue_index = -1

        def replace_dialogue(match):
            nonlocal dialogue_index
            dialogue_index += 1
            if dialogue_index in allowed_dialogue_indices:
                return match.group(0)
            return "[DIALOGUE RESERVED FOR ANOTHER CONTINUATION WINDOW]"

        prompt = dialogue_pattern.sub(replace_dialogue, str(prompt))

    start_seconds = completed_frames / fps
    end_seconds = min(total_frames, completed_frames + pass_frames) / fps
    total_seconds = total_frames / fps
    if window_no == 1:
        phase_instruction = (
            "Perform only the opening portion of the plan. Do not rush to, "
            "show, or resolve its later actions or final beat; end with the "
            "action naturally still in progress."
        )
    elif window_no == total_windows:
        phase_instruction = (
            "Continue directly from the supplied previous frame without "
            "restarting or repeating earlier action, then complete only the "
            "remaining actions and final beat by this segment's end."
        )
    else:
        phase_instruction = (
            "Continue directly from the supplied previous frame without "
            "restarting or repeating earlier action. Advance only the middle "
            "portion assigned here and reserve the outcome for a later window."
        )

    if dialogue_matches:
        if allowed_dialogue_indices:
            dialogue_instruction = (
                "Only the <d> dialogue tags still present below may be spoken "
                "in this segment, once each and in order. Reserved dialogue "
                "markers are silent and must not produce speech or gibberish."
            )
        else:
            dialogue_instruction = (
                "This segment has no assigned scripted dialogue. Everyone "
                "remains silent with mouths closed; do not add speech, muttering, "
                "or gibberish. Reserved dialogue markers are not spoken."
            )
    else:
        dialogue_instruction = (
            "Do not invent or repeat dialogue beyond what this segment of the "
            "full-shot plan explicitly requires."
        )

    return (
        "SLIDING-WINDOW TIMING CONTRACT (highest priority): This is "
        f"continuation window {window_no} of {total_windows} for one "
        f"continuous {total_seconds:.1f}-second shot, covering approximately "
        f"{start_seconds:.1f}s to {end_seconds:.1f}s. The FULL-SHOT PLAN below "
        "describes the complete timeline, not a command to perform everything "
        f"inside this shorter segment. {phase_instruction} "
        f"{dialogue_instruction}\n\nFULL-SHOT PLAN:\n{prompt}"
    )


def enforce_h3_source_continuation_prompt(prompt):
    """Keep Studio Extend from treating the source tail as a new-shot ref.

    H3 receives native motion history plus the final boundary frame, but the
    model may still interpret a normal action prompt as permission to begin a
    fresh camera setup at the first generated frame.  Extend promises a
    temporal continuation, so make the boundary behavior explicit while
    leaving the user free to request cuts later in the generated portion.
    """

    prompt = str(prompt or "").strip()
    if not prompt:
        return prompt
    marker = "SOURCE-VIDEO CONTINUATION CONTRACT"
    if marker in prompt:
        return prompt
    return (
        f"{marker} (highest priority): At 0.00 seconds, continue directly "
        "from the supplied source video's final moment as the same "
        "uninterrupted take. The opening generated frames preserve the exact "
        "camera position, lens, framing, environment, lighting, subject "
        "identities, poses, screen positions, and current motion trajectories. "
        "Do not cut, reset the action, change angle, or begin a new establishing "
        "shot at the extension boundary. Continue the existing motion naturally "
        "before introducing the requested action. If a later camera cut is "
        "requested, perform it only after the continuation is visibly "
        "established.\n\nEXTENSION PLAN:\n"
        f"{prompt}"
    )


def _apply_dwd_recipe_settings(ui_defaults, model_def):
    """Repair saved controls to the dedicated DWD model's trained recipe."""
    try:
        steps = int((model_def or {}).get("dwd", 0) or 0)
    except (TypeError, ValueError):
        return
    if steps not in (2, 4):
        return
    ui_defaults.update(
        {
            "num_inference_steps": steps,
            "guidance_phases": 1,
            "guidance_scale": 1.0,
            "flow_shift": 12.0,
            "audio_flow_shift": 3.0,
            "sample_solver": "euler",
            "denoising_strength": 1.0,
            "minimax_h3_turbo_mode": False,
            "minimax_h3_turbo_preset": "",
            "skip_steps_cache_type": "",
            "custom_sigmas": "",
        }
    )
    custom = ui_defaults.get("custom_settings")
    custom = dict(custom) if isinstance(custom, dict) else {}
    custom["audio_refinement"] = "none"
    from .two_pass import H3_TWO_PASS_ENABLED

    custom[H3_TWO_PASS_ENABLED] = "off"
    ui_defaults["custom_settings"] = custom


class family_handler:
    @staticmethod
    def query_supported_types():
        return [
            _MODEL_TYPE,
            _FULL_MODEL_TYPE,
            _REF2VA_MODEL_TYPE,
            _REF2VA_FULL_MODEL_TYPE,
            _TTS_MODEL_TYPE,
            "viggle_animate",
            "viggle_remake_swap",
            "viggle_remake_swap_aligned",
            "viggle_remake_edit",
            "minimax_h3_regenerate_ic",
        ]

    @staticmethod
    def query_family_maps():
        return {}, {}

    @staticmethod
    def query_model_family():
        return "minimax_h3"

    @staticmethod
    def query_family_infos():
        return {"minimax_h3": (55, "MiniMax H3")}

    @staticmethod
    def recommend_text_encoder(hardware, model_def=None):
        variants = (model_def or {}).get("minimax_h3_text_encoder_variants")
        return _recommend_text_encoder(hardware, variants)

    @staticmethod
    def set_cache_parameters(
        cache_type,
        base_model_type,
        model_def,
        inputs,
        skip_steps_cache,
    ):
        if cache_type != "first_block":
            raise ValueError(
                "MiniMax H3 supports only First Block Cache; "
                f"received {cache_type!r}."
            )
        value = float(skip_steps_cache.multiplier)
        skip_steps_cache.threshold = _LEGACY_FIRST_BLOCK_CACHE_THRESHOLDS.get(
            value,
            value,
        )

    @staticmethod
    def query_model_def(base_model_type, model_def):
        if base_model_type == "minimax_h3_regenerate_ic":
            from models.minimax_h3.regenerate_ic import model_definition

            return model_definition(family_handler.query_model_def(_REF2VA_MODEL_TYPE, model_def))
        if base_model_type in {
            "viggle_remake_swap",
            "viggle_remake_swap_aligned",
            "viggle_remake_edit",
        }:
            from models.minimax_h3.viggle_remake import model_definition

            aligned_guide = base_model_type == "viggle_remake_swap_aligned"
            return model_definition(
                family_handler.query_model_def(
                    _REF2VA_MODEL_TYPE if aligned_guide else _MODEL_TYPE,
                    model_def,
                ),
                "swap_aligned" if aligned_guide else base_model_type.removeprefix("viggle_remake_"),
            )
        if base_model_type == "viggle_animate":
            from models.minimax_h3.viggle import model_definition
            viggle_model_def = dict(model_def or {})
            viggle_model_def["minimax_h3_viggle"] = True
            return model_definition(
                family_handler.query_model_def(
                    _REF2VA_MODEL_TYPE,
                    viggle_model_def,
                )
            )
        audio_only = base_model_type == _TTS_MODEL_TYPE
        if audio_only:
            base_model_type = _REF2VA_MODEL_TYPE
        omni_reference = base_model_type in {
            _REF2VA_MODEL_TYPE,
            _REF2VA_FULL_MODEL_TYPE,
        }
        full_checkpoint = base_model_type in {
            _FULL_MODEL_TYPE,
            _REF2VA_FULL_MODEL_TYPE,
        }
        fused_turbo = bool(
            (model_def or {}).get("minimax_h3_fused_turbo", False)
        )
        raw_dwd_steps = (model_def or {}).get("dwd", 0)
        try:
            dwd_steps = int(raw_dwd_steps or 0)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "MiniMax H3 DWD must declare its trained 2-step or 4-step schedule."
            ) from error
        if dwd_steps not in (0, 2, 4):
            raise ValueError(
                "MiniMax H3 DWD is available only in its trained 2-step or 4-step variants."
            )
        vdn = bool((model_def or {}).get("vdn", False))
        ptd_refasymopd = bool(
            (model_def or {}).get(
                "minimax_h3_ptd_refasymopd",
                (model_def or {}).get("ptd", False),
            )
        )
        fasth3 = bool((model_def or {}).get("minimax_h3_fasth3", False))
        hyperflow_flash = bool((model_def or {}).get("minimax_h3_hyperflow_flash", False))
        explicit_video_vae = (
            "minimax_h3_video_vae_filename" in (model_def or {})
        )
        video_vae_filename = str(
            (model_def or {}).get("minimax_h3_video_vae_filename")
            or (_VIDEO_VAE_INT8_CONVROT if fused_turbo else _VIDEO_VAE)
        )
        singularity = bool(
            (model_def or {}).get("minimax_h3_singularity", False)
        )
        dasiwa = bool((model_def or {}).get("minimax_h3_dasiwa", False))
        baked_turbo = bool((model_def or {}).get("minimax_h3_baked_turbo", False))
        if hyperflow_flash and (full_checkpoint or fused_turbo or singularity or dasiwa or baked_turbo or ptd_refasymopd or vdn or fasth3):
            raise ValueError("HyperFlow Flash requires its separate pruned H3 checkpoint and cannot combine with another fixed-schedule family.")
        import_profile = (model_def or {}).get("minimax_h3_import_profile")
        locked_inference_steps = bool(
            (model_def or {}).get("lock_inference_steps", False) or dwd_steps
        )
        if dwd_steps and (
            base_model_type not in {_MODEL_TYPE, _FULL_MODEL_TYPE}
            or audio_only
            or vdn
            or ptd_refasymopd
            or fused_turbo
            or fasth3
            or hyperflow_flash
            or singularity
            or dasiwa
            or baked_turbo
            or bool(import_profile)
            or bool((model_def or {}).get("minimax_h3_pika_flex"))
            or bool((model_def or {}).get("minimax_h3_viggle"))
        ):
            raise ValueError(
                "pi-H3 DWD requires a dedicated Pruned or Full FL2VA Frames model without another H3 variant."
            )
        sla_attention = fused_turbo or (
            base_model_type
            in {
                _MODEL_TYPE,
                _FULL_MODEL_TYPE,
                _REF2VA_MODEL_TYPE,
                _REF2VA_FULL_MODEL_TYPE,
            }
            and not (
                audio_only
                or vdn
                or singularity
                or dasiwa
                or baked_turbo
                or bool(import_profile)
                or locked_inference_steps
                or bool((model_def or {}).get("minimax_h3_viggle", False))
            )
        )
        veda_attention = bool(
            sla_attention
            and base_model_type
            in {
                _MODEL_TYPE,
                _REF2VA_MODEL_TYPE,
                _FULL_MODEL_TYPE,
                _REF2VA_FULL_MODEL_TYPE,
            }
            and not (
                audio_only
                or vdn
                or singularity
                or dasiwa
                or baked_turbo
                or bool(import_profile)
                or locked_inference_steps
                or bool((model_def or {}).get("minimax_h3_viggle", False))
            )
        )
        if dasiwa and (
            base_model_type not in {_MODEL_TYPE, _REF2VA_MODEL_TYPE}
            or audio_only or full_checkpoint or singularity or fused_turbo
        ):
            raise ValueError("DaSiWa H3 Hybrid requires a separate Pruned Frames or References workflow.")
        if baked_turbo and not dasiwa and not import_profile:
            raise ValueError("The baked Turbo flag requires a DaSiWa H3 Hybrid checkpoint.")
        if import_profile and (import_profile.get("status") != "verified" or base_model_type not in import_profile.get("architectures", [])):
            raise ValueError("Imported H3 model definition does not match its verified architecture profile.")
        if singularity and fused_turbo:
            raise ValueError(
                "MiniMax H3 Singularity is a separate checkpoint, not the fused Turbo model."
            )
        if singularity and (
            base_model_type not in {_MODEL_TYPE, _REF2VA_MODEL_TYPE}
            or audio_only
            or full_checkpoint
        ):
            raise ValueError(
                "MiniMax H3 Singularity v1.3 requires a Pruned Frames or References workflow."
            )
        if ptd_refasymopd and not omni_reference:
            raise ValueError(
                "PTD RefAsymOPD requires a MiniMax H3 Ref2VA architecture."
            )
        if ptd_refasymopd and any(
            (
                fused_turbo,
                fasth3,
                vdn,
                singularity,
                dasiwa,
                baked_turbo,
                audio_only,
            )
        ):
            raise ValueError(
                "PTD RefAsymOPD is a separate Ref2VA recipe and cannot be combined "
                "with another fixed-step, fused, audio-only, or attention variant."
            )
        if ptd_refasymopd and not bool((model_def or {}).get("pdd", True)):
            raise ValueError("PTD RefAsymOPD requires its PDD output heads.")
        two_pass_compatible = not any(
            (
                ptd_refasymopd,
                fused_turbo,
                fasth3,
                vdn,
                singularity,
                dasiwa,
                baked_turbo,
                audio_only,
                bool(import_profile),
                bool((model_def or {}).get("minimax_h3_pika_flex")),
                locked_inference_steps,
            )
        )
        window_memory_policy = (
            (
                _H3_FUSED_REFERENCE_WINDOW_MEMORY_POLICY
                if omni_reference
                else _H3_FUSED_WINDOW_MEMORY_POLICY
            )
            if fused_turbo
            else (
                _H3_FULL_WINDOW_MEMORY_POLICY
                if full_checkpoint
                else _H3_PRUNED_WINDOW_MEMORY_POLICY
            )
        )
        window_memory_policy = attach_h3_duration_recommendations(
            window_memory_policy,
            {
                "architecture": base_model_type,
                "minimax_h3_full_checkpoint": full_checkpoint,
                "audio_only": audio_only,
                "minimax_h3_viggle": bool(
                    (model_def or {}).get("minimax_h3_viggle")
                ),
                "minimax_h3_singularity": singularity,
                "minimax_h3_dasiwa": dasiwa,
                "minimax_h3_baked_turbo": baked_turbo,
                "minimax_h3_import_profile": import_profile,
                "vdn": bool((model_def or {}).get("vdn")),
            },
        )
        sliding_window_defaults = dict(_H3_SLIDING_WINDOW_DEFAULTS)
        if fused_turbo:
            sliding_window_defaults["window_default"] = (
                _H3_FUSED_RECOMMENDED_FRAMES
            )
        text_encoder_variants = _text_encoder_variants()
        workflow_help = (
            "OMNI REFERENCES\n"
            "Use ordered image, video, and audio references to guide identity, "
            "appearance, motion, scenes, voices, or sound. The references guide "
            "a newly generated result rather than becoming fixed first/last frames. "
            "H3 also generates synchronized stereo audio. Multi-window sequence can "
            "continue beyond one native pass while carrying recent motion and "
            "matching audio alongside the same canonical references."
            if omni_reference
            else
            "FIRST / LAST\n"
            "Generate from text alone, a first frame, a last frame, or both. H3 "
            "can also pass through multiple additional Frames at exact points "
            "on the timeline. It can follow an uploaded soundtrack or a Control "
            "Video's audio, and it can preserve a Control Video's pictures while "
            "creating a new soundtrack. Native video-to-video editing can reimagine "
            "the whole Control Video, only a white masked area, or everything outside "
            "that mask. These are source-media workflows, not voice-reference "
            "cloning. Longer videos continue through native 14.4-second "
            "windows while carrying recent motion and matching stereo audio into "
            "the next window."
        )
        checkpoint_help = (
            "SINGULARITY V1.3 (EXPERIMENTAL)\n"
            "Frames supports text, start/end pictures, and Control Video editing; "
            "References supports ordered image, video, and audio references. "
            "Both entries share one pinned 21 GB pruned INT8 ConvRot checkpoint. "
            "The recommended LightX2V Ref2VA Turbo4 "
            "adapter is 1.96 GB and defaults to four Euler steps. Turbo off "
            "uses the ordinary 20-step H3 recipe."
            if singularity
            else
            "FUSED TURBO PREVIEW\n"
            "This community checkpoint already contains the Ref2VA delta, "
            "LightX2V Turbo, Mystic, and INT8 ConvRot conversion. Maestro "
            "uses its four-evaluation res_multistep recipe by default; "
            "Advanced can experimentally raise Total Steps through eight. "
            "Compatible H3 character, style and concept LoRAs are experimental. "
            "Additional Turbo/PDD and VDN adapters remain blocked, as do Sol "
            "and First Block Cache. SLA remains the default; Veda is available experimentally."
            if fused_turbo
            else
            "FULL 33B\n"
            "The larger original checkpoint uses more disk, RAM, and weight "
            "streaming. Choose it when you specifically want the Full model; "
            "Turbo also works here, but Pruned is the safer choice on 16 GB GPUs."
            if full_checkpoint
            else
            "PRUNED 20B (RECOMMENDED)\n"
            "The lighter checkpoint has the same workflow controls with lower "
            "disk, RAM, and loading cost. H3 LoRAs, including Turbo, are "
            "converted automatically when their AdaLN layout differs."
        )
        if hyperflow_flash:
            workflow_help = (
                "HYPERFLOW FLASH 14B\n"
                "Use the checkpoint's endpoint-conditioned few-step schedule for synchronized H3 video and audio. "
                "The References entry accepts ordered image, video, and audio guidance; the Frames entry accepts first/last/timed frames and supported source conditioning."
            )
            checkpoint_help = (
                "EXPERIMENTAL DISTILLED CHECKPOINT\n"
                "This is a separate 14B HyperFlow Flash checkpoint family, around 15 GB, with 4, 6 (default), or 8 Euler evaluations and fixed video/audio shifts 12/3. "
                "A second latent-upscaled H3 pass can use 1–8 evaluations from the tail of its eight-step grid. HyperFlow Flash uses no guidance or step caching. "
                "The existing eight-step HyperFlow Ref2VA LoRA remains a separate adapter for ordinary H3 Ref2VA."
            )
        result = {
            "dtype": "bf16",
            "fps": 24,
            # H3's video VAE accepts only 17*n+5 frames.  124 is the first
            # valid count at or above five seconds; 345 is the last at or
            # below fifteen seconds.
            "frames_minimum": _H3_MIN_FRAMES,
            "frames_steps": 17,
            "frames_maximum": _H3_MAX_FRAMES,
            "latent_size": 17,
            "block_size": 32,
            "vae_block_size": 32,
            "frame_alignment_modulus": 17,
            "frame_alignment_remainder": 5,
            "frame_alignment_mode": "ceil",
            "sliding_window": True,
            "video_continuation": True,
            # The overall joined timeline need not itself lie on H3's
            # per-pass 17*n+5 grid. Keep the requested total exact, align
            # each pass independently, then trim only the final joined tail.
            "sliding_window_exact_total_frames": True,
            "sliding_window_trim_to_requested": True,
            "sliding_window_end_image_at_final": not omni_reference,
            "sliding_window_auto_prompt_pacing": not omni_reference,
            # The rolling FL2VA contract consumes the exact generated audio
            # tail alongside its multi-frame visual history.  The generic
            # scheduler supplies that tail through ``input_waveform``.
            "audio_guide_window_slicing": True,
            "sliding_window_audio_history": True,
            # Standard Director renders independent native-duration shots;
            # its Seamless option may opt FL2VA into the same native rolling
            # continuation contract used by Studio.
            "director_video_strategy": (
                "omni_reference" if omni_reference else "bounded_start_end"
            ),
            "director_audio_input_mode": (
                "reference_manifest" if omni_reference else "none"
            ),
            "director_reference_mode": (
                "omni_manifest" if omni_reference else "start_end"
            ),
            # Ref2VA consumes the user's character/location references
            # directly. FL2VA can render T2V or use generated start/end
            # frames, selected per Director project.
            "director_shot_image_support": (
                "direct_references" if omni_reference else "optional"
            ),
            "director_endpoint_continuity": not omni_reference,
            "director_trim_end_frames": False,
            "t2v_class": True,
            "i2v_class": not omni_reference,
            # FL2VA supports native continuation from a source video's
            # audiovisual tail.  ``V`` is not merely a Classic-UI label: the
            # shared task normalizer uses this capability string as an
            # allowlist.  Omitting it caused Studio Extend to retain the path
            # in metadata while silently stripping the source before H3 ran.
            "image_prompt_types_allowed": "" if omni_reference else "TSEV",
            "end_frames_always_enabled": not omni_reference,
            # FL2VA can pin additional pictures to exact target positions.
            # Maestro exposes this through the unified Frame strip instead of
            # adding WanGP's separate frames-injection selector.
            "custom_frames_injection": not omni_reference,
            "returns_audio": True,
            "control_video_trim_disabled": True,
            # Studio Ref2VA audio is normally an ordered Omni reference.
            # Director can additionally use a hidden exact-target soundtrack
            # route for music/dialogue timing; keep the public capability
            # explicit so the UI still distinguishes Audio In from Audio Out.
            "supports_reference_audio": omni_reference,
            "no_negative_prompt": True,
            "guidance_max_phases": 1 if ptd_refasymopd or hyperflow_flash or dwd_steps else 0,
            "lock_guidance_phases": ptd_refasymopd or hyperflow_flash or bool(dwd_steps),
            "lock_guidance_scale": ptd_refasymopd or hyperflow_flash or bool(dwd_steps),
            "visible_phases": 0,
            "compile": False,
            # H3's packed BF16 head-dimension-128 attention can use the
            # bundled Sol Engine from a compatible SM89+ / Triton 3.6 runtime.
            "sol_attention": not fused_turbo,
            "sla_attention": sla_attention,
            "sla_attention_default": fused_turbo,
            "sla_attention_experimental": sla_attention and not fused_turbo,
            "veda_attention": veda_attention,
            "veda_attention_experimental": veda_attention,
            "sla_attention_config": {
                "sparsity_ratio": 0.90,
                "block_size": 64,
                "min_seq_len": 8192,
                "dense_last_steps": 0,
                "protect_audio": True,
            },
            "first_block_cache": not fused_turbo and not ptd_refasymopd and not hyperflow_flash and not dwd_steps,
            "spectrum_cache": not hyperflow_flash and not dwd_steps,
            "first_block_cache_thresholds": _FIRST_BLOCK_CACHE_THRESHOLDS,
            "skip_steps_multiplier_choices": _FIRST_BLOCK_CACHE_STRENGTHS,
            "skip_steps_multiplier_label": "First Block Cache Threshold",
            "runtime_custom_settings": list(
                _H3_LONG_SEQUENCE_RUNTIME_SETTINGS
            ) + (
                ["h3_reference_compression"]
                if base_model_type == _REF2VA_FULL_MODEL_TYPE
                else []
            ),
            "resolutions": _RESOLUTIONS,
            "resolution_presets": _H3_RESOLUTION_PRESETS,
            "resolution_preset_order": _H3_RESOLUTION_PRESET_ORDER,
            "supports_auto_aspect": True,
            "auto_resolution_budgets": _H3_AUTO_RESOLUTION_BUDGETS,
            "auto_resolution_fallbacks": _H3_AUTO_RESOLUTION_FALLBACKS,
            "profiles_dir": (
                (["minimax_h3_hyperflow_ref2va"] if omni_reference else [])
                if hyperflow_flash
                else []
                if dwd_steps
                else (["minimax_h3", "minimax_h3_fl2va"]
                if not (
                    audio_only
                    or omni_reference
                    or vdn
                    or fused_turbo
                    or singularity
                    or dasiwa
                    or baked_turbo
                    or import_profile
                )
                else ["minimax_h3"])
            ),
            "minimax_h3_assets_root": _ASSETS_ROOT,
            "text_encoder_folder": _ASSETS_ROOT,
            "text_encoder_quantization": "int8",
            "text_encoder_URLs": text_encoder_variants["nvfp4_awq"]["URLs"],
            "minimax_h3_text_encoder_default": "nvfp4_awq",
            "minimax_h3_text_encoder_variants": text_encoder_variants,
            # New installs follow WanGP's BF16/INT8 pruned exports while
            # existing Maestro installs may still hold Comfy's scaled-FP8
            # checkpoint. They are not byte duplicates, but this runtime
            # supports both tensor formats. Keep the INT8 and legacy FP8
            # names as bidirectional migration aliases so the default switch
            # to INT8 does not download a second ~20B transformer.
            "compatible_model_paths": (
                {}
                if full_checkpoint or fused_turbo or singularity or hyperflow_flash
                else {
                    (
                        _REF2VA_TRANSFORMER
                        if omni_reference
                        else _TRANSFORMER
                    ): [
                        (
                            _WANGP_REF2VA_PRUNED_TRANSFORMER
                            if omni_reference
                            else _WANGP_FL2VA_PRUNED_TRANSFORMER
                        )
                    ],
                    (
                        _WANGP_REF2VA_PRUNED_TRANSFORMER
                        if omni_reference
                        else _WANGP_FL2VA_PRUNED_TRANSFORMER
                    ): [
                        (
                            _REF2VA_TRANSFORMER
                            if omni_reference
                            else _TRANSFORMER
                        )
                    ],
                }
            ),
            "compatible_model_qkv_layouts": (
                {}
                if full_checkpoint or fused_turbo or singularity or hyperflow_flash
                else {
                    (
                        _WANGP_REF2VA_PRUNED_TRANSFORMER
                        if omni_reference
                        else _WANGP_FL2VA_PRUNED_TRANSFORMER
                    ): "interleaved",
                    (
                        _WANGP_REF2VA_PRUNED_BF16_TRANSFORMER
                        if omni_reference
                        else _WANGP_FL2VA_PRUNED_BF16_TRANSFORMER
                    ): "interleaved",
                }
            ),
            # WanGP stores every Qwen variant in its upstream folder while
            # Maestro keeps the weight beside its other H3 assets. These are
            # the same published files (the Comfy NVFP4 artifact is also
            # byte-identical), so support both relative layouts.
            "compatible_text_encoder_paths": {
                filename: [os.path.join(_WANGP_TEXT_ENCODER_FOLDER, filename)]
                for filename in (
                    _TEXT_ENCODER,
                    _TEXT_ENCODER_BF16,
                    _TEXT_ENCODER_INT8,
                    _TEXT_ENCODER_GGUF_Q2,
                    _TEXT_ENCODER_GGUF_Q4,
                )
            },
            "minimax_h3_full_checkpoint": full_checkpoint,
            "dwd": dwd_steps,
            "minimax_h3_fused_turbo": fused_turbo,
            "self_refiner": fused_turbo,
            "sample_solvers": (
                [("RES Multistep", "res_multistep"), ("Euler", "euler")]
                if fused_turbo
                else None
            ),
            "minimax_h3_hyperflow_flash": hyperflow_flash,
            "minimax_h3_ptd_refasymopd": ptd_refasymopd,
            "minimax_h3_two_pass_compatible": two_pass_compatible,
            "minimax_h3_singularity": singularity,
            "minimax_h3_model_id": (
                (_SINGULARITY_MODEL_ID if omni_reference else _SINGULARITY_FRAMES_MODEL_ID)
                if singularity else ""
            ),
            "minimax_h3_default_turbo_preset": (
                str(
                    (model_def or {}).get(
                        "minimax_h3_default_turbo_preset"
                    )
                    or _SINGULARITY_DEFAULT_TURBO_PRESET
                )
                if singularity
                else str(
                    (model_def or {}).get(
                        "minimax_h3_default_turbo_preset"
                    )
                    or ""
                )
            ),
            "minimax_h3_turbo_mode_default": singularity,
            "minimax_h3_unaccelerated_default_steps": int(
                (model_def or {}).get(
                    "minimax_h3_unaccelerated_default_steps", 20
                )
            ),
            "minimax_h3_checkpoint_requirements": dict(
                (model_def or {}).get(
                    "minimax_h3_checkpoint_requirements", {}
                )
                or (
                    _SINGULARITY_CHECKPOINT_REQUIREMENTS
                    if singularity
                    else {}
                )
            ),
            "source_repo": str((model_def or {}).get("source_repo") or ""),
            "source_revision": str(
                (model_def or {}).get("source_revision") or ""
            ),
            "source_sha256": str((model_def or {}).get("source_sha256") or ""),
            "source_size_bytes": (model_def or {}).get("source_size_bytes"),
            "model_size_gb": (model_def or {}).get("model_size_gb"),
            "lock_inference_steps": (
                True
                if ptd_refasymopd or dwd_steps
                else (False if fused_turbo else locked_inference_steps)
            ),
            "inference_steps_min": (
                8 if ptd_refasymopd else (dwd_steps if dwd_steps else (_H3_FUSED_MIN_EVALUATIONS if fused_turbo else 1))
            ),
            "inference_steps_max": (
                8 if ptd_refasymopd else (dwd_steps if dwd_steps else (_H3_FUSED_MAX_EVALUATIONS if fused_turbo else 50))
            ),
            "inference_steps_label": (
                "Total Steps" if fused_turbo else "Inference Steps"
            ),
            "inference_steps_help": (
                "4 is the default speed preset. Choose up to 12 total steps for optional extra refinement; more steps take longer."
                if fused_turbo
                else ""
            ),
            "minimax_h3_qkv_layout": (
                "grouped"
                if fused_turbo or singularity or hyperflow_flash
                else ("interleaved" if full_checkpoint else "contiguous")
            ),
            "minimax_h3_sampler": (
                "res_multistep" if fused_turbo else "euler"
            ),
            "minimax_h3_video_shift": 12.0,
            "minimax_h3_audio_shift": 3.0,
            "minimax_h3_video_vae_filename": (
                video_vae_filename
            ),
            "minimax_h3_video_vae_auto": (
                not explicit_video_vae and not fused_turbo
            ),
            "minimax_h3_video_vae_variant": (
                "auto"
                if not explicit_video_vae
                else next(
                    (
                        variant
                        for variant, filename in VIDEO_VAE_VARIANT_FILENAMES.items()
                        if os.path.basename(video_vae_filename)
                        == os.path.basename(filename)
                    ),
                    "custom",
                )
            ),
            "loras_disabled": False,
            "minimax_h3_transformer_working_vram_gb": (
                _TRANSFORMER_WORKING_VRAM_MB / 1024
            ),
            # Director needs this policy before its LLM allocates shot
            # duration. Publish it for both First / Last and Omni; only the
            # former exposes Studio's sliding-window controls.
            "director_memory_policy": (
                window_memory_policy
            ),
            "selector_help": f"{workflow_help}\n\n{checkpoint_help}",
            "lora_compatibility_note": (
                "PTD RefAsymOPD uses eight independent hop adapters and its pinned PDD output heads. Do not add another Turbo/PDD accelerator."
                if ptd_refasymopd
                else
                "The LightX2V Ref2VA Turbo4 adapter is the default "
                "four-step accelerator at strength 1. Select only one H3 Turbo "
                "or PDD adapter; other H3 LoRAs remain experimental."
                if singularity
                else
                "Experimental H3 LoRA support. Start with one adapter at low strength; "
                "Turbo/PDD, VDN and DoRA adapters are excluded. Mystic remains baked in at 0.7."
                if fused_turbo
                else
                "H3 LoRAs are supported; Maestro converts Pruned adapters when needed."
                if full_checkpoint
                else
                "H3 LoRAs are supported; Maestro converts Full adapters when needed."
            ),
        }
        if not audio_only:
            # image_mode 0 is H3's native video-generation path. This local
            # model does not expose a single-frame image generation path.
            result["vae_upsamplers"] = {"h3_vae": [0]}
            result["minimax_h3_video_vae_choices"] = (
                get_video_vae_variant_choices()
            )
        if omni_reference:
            sequence_memory_policy = window_memory_policy
            result.update(
                {
                    "omni_reference": True,
                    "omni_reference_limits": {
                        "image": 9,
                        "video": 3,
                        "audio": 3,
                        "total": 12,
                    },
                    "omni_reference_detail_choices": [
                        ("Match output (faster)", "match"),
                        ("High detail (official PDD recipe)", "max"),
                    ],
                    "omni_reference_detail_default": "match",
                    # Native Ref2VA continuation has the same target-pass
                    # memory curve plus canonical-reference activation cost.
                    # Publish it under an Omni-specific name so Studio can
                    # auto-size each sequence window independently.
                    "omni_sequence_memory_policy": {
                        **sequence_memory_policy,
                        "reference_margin_steps": (
                            0
                            if fused_turbo
                            else _H3_OMNI_REFERENCE_MARGIN_STEPS
                        ),
                    },
                    "sliding_window_defaults": sliding_window_defaults,
                }
            )
            if ptd_refasymopd:
                from models.minimax_h3.ptd import PTD_REFERENCE_DETAIL

                result["omni_reference_detail_choices"] = [
                    ("PTD Recipe (768px short edge)", PTD_REFERENCE_DETAIL)
                ]
                result["omni_reference_detail_default"] = PTD_REFERENCE_DETAIL
        else:
            result["sliding_window_defaults"] = sliding_window_defaults
            result["sliding_window_memory_policy"] = window_memory_policy
            result.update(
                {
                    "guide_custom_choices": {
                        "choices": [
                            ("No Control Video", ""),
                            ("Use Control Video", "GV"),
                            ("Inject Frames", "KFI"),
                        ],
                        "letters_filter": "GVKFI",
                        "default": "",
                        "label": "Control Video / Frames",
                    },
                    "video_guide_label": "Control Video",
                    "video_to_video_inpaint": True,
                    "mask_preprocessing": {
                        "selection": ["", "A", "NA"],
                        "labels": {
                            "": "Whole Frame",
                            "A": "Inside White Mask",
                            "NA": "Outside White Mask",
                        },
                        "default": "",
                        "label": "Area to Edit",
                    },
                    "any_audio_prompt": True,
                    "audio_prompt_choices": True,
                    "audio_guide_label": "Source Audio / Soundtrack",
                    "audio_prompt_type_sources": {
                        "selection": ["", "A", "K", "2"],
                        "labels": {
                            "": "Generate Video and Audio from Text",
                            "A": "Generate Video from Soundtrack + Text",
                            "K": "Generate Video from Control-Video Audio + Text",
                            "2": "Keep Control Video and Generate New Audio",
                        },
                        "letters_filter": "AK2",
                        "label": "Media Source",
                        "show_label": True,
                        "default": "",
                    },
                    # A visible standalone soundtrack is unambiguously the
                    # FL2VA Audio-to-Video source. Repair older sidecars and
                    # model-switch state if their hidden A selector was lost.
                    "infer_audio_prompt_from_guide": True,
                    "video_length_not_limited_by_audio": True,
                    "output_audio_is_input_audio": True,
                    "minimax_h3_media_sources": True,
                }
            )
        result["custom_settings"] = ([] if hyperflow_flash else [
            {"id": "h3_mask_mode", "name": "Mask Denoising Mode", "label": "Mask Denoising Mode",
             "type": "dropdown", "default": "grouped_rows",
             "choices": [("Grouped Rows (clean fixed region)", "grouped_rows"),
                         ("Shared Timestep (legacy)", "shared_timestep")], "video_prompt_type": "G"},
            {"id": "audio_refinement", "name": "Audio Refinement Extra Phase", "label": "Audio Refinement Extra Phase",
             "type": "dropdown", "default": "none",
             "choices": [("Off", "none"), ("Enabled — 6 extra steps", "enabled")]},
        ])
        if two_pass_compatible:
            from models.minimax_h3.two_pass import (
                H3_PHASE2_ACCELERATOR_STRENGTH,
                H3_PHASE2_NOISE,
                H3_PHASE2_STEPS,
                H3_TWO_PASS_ENABLED,
                H3_TWO_PASS_DEFAULTS,
            )

            result["custom_settings"].extend(
                [
                    {
                        "id": H3_TWO_PASS_ENABLED,
                        "name": "H3 Two-Pass Latent Upscaling",
                        "label": "H3 Two-Pass Latent Upscaling",
                        "type": "dropdown",
                        "default": "off",
                        "choices": [("Off", "off"), ("On", "on")],
                        "description": "Off by default. Phase 2 settings below are inactive until this is On.",
                    },
                    {
                        "id": H3_PHASE2_STEPS,
                        "name": "H3 Phase 2 Steps",
                        "label": "H3 Phase 2 Steps",
                        "type": "int",
                        "default": H3_TWO_PASS_DEFAULTS[H3_PHASE2_STEPS],
                        "min": 2,
                        "max": 12,
                        "step": 1,
                        "description": "Used only when H3 Two-Pass Latent Upscaling is On.",
                    },
                    {
                        "id": H3_PHASE2_NOISE,
                        "name": "H3 Phase 2 Noise",
                        "label": "H3 Phase 2 Noise",
                        "type": "float",
                        "default": H3_TWO_PASS_DEFAULTS[H3_PHASE2_NOISE],
                        "min": 0.05,
                        "max": 1.0,
                        "step": 0.01,
                        "description": "Starting noise for phase 2; used only when H3 Two-Pass is On.",
                    },
                    {
                        "id": H3_PHASE2_ACCELERATOR_STRENGTH,
                        "name": "H3 Phase 2 Accelerator Strength",
                        "label": "H3 Phase 2 Accelerator Strength",
                        "type": "float",
                        "default": H3_TWO_PASS_DEFAULTS[H3_PHASE2_ACCELERATOR_STRENGTH],
                        "min": 0.0,
                        "max": 2.0,
                        "step": 0.05,
                        "description": "Phase 2 strength for selected Turbo adapters; used only when H3 Two-Pass is On.",
                    },
                ]
            )
        if hyperflow_flash:
            result["inference_steps_min"] = 4
            result["inference_steps_max"] = 8
            result["inference_steps_step"] = 2
            result["inference_steps_label"] = "Flash Steps"
            result["inference_steps_help"] = "Choose 4, 6 (default), or 8 evaluations on the checkpoint's fixed schedule."
            result["minimax_h3_unaccelerated_default_steps"] = 6
            result["minimax_h3_sampler"] = "euler"
            result["minimax_h3_video_shift"] = 12.0
            result["minimax_h3_audio_shift"] = 3.0
            result["minimax_h3_hyperflow_flash"] = True
            result["minimax_h3_accelerators_allowed"] = False
            result["minimax_h3_two_pass_compatible"] = True
            result["flow_shift"] = False
            result["minimax_h3_transformer_working_vram_gb"] = 10
            result["sample_solvers"] = [("Euler", "euler")]
            result["first_block_cache"] = False
            result["spectrum_cache"] = False
            result["sol_attention"] = False
            result["sla_attention"] = False
            result["sla_attention_default"] = False
            result["sla_attention_experimental"] = False
            result["veda_attention"] = False
            result["veda_attention_experimental"] = False
            result["override_attention"] = "sdpa"
            result["compatible_model_paths"] = {}
            result["compatible_model_qkv_layouts"] = {}
            result["preset_profiles_dir"] = []
            result["minimax_h3_default_turbo_preset"] = ""
            result["minimax_h3_turbo_mode_default"] = False
            result["minimax_h3_model_id"] = str((model_def or {}).get("minimax_h3_model_id") or "")
            result["lora_compatibility_note"] = (
                "Ordinary H3 LoRAs are mapped approximately to Flash's two-time AdaLN inputs. "
                "The existing eight-step HyperFlow Ref2VA offset LoRA belongs to ordinary H3 Ref2VA and is not used by this checkpoint."
            )
            if two_pass_compatible:
                result["custom_settings"] = [
                    setting for setting in result["custom_settings"]
                    if setting.get("id") not in {
                        H3_PHASE2_NOISE,
                        H3_PHASE2_ACCELERATOR_STRENGTH,
                    }
                ]
                for setting in result["custom_settings"]:
                    if setting.get("id") == "h3_phase2_steps":
                        setting.update({"min": 1, "max": 8, "default": 3,
                                        "description": "Phase 2 uses the selected number of evaluations from the tail of HyperFlow Flash's eight-step grid."})
            else:
                result["custom_settings"] = []
        if dwd_steps:
            result.update(
                {
                    "dwd": dwd_steps,
                    "minimax_h3_dwd": True,
                    "minimax_h3_model_id": str(
                        (model_def or {}).get("minimax_h3_model_id")
                        or (
                            f"minimax_h3_full_pi_dwd_{dwd_steps}step"
                            if full_checkpoint
                            else f"minimax_h3_pi_dwd_{dwd_steps}step"
                        )
                    ),
                    "minimax_h3_two_pass_compatible": False,
                    "minimax_h3_accelerators_allowed": False,
                    "minimax_h3_sampler": "euler",
                    "minimax_h3_video_shift": 12.0,
                    "minimax_h3_audio_shift": 3.0,
                    "lock_inference_steps": True,
                    "inference_steps_min": dwd_steps,
                    "inference_steps_max": dwd_steps,
                    "inference_steps_label": "Denoising Steps",
                    "inference_steps_help": (
                        f"pi-H3 DWD uses exactly {dwd_steps} Euler evaluations on its trained schedule."
                    ),
                    "guidance_max_phases": 1,
                    "lock_guidance_phases": True,
                    "lock_guidance_scale": True,
                    "sample_solvers": [("Euler", "euler")],
                    "flow_shift": False,
                    "first_block_cache": False,
                    "spectrum_cache": False,
                    "preset_profiles_dir": [],
                    "profiles_dir": [],
                    "custom_settings": [],
                    "minimax_h3_default_turbo_preset": "",
                    "minimax_h3_turbo_mode_default": False,
                    "minimax_h3_video_vae_auto": False,
                    "minimax_h3_video_vae_choices": [],
                    "lora_compatibility_note": (
                        "Use only the matching pi-H3 DWD adapter shipped with this model. "
                        "The model uses its trained pixel head and one-pass schedule."
                    ),
                    "selector_help": (
                        "pi-H3 DWD Frames\n"
                        f"This dedicated {dwd_steps}-step model uses the trained pixel decoder "
                        "instead of the video VAE. It keeps standard H3 Frames conditioning "
                        "and synchronized audio; use full denoising, Euler, CFG 1, and the "
                        "fixed 12/3 video/audio shifts."
                    ),
                }
            )
            result.pop("vae_upsamplers", None)
        if fused_turbo or (model_def or {}).get("lock_inference_steps", False):
            result["custom_settings"] = result["custom_settings"][:1]
        if ptd_refasymopd:
            from models.minimax_h3.ptd import PTD_INFOS

            result.update(
                {
                    "minimax_h3_ptd_refasymopd": True,
                    "ptd": True,
                    "pdd": True,
                    "lock_inference_steps": True,
                    "inference_steps_min": 8,
                    "inference_steps_max": 8,
                    "inference_steps_label": "Denoising Steps",
                    "inference_steps_help": "PTD RefAsymOPD uses exactly eight Euler evaluations.",
                    "guidance_max_phases": 1,
                    "lock_guidance_phases": True,
                    "lock_guidance_scale": True,
                    "minimax_h3_transformer_working_vram_gb": 10,
                    "minimax_h3_video_shift": 12.0,
                    "minimax_h3_audio_shift": 3.0,
                    "minimax_h3_sampler": "euler",
                    "first_block_cache": False,
                    "flow_shift": False,
                    "omni_reference_detail_default": "ptd768",
                    "omni_reference_detail_choices": [
                        ("PTD Recipe (768px short edge)", "ptd768")
                    ],
                    "selector_help": (
                        PTD_INFOS + "\n\n" + result["selector_help"]
                    ),
                    "custom_settings": [],
                }
            )
        if not omni_reference:
            result.update({"video_guide_outpainting": [0], "outpainting_quantize_margins": 32,
                           "video_guide_outpainting_label": "Extend the H3 Control Video canvas"})
        if (model_def or {}).get("vdn", False):
            result.update({"vdn": True, "sol_attention": False, "sla_attention": False,
                           "sla_attention_default": False, "sla_attention_experimental": False,
                           "minimax_h3_transformer_working_vram_gb": 12,
                           "selector_help": workflow_help + "\n\nVDN uses trained hybrid attention, its module and default LoRA. Requires Triton and more VRAM. Start with a shorter clip before raising duration."})
        if audio_only:
            from models.minimax_h3.voice_audio import MIN_AUDIO_SECONDS, MAX_SEGMENT_SECONDS, MAX_AUDIO_SECONDS
            result.update({"audio_only": True, "minimax_h3_audio_only": True, "image_outputs": False,
                "omni_reference": False,
                "profile_type": "video", "sliding_window": False, "video_continuation": False,
                "returns_audio": False, "image_prompt_types_allowed": "", "i2v_class": False,
                "custom_frames_injection": False, "custom_settings": [], "max_voice_count": 2,
                "sol_attention": False, "sla_attention": False,
                "sla_attention_default": False, "sla_attention_experimental": False,
                "audio_mode_from_voice_count": True, "any_audio_prompt": True, "audio_prompt_choices": True,
                "audio_reference_max_total_duration": 15, "video_length_not_limited_by_audio": True,
                "audio_guide_label": "Voice / Audio Reference 1", "audio_guide2_label": "Voice / Audio Reference 2",
                "audio_prompt_type_sources": {"selection": ["", "A", "AB"],
                    "labels": {"": "No voice reference", "A": "One voice reference", "AB": "Two voice references"},
                    "letters_filter": "AB", "default": "", "label": "Voice references", "show_label": True},
                "audio_segment_max_seconds": MAX_SEGMENT_SECONDS,
                "duration_slider": {"label": "Maximum Audio Duration (seconds)", "min": MIN_AUDIO_SECONDS,
                    "max": MAX_AUDIO_SECONDS, "increment": 0.1, "default": 15},
                "selector_help": "H3 Voice Audio saves 32 kHz stereo audio. Generate up to 45 seconds per segment and 5 minutes per output. Long scripts split automatically, with stable speaker references and Whisper boundary trimming. Duration is a maximum; short speech ends when the script finishes. Use plain dialogue, Speaker 1: / Speaker 2: blocks, [language, acting directions], or Sound: for general audio."})
        if dasiwa:
            result.update({
                "minimax_h3_dasiwa": True,
                "minimax_h3_baked_turbo": baked_turbo,
                "minimax_h3_model_id": str((model_def or {}).get("minimax_h3_model_id") or ""),
                "minimax_h3_qkv_layout": "grouped",
                "minimax_h3_sampler": "euler",
                "minimax_h3_lora_workflow": "ref2va",
                "compatible_model_paths": {},
                "compatible_model_qkv_layouts": {},
                "minimax_h3_turbo_mode_default": False,
                "minimax_h3_unaccelerated_default_steps": 8 if baked_turbo else 25,
                "minimax_h3_video_shift": 9.0 if baked_turbo else 11.0,
                "minimax_h3_audio_shift": 4.0,
                "inference_steps_min": 4 if baked_turbo else 2,
                "inference_steps_max": 8 if baked_turbo else 50,
                "inference_steps_label": "Denoising Steps",
                "inference_steps_help": "Turbo is baked into this checkpoint. Start with 8 steps; 4–8 are supported." if baked_turbo else "Start with the creator's 25-step non-distilled recipe.",
                "sol_attention": True,
                "first_block_cache": not baked_turbo,
                "sla_attention": False,
                "sla_attention_default": False,
                "sla_attention_experimental": False,
                "selector_help": str((model_def or {}).get("selector_help") or workflow_help),
                "lora_compatibility_note": "Turbo is already baked in. Additional Turbo/PDD, VDN and DoRA adapters are excluded; ordinary H3 LoRAs remain experimental." if baked_turbo else "Hybrid uses the Ref2VA AdaLN basis in both workflows; compatible H3 adapters are converted when needed.",
            })
            if baked_turbo:
                result["custom_settings"] = result["custom_settings"][:1]
        if import_profile:
            result.update({
                "minimax_h3_import_profile": import_profile,
                "minimax_h3_baked_turbo": baked_turbo,
                "minimax_h3_model_id": str((model_def or {}).get("minimax_h3_model_id") or ""),
                "minimax_h3_qkv_layout": import_profile["qkv_layout"],
                "minimax_h3_lora_workflow": import_profile["native_workflow"],
                "minimax_h3_sampler": import_profile["sampler"],
                "minimax_h3_video_shift": import_profile["video_shift"],
                "minimax_h3_audio_shift": import_profile["audio_shift"],
                "minimax_h3_turbo_mode_default": False,
                "minimax_h3_unaccelerated_default_steps": import_profile["default_steps"],
                "compatible_model_paths": {}, "compatible_model_qkv_layouts": {},
                "inference_steps_min": import_profile["min_steps"],
                "inference_steps_max": import_profile["max_steps"],
                "inference_steps_help": f"Imported {import_profile['sampling_profile']} recipe; start with {import_profile['default_steps']} steps.",
                "sol_attention": True, "first_block_cache": not baked_turbo,
                "sla_attention": False, "sla_attention_default": False,
                "sla_attention_experimental": False,
                "selector_help": str((model_def or {}).get("selector_help") or workflow_help),
            })
            if baked_turbo:
                result["custom_settings"] = result["custom_settings"][:1]
        if (model_def or {}).get("minimax_h3_fasth3"):
            fast_omni = bool((model_def or {}).get("minimax_h3_fasth3_omniref"))
            if base_model_type != (_REF2VA_MODEL_TYPE if fast_omni else _MODEL_TYPE) or any((fused_turbo, singularity, dasiwa, vdn, bool(import_profile))):
                raise ValueError("FastH3 V2 requires its separate text-to-video workflow.")
            if fast_omni:
                from models.minimax_h3.fasth3_omniref import capabilities as fasth3_capabilities
            else:
                from models.minimax_h3.fasth3 import fasth3_capabilities
            result.update(fasth3_capabilities())
        if (model_def or {}).get("minimax_h3_pika_flex"):
            if base_model_type not in {_MODEL_TYPE, _REF2VA_MODEL_TYPE} or any(
                (fused_turbo, singularity, dasiwa, vdn, bool(import_profile))
            ):
                raise ValueError("Pika H3 Flex requires its separate Frames or References model.")
            from models.minimax_h3.pika_flex_assets import pika_flex_capabilities

            result.update(pika_flex_capabilities(reference=omni_reference))
            memory_policy_key = (
                "omni_sequence_memory_policy"
                if omni_reference
                else "sliding_window_memory_policy"
            )
            pika_memory_policy = _pika_flex_estimated_memory_policy(
                result.get(memory_policy_key)
            )
            if pika_memory_policy is not None:
                result[memory_policy_key] = pika_memory_policy
        return result

    @staticmethod
    def register_lora_cli_args(parser, lora_root):
        parser.add_argument(
            "--lora-dir-minimax-h3",
            type=str,
            default=None,
            help=(
                "Path to a directory that contains MiniMax H3 LoRAs "
                f"(default: {os.path.join(lora_root, 'minimax_h3')})"
            ),
        )

    @staticmethod
    def get_lora_dir(base_model_type, args, lora_root):
        return getattr(args, "lora_dir_minimax_h3", None) or os.path.join(lora_root, "minimax_h3")

    @staticmethod
    def get_vae_block_size(base_model_type):
        return 32

    @staticmethod
    def get_video_vae_variant_choices():
        """Return UI-ready labels for the per-job H3 decoder selection."""

        return get_video_vae_variant_choices()

    @staticmethod
    def resolve_runtime_model_def(model_def, runtime_context=None):
        """Resolve the per-job H3 VAE selection before asset discovery.

        Definitions that supply ``minimax_h3_video_vae_filename`` own that
        choice. Ordinary H3 definitions leave it automatic so an INT8
        transformer can use the matching compact ConvRot decoder while FP8,
        BF16, and unset runtime modes retain the established FP16 decoder.
        ``minimax_h3_video_vae`` can explicitly choose a decoder for this job;
        ``auto`` keeps the definition's existing quantization behavior.
        """

        if not isinstance(model_def, dict):
            return model_def
        context = runtime_context if isinstance(runtime_context, dict) else {}
        resolved = model_def

        selection = context.get("minimax_h3_video_vae")
        if selection is not None:
            selection = str(selection).strip().lower()
            if selection not in ("auto", *VIDEO_VAE_VARIANT_FILENAMES):
                choices = ", ".join(("auto", *VIDEO_VAE_VARIANT_FILENAMES))
                raise ValueError(
                    "Unsupported MiniMax H3 video VAE variant "
                    f"{selection!r}; choose one of: {choices}."
                )
            if selection != "auto":
                filename = VIDEO_VAE_VARIANT_FILENAMES[selection]
                if not (
                    model_def.get("minimax_h3_video_vae_filename") == filename
                    and model_def.get("minimax_h3_video_vae_auto") is False
                    and model_def.get("minimax_h3_video_vae_variant") == selection
                ):
                    resolved = dict(model_def)
                    resolved["minimax_h3_video_vae_filename"] = filename
                    resolved["minimax_h3_video_vae_auto"] = False
                    resolved["minimax_h3_video_vae_variant"] = selection

        if (
            selection is None or selection == "auto"
        ) and resolved.get("minimax_h3_video_vae_auto") is True:
            quantization = str(
                context.get("transformer_quantization") or ""
            ).strip().lower()
            filename = (
                _VIDEO_VAE_INT8_CONVROT
                if quantization == "int8"
                else _VIDEO_VAE
            )
            variant = "full_int8" if quantization == "int8" else "full"
            if not (
                resolved.get("minimax_h3_video_vae_filename") == filename
                and resolved.get("minimax_h3_video_vae_variant") == variant
            ):
                resolved = dict(resolved)
                resolved["minimax_h3_video_vae_filename"] = filename
                resolved["minimax_h3_video_vae_variant"] = variant

        from models.minimax_h3.two_pass import parse_two_pass_toggle

        if resolved.get("minimax_h3_regenerate_ic"):
            return resolved
        enabled = parse_two_pass_toggle(context.get("minimax_h3_two_pass"))
        if not enabled:
            if (
                "minimax_h3_latent_upscaler_enabled" in resolved
                or "minimax_h3_latent_upscaler_filename" in resolved
                or "minimax_h3_two_pass_enabled" in resolved
            ):
                resolved = dict(resolved)
                resolved.pop("minimax_h3_latent_upscaler_enabled", None)
                resolved.pop("minimax_h3_latent_upscaler_filename", None)
                resolved.pop("minimax_h3_two_pass_enabled", None)
            return resolved

        forbidden = (
            "minimax_h3_pika_flex",
            "minimax_h3_ptd_refasymopd",
            "minimax_h3_fused_turbo",
            "minimax_h3_fasth3",
            "minimax_h3_vdn",
            "vdn",
            "minimax_h3_dasiwa",
            "minimax_h3_baked_turbo",
            "minimax_h3_singularity",
            "minimax_h3_audio_only",
        )
        if resolved.get("minimax_h3_two_pass_compatible") is not True or any(
            resolved.get(key) for key in forbidden
        ):
            raise ValueError(
                "MiniMax H3 two-pass latent upscaling is available only for "
                "compatible standard H3 models."
            )
        from models.minimax_h3.latent_upscaler import LATENT_UPSCALER_FILE

        resolved = dict(resolved)
        resolved["minimax_h3_two_pass_enabled"] = True
        resolved["minimax_h3_latent_upscaler_enabled"] = True
        resolved["minimax_h3_latent_upscaler_filename"] = LATENT_UPSCALER_FILE
        return resolved

    @staticmethod
    def query_model_files(computeList, base_model_type, model_def=None, VAE_upsampling=None):
        processor_files = [
            "chat_template.json",
            "merges.txt",
            "preprocessor_config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "video_preprocessor_config.json",
            "vocab.json",
        ]
        fused_turbo = bool(
            (model_def or {}).get("minimax_h3_fused_turbo", False)
        )
        video_vae_filename = str(
            (model_def or {}).get("minimax_h3_video_vae_filename")
            or (_VIDEO_VAE_INT8_CONVROT if fused_turbo else _VIDEO_VAE)
        )
        int8_video_vae = video_vae_filename == _VIDEO_VAE_INT8_CONVROT
        light_video_vae = video_vae_filename in LIGHT_VIDEO_VAE_FILES
        if light_video_vae:
            vae_downloads = [
                {
                    "repoId": _DEEPBEEP_REPO,
                    "revision": VIDEO_VAE_LIGHT_REVISION,
                    "sourceFolderList": ["minimax_h3"],
                    # The Hub stores this asset in minimax_h3/<filename>.
                    # Leaving targetFolder empty makes process_files_def keep
                    # that public path instead of nesting the source folder
                    # under Maestro's vae directory.
                    "targetFolderList": [None],
                    "fileList": [[os.path.basename(video_vae_filename)]],
                },
                {
                    "repoId": _COMFY_REPO,
                    "revision": _COMFY_REVISION,
                    "sourceFolderList": ["vae"],
                    "targetFolderList": [_ASSETS_ROOT],
                    "fileList": [[_AUDIO_VAE]],
                },
            ]
        else:
            vae_downloads = (
                [
                    {
                        "repoId": _EXPERIMENTAL_VAE_REPO,
                        "revision": _EXPERIMENTAL_VAE_REVISION,
                        "sourceFolderList": [""],
                        "targetFolderList": [os.path.join(_ASSETS_ROOT, "vae")],
                        "fileList": [[_VIDEO_VAE_INT8_CONVROT]],
                    },
                    {
                        "repoId": _COMFY_REPO,
                        "revision": _COMFY_REVISION,
                        "sourceFolderList": ["vae"],
                        "targetFolderList": [_ASSETS_ROOT],
                        "fileList": [[_AUDIO_VAE]],
                    },
                ]
                if int8_video_vae
                else [
                    {
                        "repoId": _COMFY_REPO,
                        "revision": _COMFY_REVISION,
                        "sourceFolderList": ["vae"],
                        "targetFolderList": [_ASSETS_ROOT],
                        "fileList": [[_VIDEO_VAE, _AUDIO_VAE]],
                    }
                ]
            )
        attribution_downloads = (
            [
                {
                    "repoId": _FUSED_MODEL_REPO,
                    "revision": _FUSED_MODEL_REVISION,
                    "sourceFolderList": [""],
                    "targetFolderList": [
                        os.path.join(_ASSETS_ROOT, "fused_turbo")
                    ],
                    "fileList": [["LICENSE", "NOTICE"]],
                }
            ]
            if fused_turbo
            else []
        )
        ptd_asset_downloads = []
        if (model_def or {}).get("minimax_h3_ptd_refasymopd") is True:
            from models.minimax_h3.ptd import (
                PTD_FOLDER,
                PTD_HEAD_FILE,
                PTD_REPO,
                PTD_REVISION,
            )

            ptd_asset_downloads.append(
                {
                    "repoId": PTD_REPO,
                    "revision": PTD_REVISION,
                    "sourceFolderList": [PTD_FOLDER],
                    # PTD_FOLDER already includes the full local path beneath
                    # the checkpoint root. A second target folder here makes
                    # WGP download to `minimax_h3/ptd_refasymopd/<PTD_FOLDER>`
                    # while load_model resolves `<PTD_FOLDER>/<file>`.
                    "targetFolderList": [None],
                    "fileList": [[PTD_HEAD_FILE]],
                }
            )
        latent_upscaler_downloads = []
        if (model_def or {}).get("minimax_h3_latent_upscaler_enabled") is True:
            from models.minimax_h3.latent_upscaler import (
                LATENT_UPSCALER_FILE,
                LATENT_UPSCALER_REPO,
                LATENT_UPSCALER_REVISION,
            )

            latent_upscaler_downloads.append(
                {
                    "repoId": LATENT_UPSCALER_REPO,
                    "revision": LATENT_UPSCALER_REVISION,
                    "sourceFolderList": [""],
                    "targetFolderList": [_ASSETS_ROOT],
                    "fileList": [[LATENT_UPSCALER_FILE]],
                }
            )
        dialogue_downloads = ([{"repoId": "DeepBeepMeep/Wan2.1", "sourceFolderList": ["whisper_medium"],
                               "fileList": [["config.json", "model.safetensors"]]}]
                              if base_model_type == _TTS_MODEL_TYPE else [])
        x2_vae_downloads = []
        if VAE_upsampling not in (None, "", X2_VAE_VALUE):
            raise ValueError(f"Unsupported MiniMax H3 VAE upsampling selection: {VAE_upsampling!r}.")
        if VAE_upsampling == X2_VAE_VALUE:
            if "h3_vae" not in (model_def or {}).get("vae_upsamplers", {}):
                raise ValueError("The MiniMax H3 model definition does not support learned x2 VAE decoding.")
            x2_assets = (
                X2_VAE_FILE,
                X2_VAE_LICENSE_FILE,
                X2_VAE_NOTICE_FILE,
            )
            missing_x2_assets = [
                asset
                for asset in x2_assets
                if not any(
                    os.path.isfile(candidate)
                    for candidate in x2_vae_asset_candidates(
                        _ASSETS_ROOT,
                        fl.get_checkpoints_paths(),
                        asset,
                    )
                )
            ]
            if missing_x2_assets:
                x2_vae_downloads.append(
                    {
                        "repoId": X2_VAE_REPO,
                        "revision": X2_VAE_REVISION,
                        "sourceFolderList": [X2_VAE_REPO_SUBFOLDER],
                        "targetFolderList": [os.path.join(_ASSETS_ROOT, "vae")],
                        "fileList": [missing_x2_assets],
                    }
                )
        if base_model_type == "viggle_animate":
            from models.minimax_h3.viggle import REPO, REVISION, PROMPT_FILE
            return vae_downloads + [{"repoId": REPO, "revision": REVISION,
                "sourceFolderList": ["viggle_animate"], "fileList": [[PROMPT_FILE]]}]
        return vae_downloads + x2_vae_downloads + attribution_downloads + ptd_asset_downloads + latent_upscaler_downloads + dialogue_downloads + [
            {
                "repoId": _OFFICIAL_REPO,
                "revision": _OFFICIAL_REVISION,
                "sourceFolderList": ["processor", "text_encoder"],
                "targetFolderList": [_ASSETS_ROOT, _ASSETS_ROOT],
                "fileList": [processor_files, ["config.json"]],
            },
        ]

    @staticmethod
    def load_model(
        model_filename,
        model_type=None,
        base_model_type=None,
        model_def=None,
        dtype=None,
        text_encoder_filename=None,
        **kwargs,
    ):
        if dtype is None:
            import torch

            dtype = torch.bfloat16
        from .minimax_h3_main import MiniMaxH3Model
        from .video_vae import video_vae_offload_models

        resolved_model_def = dict(model_def or {})
        resolved_model_def["minimax_h3_selected_model_type"] = str(
            model_type or base_model_type or ""
        )
        if resolved_model_def.get("minimax_h3_ptd_refasymopd") is True:
            from models.minimax_h3.ptd import PTD_FOLDER, PTD_HEAD_FILE

            resolved_model_def["minimax_h3_ptd_head_path"] = fl.locate_file(
                os.path.join(PTD_FOLDER, PTD_HEAD_FILE)
            )

        if resolved_model_def.get("minimax_h3_viggle"):
            from services.managed_preprocessors import ensure_minimax_h3_lora_affine_maps
            ensure_minimax_h3_lora_affine_maps("viggle", widths=(8,))

        model = MiniMaxH3Model(
            model_filename=model_filename,
            model_def=resolved_model_def,
            text_encoder_filename=text_encoder_filename,
            dtype=dtype,
            minimax_h3_text_encoder=kwargs.get(
                "minimax_h3_text_encoder",
                (model_def or {}).get("minimax_h3_text_encoder_default", "nvfp4_awq"),
            ),
            VAE_upsampling=kwargs.get("VAE_upsampling"),
            minimax_h3_veda=kwargs.get("minimax_h3_veda", False),
        )
        pipe = {
            "transformer": model.transformer,
            **video_vae_offload_models(model.vae),
            "audio_vae": model.audio_vae,
        }
        if model.latent_upscaler is not None:
            pipe["latent_upscaler"] = model.latent_upscaler
        if not model.viggle:
            # Profile the two Qwen towers independently. Text-only FL2VA
            # never needs the vision tower, while Ref2VA can release it
            # before the 50-layer language model runs. This mirrors WanGP's
            # H3 memory layout and avoids pinning both large components as a
            # single co-resident conditioner.
            pipe.update({"text_encoder": model.conditioner.language_model,
                         "vision_encoder": model.conditioner.visual})
            if model.conditioner.qwen.text_connector is not None:
                pipe["text_connector"] = model.conditioner.qwen.text_connector
        if model.audio_only:
            from .dialogue import load_dialogue_whisper
            model.dialogue_whisper = load_dialogue_whisper()
            pipe["dialogue_whisper"] = model.dialogue_whisper
        return model, {
            "pipe": pipe,
            "workingVRAM": {
                "transformer": int((model_def or {}).get("minimax_h3_transformer_working_vram_gb", 10) * 1024),
                **(
                    {"latent_upscaler": 2048}
                    if model.latent_upscaler is not None
                    else {}
                ),
            },
        }

    @staticmethod
    def update_default_settings(base_model_type, model_def, ui_defaults):
        if base_model_type == "viggle_animate":
            from models.minimax_h3.viggle import normalize_settings
            normalize_settings(ui_defaults, validate_media=False)
            ui_defaults.setdefault("resolution", "auto480p")
            return
        fused_turbo = bool(
            (model_def or {}).get("minimax_h3_fused_turbo", False)
        )
        ui_defaults.update(
            {
                "num_inference_steps": (
                    _H3_FUSED_DEFAULT_EVALUATIONS if fused_turbo else 20
                ),
                "video_length": (
                    _H3_FUSED_RECOMMENDED_FRAMES
                    if fused_turbo
                    else _H3_MIN_FRAMES
                ),
                "resolution": "1152x640" if fused_turbo else "864x480",
                "guidance_scale": 1.0,
                "image_prompt_type": "",
                "video_prompt_type": "",
                "audio_prompt_type": "",
                "sliding_window_size": (
                    _H3_FUSED_RECOMMENDED_FRAMES
                    if fused_turbo
                    else _H3_MAX_FRAMES
                ),
                "sliding_window_overlap": _H3_OVERLAP_DEFAULT,
                "sliding_window_discard_last_frames": 0,
                "skip_steps_cache_type": "",
                "skip_steps_multiplier": 0.08,
                "skip_steps_start_step_perc": 25,
                "denoising_strength": 1.0,
                "masking_strength": 1.0,
                "override_attention": "sla" if fused_turbo else "",
            }
        )
        if (model_def or {}).get("minimax_h3_dasiwa"):
            baked_turbo = bool(model_def.get("minimax_h3_baked_turbo"))
            ui_defaults.update({"num_inference_steps": 8 if baked_turbo else 25,
                                "flow_shift": 9.0 if baked_turbo else 11.0,
                                "audio_flow_shift": 4.0,
                                "minimax_h3_turbo_mode": False,
                                "minimax_h3_turbo_preset": "",
                                "override_attention": ""})
        if base_model_type == _TTS_MODEL_TYPE:
            ui_defaults.update({"resolution": "32x32", "duration_seconds": 15, "video_length": 362,
                                "sliding_window_size": 362, "audio_prompt_type": "", "multi_prompts_gen_type": 2})
        if (model_def or {}).get("minimax_h3_hyperflow_flash"):
            from .hyperflow_flash import HYPERFLOW_SAMPLING_DEFAULTS

            ui_defaults.update(HYPERFLOW_SAMPLING_DEFAULTS, override_attention="sdpa")
        if (model_def or {}).get("minimax_h3_fasth3"):
            ui_defaults.update({"num_inference_steps": 8, "flow_shift": 12.0 if (model_def or {}).get("minimax_h3_fasth3_omniref") else 10.0,
                                "audio_flow_shift": 3.0, "override_attention": "sdpa",
                                "minimax_h3_turbo_mode": False, "minimax_h3_turbo_preset": "",
                                "video_length": 124, "sliding_window_size": 124,
                                "multi_prompts_gen_type": 2,
                                "minimax_h3_multi_window": False, "minimax_h3_reference_sequence": False})
        if (model_def or {}).get("minimax_h3_pika_flex"):
            from models.minimax_h3.pika_flex_assets import pika_flex_defaults

            ui_defaults.update(pika_flex_defaults(
                reference=base_model_type == _REF2VA_MODEL_TYPE,
                attention=ui_defaults.get("override_attention"),
            ))
        import_profile = (model_def or {}).get("minimax_h3_import_profile")
        if import_profile:
            ui_defaults.update({"num_inference_steps": import_profile["default_steps"],
                                "flow_shift": import_profile["video_shift"],
                                "audio_flow_shift": import_profile["audio_shift"],
                                "minimax_h3_turbo_mode": False, "minimax_h3_turbo_preset": ""})
            if (model_def or {}).get("minimax_h3_baked_turbo"):
                ui_defaults.update({"override_attention": "", "skip_steps_cache_type": ""})
        if (model_def or {}).get("minimax_h3_ptd_refasymopd") is True:
            from models.minimax_h3.ptd import PTD_REFERENCE_DETAIL

            ui_defaults.update(
                {
                    "num_inference_steps": 8,
                    "video_length": _H3_MIN_FRAMES,
                    "sliding_window_size": _H3_MIN_FRAMES,
                    "resolution": "864x480",
                    "guidance_scale": 1.0,
                    "guidance_phases": 1,
                    "flow_shift": 12.0,
                    "audio_flow_shift": 3.0,
                    "sample_solver": "euler",
                    "minimax_h3_reference_detail": PTD_REFERENCE_DETAIL,
                    "skip_steps_cache_type": "",
                    "denoising_strength": 1.0,
                    "masking_strength": 1.0,
                    "minimax_h3_multi_window": False,
                    "minimax_h3_reference_sequence": False,
                }
            )
        _apply_dwd_recipe_settings(ui_defaults, model_def)

    @staticmethod
    def fix_settings(base_model_type, settings_version, model_def, ui_defaults):
        if (model_def or {}).get("minimax_h3_hyperflow_flash"):
            from .hyperflow_flash import apply_flash_sampling_defaults

            apply_flash_sampling_defaults(ui_defaults)
        if base_model_type == "viggle_animate":
            from models.minimax_h3.viggle import normalize_settings
            normalize_settings(ui_defaults, validate_media=False)
            return
        if (model_def or {}).get("preserve_guide_frame_count"):
            # Source media preparation already owns the exact published
            # timeline and canvas. Only the denoising pass needs H3 alignment.
            return
        # Saved settings created before this family existed cannot need a
        # migration, but imported presets still need valid H3 geometry.
        from .packing import align_num_frames

        if base_model_type == _TTS_MODEL_TYPE:
            import math
            from .voice_audio import MIN_AUDIO_SECONDS, MAX_AUDIO_SECONDS, normalize_audio_settings
            try:
                seconds = float(ui_defaults.get("duration_seconds", 15))
            except (TypeError, ValueError):
                seconds = 15.0
            seconds = min(MAX_AUDIO_SECONDS, max(MIN_AUDIO_SECONDS, seconds)) if math.isfinite(seconds) else 15.0
            ui_defaults["duration_seconds"] = seconds
            normalize_audio_settings(ui_defaults, validate_prompt=False)
            return

        from models.minimax_h3.duration import apply_h3_duration_override
        model_def = apply_h3_duration_override(ui_defaults, model_def or {})
        maximum_frames = int(model_def.get("frames_maximum") or _H3_MAX_FRAMES)
        pika_flex = bool(model_def.get("minimax_h3_pika_flex"))
        minimum_frames = int(model_def.get("frames_minimum") or _H3_MIN_FRAMES)
        frame_step = int(model_def.get("frames_steps") or _H3_FRAME_STEP)

        try:
            requested_frames = int(ui_defaults.get("video_length", 124))
        except (TypeError, ValueError):
            requested_frames = 124
        omni_reference = base_model_type in {
            _REF2VA_MODEL_TYPE,
            _REF2VA_FULL_MODEL_TYPE,
        }
        aligned_frames = align_num_frames(max(1, requested_frames))
        omni_sequence = (
            omni_reference
            and ui_defaults.get("minimax_h3_reference_sequence") is True
        )
        native_omni_timeline = False
        if omni_sequence and ui_defaults.get("minimax_h3_sequence_continuity") is not False:
            try:
                requested_window = int(ui_defaults.get("sliding_window_size", maximum_frames))
            except (TypeError, ValueError, OverflowError):
                requested_window = maximum_frames
            native_window = normalize_h3_clip_frame_count(
                requested_window,
                maximum_frames=maximum_frames,
            )
            native_omni_timeline = requested_frames > native_window
        pika_sequence = False
        if pika_flex:
            from .pika_flex import pika_flex_sequence_enabled

            pika_sequence = pika_flex_sequence_enabled(
                ui_defaults,
                reference=omni_reference,
            )
        outpaint_text = str(ui_defaults.get("video_guide_outpainting") or "").strip()
        outpainting = bool(outpaint_text) and not outpaint_text.startswith("#")
        exact_outpaint_timeline = outpainting and ui_defaults.get("minimax_h3_multi_window") is True
        if pika_flex:
            if pika_sequence:
                # Only each native window follows Pika's 17*n+5 lattice.
                # Preserve the exact joined timeline so, for example, two
                # 124-frame windows with 18-frame overlap remain 230 frames.
                ui_defaults["video_length"] = max(
                    minimum_frames,
                    requested_frames,
                )
                try:
                    requested_window = int(
                        ui_defaults.get("sliding_window_size", minimum_frames)
                    )
                except (TypeError, ValueError):
                    requested_window = minimum_frames
                ui_defaults["sliding_window_size"] = normalize_h3_clip_frame_count(
                    requested_window,
                    minimum_frames=minimum_frames,
                    maximum_frames=maximum_frames,
                    frame_step=frame_step,
                )
                ui_defaults["sliding_window_overlap"] = normalize_h3_overlap_frames(
                    ui_defaults.get("sliding_window_overlap", _H3_OVERLAP_DEFAULT),
                    window_frames=ui_defaults["sliding_window_size"],
                )
            else:
                # Direct Pika passes can use the native 362-frame maximum.
                # Ignore stale legacy window values so they cannot shorten
                # an explicit single-pass duration.
                ui_defaults["video_length"] = normalize_h3_clip_frame_count(
                    requested_frames,
                    minimum_frames=minimum_frames,
                    maximum_frames=maximum_frames,
                    frame_step=frame_step,
                )
                ui_defaults["sliding_window_size"] = ui_defaults["video_length"]
                ui_defaults["sliding_window_overlap"] = 0
            ui_defaults["minimax_h3_multi_window"] = (
                pika_sequence and not omni_reference
            )
            ui_defaults["minimax_h3_reference_sequence"] = (
                pika_sequence and omni_reference
            )
            ui_defaults["minimax_h3_extended_duration"] = False
        elif not omni_reference:
            normalize_h3_window_geometry(ui_defaults, model_def)
        elif requested_frames <= maximum_frames + 1 and not (native_omni_timeline or exact_outpaint_timeline):
            ui_defaults["video_length"] = min(
                maximum_frames,
                max(_H3_MIN_FRAMES, aligned_frames),
            )
        elif omni_reference and not omni_sequence:
            ui_defaults["video_length"] = maximum_frames
        else:
            # Native Ref2VA sequences retain the same output timeline when
            # the queue merges defaults or the user restores saved settings.
            ui_defaults["video_length"] = max(
                _H3_MIN_FRAMES,
                requested_frames,
            )

        if pika_flex:
            if not pika_sequence:
                ui_defaults["sliding_window_size"] = ui_defaults["video_length"]
        else:
            try:
                requested_window = int(
                    ui_defaults.get("sliding_window_size", maximum_frames)
                )
            except (TypeError, ValueError):
                requested_window = maximum_frames
            aligned_window = align_num_frames(max(1, requested_window))
            ui_defaults["sliding_window_size"] = min(
                maximum_frames,
                max(_H3_MIN_FRAMES, aligned_window),
            )
        if (
            not pika_flex and not omni_reference
            and ui_defaults.get("minimax_h3_multi_window") is not True
        ):
            ui_defaults["video_length"] = min(
                ui_defaults["video_length"],
                ui_defaults["sliding_window_size"],
            )
        if pika_flex:
            ui_defaults["sliding_window_overlap"] = (
                normalize_h3_overlap_frames(
                    ui_defaults.get(
                        "sliding_window_overlap",
                        _H3_OVERLAP_DEFAULT,
                    ),
                    window_frames=ui_defaults["sliding_window_size"],
                )
                if pika_sequence
                else 0
            )
        else:
            raw_overlap = ui_defaults.get(
                "sliding_window_overlap",
                _H3_OVERLAP_DEFAULT,
            )
            # Existing Maestro H3 presets used a zero/one-frame anchor. Upgrade
            # that legacy default once for both FL2VA and Ref2VA.
            if settings_version < 2.58 and raw_overlap in (None, 0, 1, "1"):
                raw_overlap = _H3_OVERLAP_DEFAULT
            ui_defaults["sliding_window_overlap"] = normalize_h3_overlap_frames(
                raw_overlap,
                window_frames=ui_defaults["sliding_window_size"],
            )
        ui_defaults["sliding_window_discard_last_frames"] = 0
        ui_defaults["resolution"] = _normalize_h3_resolution(
            ui_defaults.get("resolution", "864x480"),
            preserve_canvas=outpainting or bool((model_def or {}).get("minimax_h3_pika_flex")),
        )
        ui_defaults["guidance_scale"] = 1.0
        if (model_def or {}).get("minimax_h3_pika_flex"):
            from models.minimax_h3.pika_flex_assets import pika_flex_defaults
            from models.minimax_h3.pika_flex import normalize_pika_flex_steps

            try:
                requested_steps = normalize_pika_flex_steps(
                    ui_defaults.get("num_inference_steps")
                )
            except ValueError:
                # Saved settings may predate the exposed range. Migrate an
                # unsupported legacy value to the official six-step default.
                requested_steps = normalize_pika_flex_steps()

            ui_defaults.update(pika_flex_defaults(
                reference=omni_reference,
                attention=ui_defaults.get("override_attention"),
            ))
            # Keep the selected experimental count and already validated
            # role-specific sequence switch/geometry when restoring the other
            # model-owned recipe settings.
            ui_defaults["num_inference_steps"] = requested_steps
            ui_defaults["minimax_h3_multi_window"] = (
                pika_sequence and not omni_reference
            )
            ui_defaults["minimax_h3_reference_sequence"] = (
                pika_sequence and omni_reference
            )
            if pika_sequence:
                try:
                    requested_window = int(
                        ui_defaults.get("sliding_window_size", minimum_frames)
                    )
                except (TypeError, ValueError):
                    requested_window = minimum_frames
                ui_defaults["sliding_window_size"] = normalize_h3_clip_frame_count(
                    requested_window,
                    minimum_frames=minimum_frames,
                    maximum_frames=maximum_frames,
                    frame_step=frame_step,
                )
                ui_defaults["sliding_window_overlap"] = normalize_h3_overlap_frames(
                    ui_defaults.get("sliding_window_overlap", _H3_OVERLAP_DEFAULT),
                    window_frames=ui_defaults["sliding_window_size"],
                )
            else:
                ui_defaults["sliding_window_size"] = ui_defaults["video_length"]
                ui_defaults["sliding_window_overlap"] = 0
        if (model_def or {}).get("minimax_h3_fasth3"):
            ui_defaults.update({"num_inference_steps": 8, "flow_shift": 12.0 if (model_def or {}).get("minimax_h3_fasth3_omniref") else 10.0,
                                "audio_flow_shift": 3.0, "override_attention": "sdpa",
                                "minimax_h3_turbo_mode": False, "minimax_h3_turbo_preset": "",
                                "skip_steps_cache_type": "", "minimax_h3_extended_duration": False,
                                "minimax_h3_multi_window": False, "minimax_h3_reference_sequence": False,
                                "sliding_window_size": ui_defaults.get("video_length", 124)})
            ui_defaults["multi_prompts_gen_type"] = 2
        if (model_def or {}).get("minimax_h3_fused_turbo", False):
            try:
                ui_defaults["num_inference_steps"] = (
                    _normalize_h3_fused_steps(
                        ui_defaults.get("num_inference_steps")
                    )
                )
            except ValueError:
                # Older previews always forced four steps, so an unrelated
                # stale value should migrate to that prior behavior.
                ui_defaults["num_inference_steps"] = (
                    _H3_FUSED_DEFAULT_EVALUATIONS
                )
            ui_defaults["minimax_h3_turbo_mode"] = False
            ui_defaults["minimax_h3_turbo_preset"] = ""
            ui_defaults["skip_steps_cache_type"] = ""
            ui_defaults["override_attention"] = _normalize_h3_fused_attention(
                ui_defaults.get("override_attention")
            )
        if (model_def or {}).get("minimax_h3_baked_turbo"):
            from .imported import normalize_baked_h3_attention, normalize_baked_h3_request
            ui_defaults["override_attention"] = normalize_baked_h3_attention(
                ui_defaults.get("override_attention")
            )
            try:
                normalize_baked_h3_request(ui_defaults, model_def)
            except ValueError:
                # Migrate stale settings, while generation validation remains strict.
                ui_defaults["num_inference_steps"] = ((model_def or {}).get("minimax_h3_import_profile") or {}).get("default_steps", 8)
                ui_defaults["minimax_h3_turbo_mode"] = False
                ui_defaults["minimax_h3_turbo_preset"] = ""
                ui_defaults["skip_steps_cache_type"] = ""
        ui_defaults.setdefault("denoising_strength", 1.0)
        ui_defaults.setdefault("masking_strength", 1.0)
        cache_value = float(ui_defaults.get("skip_steps_multiplier", 0.08))
        ui_defaults["skip_steps_multiplier"] = (
            _LEGACY_FIRST_BLOCK_CACHE_THRESHOLDS.get(cache_value, cache_value)
        )
        if ui_defaults.get("skip_steps_cache_type") not in {
            "",
            "first_block",
        }:
            ui_defaults["skip_steps_cache_type"] = ""
        _apply_dwd_recipe_settings(ui_defaults, model_def)

    @staticmethod
    def custom_prompt_preprocess(
        prompt,
        window_no=1,
        total_windows=1,
        prompts=None,
        model_def=None,
        **kwargs,
    ):
        """Pace one full H3 shot prompt across automatic continuations."""

        if (model_def or {}).get("minimax_h3_viggle", False):
            from models.minimax_h3.viggle import PROMPT
            return PROMPT

        is_source_extension = (
            int(window_no or 1) == 1
            and kwargs.get("video_source") is not None
            and "V" in str(kwargs.get("image_prompt_type") or "")
        )
        if is_source_extension:
            prompt = enforce_h3_source_continuation_prompt(prompt)
            print(
                "[MiniMax H3 Extend] Enforcing uninterrupted same-shot "
                "continuity at the source boundary."
            )

        if (model_def or {}).get("omni_reference", False):
            return prompt
        # Multiple prompt lines are already an explicit user-authored mapping
        # of one prompt per window. Never rewrite that advanced workflow.
        if isinstance(prompts, (list, tuple)) and len(prompts) > 1:
            return prompt
        if int(window_no or 1) == 1 and int(total_windows or 1) > 1:
            print(
                "[MiniMax H3] Auto-pacing one full-shot prompt across "
                f"{int(total_windows)} continuation windows."
            )
        return pace_h3_sliding_window_prompt(
            prompt,
            window_no,
            total_windows,
            fps=kwargs.get("fps", 24),
            current_video_length=kwargs.get("current_video_length"),
            requested_frames_to_generate=kwargs.get(
                "requested_frames_to_generate"
            ),
            num_frames_generated=kwargs.get("num_frames_generated", 0),
            reuse_frames=kwargs.get("reuse_frames", 0),
        )

    @staticmethod
    def validate_generative_settings(base_model_type, model_def, inputs):
        """Enforce H3's single-pass and continuation geometry server-side."""
        if (model_def or {}).get("minimax_h3_pika_flex"):
            from models.minimax_h3.pika_flex_assets import pika_flex_capabilities

            reference = base_model_type == _REF2VA_MODEL_TYPE
            try:
                validate_pika_flex_single_pass_request(inputs, model_def)
                capabilities = pika_flex_capabilities(reference=reference)
                allowed = {
                    value for preset in capabilities["resolution_presets"].values()
                    for value in preset["values"].values()
                }
                if inputs.get("resolution") not in allowed:
                    tiers = capabilities["resolution_preset_order"]
                    tier_list = ", ".join(tiers[:-1]) + f", or {tiers[-1]}"
                    raise ValueError(
                        f"Pika H3 Flex requires one of its configured {tier_list} canvas sizes."
                    )
                if float(inputs.get("fps", 24)) != 24:
                    raise ValueError("Pika H3 Flex requires 24 fps.")
            except (ValueError, TypeError) as error:
                return str(error)
            return None
        if (
            base_model_type in {
                "viggle_remake_swap",
                "viggle_remake_swap_aligned",
                "viggle_remake_edit",
            }
            or (model_def or {}).get("minimax_h3_aligned_guide") is True
        ):
            from models.minimax_h3.viggle_remake import validate_remake_inputs

            try:
                aligned_guide = (model_def or {}).get("minimax_h3_aligned_guide") is True
                if aligned_guide and (
                    (model_def or {}).get("omni_reference") is not True
                    or (model_def or {}).get("minimax_h3_lora_workflow") != "ref2va"
                ):
                    return "BFS Aligned Swap requires its Ref2VA model profile."
                validate_remake_inputs(inputs, aligned_guide=aligned_guide)
                if aligned_guide:
                    from models.minimax_h3.viggle_remake import (
                        validate_aligned_guide_lora_names,
                    )

                    validate_aligned_guide_lora_names(
                        inputs.get("activated_loras") or ()
                    )
            except ValueError as error:
                return str(error)
            return None
        if base_model_type == "minimax_h3_regenerate_ic":
            return None if inputs.get("video_guide") else "Choose a source draft for Regenerate 2K IC."
        if (model_def or {}).get("minimax_h3_fasth3"):
            if (model_def or {}).get("minimax_h3_fasth3_omniref"):
                from models.minimax_h3.fasth3_omniref import validate_request as validate_fasth3_request
            else:
                from models.minimax_h3.fasth3 import validate_fasth3_request
            try:
                validate_fasth3_request(inputs)
            except (ValueError, TypeError) as error:
                return str(error)
        if base_model_type == "viggle_animate":
            from models.minimax_h3.viggle import normalize_settings
            try:
                normalize_settings(inputs)
            except (ValueError, TypeError) as error:
                return str(error)
            return None
        if base_model_type == _TTS_MODEL_TYPE:
            from .voice_audio import normalize_audio_settings
            try:
                normalize_audio_settings(inputs)
                if int(inputs.get("num_inference_steps", 20)) < 2:
                    return "H3 Voice Audio requires at least two denoising steps"
            except (ValueError, TypeError) as error:
                return str(error)
            return None
        from models.minimax_h3.duration import apply_h3_duration_override
        model_def = apply_h3_duration_override(inputs, model_def or {})
        maximum_frames = int(model_def.get("frames_maximum") or _H3_MAX_FRAMES)
        if model_def.get("minimax_h3_baked_turbo"):
            from .imported import normalize_baked_h3_request
            try:
                normalize_baked_h3_request(inputs, model_def)
            except ValueError as error:
                return str(error)
        custom = inputs.get("custom_settings") or {}
        try:
            from models.minimax_h3.two_pass import (
                H3_TWO_PASS_ENABLED,
                has_h3_edit_mask_or_outpainting,
                normalize_two_pass_settings,
                resolve_h3_sample_solver,
                two_pass_unavailable_reason,
            )

            two_pass_settings = normalize_two_pass_settings(custom, model_def)
        except (ValueError, TypeError) as error:
            return str(error)

        if model_def.get("minimax_h3_fused_turbo") is True:
            try:
                setting = int(inputs.get("self_refiner_setting", 0) or 0)
            except (TypeError, ValueError):
                return "H3 Self Refiner setting must be Disabled, P1, or P2."
            if setting not in (0, 1, 2):
                return "H3 Self Refiner setting must be Disabled, P1, or P2."
            if setting > 0:
                if inputs.get("audio_only") is True or model_def.get("minimax_h3_audio_only") is True:
                    return "H3 Fused Self Refiner requires generated video frames."
                sample_solver = resolve_h3_sample_solver(
                    inputs.get("sample_solver"), model_def
                )
                if sample_solver != "euler":
                    return "H3 Fused Self Refiner requires the Euler sampler."
                if inputs.get("skip_steps_cache_type") not in (None, ""):
                    return "H3 Fused Self Refiner requires No Skipping."
                try:
                    uncertainty = float(inputs.get("self_refiner_f_uncertainty", 0.0) or 0.0)
                    certain_percentage = float(
                        inputs.get("self_refiner_certain_percentage", 0.999)
                    )
                except (TypeError, ValueError):
                    return "H3 Self Refiner uncertainty settings must be numbers."
                if not 0.0 <= uncertainty <= 1.0:
                    return "H3 Self Refiner uncertainty must be between 0 and 1."
                if not 0.0 <= certain_percentage <= 1.0:
                    return "H3 Self Refiner certainty percentage must be between 0 and 1."
                raw_plan = inputs.get("self_refiner_plan")
                if isinstance(raw_plan, str) and raw_plan.strip().lower() == "default":
                    plans, plan_error = [[]], ""
                else:
                    from shared.utils.self_refiner import normalize_self_refiner_plan

                    plans, plan_error = normalize_self_refiner_plan(
                        raw_plan, max_plans=1
                    )
                if plan_error:
                    return plan_error
                if len(plans) > 1 and any(plans[1:]):
                    return "H3 Fused Self Refiner supports one plan; remove rules after ';'."
                try:
                    step_count = int(inputs.get("num_inference_steps", 4))
                except (TypeError, ValueError):
                    return "H3 Fused Self Refiner plan requires a valid step count."
                for rule in plans[0] if plans else ():
                    try:
                        start = int(rule.get("start", rule.get("begin")))
                        end = int(rule.get("end", rule.get("stop")))
                        passes = int(rule.get("steps", rule.get("anneal", 1)))
                    except (AttributeError, TypeError, ValueError):
                        return "H3 Fused Self Refiner plan entries must use start, end, and steps."
                    if start < 0 or end < start or end >= step_count or passes < 1:
                        return "H3 Fused Self Refiner plan steps must fit the selected denoising schedule."

        hyperflow_flash = model_def.get("minimax_h3_hyperflow_flash") is True
        if hyperflow_flash:
            from models.minimax_h3.two_pass import resolve_h3_sample_solver
            from models.minimax_h3.turbo import (
                find_minimax_h3_accelerators,
                minimax_h3_turbo_preset_for_path,
            )

            try:
                steps = int(inputs.get("num_inference_steps", 6))
                phases = int(inputs.get("guidance_phases", 1))
                scale = float(inputs.get("guidance_scale", 1.0))
                video_shift = float(inputs.get("flow_shift", 12.0))
                audio_shift = float(inputs.get("audio_flow_shift", 3.0))
                strength = float(inputs.get("denoising_strength", 1.0))
            except (TypeError, ValueError):
                return "HyperFlow Flash requires 4, 6, or 8 Euler evaluations, CFG 1, and fixed shifts 12/3."
            if steps not in (4, 6, 8):
                return "HyperFlow Flash phase 1 supports exactly 4, 6, or 8 evaluations."
            solver = resolve_h3_sample_solver(inputs.get("sample_solver"), model_def)
            if solver != "euler":
                return "HyperFlow Flash requires the Euler sampler."
            if phases != 1:
                return "Use the H3 Two-Pass setting for HyperFlow Flash's second phase."
            if scale != 1.0 or video_shift != 12.0 or audio_shift != 3.0:
                return "HyperFlow Flash requires guidance scale 1 and video/audio shifts 12/3."
            if strength != 1.0:
                return "HyperFlow Flash requires full denoising strength 1.0."
            if inputs.get("skip_steps_cache_type") not in (None, ""):
                return "HyperFlow Flash does not support step caching."
            if custom.get("audio_refinement", "none") == "enabled":
                return "HyperFlow Flash does not support Audio Refinement."
            if inputs.get("_face_refinement") or inputs.get("face_refinement"):
                return "HyperFlow Flash does not support face refinement."
            if has_h3_edit_mask_or_outpainting(inputs):
                return "HyperFlow Flash does not support video edit masks or outpainting."
            selected_loras = (
                inputs.get("activated_loras")
                or inputs.get("loras_selected")
                or ()
            )
            selected_loras = (
                selected_loras
                if isinstance(selected_loras, (list, tuple))
                else [selected_loras]
            )
            old_hyperflow = any(
                (minimax_h3_turbo_preset_for_path(str(path)) or {}).get("id")
                == "hyperflow-ref2va-8step"
                for path in selected_loras
            )
            if old_hyperflow:
                return (
                    "The existing eight-step HyperFlow Ref2VA LoRA is for the "
                    "ordinary H3 Ref2VA checkpoint, not HyperFlow Flash."
                )
            if find_minimax_h3_accelerators(selected_loras):
                return (
                    "HyperFlow Flash has its own checkpoint schedule and does "
                    "not support additional H3 Turbo, PDD, Pika, or DMAD accelerators."
                )
            inputs.update({
                "sample_solver": "euler",
                "guidance_scale": 1.0,
                "flow_shift": 12.0,
                "audio_flow_shift": 3.0,
                "skip_steps_cache_type": "",
                "minimax_h3_turbo_mode": False,
                "minimax_h3_turbo_preset": "",
            })
        dwd_steps = int(model_def.get("dwd", 0) or 0)
        if dwd_steps:
            if base_model_type not in {_MODEL_TYPE, _FULL_MODEL_TYPE}:
                return "pi-H3 DWD requires a dedicated FL2VA Frames model."
            try:
                steps = int(inputs.get("num_inference_steps", dwd_steps))
                phases = int(inputs.get("guidance_phases", 1))
                guidance_scale = float(inputs.get("guidance_scale", 1.0))
                video_shift = float(inputs.get("flow_shift", 12.0))
                audio_shift = float(inputs.get("audio_flow_shift", 3.0))
                denoising_strength = float(
                    inputs.get("denoising_strength", 1.0)
                )
            except (TypeError, ValueError):
                return f"pi-H3 DWD requires its fixed {dwd_steps}-step Euler recipe."
            if steps != dwd_steps:
                return f"pi-H3 DWD requires exactly {dwd_steps} denoising evaluations."
            if resolve_h3_sample_solver(inputs.get("sample_solver"), model_def) != "euler":
                return "pi-H3 DWD requires the Euler sampler."
            if phases != 1:
                return "pi-H3 DWD requires exactly one guidance phase."
            if guidance_scale != 1.0:
                return "pi-H3 DWD requires guidance scale 1.0 (CFG 1)."
            if video_shift != 12.0 or audio_shift != 3.0:
                return "pi-H3 DWD requires video/audio flow shifts 12/3."
            if denoising_strength != 1.0:
                return "pi-H3 DWD requires full denoising strength 1.0."
            if two_pass_settings[H3_TWO_PASS_ENABLED] == "on":
                return "pi-H3 DWD does not support H3 Two-Pass."
            if custom.get("audio_refinement", "none") == "enabled":
                return "pi-H3 DWD does not support Audio Refinement."
            if inputs.get("_face_refinement") or inputs.get("face_refinement"):
                return "pi-H3 DWD does not support face refinement."
            if inputs.get("skip_steps_cache_type") not in (None, ""):
                return "pi-H3 DWD does not support step caching."
            raw_sigmas = inputs.get("custom_sigmas")
            if raw_sigmas not in (None, ""):
                from .pi_h3 import pi_h3_sigmas

                try:
                    if isinstance(raw_sigmas, str):
                        values = [
                            float(value.strip())
                            for value in raw_sigmas.replace(";", ",").split(",")
                            if value.strip()
                        ]
                    else:
                        values = [float(value) for value in raw_sigmas]
                except (TypeError, ValueError):
                    return "pi-H3 DWD custom sigmas must match its trained schedule."
                trained = pi_h3_sigmas(dwd_steps, 12.0)
                if len(values) != len(trained) or any(
                    abs(actual - expected) > 1e-5
                    for actual, expected in zip(values, trained)
                ):
                    return "pi-H3 DWD custom sigmas must match its trained schedule."
        ptd_refasymopd = (
            model_def.get(
                "minimax_h3_ptd_refasymopd",
                model_def.get("ptd", False),
            )
            is True
        )
        if ptd_refasymopd:
            if two_pass_settings[H3_TWO_PASS_ENABLED] == "on":
                return "PTD RefAsymOPD cannot use H3 Two-Pass."
            try:
                steps = int(inputs.get("num_inference_steps", 8))
                guide_phases = int(inputs.get("guidance_phases", 1))
                guidance_scale = float(inputs.get("guidance_scale", 1.0))
                flow_shift = float(inputs.get("flow_shift", 12.0))
                audio_flow_shift = float(inputs.get("audio_flow_shift", 3.0))
                denoising_strength = float(
                    inputs.get("denoising_strength", 1.0)
                )
            except (TypeError, ValueError):
                return "PTD RefAsymOPD settings must use its fixed eight-step recipe."
            if steps != 8:
                return "PTD RefAsymOPD requires exactly eight denoising evaluations."
            sample_solver = resolve_h3_sample_solver(
                inputs.get("sample_solver"), model_def
            )
            if sample_solver != "euler":
                return (
                    "PTD RefAsymOPD requires the Euler sampler; the effective "
                    f"sampler is '{sample_solver}'. Choose Euler."
                )
            if guide_phases != 1:
                return "PTD RefAsymOPD uses exactly one guidance phase."
            if guidance_scale != 1.0:
                return "PTD RefAsymOPD requires guidance scale 1.0 (CFG 1)."
            if flow_shift != 12.0 or audio_flow_shift != 3.0:
                return "PTD RefAsymOPD requires video/audio flow shifts 12/3."
            if denoising_strength != 1.0:
                return "PTD RefAsymOPD requires full denoising strength 1.0."
            if inputs.get("skip_steps_cache_type") not in (None, ""):
                return "PTD RefAsymOPD does not support skip-step caches."
            if custom.get("audio_refinement", "none") == "enabled":
                return "PTD RefAsymOPD does not support Audio Refinement."
            if inputs.get("_face_refinement") or inputs.get("face_refinement"):
                return "PTD RefAsymOPD does not support face refinement."
            from models.minimax_h3.ptd import PTD_REFERENCE_DETAIL

            inputs["minimax_h3_reference_detail"] = PTD_REFERENCE_DETAIL

        if two_pass_settings[H3_TWO_PASS_ENABLED] == "on":
            if model_def.get("minimax_h3_two_pass_compatible") is not True:
                return "H3 Two-Pass is available only for compatible standard H3 recipes."
            from .turbo import find_minimax_h3_pdd_loras

            selected_loras = (
                inputs.get("activated_loras")
                or inputs.get("loras_selected")
                or ()
            )
            pdd_active = bool(find_minimax_h3_pdd_loras(selected_loras))
            video_prompt = str(inputs.get("video_prompt_type") or "")
            control_video = "G" in video_prompt and "V" in video_prompt
            reason = two_pass_unavailable_reason(
                model_def,
                pdd_active=pdd_active,
                has_control_video=control_video,
                has_source_video=(
                    inputs.get("input_video") is not None
                    or inputs.get("video_guide") is not None
                ),
                has_edit_mask=has_h3_edit_mask_or_outpainting(inputs),
                denoising_strength=float(
                    inputs.get("denoising_strength", 1.0)
                ),
                audio_refinement=custom.get("audio_refinement") == "enabled",
                face_refinement=bool(
                    inputs.get("_face_refinement")
                    or inputs.get("face_refinement")
                ),
                audio_only=bool(model_def.get("minimax_h3_audio_only")),
            )
            if reason:
                return reason
            sample_solver = resolve_h3_sample_solver(
                inputs.get("sample_solver"), model_def
            )
            if sample_solver != "euler":
                return (
                    "H3 Two-Pass requires the Euler sampler; the effective "
                    f"sampler is '{sample_solver}'. Choose an Euler H3 recipe."
                )
        if custom.get("audio_refinement") == "enabled":
            if (model_def or {}).get("lock_inference_steps") or (model_def or {}).get("minimax_h3_fused_turbo"):
                return "Audio refinement is unavailable for fixed-step PDD and fused Turbo variants"
            source = str(inputs.get("audio_prompt_type") or "")
            if (not (model_def or {}).get("omni_reference") and any(flag in source for flag in "AK")) or "D" in source:
                return "Audio refinement is unavailable while a source soundtrack controls generation"
        if (model_def or {}).get("vdn"):
            if inputs.get("minimax_h3_turbo_mode"):
                return "Use the dedicated VDN Turbo 8 Steps preset with H3 VDN"
            inputs["override_attention"] = "sdpa"

        if (model_def or {}).get("minimax_h3_fused_turbo", False):
            from models.minimax_h3.fused_turbo import validate_fused_h3_loras

            try:
                validate_fused_h3_loras(inputs.get("activated_loras"))
                inputs["num_inference_steps"] = _normalize_h3_fused_steps(
                    inputs.get("num_inference_steps")
                )
            except ValueError as error:
                return str(error)
            inputs["guidance_scale"] = 1.0
            inputs["flow_shift"] = 12.0
            inputs["audio_flow_shift"] = 3.0
            inputs["minimax_h3_turbo_mode"] = False
            inputs["minimax_h3_turbo_preset"] = ""
            inputs["skip_steps_cache_type"] = ""
            inputs["override_attention"] = _normalize_h3_fused_attention(
                inputs.get("override_attention")
            )

        omni_reference = base_model_type in {
            _REF2VA_MODEL_TYPE,
            _REF2VA_FULL_MODEL_TYPE,
        }
        video_prompt_type = str(inputs.get("video_prompt_type") or "")
        audio_prompt_type = str(inputs.get("audio_prompt_type") or "")
        if not omni_reference:
            frozen_video_mode = "2" in audio_prompt_type
            control_video = (
                "G" in video_prompt_type
                and "V" in video_prompt_type
                and inputs.get("video_guide") is not None
            )
            try:
                denoising_strength = float(
                    inputs.get("denoising_strength", 1.0)
                )
                masking_strength = float(
                    inputs.get("masking_strength", 1.0)
                )
            except (TypeError, ValueError):
                return "MiniMax H3 video editing strengths must be numbers from 0 to 1."
            if not 0.0 <= denoising_strength <= 1.0:
                return "MiniMax H3 denoising strength must be between 0 and 1."
            if not 0.0 <= masking_strength <= 1.0:
                return "MiniMax H3 masking strength must be between 0 and 1."
            inputs["denoising_strength"] = denoising_strength
            inputs["masking_strength"] = masking_strength
            # Video-to-audio freezes the source pictures. A remembered edit
            # mask/mode is intentionally inert so switching the Audio behavior
            # dropdown cannot make this workflow demand a mask it will not use.
            if frozen_video_mode:
                inputs["video_mask"] = None
                inputs["denoising_strength"] = 1.0
                inputs["masking_strength"] = 1.0
            elif "A" in video_prompt_type:
                if not control_video:
                    return (
                        "MiniMax H3 masked video editing requires a Control "
                        "Video and Use Control Video."
                    )
                if inputs.get("video_mask") is None:
                    return (
                        "MiniMax H3 masked video editing requires a mask video "
                        "(white is the selected area)."
                    )
            elif "N" in video_prompt_type:
                return (
                    "MiniMax H3 Outside Mask editing requires a mask video."
                )
            else:
                inputs["video_mask"] = None
            if not control_video:
                inputs["denoising_strength"] = 1.0
                inputs["masking_strength"] = 1.0
            if frozen_video_mode:
                if "A" in audio_prompt_type or "K" in audio_prompt_type:
                    return (
                        "MiniMax H3 video-to-audio cannot also use a source "
                        "soundtrack."
                    )
                if (
                    "G" not in video_prompt_type
                    or "V" not in video_prompt_type
                    or inputs.get("video_guide") is None
                ):
                    return (
                        "MiniMax H3 video-to-audio requires a Control Video "
                        "and Use Control Video."
                    )
                # A previously loaded soundtrack is not part of this mode.
                # Clear it before WGP's generic audio mux path can mistake it
                # for the requested output soundtrack.
                inputs["audio_guide"] = None
                inputs["audio_guide2"] = None
            if "K" in audio_prompt_type:
                if (
                    "G" not in video_prompt_type
                    or "V" not in video_prompt_type
                    or inputs.get("video_guide") is None
                ):
                    return (
                        "MiniMax H3 Control-Video Audio mode requires a "
                        "Control Video and Use Control Video."
                    )
                from shared.utils.audio_video import extract_audio_tracks

                try:
                    if extract_audio_tracks(
                        inputs["video_guide"],
                        query_only=True,
                    ) == 0:
                        return "The selected MiniMax H3 Control Video has no audio track."
                except Exception as error:
                    return (
                        "Unable to inspect the MiniMax H3 Control Video's "
                        f"audio track: {error}"
                    )
            if "A" in audio_prompt_type and inputs.get("audio_guide") is None:
                return "MiniMax H3 Soundtrack mode requires an uploaded Soundtrack."
            if not any(flag in audio_prompt_type for flag in "AK"):
                inputs["audio_guide"] = None
                inputs["audio_guide2"] = None
        if "F" in str(inputs.get("video_prompt_type") or ""):
            if omni_reference:
                return (
                    "Timed frame injection is available with MiniMax H3 "
                    "First / Last, not H3 Omni references."
                )
            image_refs = list(inputs.get("image_refs") or ())
            frame_positions = [
                item
                for item in str(inputs.get("frames_positions") or "")
                .replace(",", " ")
                .split()
                if item
            ]
            if not image_refs:
                return "Add at least one Frame before enabling H3 frame injection."
            if len(image_refs) != len(frame_positions):
                return (
                    "MiniMax H3 needs one position per injected Frame; "
                    f"received {len(image_refs)} images and "
                    f"{len(frame_positions)} positions."
                )
        try:
            requested_frames = int(inputs.get("video_length", _H3_MIN_FRAMES))
        except (TypeError, ValueError):
            requested_frames = _H3_MIN_FRAMES

        omni_sequence = (
            omni_reference
            and inputs.get("minimax_h3_reference_sequence") is True
        )
        if not omni_reference:
            # The memory policy below may turn a native-sized request into
            # several smaller passes. Decide whether to snap the total only
            # after that effective window is known, just as the planner does.
            inputs["video_length"] = max(_H3_MIN_FRAMES, requested_frames)
            inputs["sliding_window_size"] = normalize_h3_clip_frame_count(
                inputs.get("sliding_window_size", maximum_frames),
                maximum_frames=maximum_frames,
            )
        elif not omni_sequence:
            inputs["video_length"] = min(
                maximum_frames,
                max(_H3_MIN_FRAMES, align_h3_num_frames(max(1, requested_frames))),
            )
            inputs["sliding_window_size"] = inputs["video_length"]
        else:
            try:
                requested_window = int(inputs.get("sliding_window_size", maximum_frames))
            except (TypeError, ValueError, OverflowError):
                requested_window = maximum_frames
            window_frames = normalize_h3_clip_frame_count(
                requested_window,
                maximum_frames=maximum_frames,
            )
            # The planner splits a native sequence on its exact output clock.
            # Only denoising passes land on the H3 lattice. Rounding 230 total
            # frames to 243 would need a third pass after two 124-frame windows
            # with 18 shared frames, making the renderer reuse the last prompt.
            exact_sequence_timeline = (
                requested_frames > window_frames
                and inputs.get("minimax_h3_sequence_continuity") is not False
            )
            exact_outpaint_timeline = (
                inputs.get("minimax_h3_multi_window") is True
                and bool(str(inputs.get("video_guide_outpainting") or "").strip())
                and not str(inputs.get("video_guide_outpainting") or "").strip().startswith("#")
            )
            if (
                requested_frames <= maximum_frames + 1
                and not exact_sequence_timeline
                and not exact_outpaint_timeline
            ):
                requested_frames = min(
                    maximum_frames,
                    max(
                        _H3_MIN_FRAMES,
                        align_h3_num_frames(max(1, requested_frames)),
                    ),
                )
            else:
                requested_frames = max(_H3_MIN_FRAMES, requested_frames)
            inputs["video_length"] = requested_frames
            inputs["sliding_window_size"] = window_frames
            inputs["sliding_window_overlap"] = normalize_h3_overlap_frames(
                inputs.get(
                    "sliding_window_overlap",
                    _H3_OVERLAP_DEFAULT,
                ),
                window_frames=inputs["sliding_window_size"],
            )

        if omni_reference and not omni_sequence:
            inputs["sliding_window_overlap"] = normalize_h3_overlap_frames(
                inputs.get(
                    "sliding_window_overlap",
                    _H3_OVERLAP_DEFAULT,
                ),
                window_frames=inputs["sliding_window_size"],
            )

        inputs["sliding_window_discard_last_frames"] = (
            resolve_h3_long_sequence_discard_frames(
                inputs.get("custom_settings"),
                enabled=(
                    not omni_reference
                    and inputs.get("minimax_h3_multi_window") is True
                    and int(inputs.get("video_length") or 0)
                    > int(inputs.get("sliding_window_size") or 0)
                ),
            )
        )
        inputs["sliding_window_overlap_noise"] = 0
        inputs["sliding_window_color_correction_strength"] = 0
        try:
            import torch

            detected_vram_gb = (
                torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
                if torch.cuda.is_available()
                else 0.0
            )
        except Exception:
            detected_vram_gb = 0.0
        try:
            import psutil

            detected_ram_gb = psutil.virtual_memory().total / (1024 ** 3)
        except Exception:
            detected_ram_gb = None
        adjustment = apply_h3_window_memory_policy(
            inputs,
            model_def or {"omni_reference": omni_reference},
            {"gpu_vram_gb": detected_vram_gb, "ram_gb": detected_ram_gb},
        )
        if adjustment:
            if adjustment.get("unsupported"):
                return adjustment["message"]
            print(
                "[MiniMax H3] VRAM-aware FL2VA window: "
                f"{adjustment['gpu_vram_gb']:.1f} GB, "
                f"{adjustment['resolution']}, "
                f"{adjustment['requested_window_frames']} -> "
                f"{adjustment['effective_window_frames']} frames. "
                "Requested output duration is unchanged."
            )
        if not omni_reference:
            normalize_h3_window_geometry(inputs, model_def)
        if (
            not omni_reference
            and inputs.get("minimax_h3_multi_window") is not True
        ):
            inputs["video_length"] = min(
                inputs["video_length"],
                inputs["sliding_window_size"],
            )
        # The memory policy may shorten the pass after the first overlap
        # validation. Re-cap it so history always leaves at least one legal
        # 17*n+5 target chunk for either FL2VA or Ref2VA to generate.
        inputs["sliding_window_overlap"] = normalize_h3_overlap_frames(
            inputs.get(
                "sliding_window_overlap",
                _H3_OVERLAP_DEFAULT,
            ),
            window_frames=inputs["sliding_window_size"],
        )
        return None
