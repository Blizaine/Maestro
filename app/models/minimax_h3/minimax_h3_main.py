"""Native MiniMax H3 Base (T2VA / FL2VA / Ref2VA) runtime for Maestro.

The sampling contract follows the official Diffusers implementation pinned in
``UPSTREAM.md``.  Model construction is checkpoint-shaped so MMGP can stream
Comfy-Org's compact consumer weights on machines that cannot hold the full
42.5 GB stack in VRAM at once.
"""

from __future__ import annotations

import math
import os
from contextlib import nullcontext
from functools import partial, wraps

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import init_empty_weights
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
from tqdm import tqdm

from mmgp import offload, quant_router
from shared.qtypes.int8_convrot import install_native_lora_forwards
from shared.utils import files_locator as fl

from .audio_vae import AutoencoderKLMiniMaxH3Audio
from .aligned_guide import (
    aligned_guide_visual_condition as _aligned_guide_visual_condition,
    prepare_control_video_tensor,
)
from .checkpoint import (
    _rename_video_vae_key,
    preprocess_audio_vae_state_dict,
    preprocess_conditioner_state_dict,
    preprocess_native_video_vae_state_dict,
)
from .conditioner import MiniMaxH3Conditioner, MiniMaxH3Qwen3VL, build_h3_processor, load_h3_qwen_config
from .convrot_layout import (
    convrot_quantization_info_from_file,
    has_convrot_layout,
    restore_interleaved_h3_qkv,
)
from .vae_upsampler import (
    X2_VAE_VALUE,
    resize_video_canvas_uint8,
    resolve_x2_vae_checkpoint,
    verify_x2_vae_checkpoint,
)
from .packing import (
    MINIMAX_H3_AUDIO_CHANNELS,
    MINIMAX_H3_FPS,
    MINIMAX_H3_FRAMES_PER_CHUNK,
    MINIMAX_H3_KEYFRAME_ENCODE_SEED,
    MINIMAX_H3_KEYFRAME_NOISE_AUG,
    MINIMAX_H3_MAX_DURATION,
    MINIMAX_H3_MIN_DURATION,
    MINIMAX_H3_PIXEL_MEAN,
    MINIMAX_H3_PIXEL_STD,
    align_num_frames,
    audio_latent_num_frames,
    build_packed_sequence,
    build_row_timesteps,
    keyframe_condition_noise,
    patchify_video_latents,
    prepare_keyframe_image,
    unpack_audio_tokens,
    unpatchify_video_tokens,
    video_latent_num_frames,
)
from .runtime import runtime
from .prompt_cache import H3PromptEncodingAborted, MiniMaxH3PromptCache
from .ref2va import (
    MiniMaxH3PreparedReference,
    build_ref2va_packed_sequence,
    prepare_references,
    trim_reference_num_frames,
)
from .reference_handoff import compile_ref2va_prompt_handoff
from .handoff_metadata import capture_reference_handoff
from .reference_manifest import apply_exact_drive_audio_prompt_contract
from .reference_compression import (
    resolve_h3_reference_lora,
    compact_ref2va_packed_layout,
    kept_reference_tokens,
    submit_reference_masks,
    validate_h3_reference_compression_request,
)
from .scheduler import (
    MiniMaxH3Scheduler,
    res_multistep_update,
)
from .singularity import validate_minimax_h3_singularity_checkpoint
from .first_block_cache import MiniMaxH3FirstBlockCache
from .fused_turbo import (
    FUSED_H3_MAX_EVALUATIONS,
    FUSED_H3_MIN_EVALUATIONS,
)
from .lora_compatibility import validate_minimax_h3_loras
from .transformer import (
    MiniMaxH3Transformer,
    _activation_chunk_tokens,
    get_linear_split_map,
)
from .turbo import (
    MINIMAX_H3_TURBO_MIN_STEPS,
    find_minimax_h3_accelerators,
    find_minimax_h3_pdd_loras,
    find_minimax_h3_turbo_loras,
    h3_scheduler_grid_points,
    minimax_h3_adapter_workflow,
    minimax_h3_turbo_preset_for_path,
)
from .pi_h3 import (
    PI_H3_AUDIO_TAIL_LATENTS,
    _map_pi_h3_audio_sigmas,
    _scale_pi_h3_initial_noise,
    pi_h3_adapter_steps,
    pi_h3_dwd_adapter_steps,
    pi_h3_sigmas,
)
from .pdd import (
    PDD_NUM_EVALUATIONS,
    install_pdd_parallel_heads,
    release_pdd_parallel_heads,
)
from .ptd import install_ptd_relative_heads
from .video_vae import AutoencoderKLMiniMaxH3
from .video_vae_assets import is_light_video_vae_checkpoint


# Only `_run_h3_two_pass` can place this identity token in a phase-two request.
# It distinguishes the configured second-pass schedule (which may be 2–3 steps)
# from a normal Turbo LoRA request, whose published minimum remains enforced.
_H3_TWO_PASS_PHASE2_VALIDATION_TOKEN = object()


def _set_h3_generation_shifts(
    video_scheduler,
    audio_scheduler,
    *,
    default_video_shift: float,
    default_audio_shift: float,
    model_def: dict | None = None,
    turbo_lora_paths=(),
    requested_video_shift=None,
    allow_video_shift_override: bool = True,
) -> None:
    """Reset reusable H3 schedulers and apply a recipe-owned video shift."""

    video_scheduler.set_shift(default_video_shift)
    audio_scheduler.set_shift(default_audio_shift)
    if not allow_video_shift_override:
        return
    recipe_shift = None
    for path in turbo_lora_paths or ():
        preset = minimax_h3_turbo_preset_for_path(str(path))
        if not preset or str(preset.get("runtime") or "standard_lora") != "standard_lora":
            continue
        settings = preset.get("generation_settings") or {}
        if isinstance(settings, dict) and "flow_shift" in settings:
            recipe_shift = settings["flow_shift"]
            break
    if recipe_shift is not None:
        requested_video_shift = recipe_shift
    elif not bool((model_def or {}).get("flow_shift", False)):
        # WanGP has a generic hidden flow_shift fallback even for models that
        # do not expose that control. It is not an H3 request override.
        return
    if requested_video_shift in (None, ""):
        return
    if isinstance(requested_video_shift, bool):
        raise ValueError("MiniMax H3 flow shift must be a positive number.")
    try:
        shift = float(requested_video_shift)
    except (TypeError, ValueError) as error:
        raise ValueError(
            "MiniMax H3 flow shift must be a positive number."
        ) from error
    if not math.isfinite(shift) or shift <= 0:
        raise ValueError("MiniMax H3 flow shift must be a positive number.")
    video_scheduler.set_shift(shift)


def _set_pika_flex_schedules(
    video_scheduler,
    audio_scheduler,
    device,
    steps: int,
) -> None:
    """Apply Pika Flex's independently shifted released or resampled grids."""

    from .pika_flex import pika_flex_sigmas

    video_scheduler.set_shift(12.0)
    audio_scheduler.set_shift(3.0)
    video_scheduler.set_solver("euler")
    audio_scheduler.set_solver("euler")
    video_scheduler.set_timesteps(
        sigmas=pika_flex_sigmas(12.0, steps),
        device=device,
    )
    audio_scheduler.set_timesteps(
        sigmas=pika_flex_sigmas(3.0, steps),
        device=device,
    )


VIDEO_LATENTS_MEAN = (
    0.858090341091156,
    -0.9606591463088989,
    1.0661640167236328,
    -0.5090325474739075,
    -0.2727581858634949,
    -1.3675414323806763,
    -0.2553254961967468,
    -0.26907554268836975,
    -0.5376840829849243,
    -0.0464097298681736,
    0.6657370328903198,
    0.19690127670764923,
    -0.5460608005523682,
    -0.4035342037677765,
    -0.23683024942874908,
    0.25928452610969543,
    -0.30133944749832153,
    0.211341992020607,
    -1.1206848621368408,
    0.3581933379173279,
    -0.04225143790245056,
    0.2604829967021942,
    0.22864092886447906,
    0.7056031823158264,
)
VIDEO_LATENTS_STD = (
    1.2223774194717407,
    1.2767263650894165,
    1.6831774711608887,
    1.7549455165863037,
    1.5636216402053833,
    2.194143533706665,
    0.9653137922286987,
    1.0569885969161987,
    0.841948926448822,
    0.7729952931404114,
    1.8955937623977661,
    0.946841835975647,
    0.7996809482574463,
    0.44988900423049927,
    0.7197399735450745,
    0.6936293244361877,
    2.961095094680786,
    2.7694199085235596,
    3.0496184825897217,
    2.1088054180145264,
    3.276226282119751,
    3.1627357006073,
    2.2816812992095947,
    2.6127843856811523,
)
AUDIO_LATENTS_MEAN = (
    -0.020211687488382354,
    0.3876466479950502,
    -0.04398279799186767,
    -0.28591514936373,
    0.08179686214561671,
    -0.35782641352446604,
    0.040623809960919084,
    -0.01552534501956604,
    -0.223362481667332,
    0.1821006842509091,
    0.2941778783780663,
    -0.07901167601970885,
    -0.056815072777201,
    -0.3699028221860095,
    -0.31616315591624855,
    0.5905951377425391,
    -0.052139568068853864,
    0.013673160263486295,
    -0.03691647864630577,
    0.09732660653298163,
    -0.3394662328788498,
    -0.30685677538541667,
    -0.24504598907458763,
    -0.034698524462007344,
    0.02868032184767538,
    -0.21217779266454084,
    -0.1678263169941987,
    0.3221287889040614,
    -0.1223055851554907,
    0.4356604928128464,
    -0.0502599202236253,
    0.3979258376211797,
)
AUDIO_LATENTS_STD = (
    1.6895524230479284,
    2.76263727217653,
    1.7945344281264435,
    1.6801681847309828,
    1.6390226546605453,
    2.7788298348882177,
    1.7659090095747236,
    1.6199757612137327,
    2.6336525640336896,
    1.8539356672817833,
    2.5056497896915633,
    1.811019237886178,
    1.9579657790720237,
    1.6685498243529284,
    1.4922469314453364,
    3.298670198067373,
    1.9491804496832168,
    1.8720003270431442,
    1.8334080103291832,
    1.6488070416529093,
    1.6176957696319716,
    1.9131449234774398,
    1.5695245398428617,
    1.6943659940415912,
    1.8318420762504692,
    1.5540637421583379,
    1.9344930328968526,
    1.599198216109855,
    1.718045989838149,
    1.6307219190837705,
    1.8661226051202384,
    1.5613768203168363,
)

MINIMAX_H3_AUDIO_SAMPLE_RATE = 32000


def normalize_h3_overlap_frames(frame_count: int) -> int:
    """Round an overlap to H3's legal ``17 * n + 1`` lattice."""

    frame_count = int(frame_count or 0)
    if frame_count < 0:
        raise ValueError("MiniMax H3 overlap must be zero or a positive frame count.")
    if frame_count == 0:
        return 0
    return max(
        1,
        ((frame_count - 1 + MINIMAX_H3_FRAMES_PER_CHUNK // 2)
         // MINIMAX_H3_FRAMES_PER_CHUNK)
        * MINIMAX_H3_FRAMES_PER_CHUNK
        + 1,
    )


def floor_h3_overlap_frames(frame_count: int) -> int:
    """Floor a short continuation to the nearest usable H3 overlap."""

    frame_count = int(frame_count or 0)
    if frame_count <= 0:
        return 0
    return max(
        1,
        ((frame_count - 1) // MINIMAX_H3_FRAMES_PER_CHUNK)
        * MINIMAX_H3_FRAMES_PER_CHUNK
        + 1,
    )


def _keyframe_latent_stats_cpu() -> tuple[torch.Tensor, torch.Tensor]:
    """Return the official FL2VA keyframe normalization tensors on CPU.

    H3 rounds encoded keyframes to float16, promotes them back to float32,
    and normalizes them on CPU before returning the packed rows to the GPU.
    Maestro sets a CUDA default device globally, so an omitted ``device``
    here would silently put these constants on CUDA and break that contract.
    """
    means = torch.tensor(
        VIDEO_LATENTS_MEAN,
        dtype=torch.float32,
        device=torch.device("cpu"),
    ).view(1, -1, 1, 1, 1)
    stds = torch.tensor(
        VIDEO_LATENTS_STD,
        dtype=torch.float32,
        device=torch.device("cpu"),
    ).view(1, -1, 1, 1, 1)
    return means, stds


def _first_path(value):
    if isinstance(value, (list, tuple)):
        return value[0]
    return value


def _verify_pika_flex_base_checkpoint(
    model_filename,
    transformer_path: str,
    *,
    reference: bool,
) -> None:
    """Pin-check Flex's sole native FP8 checkpoint before model allocation."""

    if isinstance(model_filename, (list, tuple)) and len(model_filename) != 1:
        raise ValueError("Pika H3 Flex requires one pinned base transformer checkpoint.")
    from .pika_flex_assets import verify_pika_flex_checkpoint

    verify_pika_flex_checkpoint(transformer_path, reference=reference)


def _tensor_to_pil(image) -> Image.Image | None:
    if image is None:
        return None
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if not isinstance(image, torch.Tensor):
        return Image.fromarray(np.asarray(image).astype(np.uint8)).convert("RGB")

    tensor = image.detach().to("cpu")
    if tensor.ndim == 4:
        tensor = tensor[:, 0]
    if tensor.ndim != 3:
        raise ValueError(f"MiniMax H3 keyframes must be CHW tensors, got {tuple(tensor.shape)}.")
    if tensor.dtype == torch.uint8:
        pixels = tensor.permute(1, 2, 0).numpy()
    else:
        pixels = tensor.float().clamp(-1, 1).add(1).mul(127.5).round().to(torch.uint8)
        pixels = pixels.permute(1, 2, 0).numpy()
    return Image.fromarray(pixels).convert("RGB")


def _normalized_video_to_cpu_uint8(video: torch.Tensor) -> torch.Tensor:
    """Convert normalized ``[C,F,H,W]`` video to compact CPU bytes in bounded chunks."""
    if not torch.is_tensor(video) or video.ndim != 4:
        raise ValueError("MiniMax H3 output video must have shape [C,F,H,W].")
    if video.dtype == torch.uint8:
        return video.detach().to("cpu").contiguous()
    source = video.detach().to("cpu")
    output = torch.empty(source.shape, dtype=torch.uint8, device="cpu")
    for start in range(0, int(source.shape[1]), 8):
        stop = min(start + 8, int(source.shape[1]))
        # float() aliases CPU float32 inputs. Clone only this bounded chunk
        # before in-place normalization so caller-owned control/frozen buffers
        # are never modified.
        pixels = source[:, start:stop].float().clone().clamp_(-1.0, 1.0)
        pixels.add_(1.0).mul_(127.5).clamp_(0.0, 255.0)
        output[:, start:stop].copy_(pixels.to(torch.uint8))
    return output


def _as_video_tensor(input_video) -> torch.Tensor | None:
    """Normalize a continuation tensor to channel/time/height/width form."""

    if input_video is None or not isinstance(input_video, torch.Tensor):
        return None
    continuation = input_video
    if continuation.ndim == 3:
        continuation = continuation.unsqueeze(1)
    if continuation.ndim != 4 or continuation.shape[1] < 1:
        return None
    return continuation


def _prepare_control_video_tensor(
    video,
    height: int,
    width: int,
) -> torch.Tensor | None:
    """Normalize a control video to CPU ``CTHW`` pixels in ``[-1, 1]``."""
    return prepare_control_video_tensor(video, height, width)


def _resize_video_mask(
    mask: torch.Tensor,
    latent_shape: tuple[int, int, int],
    clip_length: int,
    temporal_ratio: int,
) -> torch.Tensor:
    """Project a white-edit/black-preserve video mask onto H3 latents.

    H3's VAE encodes 17-frame clips into a non-uniform temporal lattice.  A
    plain trilinear resize therefore shifts masks relative to the source
    motion.  This follows WanGP v12.44's native FL2VA inpainting mapping:
    select the same source frames used by each latent, then resize only the
    resulting latent-space mask.
    """

    if not isinstance(mask, torch.Tensor):
        mask = torch.as_tensor(mask)
    if mask.ndim == 3:
        mask = mask.unsqueeze(0)
    if mask.ndim != 4 or int(mask.shape[1]) < 1:
        raise ValueError(
            "MiniMax H3 masks must be a channel/time/height/width tensor; "
            f"received {tuple(mask.shape)}."
        )

    latent_t, latent_h, latent_w = (int(value) for value in latent_shape)
    mask = mask[:1].unsqueeze(0).float()
    if float(mask.amin()) < -0.01:
        mask = mask.add(1.0).mul(0.5)
    elif float(mask.amax()) > 1.01:
        mask = mask.div(255.0)
    mask = mask.clamp(0.0, 1.0)

    pad_frames = (-int(mask.shape[2])) % int(clip_length)
    if pad_frames:
        mask = F.pad(mask, (0, 0, 0, 0, 0, pad_frames), mode="replicate")
    offsets = torch.cat(
        (
            torch.zeros(1, dtype=torch.long, device=mask.device),
            torch.arange(
                1,
                int(clip_length),
                int(temporal_ratio),
                device=mask.device,
            ),
        )
    )
    starts = torch.arange(
        0,
        int(mask.shape[2]),
        int(clip_length),
        device=mask.device,
    )
    frame_indices = (starts[:, None] + offsets[None]).flatten()[:latent_t]
    mask = mask.index_select(2, frame_indices)
    return F.interpolate(
        mask,
        size=(latent_t, latent_h, latent_w),
        mode="nearest",
    ).ge(0.5).float()


def _reinject_video_source(
    video_rows: torch.Tensor,
    source_rows: torch.Tensor,
    noise_rows: torch.Tensor,
    editable_mask_rows: torch.Tensor | None,
    sigma: torch.Tensor | float,
    buffer_rows: torch.Tensor,
    preserved_sigma=None,
) -> None:
    """Re-inject a source video at the next H3 noise level.

    With no mask this implements ordinary video-to-video denoising.  With a
    mask, white values remain editable while black values are restored from
    the source for the configured masking-strength portion of the schedule.
    """

    torch.lerp(source_rows, noise_rows, sigma if preserved_sigma is None else preserved_sigma, out=buffer_rows)
    if editable_mask_rows is None:
        video_rows.copy_(buffer_rows)
    else:
        video_rows.lerp_(buffer_rows, 1.0 - editable_mask_rows)


def _report_h3_preview_error(callback, error) -> None:
    """Report an optional preview failure without interrupting generation."""

    report = getattr(callback, "preview_error", None)
    if callable(report):
        try:
            report(error)
        except Exception:
            pass


def _h3_video_scheduler_step(
    scheduler,
    model_output: torch.Tensor,
    timestep,
    sample: torch.Tensor,
    *,
    callback,
    index: int,
    audio_only: bool,
    frozen_target_video,
    generated_video_row_count: int,
    pika_noise_generator=None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run one H3 video update, capturing its existing x0 only for due previews."""

    wants_preview = getattr(callback, "wants_preview", None) if callback is not None else None
    preview_due = False
    if (
        generated_video_row_count > 0
        and not audio_only
        and frozen_target_video is None
        and callable(wants_preview)
    ):
        try:
            preview_due = bool(wants_preview(index))
        except Exception as error:
            _report_h3_preview_error(callback, error)

    if pika_noise_generator is not None:
        from .pika_flex import pika_flex_step

        sigma = scheduler.sigmas[index]
        next_sigma = scheduler.sigmas[index + 1]
        preview_clean = None
        if preview_due:
            preview_clean = (
                sample.float()
                + sigma.to(device=sample.device, dtype=torch.float32)
                * model_output.float()
            )
        updated = pika_flex_step(
            sample,
            model_output,
            float(sigma.item()),
            float(next_sigma.item()),
            pika_noise_generator,
        )
        return updated, preview_clean

    if preview_due:
        prev_sample, denoised = scheduler.step(
            model_output,
            timestep,
            sample,
            return_dict=False,
            return_denoised=True,
        )
        return prev_sample, denoised

    prev_sample = scheduler.step(
        model_output,
        timestep,
        sample,
        return_dict=False,
    )[0]
    return prev_sample, None


def _pika_flex_update_generated_audio_rows(
    audio_target_rows: torch.Tensor,
    audio_velocity_rows: torch.Tensor,
    generated_audio_local_indices: torch.Tensor,
    audio_scheduler,
    index: int,
    noise_generator,
) -> None:
    """Update only generated audio rows, leaving all conditioning rows intact."""

    if generated_audio_local_indices.numel() == 0:
        return
    from .pika_flex import pika_flex_step

    sample = audio_target_rows[generated_audio_local_indices]
    prediction = audio_velocity_rows[generated_audio_local_indices]
    updated = pika_flex_step(
        sample,
        prediction,
        float(audio_scheduler.sigmas[index].item()),
        float(audio_scheduler.sigmas[index + 1].item()),
        noise_generator,
    )
    audio_target_rows[generated_audio_local_indices] = updated


def _pika_flex_generated_audio_local_indices(
    num_audio_latents: int,
    target_condition_audio_latents: int,
    device,
) -> torch.Tensor:
    """Return generated target-audio rows, excluding clean exact-drive rows.

    The indices are local to the generated target audio after packed reference
    rows have been sliced away. H3 audio is channel-major, so the frozen prefix
    must be omitted independently from each stereo channel.
    """

    conditioned = min(
        int(num_audio_latents),
        max(0, int(target_condition_audio_latents)),
    )
    return torch.cat(
        [
            torch.arange(conditioned, num_audio_latents, device=device),
            torch.arange(
                num_audio_latents + conditioned,
                num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS,
                device=device,
            ),
        ]
    )


def _prepare_h3_clean_preview(
    callback,
    denoised_rows: torch.Tensor | None,
    video_rows: torch.Tensor,
    *,
    condition_row_count: int,
    generated_row_count: int,
    index: int,
    final_index: int,
    denoising_start_step: int,
    mask_end_step: int,
    source_video_rows: torch.Tensor | None,
    editable_mask_rows: torch.Tensor | None,
    num_latent_frames: int,
    latent_height: int,
    latent_width: int,
    patch_size,
) -> torch.Tensor | None:
    """Decode a due clean estimate while preserving H3 conditioning semantics."""

    if denoised_rows is None:
        return None
    try:
        target_rows = video_rows[condition_row_count:]
        if index == final_index:
            # The terminal state may include source reinjection or fixed rows;
            # use the exact rows that the final decoder will receive.
            preview_rows = target_rows
        else:
            clean_generated_rows = denoised_rows
            if source_video_rows is not None and index < denoising_start_step:
                clean_generated_rows = source_video_rows[:generated_row_count].clone()
            elif (
                source_video_rows is not None
                and index < mask_end_step
                and editable_mask_rows is not None
            ):
                source_clean_rows = source_video_rows[:generated_row_count].to(
                    clean_generated_rows
                )
                editable_rows = editable_mask_rows[:generated_row_count].to(
                    clean_generated_rows
                )
                clean_generated_rows = torch.lerp(
                    source_clean_rows,
                    clean_generated_rows,
                    editable_rows,
                )

            # H3 target-conditioned rows are not stepped by the scheduler.
            # Retain them after the generated clean rows so unpacking sees the
            # complete target timeline without ever including prefix rows.
            target_condition_rows = target_rows[generated_row_count:]
            if target_condition_rows.shape[0]:
                preview_rows = torch.cat(
                    (clean_generated_rows, target_condition_rows),
                    dim=0,
                )
            else:
                preview_rows = clean_generated_rows

        return unpatchify_video_tokens(
            preview_rows,
            num_latent_frames,
            latent_height,
            latent_width,
            24,
            patch_size,
        ).squeeze(0).detach()
    except Exception as error:
        _report_h3_preview_error(callback, error)
        return None


def _build_frozen_control_video(
    input_frames,
    input_video,
    frame_num: int,
    prefix_frames_count: int,
    height: int,
    width: int,
) -> torch.Tensor:
    """Build the exact visual timeline used by H3 video-to-audio mode.

    ``input_video`` is the previous window overlap. WGP may already prepend
    that overlap to ``input_frames``; this helper detects that combined guide
    shape and keeps only its fresh tail, returning one complete window for
    Maestro's ordinary sliding-window assembler.
    """

    control = _prepare_control_video_tensor(input_frames, height, width)
    if control is None or int(control.shape[1]) < 1:
        raise ValueError(
            "MiniMax H3 video-to-audio mode requires a readable Control Video."
        )

    requested = max(1, int(frame_num))
    continuation = _prepare_control_video_tensor(input_video, height, width)
    prefix_count = (
        min(
            max(0, int(prefix_frames_count or 0)),
            int(continuation.shape[1]),
            requested,
        )
        if continuation is not None
        else 0
    )
    pieces: list[torch.Tensor] = []
    if prefix_count:
        pieces.append(continuation[:, -prefix_count:])

    remaining = requested - prefix_count
    if remaining:
        # WGP normally prepends the same visual overlap to its processed
        # guide. Once that overlap is supplied explicitly above, take the
        # *tail* of the combined guide so those frames are not duplicated.
        fresh = (
            control[:, -remaining:]
            if prefix_count and int(control.shape[1]) > remaining
            else control[:, :remaining]
        )
        if int(fresh.shape[1]) < remaining:
            # A duration can land a few frames above the decoded source after
            # H3's 17*n+5 alignment. Hold the final source frame rather than
            # introducing a gray pad or silently shortening the output.
            fresh = torch.cat(
                [
                    fresh,
                    fresh[:, -1:].repeat(1, remaining - int(fresh.shape[1]), 1, 1),
                ],
                dim=1,
            )
        pieces.append(fresh)
    return torch.cat(pieces, dim=1) if len(pieces) > 1 else pieces[0]


def _split_continuation_video(
    input_video,
    prefix_frames_count: int,
    *,
    has_explicit_start: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """Split a legal overlap into exact history and a regenerated boundary.

    H3's overlap lattice is ``17*n+1``. The first ``17*n`` frames become
    clean multi-frame history conditions; the final frame remains the normal
    FL2VA first-frame anchor. The outer window assembler later removes the
    complete overlap, so only newly generated frames enter the joined movie.
    """

    if has_explicit_start:
        return None, None, 0
    continuation = _as_video_tensor(input_video)
    if continuation is None:
        return None, None, 0
    try:
        requested_raw = int(prefix_frames_count or 0)
    except (TypeError, ValueError):
        requested_raw = 0
    if requested_raw <= 0:
        return None, None, 0
    requested = normalize_h3_overlap_frames(requested_raw)
    continuation_count = min(requested, int(continuation.shape[1]))
    if continuation_count < requested:
        continuation_count = floor_h3_overlap_frames(continuation_count)
    if continuation_count <= 0:
        return None, None, 0
    boundary = continuation[:, -1:]
    history = (
        continuation[:, -continuation_count:-1]
        if continuation_count > 1
        else None
    )
    return history, boundary, continuation_count


def _last_continuation_frame(input_video, prefix_frames_count: int):
    """Compatibility helper returning the regenerated overlap boundary."""

    _, boundary, _ = _split_continuation_video(
        input_video,
        prefix_frames_count,
    )
    return boundary


def _resolve_h3_injected_frame_conditions(
    frames_to_inject,
    frames_relative_positions_list,
    *,
    history_count: int,
    target_frame_num: int,
):
    """Pair injected pictures with valid target-local frame indices.

    The shared scheduler reports positions relative to the complete pass,
    including carried motion history. H3's ``frame`` anchor is relative to
    the newly generated target, so that history prefix is removed once here.
    """

    frames = list(frames_to_inject or ())
    positions = list(frames_relative_positions_list or ())
    if len(frames) != len(positions):
        raise ValueError(
            "MiniMax H3 needs one injected-frame position per injected image; "
            f"received {len(frames)} images and {len(positions)} positions."
        )
    resolved = []
    for image, raw_position in zip(frames, positions):
        try:
            frame_index = int(raw_position) - int(history_count)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"MiniMax H3 received an invalid injected-frame position {raw_position!r}."
            ) from error
        if 0 <= frame_index < int(target_frame_num):
            resolved.append((image, frame_index))
    return resolved


def _prepare_stereo_waveform(
    waveform,
    sample_rate: int | None,
    sample_count: int,
    *,
    pad: bool = True,
) -> torch.Tensor | None:
    """Convert sample-major or channel-major audio to 32 kHz stereo."""

    if waveform is None or sample_count <= 0:
        return None
    audio = torch.as_tensor(waveform, dtype=torch.float32, device="cpu")
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    elif audio.ndim == 2:
        if audio.shape[0] not in (1, MINIMAX_H3_AUDIO_CHANNELS):
            if audio.shape[1] in (1, MINIMAX_H3_AUDIO_CHANNELS):
                audio = audio.transpose(0, 1)
            else:
                raise ValueError(
                    "MiniMax H3 continuation audio must be mono or stereo; "
                    f"got {tuple(audio.shape)}."
                )
    else:
        raise ValueError(
            "MiniMax H3 continuation audio must be one- or two-dimensional; "
            f"got {tuple(audio.shape)}."
        )
    if audio.shape[0] == 1:
        audio = audio.expand(MINIMAX_H3_AUDIO_CHANNELS, -1).contiguous()
    elif audio.shape[0] != MINIMAX_H3_AUDIO_CHANNELS:
        audio = audio[:MINIMAX_H3_AUDIO_CHANNELS]

    sample_rate = int(sample_rate or MINIMAX_H3_AUDIO_SAMPLE_RATE)
    if sample_rate <= 0:
        raise ValueError("MiniMax H3 continuation audio needs a positive sample rate.")
    if sample_rate != MINIMAX_H3_AUDIO_SAMPLE_RATE:
        import torchaudio.functional as audio_functional

        # MMGP sets the default device to CUDA. Torchaudio also creates
        # scalar helpers without an explicit device, even for a CPU waveform.
        # Keep those allocations on CPU until the audio encoder needs CUDA.
        with torch.device("cpu"):
            audio = audio_functional.resample(
                audio,
                sample_rate,
                MINIMAX_H3_AUDIO_SAMPLE_RATE,
            )
    audio = audio[..., :sample_count]
    if pad and audio.shape[-1] < sample_count:
        audio = F.pad(audio, (0, sample_count - audio.shape[-1]))
    return audio.contiguous()


def _strip_transformer_wrappers(
    state_dict,
    quantization_map=None,
    tied_weights_map=None,
    *,
    interleave_qkv: bool = True,
):
    # ConvRot exports store fused QKV rows in Comfy's native grouped
    # [Q, K, V] order. Preserve that order for the grouped MMGP split used by
    # INT8 ConvRot checkpoints. Only older checkpoint definitions that declare
    # the official head-interleaved layout need this physical reorder.
    if interleave_qkv and any(key.endswith(".qkv_proj.weight") for key in state_dict):
        restore_interleaved_h3_qkv(state_dict)
    prefixes = ("model.diffusion_model.", "diffusion_model.", "module.")

    def strip(mapping):
        if mapping is None:
            return None
        normalized = {}
        for key, value in mapping.items():
            while any(key.startswith(prefix) for prefix in prefixes):
                for prefix in prefixes:
                    if key.startswith(prefix):
                        key = key[len(prefix) :]
                        break
            if key.startswith("transformer_blocks."):
                for branch in ("linear_attention", "softmax_gate", "to_out_linear"):
                    if f".attn.{branch}." in key:
                        key = "blocks." + key[len("transformer_blocks."):]
                        key = key.replace(f".attn.{branch}.", f".attn.vdn.{branch}.")
                        break
            normalized[key] = value
        return normalized

    return strip(state_dict), strip(quantization_map), strip(tied_weights_map)


def _normalize_conditioner_checkpoint_namespaces(
    state_dict,
    quantization_map=None,
    tied_weights_map=None,
):
    """Map every supported Qwen checkpoint layout onto Maestro's wrapper.

    Comfy's NVFP4 export already uses ``model.*`` while BF16, Quanto INT8,
    and GGUF files can wrap the Qwen model under ``language_model.*`` or
    ``model.language_model.*``. Apply the same renames to quantization and
    tied-weight metadata. Reject conflicting aliases instead of silently
    dropping a state or metadata entry.
    """

    prefixes = (
        ("text_encoder.model.language_model.", "model."),
        ("text_encoder.model.visual.", "visual."),
        ("text_encoder.language_model.", "model."),
        ("text_encoder.model.", "model."),
        ("text_encoder.visual.", "visual."),
        ("model.language_model.", "model."),
        ("model.visual.", "visual."),
        ("language_model.", "model."),
    )

    def normalize_name(name):
        if not isinstance(name, str):
            return name
        for source_prefix, target_prefix in prefixes:
            if name.startswith(source_prefix):
                return target_prefix + name[len(source_prefix) :]
        return name

    def normalize_tied_value(value):
        if isinstance(value, str):
            return normalize_name(value)
        if isinstance(value, list):
            return [normalize_tied_value(item) for item in value]
        if isinstance(value, tuple):
            return tuple(normalize_tied_value(item) for item in value)
        return value

    def safely_equal_without_tensor_comparison(left, right):
        """Compare simple metadata without invoking tensor equality."""
        if left is right:
            return True
        if type(left) is not type(right):
            return False
        if isinstance(left, (str, bytes, int, float, complex, bool, type(None))):
            return left == right
        if isinstance(left, (list, tuple)):
            return len(left) == len(right) and all(
                safely_equal_without_tensor_comparison(a, b)
                for a, b in zip(left, right)
            )
        if isinstance(left, dict) and all(
            isinstance(key, str) for key in (*left, *right)
        ):
            return left.keys() == right.keys() and all(
                safely_equal_without_tensor_comparison(left[key], right[key])
                for key in left
            )
        # State tensors and unknown metadata objects are only considered equal
        # when they are the same object. Comparing tensors can read/materialize
        # billions of checkpoint elements and is unnecessary for collision
        # handling.
        return False

    def normalize(mapping, *, mapping_name, tied=False):
        if mapping is None:
            return None
        normalized = {}
        original_names = {}
        for key, value in mapping.items():
            normalized_key = normalize_name(key)
            normalized_value = normalize_tied_value(value) if tied else value
            if normalized_key in normalized:
                if safely_equal_without_tensor_comparison(
                    normalized[normalized_key], normalized_value
                ):
                    continue
                raise ValueError(
                    "Conflicting conditioner checkpoint namespace aliases in "
                    f"{mapping_name} for {normalized_key!r}: "
                    f"{original_names[normalized_key]!r} and {key!r}"
                )
            normalized[normalized_key] = normalized_value
            original_names[normalized_key] = key
        return normalized

    return (
        normalize(state_dict, mapping_name="state_dict"),
        normalize(quantization_map, mapping_name="quantization_map"),
        normalize(tied_weights_map, mapping_name="tied_weights_map", tied=True),
    )


def probe_h3_checkpoint(
    filename: str,
) -> dict[str, int | bool | str | tuple | list[str] | None]:
    """Inspect H3 tensor headers before allocating its 20B/33B network."""

    state_dict, metadata = quant_router.load_metadata_state_dict(filename)
    metadata_quantization_format = str(
        (metadata or {}).get("quantization_format", "")
    ).lower()
    convrot = (
        "convrot" in metadata_quantization_format
        or has_convrot_layout(state_dict)
    )
    # Apply the same SafeTensor namespace cleanup used by the full loader,
    # without reordering QKV rows. The metadata-only tensors retain dtype and
    # shape, so this can distinguish FP32 compressed AdaLN projections before
    # building the very large transformer.
    state_dict, _, _ = _strip_transformer_wrappers(
        state_dict,
        interleave_qkv=False,
    )
    table = None
    for key, tensor in state_dict.items():
        if key == "adaln_t_table":
            table = tensor
            break
    if table is None:
        from .hyperflow_flash import probe_flash_checkpoint

        flash = probe_flash_checkpoint(state_dict, metadata)
        return {
            "compressed_modulation": False,
            "adaln_curve_grid": None,
            "time_embed_dim": int(flash.get("time_embed_dim", 2688)),
            "convrot": convrot,
            "quantization_format": metadata_quantization_format,
            "convrot_group_size": None,
            "fp32_adaln_modules": [],
            **flash,
        }
    if len(table.shape) != 2 or int(table.shape[0]) < 2:
        raise ValueError(f"Invalid H3 AdaLN curve table shape: {tuple(table.shape)}")
    if not table.dtype.is_floating_point:
        raise ValueError("The H3 AdaLN curve must use unquantized floating-point storage.")
    adaln_weight_suffix = ".adaln_proj.linear.weight"
    fp32_adaln_modules = []
    for name, tensor in state_dict.items():
        if not name.endswith(adaln_weight_suffix) or tensor.dtype != torch.float32:
            continue
        module_name = name[: -len(".weight")]
        if module_name == "final_layer.adaln_proj.linear":
            fp32_adaln_modules.append(module_name)
        elif module_name.startswith("blocks."):
            block_index = module_name[len("blocks.") :].split(".", 1)[0]
            if (
                block_index.isdecimal()
                and int(block_index) < 50
                and module_name == f"blocks.{block_index}.adaln_proj.linear"
            ):
                fp32_adaln_modules.append(module_name)
    return {
        "compressed_modulation": True,
        "adaln_curve_grid": int(table.shape[0]),
        "time_embed_dim": int(table.shape[1]),
        "convrot": convrot,
        "quantization_format": metadata_quantization_format,
        "convrot_group_size": None,
        "fp32_adaln_modules": sorted(fp32_adaln_modules),
    }


def _preprocess_conditioner_checkpoint(
    state_dict,
    quantization_map=None,
    tied_weights_map=None,
    *,
    variant: str,
):
    """Normalize Qwen namespaces and preprocess only the NVFP4 embedding.

    The distilled 4B token table needs its explicit ConvRot marker so MMGP's
    embedding handler can undo the row rotation after lookup. NVFP4 uses a
    plain row-scaled INT8 table, which keeps the existing preprocessing path.
    """

    state_dict, quantization_map, tied_weights_map = (
        _normalize_conditioner_checkpoint_namespaces(
            state_dict,
            quantization_map,
            tied_weights_map,
        )
    )
    if variant == "nvfp4_awq":
        state_dict = preprocess_conditioner_state_dict(state_dict)
    return state_dict, quantization_map, tied_weights_map


def _resolve_dwd_weight_overrides(state_dict, quantization_map, tied_weights_map):
    """Give each trained DWD projection precedence over the matching base weight.

    MMGP converts each file before merging it. ConvRot writes weight._data
    and weight._scale, so a scaled FP8 or dense base's plain weight survives
    the merge and would take precedence when loading the module.
    """
    for name, config in quantization_map.items():
        weight = name + ".weight"
        if config.get("weights") != "qint8_convrot" or weight not in state_dict:
            continue
        if not all(key in state_dict for key in (
            weight + "._data", weight + "._scale", name + ".convrot_group_size",
        )):
            raise ValueError(f"Incomplete pi-H3 DWD ConvRot override for {name!r}.")
        del state_dict[weight]
        state_dict.pop(name + ".weight_scale", None)
        state_dict.pop(name + ".comfy_quant", None)
    return state_dict, quantization_map, tied_weights_map


def _lock_fp32_adaln_modules(transformer, module_names) -> None:
    """Keep checkpoint-FP32 compressed AdaLN projections at their source dtype."""

    if not getattr(transformer, "use_adaln_curves", False):
        return
    for module_name in module_names or ():
        projection = transformer.get_submodule(module_name)
        if not isinstance(projection, torch.nn.Linear):
            raise ValueError(
                f"MiniMax H3 FP32 AdaLN target {module_name!r} is not a Linear projection."
            )
        projection._lock_dtype = torch.float32


def _load_transformer(
    filename: str,
    dtype: torch.dtype,
    *,
    qkv_layout: str = "contiguous",
    image_model: bool = False,
    sla_config=None,
    vdn: bool = False,
    dwd_steps: int | None = None,
    singularity: bool = False,
    dasiwa: bool = False,
    import_profile: dict | None = None,
    veda_filename: str | None = None,
    fasth3: bool = False,
    fasth3_omniref: bool = False,
    hyperflow_flash: bool = False,
) -> MiniMaxH3Transformer:
    from .turbo import safetensors_header
    filenames = list(filename) if isinstance(filename, (list, tuple)) else [filename]
    header = safetensors_header(_first_path(filename))
    dwd_modules = []
    for module_path in filenames[1:]:
        module_header = safetensors_header(str(module_path))
        dwd_key = next(
            (key for key in module_header if str(key).endswith("dwd_head.time_table")),
            None,
        )
        if dwd_key is None:
            continue
        metadata = module_header.get("__metadata__", {})
        try:
            module_steps = int(metadata.get("num_inference_steps") or 0)
        except (AttributeError, TypeError, ValueError):
            module_steps = 0
        dwd_modules.append((str(module_path), module_steps))
    if dwd_steps is not None:
        dwd_steps = int(dwd_steps)
        if dwd_steps not in (2, 4):
            raise ValueError("MiniMax H3 DWD is available only in its trained 2-step or 4-step variants.")
        if len(dwd_modules) != 1:
            raise ValueError("MiniMax H3 DWD requires exactly one matching trained DWD module.")
        module_path, module_steps = dwd_modules[0]
        if module_steps != dwd_steps:
            raise ValueError(
                f"The selected pi-H3 DWD module is trained for {module_steps} steps, "
                f"but the model profile requests {dwd_steps}."
            )
    elif dwd_modules:
        raise ValueError("A pi-H3 DWD module requires its dedicated H3 DWD model variant.")
    if image_model:
        if fasth3 or fasth3_omniref or vdn or singularity or dasiwa or import_profile:
            raise ValueError("MiniMax H3 Image only supports its native six-step checkpoint.")
        video_head = header.get("final_layer.video_out.weight", {})
        video_bias = header.get("final_layer.video_out.bias", {})
        if video_head.get("shape") != [576, 5376] or video_bias.get("shape") != [576]:
            raise ValueError(
                "MiniMax H3 Image requires the native six-head final layer "
                "(video_out.weight [576,5376], bias [576])."
            )
        if str(video_head.get("dtype", "")).upper() != "F32" or str(
            video_bias.get("dtype", "")
        ).upper() != "F32":
            raise ValueError("MiniMax H3 Image final PDD heads must be stored as FP32.")
        if qkv_layout != "grouped":
            raise ValueError("MiniMax H3 Image requires grouped ConvRot QKV rows.")
    gates = [key for key in header if key.endswith(".attn.to_gate_compress.weight")]
    omni_variant = None
    if gates and not fasth3:
        raise ValueError("This H3 checkpoint requires trained VSA-H3 attention. Select the dedicated FastH3 model; ordinary H3 cannot discard its compression gates.")
    if fasth3:
        if fasth3_omniref:
            from .fasth3_omniref import (
                checkpoint_variant_from_size,
                require_nvfp4_kernel_support,
                verify_checkpoint,
            )
            candidate_variant = checkpoint_variant_from_size(_first_path(filename))
            if candidate_variant == "nvfp4":
                require_nvfp4_kernel_support(torch.device("cuda"))
            omni_variant = verify_checkpoint(_first_path(filename), header)
        else:
            from .fasth3 import verify_fasth3_checkpoint
            verify_fasth3_checkpoint(_first_path(filename))
        if not fasth3_omniref and (len(gates) != 50 or any(header.get(f"blocks.{i}.attn.to_gate_compress.weight", {}).get("shape") != [7168, 5376] for i in range(50))):
            raise ValueError("FastH3 V2 requires all 50 trained compression-gate projections.")
    checkpoint = probe_h3_checkpoint(_first_path(filename))
    if bool(checkpoint.get("hyperflow_flash")) != bool(hyperflow_flash):
        if checkpoint.get("hyperflow_flash"):
            raise ValueError("This is a HyperFlow Flash checkpoint. Select the dedicated H3 HyperFlow model entry.")
        if hyperflow_flash:
            raise ValueError("The selected H3 HyperFlow entry requires its HyperFlow Flash checkpoint.")
    qkv_layout = str(qkv_layout or "contiguous").strip().lower()
    if qkv_layout not in {"contiguous", "grouped", "interleaved"}:
        raise ValueError(f"Unsupported MiniMax H3 QKV layout {qkv_layout!r}")
    if singularity or dasiwa:
        # MMGP's metadata-only loader returns descriptor tensor stubs. Read
        # just the tiny Comfy quantization marker tensors from this pinned
        # checkpoint; never materialize the model weights during the probe.
        checkpoint.update(
            convrot_quantization_info_from_file(_first_path(filename))
        )
    if singularity:
        validate_minimax_h3_singularity_checkpoint(checkpoint, qkv_layout)
    if dasiwa:
        from .dasiwa import validate_dasiwa_checkpoint
        validate_dasiwa_checkpoint(checkpoint, qkv_layout)
    if import_profile:
        from services.civitai_checkpoints import inspect_local_h3
        verified = inspect_local_h3(_first_path(filename), import_profile.get("source") or {},
                                   sampling_profile=import_profile.get("sampling_profile", "auto"),
                                   native_workflow=import_profile.get("native_workflow", "auto"),
                                   qkv_layout=import_profile.get("qkv_layout_selection", "auto"))
        if verified.get("status") != "verified" or any(
            verified.get(key) != import_profile.get(key) for key in
            ("compressed_modulation", "adaln_curve_grid", "time_embed_dim", "qkv_layout", "quantization_format", "convrot_group_size")
        ) or any(
            verified.get(key) != import_profile[key] for key in
            ("file_format", "weight_group_size", "gguf_quant_types") if key in import_profile
        ) or qkv_layout != verified["qkv_layout"]:
            raise ValueError("The imported H3 checkpoint no longer matches its verified loader profile. Re-import the file in the model browser.")
        checkpoint.update(verified)
    veda_policy = None
    if veda_filename is not None:
        from .veda.attention import VedaAttention, VedaPolicy, read_metadata
        veda_policy = VedaPolicy(read_metadata(veda_filename))
    with init_empty_weights(include_buffers=True):
        transformer = MiniMaxH3Transformer(
            curve_grid=checkpoint["adaln_curve_grid"],
            curve_dim=int(checkpoint["time_embed_dim"]),
            audio_channels=None if image_model else 32,
            video_pdd_steps=6 if image_model else 1,
            dtype=dtype,
            sla_config=sla_config,
            vdn=vdn,
            dwd_head=dwd_steps is not None,
            dropped_blocks=checkpoint.get("dropped_blocks", ()),
            endpoint_gate=checkpoint.get("endpoint_gate"),
        )
        if fasth3:
            from .fasth3_attention import FastH3Attention
            transformer.fasth3_attention = FastH3Attention(omni_ref=True) if fasth3_omniref else FastH3Attention()
            if fasth3_omniref:
                from .fasth3_omniref import PDDOutput
                transformer.final_layer.video_out = PDDOutput(5376, 96, 12.0)
                transformer.final_layer.audio_out = PDDOutput(5376, 32, 3.0)
            for block in transformer.blocks:
                block.attn.fasth3_attention = transformer.fasth3_attention
                block.attn.to_gate_compress = torch.nn.Linear(5376, 7168, bias=False, dtype=dtype)
        _lock_fp32_adaln_modules(
            transformer,
            checkpoint.get("fp32_adaln_modules", ()),
        )
        if veda_policy is not None:
            transformer.veda_attention = veda_policy
            for layer, block in enumerate(transformer.blocks):
                block.attn.veda = VedaAttention(veda_policy, layer, device="meta")
    # DWD's RoPE frequencies are nonpersistent and absent from the checkpoint.
    # Recreate them after Accelerate's meta context exits, but before MMGP
    # hydrates model data; otherwise the replacement buffer is also meta and
    # the legacy loader rejects it as a buffer with no data.
    if dwd_steps is not None:
        transformer.dwd_head.refiner.reset_rope()
    inner_size = 56 * 128
    # Comfy's scaled-FP8 pruned checkpoint already stores grouped [Q, K, V]
    # weights in the exact fused layout used by this runtime. MMGP 3.7.6's
    # scaled-FP8 splitter rebuilds the tensors as shared-storage views and can
    # mistake them for tied parameters, so that legacy definition stays fused.
    # ConvRot checkpoints use WanGP's proven independent-projection path. The
    # custom INT8 handler splits their quantized data and row scales as three
    # contiguous [Q, K, V] groups; older BF16/full definitions can still ask
    # for the head-interleaved split explicitly. Official OmniRef FP8 and NVFP4
    # use one per-tensor scale for fused QKV and deliberately stay fused even
    # though their metadata has no legacy quantization_format marker.
    split_map = None
    keep_fused_grouped_qkv = (
        checkpoint.get("quantization_format") == "scaled_fp8"
        or (fasth3_omniref and omni_variant in {"fp8", "nvfp4"})
    ) and qkv_layout == "grouped"
    # GGUF stores packed blocks whose byte shape differs from logical rows.
    # Keep fused QKV/MLP weights, as WanGP does, and interpret their verified
    # grouped/interleaved row order in the transformer forward pass.
    gguf_checkpoint = any(str(path).lower().endswith(".gguf") for path in filenames)
    if qkv_layout in {"grouped", "interleaved"} and not keep_fused_grouped_qkv and not gguf_checkpoint:
        split_map = get_linear_split_map(
            inner_size,
            interleaved=qkv_layout == "interleaved",
        )
    if split_map is not None:
        offload.split_linear_modules(transformer, split_map)
    if checkpoint.get("low_rank"):
        from .hyperflow_flash import replace_low_rank_linears

        replace_low_rank_linears(transformer, checkpoint["low_rank"], dtype)
    # MMGP's ConvRot loader installs quantized wrapper Parameters from the
    # checkpoint. Freeze the meta model before loading so those INT8-backed
    # Parameters are not created with requires_grad=True.
    transformer.requires_grad_(False)
    offload.load_model_data(
        transformer,
        [*filenames, veda_filename] if veda_filename is not None else filename,
        writable_tensors=False,
        default_dtype=dtype,
        preprocess_sd=partial(
            _strip_transformer_wrappers,
            interleave_qkv=qkv_layout == "interleaved",
        ),
        postprocess_sd=_resolve_dwd_weight_overrides if dwd_steps is not None else None,
        fused_split_map=split_map,
    )
    transformer._model_dtype = dtype
    transformer.h3_checkpoint_info = checkpoint
    transformer.dwd_steps = dwd_steps
    if singularity or dasiwa or import_profile:
        # Studio Frames changes conditioning, not this Ref2VA checkpoint's
        # AdaLN basis. MMGP otherwise chooses conversion from the UI architecture.
        transformer.h3_lora_model_type = (
            "minimax_h3_ref2va" if not import_profile or import_profile["native_workflow"] == "ref2va"
            else "minimax_h3"
        )
    transformer.split_linear_modules_map = split_map
    transformer.h3_qkv_layout = qkv_layout
    if split_map is None:
        transformer.set_qkv_layout(qkv_layout)
    print(
        "[MiniMax H3] Loaded "
        f"{'pruned 20B curve' if checkpoint['compressed_modulation'] else 'full 33B'} "
        f"transformer ({qkv_layout} QKV, "
        f"{'independent split projections' if split_map is not None else 'fused projection'})."
    )
    return transformer.eval().requires_grad_(False)


def _load_conditioner(
    filename: str,
    assets_root: str,
    dtype: torch.dtype,
    *,
    variant: str = "nvfp4_awq",
) -> MiniMaxH3Conditioner:
    distilled = variant == "distilled_4b"
    config_path = (
        os.path.join(os.path.dirname(__file__), "distilled_qwen3_vl_4b.json")
        if distilled
        else fl.locate_file(os.path.join(assets_root, "text_encoder", "config.json"))
    )
    processor_path = fl.locate_folder(os.path.join(assets_root, "processor"))
    config = load_h3_qwen_config(config_path, distilled=distilled)
    tokenizer, processor = build_h3_processor(processor_path)
    # Qwen keeps rotary-frequency tables as computed, non-persistent buffers,
    # so they are intentionally absent from the checkpoint.  Keep those small
    # buffers materialized while Accelerate places the 32B parameters on meta.
    with init_empty_weights(include_buffers=False):
        qwen = MiniMaxH3Qwen3VL(
            config,
            dtype=dtype,
            consumer_quantized=variant == "nvfp4_awq",
            distilled=distilled,
        )

    def preprocess_checkpoint(state_dict, quantization_map=None, tied_weights_map=None):
        return _preprocess_conditioner_checkpoint(
            state_dict,
            quantization_map,
            tied_weights_map,
            variant=variant,
        )

    offload.load_model_data(
        qwen,
        filename,
        writable_tensors=False,
        preprocess_sd=preprocess_checkpoint,
        default_dtype=dtype,
        ignore_unused_weights=True,
    )
    qwen._model_dtype = dtype
    # These towers are profiled independently to keep the vision encoder off
    # the GPU during text-only work. MMGP reads dtype metadata from each
    # top-level profiled module, not from its former Qwen parent; preserve the
    # override on both children so the NVFP4 checkpoint's intentional INT8
    # embedding/FP32 scale mixture cannot trip its uniform-dtype assertion.
    qwen.model._model_dtype = dtype
    qwen.visual._model_dtype = dtype
    qwen.eval().requires_grad_(False)
    conditioner = MiniMaxH3Conditioner(
        qwen,
        tokenizer,
        processor,
        gguf_vision_autocast=variant.startswith("gguf_"),
    ).eval().requires_grad_(False)
    conditioner._model_dtype = dtype
    return conditioner


def _filtered_native_video_vae_state_dict(
    state_dict,
    quantization_map=None,
    tied_weights_map=None,
    *,
    namespaces,
):
    """Keep selected VAE modules while preserving ConvRot metadata."""
    namespaces = tuple(namespaces)
    selected = {
        key: tensor
        for key, tensor in state_dict.items()
        if key.startswith(namespaces)
    }
    selected = preprocess_native_video_vae_state_dict(selected)

    def remap_metadata(mapping):
        if not isinstance(mapping, dict):
            return mapping
        result = {}
        for key, value in mapping.items():
            if not str(key).startswith(namespaces):
                continue
            result[_rename_video_vae_key(str(key))] = value
        return result

    return selected, remap_metadata(quantization_map), remap_metadata(tied_weights_map)


def _preprocess_h3_encoder_vae_state_dict(state_dict, quantization_map=None, tied_weights_map=None):
    return _filtered_native_video_vae_state_dict(
        state_dict,
        quantization_map,
        tied_weights_map,
        namespaces=("encoder.", "quant_conv.", "post_quant_conv."),
    )


def _preprocess_h3_x2_decoder_state_dict(state_dict, quantization_map=None, tied_weights_map=None):
    return _filtered_native_video_vae_state_dict(
        state_dict,
        quantization_map,
        tied_weights_map,
        namespaces=("decoder.",),
    )


def _load_x2_video_vae_weights(
    vae,
    base_checkpoint,
    x2_checkpoint,
    *,
    base_dtype: torch.dtype = torch.float16,
) -> None:
    """Load base conditioning modules and the learned decoder without meta leftovers."""
    encoder_modules = torch.nn.ModuleDict(
        {
            "encoder": vae.encoder,
            "quant_conv": vae.quant_conv,
            "post_quant_conv": vae.post_quant_conv,
        }
    )
    offload.load_model_data(
        encoder_modules,
        base_checkpoint,
        writable_tensors=False,
        preprocess_sd=_preprocess_h3_encoder_vae_state_dict,
        default_dtype=base_dtype,
        fp32_dtype=base_dtype,
        ignore_missing_keys=True,
        ignore_unused_weights=True,
    )
    del encoder_modules

    decoder_modules = torch.nn.ModuleDict({"decoder": vae.decoder})
    offload.load_model_data(
        decoder_modules,
        x2_checkpoint,
        writable_tensors=False,
        preprocess_sd=_preprocess_h3_x2_decoder_state_dict,
        default_dtype=None,
        fp32_dtype=torch.float16,
        ignore_missing_keys=True,
        ignore_unused_weights=True,
    )
    del decoder_modules


def _load_video_vae(
    filename: str,
    x2_filename: str | None = None,
    *,
    x2_verified: bool = False,
) -> AutoencoderKLMiniMaxH3:
    # Rotary tables are computed, non-persistent buffers and therefore are
    # not present in the compact checkpoint. The optional learned x2 file is
    # decoder-only: keep the selected base checkpoint's encoder/quantization
    # path intact and overlay just its decoder modules.
    upsampling = x2_filename is not None
    lightvae = is_light_video_vae_checkpoint(filename)
    checkpoint_dtype = (
        _video_vae_checkpoint_dtype(filename)
        if lightvae
        else torch.float16
    )
    if upsampling and not x2_verified:
        verify_x2_vae_checkpoint(x2_filename)
    with init_empty_weights(include_buffers=False):
        vae = AutoencoderKLMiniMaxH3(
            out_channels=12 if upsampling else 3,
            decoder_num_layers=12 if lightvae and not upsampling else 36,
            latents_mean=VIDEO_LATENTS_MEAN,
            latents_std=VIDEO_LATENTS_STD,
            native_checkpoint_layout=True,
        )

    if upsampling:
        _load_x2_video_vae_weights(
            vae,
            filename,
            x2_filename,
            base_dtype=checkpoint_dtype,
        )
        vae.upsampling_set = X2_VAE_VALUE
        print(
            "[MiniMax H3 VAE] Loaded pinned x2 decoder over the selected native "
            "encoder; x2 weights replace decoder modules only."
        )
    else:
        offload.load_model_data(
            vae,
            filename,
            writable_tensors=False,
            preprocess_sd=preprocess_native_video_vae_state_dict,
            default_dtype=checkpoint_dtype,
            fp32_dtype=checkpoint_dtype,
        )
        vae.upsampling_set = None
        print("[MiniMax H3 VAE] Native checkpoint layout; skipping decoder weight repacking in RAM.")
    vae._model_dtype = torch.float16 if upsampling else checkpoint_dtype
    vae._interrupt = False
    return vae.eval().requires_grad_(False)


def _video_vae_checkpoint_dtype(filename: str) -> torch.dtype:
    """Read the encoder storage dtype from the safetensors header only."""

    state_dict, _metadata = quant_router.load_metadata_state_dict(filename)
    encoder_weight = state_dict.get("encoder.conv_in.weight")
    if encoder_weight is None:
        raise ValueError(
            f"MiniMax H3 video VAE is missing encoder.conv_in.weight: {filename}"
        )
    dtype = encoder_weight.dtype
    del state_dict
    if dtype == torch.float32:
        return torch.float16
    if dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(
            "MiniMax H3 LightVAE encoder weights must be FP16, BF16, or FP32; "
            f"found {dtype} in {filename}."
        )
    return dtype


def _locate_video_vae_file(assets_root: str, filename: str) -> str:
    """Resolve Maestro and upstream LightVAE layouts through files_locator."""

    candidates = [os.path.join(assets_root, "vae", filename)]
    if is_light_video_vae_checkpoint(filename):
        basename = os.path.basename(filename)
        candidates.extend(
            (
                os.path.join(assets_root, "vae", "minimax_h3", basename),
                os.path.join("minimax_h3", basename),
            )
        )
    for candidate in candidates:
        path = fl.locate_file(candidate, error_if_none=False)
        if path:
            return path
    return fl.locate_file(candidates[0])


def _load_audio_vae(filename: str) -> AutoencoderKLMiniMaxH3Audio:
    # Preserve any computed codec buffers while keeping all learned
    # parameters empty until MMGP streams the checkpoint.
    with init_empty_weights(include_buffers=False):
        vae = AutoencoderKLMiniMaxH3Audio(
            latents_mean=AUDIO_LATENTS_MEAN,
            latents_std=AUDIO_LATENTS_STD,
        )
    offload.load_model_data(
        vae,
        filename,
        writable_tensors=False,
        preprocess_sd=preprocess_audio_vae_state_dict,
        default_dtype=torch.float32,
    )
    vae._model_dtype = torch.float32
    return vae.eval().requires_grad_(False)


def _log_h3_asset_sources(components: dict[str, str]) -> None:
    """Print an actionable component-by-component sharing diagnostic."""

    print("[MiniMax H3 Assets] Resolved component sources:")
    for component, path in components.items():
        source = fl.describe_file_source(path)
        kind = source["kind"]
        installation = source.get("installation")
        if kind == "linked":
            origin = f"linked install '{installation}'"
        elif kind == "primary":
            origin = f"primary install '{installation}'"
        else:
            origin = kind
        print(f"[MiniMax H3 Assets]   {component}: {origin} -> {source['path']}")
        if component == "transformer":
            filename = os.path.basename(str(source["path"])).lower()
            if "int8_convrot" in filename:
                checkpoint_format = "INT8 ConvRot"
            elif "fp8_scaled" in filename:
                checkpoint_format = "scaled FP8 (legacy compatible)"
            elif "bf16" in filename:
                checkpoint_format = "BF16"
            else:
                checkpoint_format = "unrecognized filename format"
            print(
                "[MiniMax H3 Assets]   transformer quantization: "
                f"{checkpoint_format}"
            )


def _release_reference_adapter_after_generate(method):
    """Release request-owned CodecOPSD factors on every return path."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            self._h3_reference_compression_enabled = False
            self._release_h3_reference_lora()

    return wrapped


class MiniMaxH3Model:
    """Maestro generation wrapper for the H3 FL2VA, Ref2VA and audio checkpoints."""
    audio_only = False
    vdn = False
    viggle = False

    def __init__(
        self,
        model_filename,
        model_def,
        text_encoder_filename,
        dtype: torch.dtype = torch.bfloat16,
        minimax_h3_text_encoder: str = "nvfp4_awq",
        VAE_upsampling: str | None = None,
        minimax_h3_veda: bool = False,
        **_kwargs,
    ):
        self.device = torch.device("cuda")
        self.dtype = dtype
        self.model_def = model_def
        self._h3_reference_lora_name = None
        raw_dwd_steps = model_def.get("dwd", 0)
        try:
            self.dwd_steps = int(raw_dwd_steps or 0)
        except (TypeError, ValueError) as error:
            raise ValueError("MiniMax H3 DWD must declare its trained 2-step or 4-step schedule.") from error
        if self.dwd_steps not in (0, 2, 4):
            raise ValueError("MiniMax H3 DWD is available only in its trained 2-step or 4-step variants.")
        self.pika_flex = bool(model_def.get("minimax_h3_pika_flex"))
        self.video_vae_variant = str(
            model_def.get("minimax_h3_video_vae_variant") or "auto"
        )
        self.veda = bool(minimax_h3_veda)
        self.fasth3 = bool(model_def.get("minimax_h3_fasth3"))
        self.fasth3_omniref = bool(model_def.get("minimax_h3_fasth3_omniref"))
        self.hyperflow_flash = bool(model_def.get("minimax_h3_hyperflow_flash"))
        if self.fasth3 and (self.veda or (model_def.get("omni_reference") and not self.fasth3_omniref) or model_def.get("vdn")):
            raise ValueError("FastH3 V2 is a separate T2AV model with mandatory VSA-H3 attention.")
        if self.fasth3:
            from .fasth3_attention import FastH3Attention
            FastH3Attention.require_supported(self.device, dtype)
        if self.veda and (not model_def.get("veda_attention") or dtype != torch.bfloat16):
            raise ValueError("Experimental H3 Veda requires a Veda-capable H3 model with BF16 activations.")
        self.assets_root = model_def.get("minimax_h3_assets_root", "minimax_h3")
        self.audio_only = bool(model_def.get("minimax_h3_audio_only", False))
        self.viggle = bool(model_def.get("minimax_h3_viggle", False))
        self.remake_mode = model_def.get("minimax_h3_viggle_remake")
        self.minimax_h3_aligned_guide = bool(
            model_def.get("minimax_h3_aligned_guide", False)
        )
        if self.minimax_h3_aligned_guide and (
            self.remake_mode != "swap"
            or model_def.get("omni_reference") is not True
            or model_def.get("minimax_h3_lora_workflow") != "ref2va"
        ):
            raise ValueError(
                "BFS Aligned Swap requires its Ref2VA swap model profile."
            )
        self.regenerate_ic = model_def.get("minimax_h3_regenerate_ic") is True
        if VAE_upsampling not in (None, "", X2_VAE_VALUE):
            raise ValueError(f"Unsupported MiniMax H3 VAE upsampling selection: {VAE_upsampling!r}.")
        if VAE_upsampling == X2_VAE_VALUE and (self.audio_only or self.viggle):
            raise ValueError("The MiniMax H3 learned x2 VAE is available for standard generated video only.")
        self.VAE_upsampling = X2_VAE_VALUE if VAE_upsampling == X2_VAE_VALUE else None
        self.dialogue_whisper = None
        self.omni_reference = self.viggle or self.remake_mode is not None or self.regenerate_ic or self.audio_only or bool(model_def.get("omni_reference", False))
        self.vdn = bool(model_def.get("vdn", False))
        if self.vdn:
            from .vdn_attention import triton
            if triton is None:
                raise ValueError("H3 VDN requires Triton. Use Maestro's Triton/Sol runtime or install Triton before selecting VDN.")
            if not isinstance(model_filename, (list, tuple)) or len(model_filename) < 2:
                raise ValueError("H3 VDN requires its trained module in addition to the FL2VA checkpoint")
        self._fused_turbo = bool(
            model_def.get("minimax_h3_fused_turbo", False)
        )
        self.ptd_refasymopd = bool(
            model_def.get("minimax_h3_ptd_refasymopd", False)
        )
        if self.ptd_refasymopd and not model_def.get("omni_reference", False):
            raise ValueError("PTD RefAsymOPD requires a MiniMax H3 Ref2VA model.")
        self.singularity = bool(model_def.get("minimax_h3_singularity", False))
        self.dasiwa = bool(model_def.get("minimax_h3_dasiwa", False))
        self._baked_turbo = bool(model_def.get("minimax_h3_baked_turbo", False))
        if self.dwd_steps and (
            model_def.get("omni_reference")
            or self.vdn
            or self.fasth3
            or self.hyperflow_flash
            or self.pika_flex
            or self._fused_turbo
            or self.ptd_refasymopd
            or self.singularity
            or self.dasiwa
            or self._baked_turbo
            or self.audio_only
            or self.viggle
            or self.veda
        ):
            raise ValueError("pi-H3 DWD requires a dedicated FL2VA Frames model without another H3 variant.")
        if self.dwd_steps and VAE_upsampling == X2_VAE_VALUE:
            raise ValueError("pi-H3 DWD uses its trained pixel head and does not support VAE upsampling.")
        if self.singularity and self._fused_turbo:
            raise ValueError(
                "MiniMax H3 Singularity uses a separate checkpoint and cannot be marked as fused Turbo."
            )
        self.sample_solver = str(
            model_def.get("minimax_h3_sampler") or "euler"
        ).strip().lower()
        if self.fasth3 or self.pika_flex or self.hyperflow_flash:
            self.sample_solver = "euler"
        if self.pika_flex and (
            self.fasth3
            or self.vdn
            or self._fused_turbo
            or self.ptd_refasymopd
            or self.singularity
            or self.dasiwa
            or self._baked_turbo
            or self.audio_only
            or self.viggle
            or self.veda
        ):
            raise ValueError(
                "Pika H3 Flex requires its native single-adapter H3 recipe and "
                "cannot be combined with another H3 variant."
            )

        transformer_path = _first_path(model_filename)
        if not transformer_path:
            raise FileNotFoundError("MiniMax H3 transformer checkpoint is missing.")
        if self.pika_flex:
            _verify_pika_flex_base_checkpoint(
                model_filename,
                transformer_path,
                reference=self.omni_reference,
            )
        if not text_encoder_filename and not self.viggle:
            raise FileNotFoundError("MiniMax H3 Qwen3-VL conditioner checkpoint is missing.")

        video_vae_filename = str(
            model_def.get("minimax_h3_video_vae_filename")
            or "minimax_h3_video_vae_fp16.safetensors"
        )
        video_vae_path = _locate_video_vae_file(
            self.assets_root,
            video_vae_filename,
        )
        audio_vae_path = fl.locate_file(
            os.path.join(self.assets_root, "vae", "minimax_h3_audio_vae_fp32.safetensors")
        )
        x2_video_vae_path = (
            resolve_x2_vae_checkpoint(
                self.assets_root,
                fl.get_checkpoints_paths(),
            )
            if self.VAE_upsampling == X2_VAE_VALUE
            else None
        )

        asset_sources = {
            "transformer": transformer_path,
            "text/vision encoder": text_encoder_filename,
            "video VAE": video_vae_path,
            "audio VAE": audio_vae_path,
        }
        if x2_video_vae_path is not None:
            asset_sources["learned x2 VAE decoder"] = x2_video_vae_path
        _log_h3_asset_sources(asset_sources)

        self.text_encoder_variant = str(minimax_h3_text_encoder or "nvfp4_awq")
        qkv_layout = str(model_def.get("minimax_h3_qkv_layout") or "contiguous")
        qkv_layout = str(
            model_def.get("compatible_model_qkv_layouts", {}).get(
                os.path.basename(transformer_path),
                qkv_layout,
            )
        )
        veda_filename = None
        if self.veda:
            from .veda_assets import ensure_predictor
            veda_filename = ensure_predictor(
                self.omni_reference, bool(probe_h3_checkpoint(transformer_path).get("convrot"))
            )
            print(f"[MiniMax H3 Veda] Verified learned predictor: {veda_filename}")
        self.transformer = _load_transformer(
            model_filename if self.vdn or self.dwd_steps else transformer_path,
            dtype,
            qkv_layout=qkv_layout,
            sla_config=model_def.get("sla_attention_config"),
            vdn=self.vdn,
            dwd_steps=self.dwd_steps or None,
            singularity=self.singularity,
            dasiwa=self.dasiwa,
            import_profile=model_def.get("minimax_h3_import_profile"),
            veda_filename=veda_filename,
            fasth3=self.fasth3,
            fasth3_omniref=self.fasth3_omniref,
            hyperflow_flash=self.hyperflow_flash,
        )
        from .viggle import load_conditioner
        self.conditioner = load_conditioner() if self.viggle else _load_conditioner(
            text_encoder_filename,
            self.assets_root,
            dtype,
            variant=self.text_encoder_variant,
        )
        self._plain_prompt_cache = MiniMaxH3PromptCache()
        self.vae = _load_video_vae(
            video_vae_path,
            x2_video_vae_path,
            x2_verified=x2_video_vae_path is not None,
        )
        self.audio_vae = _load_audio_vae(audio_vae_path)
        self.scheduler = MiniMaxH3Scheduler(
            shift=3.0 if self.viggle else float(model_def.get("minimax_h3_video_shift", 12.0)),
            solver=self.sample_solver,
        )
        self._default_video_shift = self.scheduler.shift
        self.audio_scheduler = MiniMaxH3Scheduler(shift=float(model_def.get("minimax_h3_audio_shift", 3.0)))
        self._default_audio_shift = self.audio_scheduler.shift
        self._turbo_lora_active = False
        self._turbo_lora_paths: tuple[str, ...] = ()
        self._pdd_lora_active = False
        self._pdd_lora_path: str | None = None
        self._pdd_lora_strength = 1.0
        self._pdd_controller = None
        self._ptd_lora_paths: tuple[str, ...] = ()
        self._ptd_head_path = model_def.get("minimax_h3_ptd_head_path")
        self.latent_upscaler = None
        # This immutable pipeline identity lets WanGP reload on Off/On changes.
        # Every H3 pipeline starts false; the handler opts in before loading the
        # separate latent-upscaler asset.
        self.two_pass_enabled = (
            model_def.get("minimax_h3_two_pass_enabled") is True
        )
        self.__interrupt = False

        if model_def.get("minimax_h3_latent_upscaler_enabled") is True:
            if model_def.get("minimax_h3_two_pass_compatible") is not True and not self.regenerate_ic:
                raise ValueError(
                    "The latent upscaler was requested for an incompatible MiniMax H3 model."
                )
            from .latent_upscaler import (
                LATENT_UPSCALER_FILE,
                load_h3_latent_upscaler,
            )

            upscaler_filename = str(
                model_def.get("minimax_h3_latent_upscaler_filename")
                or LATENT_UPSCALER_FILE
            )
            upscaler_path = fl.locate_file(
                os.path.join(self.assets_root, upscaler_filename)
            )
            self.latent_upscaler = load_h3_latent_upscaler(upscaler_path)
            self.two_pass_enabled = not self.regenerate_ic

    def validate_loras(
        self,
        loras_selected,
        *,
        minimax_h3_experimental_loras=None,
    ) -> None:
        """Validate special H3 adapter requirements before MMGP loads them."""

        # A retained model can be reused across jobs. Always restore its
        # ordinary heads before inspecting the next job's adapter selection.
        self.release_special_loras()
        self._pi_h3_steps = self.dwd_steps or None
        self._pi_h3_lora_path = None
        selected_paths = [str(path) for path in (loras_selected or [])]
        regular_pi = [
            (path, pi_h3_adapter_steps(path))
            for path in selected_paths
            if pi_h3_adapter_steps(path) is not None
        ]
        dwd_pi = [
            (path, pi_h3_dwd_adapter_steps(path))
            for path in selected_paths
            if pi_h3_dwd_adapter_steps(path) is not None
        ]
        if self.dwd_steps:
            if len(dwd_pi) != 1 or dwd_pi[0][1] != self.dwd_steps or regular_pi:
                raise ValueError(
                    f"pi-H3 DWD requires its matching {self.dwd_steps}-step DWD LoRA and cannot use a regular pi-H3 adapter."
                )
            self._pi_h3_lora_path = dwd_pi[0][0]
        elif dwd_pi:
            raise ValueError("pi-H3 DWD LoRAs require their dedicated DWD model variant.")
        elif len(regular_pi) > 1:
            raise ValueError("MiniMax H3 supports only one pi-H3 LoRA at a time.")
        elif regular_pi:
            self._pi_h3_steps = regular_pi[0][1]
            self._pi_h3_lora_path = regular_pi[0][0]
        if getattr(self, "pika_flex", False):
            if self._pi_h3_steps is not None:
                raise ValueError("pi-H3 uses its own trained schedule and cannot be combined with Pika H3 Flex.")
            from .pika_flex_lora_compatibility import validate_pika_flex_lora_selection

            validate_pika_flex_lora_selection(
                loras_selected,
                reference=self.omni_reference,
                enabled=minimax_h3_experimental_loras,
            )
            self._turbo_lora_paths = ()
            self._turbo_lora_active = False
            self._pdd_lora_active = False
            self._pdd_lora_path = None
            self._pdd_lora_strength = 1.0
            self._ptd_lora_paths = ()
            return
        if getattr(self, "minimax_h3_aligned_guide", False):
            from .viggle_remake import validate_aligned_guide_loras

            validate_aligned_guide_loras(loras_selected)
        if getattr(self, "fasth3", False):
            from .lora_compatibility import validate_fasth3_loras

            validate_fasth3_loras(
                loras_selected,
                enabled=minimax_h3_experimental_loras,
                omni_reference=getattr(self, "fasth3_omniref", False),
            )
        else:
            validate_minimax_h3_loras(loras_selected, self.model_def)
        from .ptd import is_ptd_refasymopd_adapter, ordered_ptd_adapters

        ptd_selected = tuple(
            str(path)
            for path in (loras_selected or [])
            if is_ptd_refasymopd_adapter(path)
        )
        ptd_enabled = bool(getattr(self, "ptd_refasymopd", False))
        if ptd_enabled:
            self._ptd_lora_paths = ordered_ptd_adapters(ptd_selected)
        elif ptd_selected:
            raise ValueError(
                "PTD RefAsymOPD hop adapters require the dedicated PTD RefAsymOPD model."
            )
        # PTD's eight hop LoRAs are distinct from generic Turbo/PDD
        # accelerators. Their metadata can satisfy those broad classifiers,
        # but the dedicated PTD recipe owns and schedules them separately.
        # Continue validating all non-PTD selections so a foreign accelerator
        # cannot be stacked onto the fixed PTD head bank.
        accelerator_loras = tuple(
            str(path)
            for path in (loras_selected or [])
            if not is_ptd_refasymopd_adapter(path)
        )
        if getattr(self, "_baked_turbo", False):
            if self.model_def.get("minimax_h3_import_profile"):
                from .imported import validate_imported_h3_loras
                validate_imported_h3_loras(loras_selected)
            else:
                from .dasiwa import validate_dasiwa_turbo_loras
                validate_dasiwa_turbo_loras(loras_selected)
        accelerator_paths = tuple(
            find_minimax_h3_accelerators(accelerator_loras)
        )
        if ptd_enabled and accelerator_paths:
            raise ValueError(
                "PTD RefAsymOPD cannot be combined with another Turbo or PDD accelerator."
            )
        if len(accelerator_paths) > 1:
            raise ValueError(
                "MiniMax H3 supports one accelerator at a time; select only "
                "one Turbo or PDD adapter."
            )
        turbo_paths = tuple(find_minimax_h3_turbo_loras(accelerator_loras))
        pdd_paths = tuple(find_minimax_h3_pdd_loras(accelerator_loras))
        for path in turbo_paths:
            preset = minimax_h3_turbo_preset_for_path(path)
            if preset is None:
                continue
            expected = minimax_h3_adapter_workflow(
                {**self.model_def, "omni_reference": self.omni_reference}
            )
            actual = str(preset.get("workflow") or "all").lower()
            if actual not in {"all", expected}:
                raise ValueError(
                    f"{os.path.basename(path)} is for {actual.upper()}, "
                    f"but the selected model uses {expected.upper()}."
                )
            if (
                preset.get("full_checkpoint_only")
                and not self.model_def.get("minimax_h3_full_checkpoint", False)
            ):
                required_model = (
                    "H3 Omni — Full"
                    if actual == "ref2va"
                    else "H3 First / Last — Full"
                )
                raise ValueError(
                    f"{preset.get('label') or os.path.basename(path)} requires "
                    f"{required_model}. Choose {required_model} or another "
                    "Turbo preset."
                )
        self._turbo_lora_paths = turbo_paths
        self._turbo_lora_active = bool(turbo_paths)
        self._pdd_lora_active = bool(pdd_paths)
        self._pdd_lora_path = pdd_paths[0] if pdd_paths else None
        self._pdd_lora_strength = 1.0

    def configure_special_loras(self, loras_selected, multipliers) -> None:
        """Capture the PDD head strength before MMGP preprocesses its tensors."""

        if getattr(self, "pika_flex", False):
            from .pika_flex_lora_compatibility import validate_pika_flex_adapter_strengths

            validate_pika_flex_adapter_strengths(
                loras_selected,
                multipliers,
                reference=self.omni_reference,
            )
            return
        if getattr(self, "hyperflow_flash", False):
            accelerator_loras = find_minimax_h3_accelerators(loras_selected or ())
            if accelerator_loras:
                names = ", ".join(os.path.basename(str(path)) for path in accelerator_loras)
                raise ValueError(
                    "HyperFlow Flash does not support H3 Turbo, PDD, or other "
                    f"accelerator adapters ({names})."
                )
        if self._pi_h3_lora_path is not None:
            selected = [str(path) for path in (loras_selected or [])]
            try:
                index = selected.index(self._pi_h3_lora_path)
            except ValueError as error:
                raise ValueError("MiniMax H3 pi-H3 adapter selection became inconsistent.") from error
            values = list(multipliers or [])
            strength = values[index] if index < len(values) else 1.0
            weights = strength if isinstance(strength, (list, tuple)) else (strength,)
            if not weights or any(float(weight) != 1.0 for weight in weights):
                raise ValueError("pi-H3 uses its trained LoRA strength of 1.0.")
        for index, path in enumerate(loras_selected or []):
            preset = minimax_h3_turbo_preset_for_path(str(path)) or {}
            if not str(preset.get("id", "")).startswith(("hyperflow-", "dmad-")):
                continue
            values = list(multipliers or [])
            strength = values[index] if index < len(values) else 1.0
            weights = strength if isinstance(strength, (list, tuple)) else (strength,)
            if not weights or any(float(weight) != 1.0 for weight in weights):
                raise ValueError("HyperFlow and DMAD use a fixed adapter strength of 1.0.")
        if not self._pdd_lora_active or self._pdd_lora_path is None:
            return
        selected = [str(path) for path in (loras_selected or [])]
        try:
            index = selected.index(self._pdd_lora_path)
        except ValueError as error:
            raise ValueError("MiniMax H3 PDD adapter selection became inconsistent.") from error
        values = list(multipliers or [])
        strength = values[index] if index < len(values) else 1.0
        if isinstance(strength, (list, tuple)):
            unique = {float(value) for value in strength}
            if len(unique) != 1:
                raise ValueError(
                    "MiniMax H3 PDD requires one constant adapter strength "
                    "for the full eight-step schedule."
                )
            strength = unique.pop()
        strength = float(strength)
        if not 0.0 <= strength <= 2.0:
            raise ValueError("MiniMax H3 PDD strength must be between 0 and 2.")
        self._pdd_lora_strength = strength

    def finalize_loras(self) -> None:
        """Preserve ConvRot math after MMGP attaches active LoRA hooks."""

        convrot_layers = [
            module
            for module in self.transformer.modules()
            if getattr(module, "_mm_requires_native_linear_forward", False)
        ]
        installed = install_native_lora_forwards(self.transformer)
        missing_native_hooks = any(
            getattr(module, "_mm_lora_data", None)
            and not callable(getattr(module, "_mm_lora_old_forward", None))
            for module in convrot_layers
        )
        if missing_native_hooks or (convrot_layers and self._turbo_lora_active and installed == 0):
            raise RuntimeError(
                "MiniMax H3 could not attach its ConvRot-safe LoRA path."
            )
        if installed:
            print(
                "[MiniMax H3 LoRA] Preserved native ConvRot activation math for "
                f"{installed} adapter-targeted layer(s)."
            )
        if self.ptd_refasymopd:
            if not self._ptd_head_path or not os.path.isfile(str(self._ptd_head_path)):
                raise FileNotFoundError(
                    "PTD RefAsymOPD's pinned PDD head-bank asset is missing. "
                    "Re-run model asset discovery for this PTD model."
                )
            try:
                self._pdd_controller = install_ptd_relative_heads(
                    self.transformer,
                    self._ptd_head_path,
                    strength=1.0,
                )
                if self._pdd_controller.num_steps != PDD_NUM_EVALUATIONS:
                    raise ValueError(
                        "PTD RefAsymOPD output heads must expose exactly "
                        f"{PDD_NUM_EVALUATIONS} evaluations."
                    )
            except Exception:
                self.release_special_loras()
                raise
        elif self._pdd_lora_active:
            try:
                self._pdd_controller = install_pdd_parallel_heads(
                    self.transformer,
                    self._pdd_lora_path,
                    strength=self._pdd_lora_strength,
                )
                if self._pdd_controller.num_steps != PDD_NUM_EVALUATIONS:
                    raise ValueError(
                        "MiniMax H3 PDD checkpoint does not expose the "
                        f"required {PDD_NUM_EVALUATIONS} evaluations."
                    )
            except Exception:
                self.release_special_loras()
                raise

    def release_special_loras(self) -> None:
        """Restore ordinary output heads after a PDD job or failed setup."""

        if hasattr(self, "transformer"):
            release_pdd_parallel_heads(self.transformer)
        self._pdd_controller = None

    @property
    def _interrupt(self) -> bool:
        return self.__interrupt

    @_interrupt.setter
    def _interrupt(self, value: bool) -> None:
        self.__interrupt = bool(value)
        if hasattr(self, "transformer"):
            self.transformer._interrupt = self.__interrupt
        if hasattr(self, "vae"):
            self.vae._interrupt = self.__interrupt
        if hasattr(self, "conditioner"):
            self.conditioner._interrupt = self.__interrupt
        if getattr(self, "dialogue_whisper", None) is not None:
            self.dialogue_whisper._interrupt = self.__interrupt
        if getattr(self, "latent_upscaler", None) is not None:
            self.latent_upscaler._interrupt = self.__interrupt

    @property
    def patch_size(self) -> tuple[int, int, int]:
        return tuple(self.transformer.config.patch_size)

    def _condition_pixels(
        self,
        source,
        height: int,
        width: int,
    ) -> torch.Tensor:
        """Convert a PIL keyframe or CTHW window history to normalized pixels."""

        if isinstance(source, Image.Image):
            pixels = torch.from_numpy(np.array(source.convert("RGB"), dtype=np.uint8))
            video = pixels.permute(2, 0, 1)[:, None].to(self.device)
            video = video.float().div(255.0)
        else:
            video = _as_video_tensor(source)
            if video is None:
                raise ValueError("MiniMax H3 received an invalid visual condition.")
            video = video.to(self.device)
            if video.dtype == torch.uint8:
                video = video.float().div(255.0)
            else:
                video = video.float()
                if float(video.amin()) < -0.01:
                    video = video.add(1.0).mul(0.5)
                video = video.clamp(0.0, 1.0)

        if tuple(video.shape[-2:]) != (height, width):
            video = F.interpolate(
                video.permute(1, 0, 2, 3),
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            ).permute(1, 0, 2, 3)
        pixel_mean = torch.tensor(
            MINIMAX_H3_PIXEL_MEAN,
            device=self.device,
        ).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(
            MINIMAX_H3_PIXEL_STD,
            device=self.device,
        ).view(1, -1, 1, 1, 1)
        return (video[None] - pixel_mean) / pixel_std

    def _encode_visual_conditions(
        self,
        conditions: list[dict],
        latent_height: int,
        latent_width: int,
        generator: torch.Generator,
        *,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor | None, tuple]:
        """Encode clean keyframes and multi-frame history in packed order."""

        if not conditions:
            return None, ()

        means, stds = _keyframe_latent_stats_cpu()
        rows: list[torch.Tensor] = []
        condition_shapes: list[tuple[int, int, int]] = []
        anchors: list[tuple] = []
        for condition in conditions:
            if self._interrupt:
                return None, ()
            pixels = self._condition_pixels(
                condition["source"],
                height,
                width,
            )
            posterior = self.vae.encode_condition(
                pixels,
                keep_all_latents=bool(condition.get("keep_all_latents", False)),
            )
            encoded = posterior.sample(
                generator=torch.Generator().manual_seed(
                    MINIMAX_H3_KEYFRAME_ENCODE_SEED
                )
            )
            encoded = encoded.to(torch.float16).float().cpu()
            latent_frames = int(encoded.shape[2])
            condition_shapes.append(
                (latent_frames, int(encoded.shape[3]), int(encoded.shape[4]))
            )
            rows.append(
                patchify_video_latents(
                    (encoded - means) / stds,
                    self.patch_size,
                )
            )
            anchor = str(condition["anchor"])
            if anchor == "frame":
                anchors.append(
                    (anchor, latent_frames, int(condition["frame_index"]))
                )
            else:
                anchors.append((anchor, latent_frames))

        clean_rows = torch.cat(rows).to(self.device)
        noise = keyframe_condition_noise(
            tuple(condition_shapes),
            self.patch_size,
            24,
            generator=generator,
            device=self.device,
        )
        return (
            self.scheduler.scale_noise(
                clean_rows,
                MINIMAX_H3_KEYFRAME_NOISE_AUG,
                noise,
            ),
            tuple(anchors),
        )

    def _encode_keyframes(
        self,
        images: list[Image.Image],
        latent_height: int,
        latent_width: int,
        generator: torch.Generator,
    ) -> torch.Tensor | None:
        """Backward-compatible one-frame wrapper used by focused tests."""

        rows, _ = self._encode_visual_conditions(
            [
                {"anchor": "first", "source": image}
                for image in images
            ],
            latent_height,
            latent_width,
            generator,
            height=latent_height * self.vae.spatial_compression_ratio,
            width=latent_width * self.vae.spatial_compression_ratio,
        )
        return rows

    def _encode_stereo_audio_latents(
        self,
        stereo: torch.Tensor,
    ) -> torch.Tensor:
        """Encode clean stereo samples into normalized channel-major latents."""

        posterior = self.audio_vae.encode(
            stereo.to(self.device)[:, None],
            return_dict=False,
        )[0]
        latents = posterior.mode().float().cpu().transpose(1, 2)
        audio_mean = torch.tensor(
            AUDIO_LATENTS_MEAN,
            dtype=torch.float32,
            device=torch.device("cpu"),
        ).view(1, 1, -1)
        audio_std = torch.tensor(
            AUDIO_LATENTS_STD,
            dtype=torch.float32,
            device=torch.device("cpu"),
        ).view(1, 1, -1)
        return (latents - audio_mean) / audio_std

    def _encode_target_audio_condition(
        self,
        waveform,
        sample_rate: int | None,
        history_count: int,
        target_frame_num: int,
        fps: float,
    ) -> torch.Tensor | None:
        """Encode the source soundtrack portion aligned to generated rows."""

        history_samples = int(
            round(history_count / fps * MINIMAX_H3_AUDIO_SAMPLE_RATE)
        )
        target_samples = int(
            round(target_frame_num / fps * MINIMAX_H3_AUDIO_SAMPLE_RATE)
        )
        stereo = _prepare_stereo_waveform(
            waveform,
            sample_rate,
            history_samples + target_samples,
            pad=False,
        )
        if stereo is None or int(stereo.shape[-1]) <= history_samples:
            return None
        target = stereo[..., history_samples : history_samples + target_samples]
        if int(target.shape[-1]) < 1:
            return None
        return self._encode_stereo_audio_latents(target)

    def _encode_continuation_audio(
        self,
        waveform,
        sample_rate: int | None,
        continuation_count: int,
        history_count: int,
        fps: float,
    ) -> tuple[torch.Tensor | None, tuple, torch.Tensor | None]:
        """Encode the previous window's matching audio as history/boundary rows."""

        overlap_samples = int(
            round(continuation_count / fps * MINIMAX_H3_AUDIO_SAMPLE_RATE)
        )
        stereo = _prepare_stereo_waveform(
            waveform,
            sample_rate,
            overlap_samples,
        )
        if stereo is None:
            return None, (), None
        normalized = self._encode_stereo_audio_latents(stereo)

        boundary_latents = (
            int(normalized.shape[1])
            if history_count <= 0
            else min(
                int(normalized.shape[1]),
                max(1, round(40 / fps)),
            )
        )
        history_latents = int(normalized.shape[1]) - boundary_latents
        blocks: list[torch.Tensor] = []
        anchors: list[tuple[str, int]] = []
        if history_latents > 0:
            blocks.append(normalized[:, :history_latents].reshape(-1, 32))
            anchors.append(("history", history_latents))
        if boundary_latents > 0:
            blocks.append(normalized[:, history_latents:].reshape(-1, 32))
            anchors.append(("first", boundary_latents))

        history_samples = int(
            round(history_count / fps * MINIMAX_H3_AUDIO_SAMPLE_RATE)
        )
        history_waveform = stereo[..., :history_samples] if history_samples else None
        return (
            torch.cat(blocks).to(self.device) if blocks else None,
            tuple(anchors),
            history_waveform,
        )

    def _encode_references(
        self,
        references: list,
        generator: torch.Generator,
        *,
        compress_visual_references: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Encode ordered Ref2VA visual and audio conditioning rows."""

        visual_references = [reference for reference in references if reference.kind != "audio"]
        mask_futures = []
        compression_fallback = None
        if compress_visual_references:
            try:
                if any(
                    getattr(reference, "refmod_latent", None) is not None
                    for reference in visual_references
                ):
                    raise ValueError("pre-encoded RefMods do not expose matching source pixels")
                for reference in visual_references:
                    mask_futures.append(
                        (reference, submit_reference_masks(reference))
                    )
                if not mask_futures:
                    compression_fallback = "there are no visual references in this request"
            except Exception as error:
                compression_fallback = str(error)
                for _, future in mask_futures:
                    future.cancel()
                mask_futures = []

        video_mean, video_std = _keyframe_latent_stats_cpu()
        audio_mean = torch.tensor(
            AUDIO_LATENTS_MEAN,
            dtype=torch.float32,
            device=torch.device("cpu"),
        ).view(1, 1, -1)
        audio_std = torch.tensor(
            AUDIO_LATENTS_STD,
            dtype=torch.float32,
            device=torch.device("cpu"),
        ).view(1, 1, -1)
        pixel_mean = torch.tensor(MINIMAX_H3_PIXEL_MEAN, device=self.device).view(1, -1, 1, 1, 1)
        pixel_std = torch.tensor(MINIMAX_H3_PIXEL_STD, device=self.device).view(1, -1, 1, 1, 1)

        video_rows: list[torch.Tensor] = []
        audio_rows: list[torch.Tensor] = []
        for reference in references:
            if self._interrupt:
                for _, future in mask_futures:
                    future.cancel()
                return None, None, None
            if reference.kind != "audio" and getattr(reference, "refmod_latent", None) is not None:
                # RefMods already contain normalized H3 visual latents. Keep
                # their native spatial/temporal layout and apply only the usual
                # generation-time reference noise augmentation below.
                latents = reference.refmod_latent.float().cpu()
                reference.num_latent_frames, reference.latent_height, reference.latent_width = (
                    int(n) for n in latents.shape[2:]
                )
                video_rows.append(patchify_video_latents(latents, self.patch_size))
            elif reference.kind != "audio":
                if reference.kind == "image":
                    pixels = torch.from_numpy(np.array(reference.image, dtype=np.uint8))
                    pixels = pixels.to(self.device).permute(2, 0, 1)[None, :, None]
                else:
                    usable_frames = trim_reference_num_frames(reference.frames.shape[0])
                    frames = reference.frames[:usable_frames]
                    pixels = torch.from_numpy(frames.copy()).to(self.device).permute(3, 0, 1, 2)[None]
                pixels = (pixels.to(torch.float32).div(255.0) - pixel_mean) / pixel_std
                moments = (
                    self.vae._encode_clip(pixels)
                    if reference.kind == "image"
                    else self.vae._encode(pixels)
                )
                posterior = DiagonalGaussianDistribution(moments)
                latents = posterior.sample(
                    generator=torch.Generator().manual_seed(MINIMAX_H3_KEYFRAME_ENCODE_SEED)
                )
                latents = latents.to(torch.float16).float().cpu()
                reference.num_latent_frames = int(latents.shape[2])
                reference.latent_height = int(latents.shape[3])
                reference.latent_width = int(latents.shape[4])
                video_rows.append(
                    patchify_video_latents((latents - video_mean) / video_std, self.patch_size)
                )
            if reference.has_audio:
                posterior = self.audio_vae.encode(
                    reference.waveform.to(self.device)[:, None],
                    return_dict=False,
                )[0]
                latents = posterior.mode().float().cpu().transpose(1, 2)
                reference.num_audio_latents = int(latents.shape[1])
                normalized = (latents - audio_mean) / audio_std
                audio_rows.append(normalized.reshape(-1, 32))

        if self._interrupt:
            for _, future in mask_futures:
                future.cancel()
            return None, None, None

        reference_video_keep = None
        visual_conditions = torch.cat(video_rows) if video_rows else None
        if visual_conditions is not None:
            noise = keyframe_condition_noise(
                tuple(
                    (reference.num_latent_frames, reference.latent_height, reference.latent_width)
                    for reference in references
                    if reference.kind != "audio"
                ),
                self.patch_size,
                24,
                generator=generator,
                device=self.device,
            )
            full_visual_conditions = visual_conditions
            full_noise = noise
            if mask_futures and compression_fallback is None:
                try:
                    keep_masks = [
                        kept_reference_tokens(
                            future,
                            latent_shape=(
                                reference.num_latent_frames,
                                reference.latent_height,
                                reference.latent_width,
                            ),
                        )
                        for reference, future in mask_futures
                    ]
                    if len(keep_masks) != len(video_rows):
                        raise ValueError("visual reference mask count does not match encoded Ref2VA references")
                    filtered_rows = []
                    filtered_noise = []
                    offset = 0
                    for rows, keep in zip(video_rows, keep_masks):
                        if int(rows.shape[0]) != int(keep.numel()):
                            raise ValueError(
                                "CodecOPSD mask token count does not match the encoded visual reference "
                                f"({keep.numel()} versus {rows.shape[0]} rows)."
                            )
                        row_keep = keep.to(device=rows.device)
                        filtered_rows.append(rows[row_keep])
                        filtered_noise.append(
                            full_noise[offset : offset + rows.shape[0]][
                                row_keep.to(full_noise.device)
                            ]
                        )
                        offset += int(rows.shape[0])
                    visual_conditions = torch.cat(filtered_rows)
                    noise = torch.cat(filtered_noise)
                    reference_video_keep = torch.cat(keep_masks)
                    adapter_path = resolve_h3_reference_lora()
                    adapter_name = offload.load_row_scoped_lora(
                        self.transformer,
                        adapter_path,
                        preprocess_sd=lambda state_dict: self.transformer.preprocess_loras(
                            "minimax_h3_ref2va_full",
                            state_dict,
                        ),
                        split_linear_modules_map=getattr(
                            self.transformer,
                            "split_linear_modules_map",
                            None,
                        ),
                    )
                    self._h3_reference_lora_name = adapter_name
                    print(
                        "[MiniMax H3 CodecOPSD] Enabled for canonical visual references: "
                        f"kept {int(reference_video_keep.sum())}/{reference_video_keep.numel()} rows."
                    )
                except Exception as error:
                    self._release_h3_reference_lora()
                    compression_fallback = str(error)
                    visual_conditions = full_visual_conditions
                    reference_video_keep = None
                    noise = full_noise
            if compression_fallback:
                print(
                    "[MiniMax H3 CodecOPSD] Keeping full visual reference conditioning; "
                    f"compression unavailable: {compression_fallback}"
                )
            visual_conditions = self.scheduler.scale_noise(
                visual_conditions.to(self.device),
                MINIMAX_H3_KEYFRAME_NOISE_AUG,
                noise,
            )
        audio_conditions = torch.cat(audio_rows).to(self.device) if audio_rows else None
        return visual_conditions, audio_conditions, reference_video_keep

    def _release_h3_reference_lora(self):
        adapter_name = getattr(self, "_h3_reference_lora_name", None)
        if not adapter_name:
            return
        try:
            offload.unload_row_scoped_lora(self.transformer, adapter_name)
        except Exception as error:
            print(f"[MiniMax H3 CodecOPSD] Adapter cleanup failed: {error}")
        finally:
            self._h3_reference_lora_name = None

    @torch.inference_mode()
    def _generate_h3_two_pass(self, request: dict, settings: dict):
        """Run two passes and restore the pipeline's per-job state always."""

        import copy

        original_schedules = request.get("loras_slists")
        scheduler_states = [
            (scheduler, copy.deepcopy(scheduler.__dict__))
            for scheduler in (self.scheduler, self.audio_scheduler)
        ]
        try:
            return self._run_h3_two_pass(request, settings)
        finally:
            try:
                if isinstance(original_schedules, dict):
                    from shared.utils.loras_mutipliers import update_loras_slists

                    update_loras_slists(
                        self.transformer,
                        original_schedules,
                        int(request.get("sampling_steps", 20)),
                    )
            finally:
                try:
                    offload.set_step_no_for_lora(self.transformer, 0)
                finally:
                    for scheduler, state in scheduler_states:
                        scheduler.__dict__.clear()
                        scheduler.__dict__.update(state)

    @torch.inference_mode()
    def _run_h3_two_pass(self, request: dict, settings: dict):
        """Run standard H3 at half resolution, upscale its latent, then refine."""

        from .two_pass import (
            H3_TWO_PASS_ENABLED,
            phase1_dimensions,
            phase2_lora_schedule,
            two_pass_unavailable_reason,
        )

        if self.latent_upscaler is None:
            raise ValueError(
                "H3 Two-Pass is enabled but its opt-in latent upscaler was not loaded. "
                "Reload the model with H3 Two-Pass enabled."
            )
        if self.sample_solver != "euler":
            raise ValueError("H3 Two-Pass currently requires the Euler sampler.")
        reason = two_pass_unavailable_reason(
            getattr(self, "model_def", {}),
            pdd_active=bool(self._pdd_lora_active or self.ptd_refasymopd),
            has_control_video=(
                "G" in str(request.get("video_prompt_type") or "")
                and "V" in str(request.get("video_prompt_type") or "")
            ),
            has_source_video=request.get("input_video") is not None,
            has_edit_mask=(
                request.get("input_masks") is not None
                or request.get("outpainting_dims") is not None
            ),
            denoising_strength=request.get("denoising_strength", 1.0),
            audio_refinement=(
                (request.get("custom_settings") or {}).get("audio_refinement")
                == "enabled"
            ),
            face_refinement=request.get("_face_refinement") is not None,
            audio_only=self.audio_only,
        )
        if reason:
            raise ValueError(reason)
        if request.get("_audio_segment"):
            raise ValueError("H3 Two-Pass is unavailable for segmented audio generation.")
        if self.viggle or self._fused_turbo or self.fasth3 or self.vdn or self._baked_turbo or self.dasiwa or self.singularity:
            raise ValueError("H3 Two-Pass is available for compatible standard H3 recipes only.")

        target_height = int(request["height"])
        target_width = int(request["width"])
        height1, width1 = phase1_dimensions(target_height, target_width)
        request_seed = request.get("seed")
        if request_seed is None:
            request_seed = int(torch.seed())

        original_settings = dict(request.get("custom_settings") or {})
        single_pass_settings = dict(original_settings)
        single_pass_settings[H3_TWO_PASS_ENABLED] = "off"
        phase1_request = dict(request)
        phase1_request.update(
            {
                "height": height1,
                "width": width1,
                "seed": request_seed,
                "custom_settings": single_pass_settings,
                "_h3_two_pass_internal": True,
                "_h3_capture_latents": True,
                "_h3_initial_video_latents": None,
                "_h3_initial_audio_latents": None,
                "_h3_phase2_noise": None,
                "_h3_freeze_audio": False,
                "_h3_phase2_accelerator_strength": None,
            }
        )
        phase1_result = self.generate(**phase1_request)
        if phase1_result is None or self._interrupt:
            return None
        if not isinstance(phase1_result, dict) or not phase1_result.get("_h3_latents"):
            raise RuntimeError("H3 first pass did not return its denoised latent handoff.")

        if request.get("set_progress_status") is not None:
            request["set_progress_status"]("Upscaling H3 latent between passes")
        phase1_video = phase1_result["video_latents"]
        phase2_target_size = (
            int(phase1_video.shape[2]),
            int(target_height // self.vae.spatial_compression_ratio),
            int(target_width // self.vae.spatial_compression_ratio),
        )
        scale = (
            phase2_target_size[1] / int(phase1_video.shape[-2])
            + phase2_target_size[2] / int(phase1_video.shape[-1])
        ) / 2.0
        upscaler_device = runtime.execution_device(self.latent_upscaler)
        latent_mean = torch.tensor(
            VIDEO_LATENTS_MEAN, device=upscaler_device, dtype=torch.bfloat16
        ).view(1, -1, 1, 1, 1)
        latent_std = torch.tensor(
            VIDEO_LATENTS_STD, device=upscaler_device, dtype=torch.bfloat16
        ).view(1, -1, 1, 1, 1)
        normalized_video = (
            phase1_video.to(device=upscaler_device, dtype=torch.bfloat16)
            - latent_mean
        ) / latent_std
        upscaled_video = self.latent_upscaler(
            normalized_video,
            scale,
            target_size=phase2_target_size,
        )
        if self._interrupt:
            return None
        upscaled_video = (upscaled_video * latent_std + latent_mean).detach().to(
            device="cpu", dtype=torch.float32, copy=True
        )
        del normalized_video, latent_mean, latent_std
        phase2_audio = phase1_result["audio_latents"].detach().to(
            device="cpu", dtype=torch.float32, copy=True
        )
        del phase1_video, phase1_result

        phase2_request = dict(request)
        phase2_request.update(
            {
                "height": target_height,
                "width": target_width,
                "sampling_steps": settings["h3_phase2_steps"],
                "seed": request_seed,
                "custom_settings": single_pass_settings,
                "_h3_two_pass_internal": True,
                "_h3_capture_latents": False,
                "_h3_initial_video_latents": upscaled_video,
                "_h3_initial_audio_latents": phase2_audio,
                "_h3_phase2_noise": settings["h3_phase2_noise"],
                "_h3_freeze_audio": True,
                "_h3_phase2_accelerator_strength": settings[
                    "h3_phase2_accelerator_strength"
                ],
                "_h3_phase2_validation_token": (
                    _H3_TWO_PASS_PHASE2_VALIDATION_TOKEN
                ),
            }
        )
        selected_loras = request.get("loras_selected") or ()
        original_schedules = request.get("loras_slists")
        phase2_schedules = phase2_lora_schedule(
            original_schedules,
            selected_loras,
            self._turbo_lora_paths,
            settings["h3_phase2_accelerator_strength"],
        )
        if phase2_schedules is not None:
            phase2_request["loras_slists"] = phase2_schedules
        if self._interrupt:
            return None
        return self.generate(**phase2_request)

    @_release_reference_adapter_after_generate
    @torch.inference_mode()
    def generate(
        self,
        input_prompt: str,
        image_start=None,
        image_end=None,
        input_frames=None,
        input_ref_images=None,
        input_masks=None,
        input_video=None,
        input_waveform=None,
        input_waveform_sample_rate: int | None = None,
        denoising_strength: float = 1.0,
        masking_strength: float = 1.0,
        prefix_frames_count: int = 0,
        frame_num: int = 124,
        height: int = 480,
        width: int = 864,
        fps: float = MINIMAX_H3_FPS,
        sampling_steps: int = 20,
        seed: int | None = None,
        callback=None,
        set_progress_status=None,
        minimax_h3_references=None,
        minimax_h3_reference_detail: str = "match",
        minimax_h3_exact_drive_audio_ordinal: int | None = None,
        frames_to_inject=None,
        frames_relative_positions_list=None,
        audio_prompt_type: str = "",
        video_prompt_type: str = "",
        window_start_frame_no: int = 0,
        custom_settings=None,
        duration_seconds=15,
        audio_guide=None,
        audio_guide2=None,
        outpainting_dims=None,
        _audio_segment=False,
        _audio_speaker=None,
        _face_refinement=None,
        minimax_h3_extended_duration=False,
        _h3_two_pass_internal=False,
        _h3_capture_latents=False,
        _h3_initial_video_latents=None,
        _h3_initial_audio_latents=None,
        _h3_phase2_noise=None,
        _h3_freeze_audio=False,
        _h3_phase2_accelerator_strength=None,
        **_kwargs,
    ):
        compression_mode = validate_h3_reference_compression_request(
            {
                "custom_settings": custom_settings,
                "generation_mode": _kwargs.get(
                    "generation_mode",
                    _kwargs.get("mode", "video"),
                ),
                "denoising_strength": denoising_strength,
                "input_masks": input_masks,
                "outpainting_dims": outpainting_dims,
                "input_video": input_video,
                "input_frames": input_frames,
                "image_start": image_start,
                "image_end": image_end,
                "prefix_frames_count": prefix_frames_count,
                "window_start_frame_no": window_start_frame_no,
                "skip_steps_cache_type": _kwargs.get("skip_steps_cache_type"),
                "loras_selected": _kwargs.get("loras_selected"),
                "override_attention": _kwargs.get("override_attention"),
                "attention_mode": _kwargs.get("attention_mode"),
                "active_transformer_cache": getattr(self.transformer, "cache", None),
            },
            getattr(self, "model_def", {}) or {},
            model_type=str(
                (getattr(self, "model_def", {}) or {}).get(
                    "minimax_h3_selected_model_type",
                    "",
                )
            ),
        )
        self._h3_reference_compression_enabled = compression_mode == "on"
        if not _audio_segment:
            self._interrupt = False
        aligned_guide = bool(getattr(self, "minimax_h3_aligned_guide", False))
        if not isinstance(input_prompt, str):
            raise ValueError("MiniMax H3 accepts one text prompt per generation.")
        if getattr(self, "pika_flex", False):
            from .pika_flex import (
                is_pika_flex_single_frame_start_anchor,
                normalize_pika_flex_steps,
                validate_pika_flex_request,
            )

            sampling_steps = normalize_pika_flex_steps(sampling_steps)

            pika_request = {
                key: value
                for key, value in _kwargs.items()
                if key not in {
                    "loras_selected",
                    "pika_local_window_start_frame_no",
                }
            }
            def has_requested_shift(value) -> bool:
                return value is not None and not (
                    isinstance(value, str) and not value.strip()
                )

            for shift_key in ("flow_shift", "shift"):
                if has_requested_shift(_kwargs.get(shift_key)):
                    validate_pika_flex_request(
                        {"flow_shift": _kwargs[shift_key]}
                    )
            if has_requested_shift(_kwargs.get("flow_shift")):
                pika_request["flow_shift"] = _kwargs["flow_shift"]
            elif has_requested_shift(_kwargs.get("shift")):
                pika_request["flow_shift"] = _kwargs["shift"]
            else:
                pika_request.pop("flow_shift", None)
            pika_request.pop("shift", None)
            pika_request.update(
                {
                    "sampling_steps": sampling_steps,
                    "guidance_scale": _kwargs.get("guidance_scale"),
                    "audio_flow_shift": (
                        _kwargs.get("audio_flow_shift")
                        if has_requested_shift(_kwargs.get("audio_flow_shift"))
                        else None
                    ),
                    "guidance_phases": _kwargs.get(
                        "guidance_phases",
                        _kwargs.get("guide_phases"),
                    ),
                    "denoising_strength": denoising_strength,
                    "masking_strength": masking_strength,
                    "image_start": image_start,
                    "image_end": image_end,
                    "input_frames": input_frames,
                    "input_ref_images": input_ref_images,
                    "input_masks": input_masks,
                    "input_video": input_video,
                    "input_waveform": input_waveform,
                    "audio_guide": audio_guide,
                    "audio_guide2": audio_guide2,
                    "audio_prompt_type": audio_prompt_type,
                    "minimax_h3_references": minimax_h3_references,
                    "prefix_frames_count": prefix_frames_count,
                    "window_start_frame_no": _kwargs.get(
                        "pika_local_window_start_frame_no",
                        window_start_frame_no,
                    ),
                    "frame_num": frame_num,
                    "input_waveform_sample_rate": input_waveform_sample_rate,
                    "frames_to_inject": frames_to_inject,
                    "video_prompt_type": video_prompt_type,
                    "custom_settings": custom_settings,
                    "face_refinement": _face_refinement,
                    "minimax_h3_multi_window": _kwargs.get(
                        "minimax_h3_multi_window", False
                    ),
                    "minimax_h3_reference_sequence": _kwargs.get(
                        "minimax_h3_reference_sequence", False
                    ),
                }
            )
            sequence_enabled = bool(
                pika_request["minimax_h3_reference_sequence"]
                if self.omni_reference
                else pika_request["minimax_h3_multi_window"]
            )
            if is_pika_flex_single_frame_start_anchor(
                image_start=image_start,
                input_video=input_video,
                prefix_frames_count=prefix_frames_count,
                window_start_frame_no=window_start_frame_no,
                allow_frames=not self.omni_reference,
            ):
                # WGP passes its first image again as input_video for ordinary
                # Frames requests. Explicit image_start makes H3 discard this
                # single-frame carrier before continuation preparation.
                pika_request["input_video"] = None
                pika_request["prefix_frames_count"] = 0
            if outpainting_dims is not None:
                raise ValueError("Pika H3 Flex does not support masks or outpainting.")
            if (
                _h3_two_pass_internal
                or _h3_capture_latents
                or _h3_initial_video_latents is not None
                or _h3_initial_audio_latents is not None
                or _h3_freeze_audio
                or _h3_phase2_noise is not None
                or _h3_phase2_accelerator_strength is not None
            ):
                raise ValueError(
                    "Pika H3 Flex does not support H3 Two-Pass or latent continuation."
                )
            validate_pika_flex_request(
                pika_request,
                allow_frames=not self.omni_reference,
                allow_references=self.omni_reference,
                allow_continuation=sequence_enabled,
                allow_exact_drive_audio=self.omni_reference,
            )
        from .two_pass import (
            H3_TWO_PASS_ENABLED,
            build_two_pass_generate_request,
            normalize_two_pass_settings,
            phase2_clean_audio_timesteps,
        )

        model_def = getattr(self, "model_def", {}) or {}
        hyperflow_flash = bool(getattr(self, "hyperflow_flash", False))
        two_pass_settings = normalize_two_pass_settings(custom_settings, model_def)
        pi_steps = self.dwd_steps or getattr(self, "_pi_h3_steps", None)
        if pi_steps:
            if int(sampling_steps) != int(pi_steps):
                raise ValueError(
                    f"pi-H3 requires exactly {pi_steps} denoising evaluations on its trained schedule."
                )
            if self.sample_solver != "euler" or str(_kwargs.get("sample_solver") or "euler").lower() != "euler":
                raise ValueError("pi-H3 requires the Euler sampler.")
            if int(_kwargs.get("guide_phases", _kwargs.get("guidance_phases", 1)) or 1) != 1:
                raise ValueError("pi-H3 requires exactly one guidance phase.")
            try:
                guidance_scale = float(_kwargs.get("guidance_scale", 1.0) or 1.0)
            except (TypeError, ValueError) as error:
                raise ValueError("pi-H3 requires guidance scale 1.0.") from error
            if guidance_scale != 1.0:
                raise ValueError("pi-H3 requires guidance scale 1.0.")
            requested_shift = _kwargs.get("flow_shift", _kwargs.get("shift"))
            if requested_shift not in (None, ""):
                try:
                    if float(requested_shift) != 12.0:
                        raise ValueError("pi-H3 requires video flow shift 12.")
                except (TypeError, ValueError) as error:
                    raise ValueError("pi-H3 requires video flow shift 12.") from error
            requested_audio_shift = _kwargs.get("audio_flow_shift")
            if requested_audio_shift not in (None, ""):
                try:
                    if float(requested_audio_shift) != 3.0:
                        raise ValueError("pi-H3 requires the native H3 audio flow shift 3.")
                except (TypeError, ValueError) as error:
                    raise ValueError("pi-H3 requires the native H3 audio flow shift 3.") from error
            raw_sigmas = _kwargs.get("custom_sigmas")
            if raw_sigmas not in (None, ""):
                if isinstance(raw_sigmas, str):
                    values = [item.strip() for item in raw_sigmas.replace(";", ",").split(",") if item.strip()]
                elif isinstance(raw_sigmas, (list, tuple)):
                    values = list(raw_sigmas)
                else:
                    raise ValueError("pi-H3 custom sigmas must match its trained schedule.")
                try:
                    values = [float(value) for value in values]
                except (TypeError, ValueError) as error:
                    raise ValueError("pi-H3 custom sigmas must match its trained schedule.") from error
                expected = pi_h3_sigmas(pi_steps, 12.0)
                if len(values) != len(expected) or any(
                    abs(actual - trained) > 1e-5
                    for actual, trained in zip(values, expected)
                ):
                    raise ValueError("pi-H3 custom sigmas must match its trained schedule.")
            try:
                requested_denoising = float(denoising_strength)
            except (TypeError, ValueError) as error:
                raise ValueError("pi-H3 requires full denoising strength 1.0.") from error
            if requested_denoising != 1.0:
                raise ValueError("pi-H3 does not support partial-schedule denoising.")
            if (
                two_pass_settings[H3_TWO_PASS_ENABLED] == "on"
                or _h3_two_pass_internal
                or _h3_capture_latents
                or _h3_initial_video_latents is not None
                or _h3_initial_audio_latents is not None
                or _h3_phase2_noise is not None
                or _h3_phase2_accelerator_strength is not None
                or _kwargs.get("starting_sigma") is not None
                or _kwargs.get("refinement_mode")
                or _kwargs.get("image_mode")
                or (custom_settings or {}).get("audio_refinement") == "enabled"
                or _face_refinement is not None
                or getattr(self.transformer, "cache", None) is not None
                or _kwargs.get("skip_steps_cache_type") not in (None, "")
            ):
                raise ValueError(
                    "pi-H3 requires one full denoising pass without refinement, image mode, latent handoff, or step caching."
                )
        if two_pass_settings[H3_TWO_PASS_ENABLED] == "on" and not _h3_two_pass_internal:
            from inspect import signature

            request = build_two_pass_generate_request(
                locals(), signature(self.generate)
            )
            return self._generate_h3_two_pass(request, two_pass_settings)
        if self.ptd_refasymopd:
            from .ptd import PTD_NUM_STEPS

            if int(sampling_steps) != PTD_NUM_STEPS:
                raise ValueError(
                    f"PTD RefAsymOPD requires exactly {PTD_NUM_STEPS} Euler evaluations."
                )
            if self.sample_solver != "euler":
                raise ValueError("PTD RefAsymOPD requires the Euler sampler.")
            if two_pass_settings[H3_TWO_PASS_ENABLED] == "on":
                raise ValueError("PTD RefAsymOPD cannot use H3 Two-Pass.")
            if int(_kwargs.get("guide_phases", 1) or 1) != 1:
                raise ValueError("PTD RefAsymOPD uses exactly one guidance phase.")
            from .ptd import validate_ptd_cfg_settings

            validate_ptd_cfg_settings(_kwargs)
            if (
                (custom_settings or {}).get("audio_refinement") == "enabled"
                or _face_refinement is not None
            ):
                raise ValueError(
                    "PTD RefAsymOPD cannot use Audio Refinement or face refinement."
                )
            try:
                requested_denoising = float(denoising_strength)
            except (TypeError, ValueError) as error:
                raise ValueError("PTD RefAsymOPD requires full denoising strength 1.0.") from error
            if requested_denoising != 1.0:
                raise ValueError("PTD RefAsymOPD does not support partial-schedule denoising.")
            if getattr(self.transformer, "cache", None) is not None:
                raise ValueError("PTD RefAsymOPD does not support skip-step caches.")
        if getattr(self, "fasth3", False):
            if getattr(self, "fasth3_omniref", False):
                from .fasth3_omniref import validate_request as validate_fasth3_request
            else:
                from .fasth3 import validate_fasth3_request
            validate_fasth3_request({
                "sampling_steps": sampling_steps, "frame_num": frame_num,
                "image_start": image_start, "image_end": image_end, "input_frames": input_frames,
                "input_ref_images": input_ref_images, "input_masks": input_masks,
                "input_video": input_video, "input_waveform": input_waveform,
                "minimax_h3_references": minimax_h3_references,
                "prefix_frames_count": prefix_frames_count, "window_start_frame_no": window_start_frame_no,
                "frames_to_inject": frames_to_inject, "audio_guide": audio_guide,
                "audio_guide2": audio_guide2, "audio_prompt_type": audio_prompt_type,
                "video_prompt_type": video_prompt_type, "denoising_strength": denoising_strength,
                "custom_settings": custom_settings,
                "loras_selected": _kwargs.get("loras_selected"),
                "minimax_h3_experimental_loras": _kwargs.get("minimax_h3_experimental_loras"),
            })
            if _face_refinement is not None:
                raise ValueError("FastH3 V2 does not support H3 face refinement.")
            minimax_h3_extended_duration = False
        if self.audio_only and not _audio_segment:
            from .dialogue import generate_audio
            return generate_audio(
                self, input_prompt, duration_seconds=duration_seconds, audio_guide=audio_guide,
                audio_guide2=audio_guide2, audio_prompt_type=audio_prompt_type, seed=seed,
                sampling_steps=sampling_steps, callback=callback, set_progress_status=set_progress_status,
                fps=fps, custom_settings=custom_settings, minimax_h3_reference_detail=minimax_h3_reference_detail,
            )
        if self._interrupt:
            return None
        audio_only_duration = None
        if self.viggle:
            if int(frame_num) > 124 or int(sampling_steps) != 3:
                raise ValueError("Viggle requires three evaluations and at most 124 frames per window.")
        if self.remake_mode is not None:
            from .viggle_remake import MAX_FRAMES, MIN_FRAMES, STEPS

            if not MIN_FRAMES <= int(frame_num) <= MAX_FRAMES or (
                not aligned_guide and int(sampling_steps) != STEPS
            ):
                raise ValueError("Viggle Remake requires six evaluations and a single 90–345 frame window.")
        if self.audio_only:
            from .voice_audio import audio_request
            guides = ([audio_guide] if "A" in audio_prompt_type else []) + ([audio_guide2] if "B" in audio_prompt_type else [])
            if any(not guide for guide in guides):
                raise ValueError("Upload an audio reference for every selected H3 voice")
            input_prompt, audio_only_duration, minimax_h3_references = audio_request(input_prompt, duration_seconds, guides)
            if _audio_speaker is not None and len(minimax_h3_references) == 1:
                minimax_h3_references[0]["role"] = f"Speaker {_audio_speaker}"
            height = width = 32
            frame_num = align_num_frames(round(audio_only_duration * MINIMAX_H3_FPS))
            input_video = image_start = image_end = input_frames = input_masks = None
            prefix_frames_count = 0
        if height % 32 or width % 32:
            raise ValueError(f"MiniMax H3 dimensions must be multiples of 32, got {width}x{height}.")

        fps = float(fps or MINIMAX_H3_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError("MiniMax H3 requires a positive finite frame rate")
        if _face_refinement is None and abs(fps - MINIMAX_H3_FPS) > 1e-6:
            raise ValueError(
                f"MiniMax H3 generates at {MINIMAX_H3_FPS} fps, got {fps:g}."
            )
        frame_num = align_num_frames(int(frame_num))
        duration = frame_num / fps
        if self._pdd_lora_active and duration > 10.13:
            print(
                "[MiniMax H3 PDD] Long accelerated clip: "
                f"{duration:.2f}s. Alibaba's published Ref2VA PDD examples "
                "cover up to 10.13s; Maestro will continue, but quality "
                "beyond that demonstrated envelope is experimental."
            )
        from .duration import H3_EXPERIMENTAL_MAX_SECONDS
        maximum_duration = (
            H3_EXPERIMENTAL_MAX_SECONDS
            if minimax_h3_extended_duration is True and not self.viggle
            else MINIMAX_H3_MAX_DURATION
        )
        minimum_duration = MINIMAX_H3_MIN_DURATION
        if self.remake_mode is not None or self.regenerate_ic:
            minimum_duration = int(self.model_def["frames_minimum"]) / fps
            maximum_duration = int(self.model_def["frames_maximum"]) / fps
        if getattr(self, "pika_flex", False):
            # Flex's advertised 15s preset is the legal 17*n+5 lattice point
            # 362/24 = 15.083s. Honor that endpoint without extending its pass.
            maximum_duration = 362 / MINIMAX_H3_FPS
        if _face_refinement is None and not self.audio_only and not minimum_duration <= duration <= maximum_duration:
            raise ValueError(
                f"MiniMax H3's selected duration limit is {minimum_duration:g}-{maximum_duration:g}s at 24 fps; "
                f"the aligned request is {frame_num} frames ({duration:.3f}s)."
            )
        hyperflow_flash_phase2 = hyperflow_flash and _h3_initial_video_latents is not None
        if int(sampling_steps) < 2 and not hyperflow_flash_phase2:
            raise ValueError("MiniMax H3 needs at least two scheduler grid points.")
        if hyperflow_flash:
            from .hyperflow_flash import HYPERFLOW_STEPS

            allowed_steps = range(1, 9) if hyperflow_flash_phase2 else HYPERFLOW_STEPS
            if int(sampling_steps) not in allowed_steps:
                allowed = "1-8 phase-2" if hyperflow_flash_phase2 else "4, 6 or 8 phase-1"
                raise ValueError(f"HyperFlow H3 Flash requires {allowed} evaluations.")
            if self.sample_solver != "euler":
                raise ValueError("HyperFlow H3 Flash requires the Euler sampler.")
            if (
                _h3_two_pass_internal is False
                and int(_kwargs.get("guide_phases", _kwargs.get("guidance_phases", 1)) or 1) != 1
            ):
                raise ValueError("HyperFlow H3 Flash uses the H3 Two-Pass option for its second phase.")
            if (
                float(denoising_strength) != 1.0
                or input_masks is not None
                or outpainting_dims is not None
                or _face_refinement is not None
                or (custom_settings or {}).get("audio_refinement") == "enabled"
                or getattr(self.transformer, "cache", None) is not None
            ):
                raise ValueError("HyperFlow H3 Flash requires full denoising without masks, refinement or step caching.")
            if self._pdd_lora_active or self.ptd_refasymopd or self.fasth3 or self.vdn:
                raise ValueError("HyperFlow H3 Flash cannot be combined with another fixed-schedule H3 accelerator.")
        if self._baked_turbo:
            profile = self.model_def.get("minimax_h3_import_profile")
            if profile:
                from .imported import normalize_imported_h3_steps
                sampling_steps = normalize_imported_h3_steps(sampling_steps, profile)
            else:
                from .dasiwa import normalize_dasiwa_turbo_steps
                sampling_steps = normalize_dasiwa_turbo_steps(sampling_steps)
        if self._fused_turbo and not (
            FUSED_H3_MIN_EVALUATIONS
            <= int(sampling_steps)
            <= FUSED_H3_MAX_EVALUATIONS
        ):
            raise ValueError(
                f"H3 Fused Turbo supports {FUSED_H3_MIN_EVALUATIONS}-{FUSED_H3_MAX_EVALUATIONS} total denoising steps; "
                f"received {int(sampling_steps)}. Four is the published default."
            )
        turbo_minimum_steps = max((
            int((minimax_h3_turbo_preset_for_path(path) or {}).get(
                "minimum_steps", MINIMAX_H3_TURBO_MIN_STEPS
            )) for path in self._turbo_lora_paths
        ), default=MINIMAX_H3_TURBO_MIN_STEPS)
        trusted_phase2_schedule = (
            _kwargs.get("_h3_phase2_validation_token")
            is _H3_TWO_PASS_PHASE2_VALIDATION_TOKEN
            and _h3_two_pass_internal is True
            and _h3_initial_video_latents is not None
            and _h3_initial_audio_latents is not None
            and _h3_freeze_audio is True
        )
        if (
            self._turbo_lora_active
            and int(sampling_steps) < turbo_minimum_steps
            and not trusted_phase2_schedule
            and not self.regenerate_ic
        ):
            raise ValueError(
                "MiniMax H3 Turbo LoRA needs at least "
                f"{turbo_minimum_steps} denoising steps; "
                f"received {int(sampling_steps)}."
            )
        if self._pdd_lora_active and int(sampling_steps) != PDD_NUM_EVALUATIONS:
            raise ValueError(
                "Alibaba PAI MiniMax H3 Acc-LoRAs require exactly "
                f"{PDD_NUM_EVALUATIONS} model evaluations; received "
                f"{int(sampling_steps)}."
            )
        dmad_presets = [
            preset
            for path in self._turbo_lora_paths
            if (preset := minimax_h3_turbo_preset_for_path(path))
            and (preset.get("generation_settings") or {}).get("sample_solver") == "dmad_renoise"
        ]
        dmad = bool(dmad_presets)
        from .hyperflow_recipe import HYPERFLOW_PRESET, hyperflow_sigmas, load_hyperflow_offsets, step_conditioning

        hyperflow_path = next((
            path for path in self._turbo_lora_paths
            if (minimax_h3_turbo_preset_for_path(path) or {}).get("id") == HYPERFLOW_PRESET
        ), None)
        hyperflow_tables = None
        if hyperflow_path is not None:
            if (
                not self.omni_reference or self.audio_only or self.viggle
                or self.pika_flex or self.fasth3 or self.vdn or self._baked_turbo
                or self._pdd_lora_active or self.ptd_refasymopd or hyperflow_flash
                or getattr(self, "dasiwa", False) or getattr(self, "singularity", False)
            ):
                raise ValueError("HyperFlow requires standard Full or Pruned H3 Ref2VA.")
            required_steps = 3 if self.regenerate_ic else 8
            if int(sampling_steps) != required_steps or _h3_two_pass_internal or _face_refinement is not None:
                raise ValueError(f"This HyperFlow recipe requires {required_steps} evaluations in a single pass.")
            if input_masks is not None or float(denoising_strength) != 1.0 or getattr(self.transformer, "cache", None) is not None:
                raise ValueError("HyperFlow Ref2VA requires full denoising without masks or step caching.")
            hyperflow_tables = load_hyperflow_offsets(
                hyperflow_path, len(self.transformer.blocks), int(self.transformer.config.hidden_size),
            )
        if self.regenerate_ic and hyperflow_tables is None:
            raise ValueError("Regenerate 2K IC requires its pinned HyperFlow and IC adapters.")
        if _kwargs.get("sample_solver") == "dmad_renoise" and not dmad:
            raise ValueError("DMAD Re-noise requires a matching managed DMAD LoRA recipe.")
        if dmad:
            if len(self._turbo_lora_paths) != 1 or self._pdd_lora_active:
                raise ValueError("Use one DMAD recipe without other acceleration LoRAs.")
            if int(sampling_steps) != int(dmad_presets[0]["steps"]):
                raise ValueError(f"DMAD requires exactly {dmad_presets[0]['steps']} evaluations.")
            if _h3_two_pass_internal or _face_refinement is not None or float(denoising_strength) != 1.0:
                raise ValueError("DMAD uses a single full denoising pass without face refinement.")
            if getattr(self.transformer, "cache", None) is not None:
                raise ValueError("Disable step caching when using DMAD.")
        if self.ptd_refasymopd:
            from .ptd import validate_ptd_schedules

            validate_ptd_schedules(
                _kwargs.get("loras_selected") or self._ptd_lora_paths,
                _kwargs.get("loras_slists"),
            )

        audio_prompt_type = str(audio_prompt_type or "")
        video_prompt_type = str(video_prompt_type or "")
        if aligned_guide:
            if video_prompt_type != "IVU2":
                raise ValueError(
                    "BFS Aligned Swap requires the IVU2 aligned-guide video mode."
                )
            if not self.omni_reference or self.remake_mode != "swap":
                raise ValueError(
                    "BFS Aligned Swap requires its Ref2VA character-swap profile."
                )
            if input_frames is None or input_ref_images is None or len(input_ref_images) != 1:
                raise ValueError(
                    "BFS Aligned Swap requires source-video frames and exactly one replacement identity image."
                )
            if (
                input_masks is not None
                or outpainting_dims is not None
                or (frames_to_inject is not None and len(frames_to_inject) > 0)
            ):
                raise ValueError(
                    "BFS Aligned Swap supports whole-shot aligned guidance without masks, outpainting, or timed injections."
                )
            if _h3_two_pass_internal or _h3_capture_latents or _h3_initial_video_latents is not None:
                raise ValueError("BFS Aligned Swap does not support H3 Two-Pass or latent handoff.")
        denoising_strength = float(denoising_strength)
        masking_strength = float(masking_strength)
        if not 0.0 <= denoising_strength <= 1.0:
            raise ValueError(
                "MiniMax H3 denoising strength must be between 0 and 1."
            )
        if not 0.0 <= masking_strength <= 1.0:
            raise ValueError(
                "MiniMax H3 masking strength must be between 0 and 1."
            )
        frozen_video_mode = not self.omni_reference and "2" in audio_prompt_type
        if self.VAE_upsampling == X2_VAE_VALUE and frozen_video_mode:
            raise ValueError(
                "MiniMax H3 learned x2 VAE requires generated video frames; "
                "Audio from Control Video preserves source frames without VAE decoding."
            )
        source_audio_mode = (_face_refinement is not None and input_waveform is not None) or (
            any(flag in audio_prompt_type for flag in "AK")
            and (
                not self.omni_reference or self.viggle or self.remake_mode is not None or self.regenerate_ic
                # ``D`` is Maestro's internal exact-drive marker. Ordinary
                # Ref2VA voice/style audio remains a creative reference;
                # Director soundtracks and Studio's Music / Performance
                # timeline use frozen target-audio conditioning.
                or "D" in audio_prompt_type
            )
        )
        control_video_mode = _face_refinement is not None or (
            not self.omni_reference
            and "G" in video_prompt_type
            and "V" in video_prompt_type
        )
        from .masked_edit import outpaint_location, outpaint_mask, snap_mask_to_patches, grouped_rows, grouped_timesteps
        mask_mode = (custom_settings or {}).get("h3_mask_mode", "grouped_rows")
        if mask_mode not in ("grouped_rows", "shared_timestep"):
            raise ValueError("Unknown H3 mask denoising mode")
        outpaint_rect = outpaint_location(height, width, outpainting_dims)
        if outpaint_rect is not None:
            if not control_video_mode or input_frames is None:
                raise ValueError("H3 outpainting requires a Control Video")
            if mask_mode != "grouped_rows":
                raise ValueError("H3 outpainting requires Grouped Rows mask denoising")
            border_mask = outpaint_mask(input_frames, outpainting_dims)
            input_masks = border_mask if input_masks is None else torch.maximum(border_mask, input_masks.to(border_mask))
        video_to_video_mode = (
            control_video_mode
            and not frozen_video_mode
            and (denoising_strength < 1.0 or input_masks is not None or _face_refinement is not None)
        )
        if self.omni_reference and "2" in audio_prompt_type:
            raise ValueError(
                "MiniMax H3 video-to-audio is a First / Last workflow, not an Omni reference mode."
            )
        if frozen_video_mode and not all(
            flag in video_prompt_type for flag in "GV"
        ):
            raise ValueError(
                "MiniMax H3 video-to-audio requires Use Control Video."
            )
        if "K" in audio_prompt_type and not self.viggle and self.remake_mode is None and not self.regenerate_ic and not all(
            flag in video_prompt_type for flag in "GV"
        ):
            raise ValueError(
                "MiniMax H3 Control-Video Audio mode requires Use Control Video."
            )
        if source_audio_mode and input_waveform is None:
            raise ValueError(
                "MiniMax H3 source-audio mode did not receive a readable soundtrack."
            )
        refine_soundtrack = (custom_settings or {}).get("audio_refinement", "none") == "enabled"
        if refine_soundtrack:
            from .audio_refinement import refinement_unavailable
            reason = refinement_unavailable(audio_only=self.audio_only, pdd=self._pdd_lora_active,
                                            fused=self._fused_turbo or self._baked_turbo, source_audio=source_audio_mode)
            if reason:
                raise ValueError(reason)
        if frozen_video_mode:
            print(
                "[MiniMax H3] Video-to-audio: freezing Control Video "
                "pictures and generating synchronized stereo audio."
            )
        elif source_audio_mode:
            source_label = (
                "Control Video soundtrack"
                if "K" in audio_prompt_type
                else "uploaded soundtrack"
            )
            print(
                f"[MiniMax H3] Audio-driven video: preserving the {source_label} "
                "as clean target conditioning."
            )
        if video_to_video_mode:
            edit_area = (
                "masked area"
                if input_masks is not None
                else "whole frame"
            )
            print(
                "[MiniMax H3] Native video-to-video editing: "
                f"{edit_area}, denoising={denoising_strength:.2f}, "
                f"masking={masking_strength:.2f}."
            )

        history_video = boundary_video = None
        continuation_count = history_count = 0
        history_waveform = None
        frozen_control_video = None
        continuation_picture = None
        keyframes: list[Image.Image] = []
        visual_conditions: list[dict] = []
        aligned_guide_condition = None
        history_video, boundary_video, continuation_count = (
            _split_continuation_video(
                input_video,
                prefix_frames_count,
                has_explicit_start=image_start is not None and not frozen_video_mode,
            )
        )
        if frozen_video_mode:
            frozen_control_video = _build_frozen_control_video(
                input_frames,
                input_video,
                frame_num,
                continuation_count,
                height,
                width,
            )
        history_count = (
            int(history_video.shape[1])
            if history_video is not None
            else 0
        )
        if history_video is not None:
            visual_conditions.append(
                {
                    "anchor": "history",
                    "source": history_video,
                    "keep_all_latents": True,
                }
            )

        if self.omni_reference:
            continuation_picture = _tensor_to_pil(boundary_video)
            if continuation_picture is not None:
                continuation_picture = prepare_keyframe_image(
                    continuation_picture,
                    height,
                    width,
                )
                keyframes.append(continuation_picture)
                visual_conditions.append(
                    {
                        "anchor": "first",
                        "source": continuation_picture,
                    }
                )
        elif not frozen_video_mode:
            start_source = image_start if image_start is not None else boundary_video
            keyframe_sources = [
                ("first", start_source),
                ("last", image_end),
            ]
            for anchor, source in keyframe_sources:
                image = _tensor_to_pil(source)
                if image is None:
                    continue
                image = prepare_keyframe_image(
                    image,
                    height,
                    width,
                )
                keyframes.append(image)
                visual_conditions.append(
                    {"anchor": anchor, "source": image}
                )

        target_frame_num = frame_num - history_count
        if target_frame_num <= 0:
            raise ValueError(
                "MiniMax H3 sliding-window overlap leaves no frames to generate."
            )
        if align_num_frames(target_frame_num) != target_frame_num:
            raise ValueError(
                "MiniMax H3 overlap must leave a target on the 17*n+5 frame lattice; "
                f"{frame_num} total frames minus {history_count} history frames leaves "
                f"{target_frame_num}."
            )

        if frames_to_inject and self.omni_reference:
            raise ValueError(
                "Timed frame injection is available with MiniMax H3 First / Last, "
                "not H3 Omni references."
            )
        injected_conditions = _resolve_h3_injected_frame_conditions(
            frames_to_inject,
            frames_relative_positions_list,
            history_count=history_count,
            target_frame_num=target_frame_num,
        )
        for source, frame_index in injected_conditions:
            image = _tensor_to_pil(source)
            if image is None:
                raise ValueError("MiniMax H3 received an invalid injected frame image.")
            # Official H3 injection places each keyframe directly on the
            # selected output canvas; it must never redefine that aspect.
            image = prepare_keyframe_image(
                image,
                height,
                width,
            )
            keyframes.append(image)
            visual_conditions.append(
                {
                    "anchor": "frame",
                    "source": image,
                    "frame_index": frame_index,
                }
            )
        if injected_conditions:
            suffix = "s" if len(injected_conditions) != 1 else ""
            print(
                f"[MiniMax H3] Injecting {len(injected_conditions)} timed "
                f"frame{suffix} into this window."
            )
        if aligned_guide:
            aligned_guide_condition = _aligned_guide_visual_condition(
                input_frames,
                history_count,
                target_frame_num,
                height,
                width,
            )
            visual_conditions.append(aligned_guide_condition)

        request_seed = int(torch.seed() if seed is None else seed)
        # Match WanGP's pi-H3 noise stream so a seed selects the same noise on CUDA.
        generator = torch.Generator(device="cpu" if pi_steps else self.device).manual_seed(
            request_seed + 7919 if self.pika_flex else request_seed
        )
        num_latent_frames = video_latent_num_frames(target_frame_num)
        latent_height = height // self.vae.spatial_compression_ratio
        latent_width = width // self.vae.spatial_compression_ratio
        num_audio_latents = audio_latent_num_frames(target_frame_num)
        if pi_steps:
            # The released recipe denoises five extra audio latents. Decoding
            # below trims the waveform to the requested video duration.
            num_audio_latents += PI_H3_AUDIO_TAIL_LATENTS

        target_video_condition_rows = None
        target_video_condition_frames = 0
        frozen_target_video = None
        if frozen_control_video is not None:
            frozen_target_video = frozen_control_video[:, history_count:]
            pixels = self._condition_pixels(
                frozen_target_video,
                height,
                width,
            )
            posterior = self.vae.encode_condition(
                pixels,
                keep_all_latents=True,
            )
            encoded = posterior.sample(
                generator=torch.Generator().manual_seed(
                    MINIMAX_H3_KEYFRAME_ENCODE_SEED
                )
            )
            encoded = encoded.to(torch.float16).float().cpu()
            target_video_condition_frames = int(encoded.shape[2])
            if target_video_condition_frames != num_latent_frames:
                raise ValueError(
                    "MiniMax H3 could not align the frozen Control Video to "
                    f"the target latent grid ({target_video_condition_frames} "
                    f"versus {num_latent_frames} frames)."
                )
            video_mean, video_std = _keyframe_latent_stats_cpu()
            target_video_condition_rows = patchify_video_latents(
                (encoded - video_mean) / video_std,
                self.patch_size,
            ).to(self.device)

        source_video_rows = None
        editable_mask_rows = None
        outpaint_source_pixels = None
        if video_to_video_mode:
            if set_progress_status is not None:
                set_progress_status("Encoding H3 control video")
            source_video = _prepare_control_video_tensor(
                input_frames,
                height,
                width,
            )
            if source_video is None:
                raise ValueError(
                    "MiniMax H3 video-to-video editing requires a readable "
                    "Control Video."
                )
            source_video = source_video[
                :,
                history_count : history_count + target_frame_num,
            ]
            if int(source_video.shape[1]) < target_frame_num:
                if int(source_video.shape[1]) < 1:
                    raise ValueError(
                        "The MiniMax H3 Control Video does not contain frames "
                        "for this generation window."
                    )
                source_video = torch.cat(
                    [
                        source_video,
                        source_video[:, -1:].repeat(
                            1,
                            target_frame_num - int(source_video.shape[1]),
                            1,
                            1,
                        ),
                    ],
                    dim=1,
                )

            source_pixels = self._condition_pixels(
                source_video,
                height,
                width,
            )
            if outpaint_rect is not None:
                inner_h, inner_w, top, left = outpaint_rect
                outpaint_source_pixels = source_video.detach().cpu()
                source_pixels = source_pixels[..., top:top + inner_h, left:left + inner_w]
            # A V2V source is the clean reconstruction target, not a noised
            # keyframe/reference. Match WanGP's native path by using the VAE
            # posterior mode over the ordinary target-video chunking grid.
            source_posterior = self.vae.encode(
                source_pixels,
                return_dict=False,
            )[0]
            source_encoded = source_posterior.mode().float().cpu()
            if outpaint_rect is not None:
                ratio = self.vae.spatial_compression_ratio
                padded = source_encoded.new_zeros((*source_encoded.shape[:-2], latent_height, latent_width))
                padded[..., top // ratio:top // ratio + source_encoded.shape[-2],
                       left // ratio:left // ratio + source_encoded.shape[-1]] = source_encoded
                source_encoded = padded
            if int(source_encoded.shape[2]) < num_latent_frames:
                raise ValueError(
                    "MiniMax H3 could not align the Control Video to the "
                    f"target latent grid ({int(source_encoded.shape[2])} "
                    f"versus {num_latent_frames} frames)."
                )
            source_encoded = source_encoded[:, :, :num_latent_frames]
            video_mean, video_std = _keyframe_latent_stats_cpu()
            source_video_rows = patchify_video_latents(
                (source_encoded - video_mean) / video_std,
                self.patch_size,
            ).to(self.device)

            if input_masks is not None:
                source_mask = input_masks[
                    :,
                    history_count : history_count + target_frame_num,
                ]
                if int(source_mask.shape[1]) < target_frame_num:
                    if int(source_mask.shape[1]) < 1:
                        raise ValueError(
                            "The MiniMax H3 edit mask does not contain frames "
                            "for this generation window."
                        )
                    source_mask = torch.cat(
                        [
                            source_mask,
                            source_mask[:, -1:].repeat(
                                1,
                                target_frame_num - int(source_mask.shape[1]),
                                1,
                                1,
                            ),
                        ],
                        dim=1,
                    )
                latent_mask = _resize_video_mask(
                    source_mask,
                    (
                        num_latent_frames,
                        latent_height,
                        latent_width,
                    ),
                    self.vae.config.clip_length,
                    self.vae.temporal_compression_ratio,
                )
                editable_mask_rows = patchify_video_latents(
                    (snap_mask_to_patches(latent_mask, self.patch_size) if mask_mode == "grouped_rows" else latent_mask).expand(-1, 24, -1, -1, -1),
                    self.patch_size,
                ).to(self.device)

            source_video = source_pixels = source_posterior = source_encoded = None
            source_mask = None

        target_audio_condition = (
            self._encode_target_audio_condition(
                input_waveform,
                input_waveform_sample_rate,
                history_count,
                target_frame_num,
                fps,
            )
            if source_audio_mode and input_waveform is not None
            else None
        )
        if (self.remake_mode is not None or self.regenerate_ic) and target_audio_condition is None:
            silence = torch.zeros(
                (MINIMAX_H3_AUDIO_CHANNELS, math.ceil((target_frame_num + 1) * MINIMAX_H3_AUDIO_SAMPLE_RATE / fps)),
                dtype=torch.float32, device="cpu",
            )
            target_audio_condition = self._encode_target_audio_condition(
                silence, MINIMAX_H3_AUDIO_SAMPLE_RATE, history_count, target_frame_num, fps,
            )
        target_audio_condition_latents = (
            min(num_audio_latents, int(target_audio_condition.shape[1]))
            if target_audio_condition is not None
            else 0
        )

        audio_condition_rows = None
        reference_handoff_trace = None
        regenerate_latents = None
        reference_video_keep = None
        reference_lora_rows = None
        if self.omni_reference:
            if self.regenerate_ic:
                from .regenerate_ic import TASK, prepare_latents

                if history_count:
                    raise ValueError("Regenerate 2K IC accepts one draft window at a time.")
                if set_progress_status is not None:
                    set_progress_status("Encoding draft for H3 Regenerate 2K IC")
                reference, regenerate_latents = prepare_latents(
                    self, input_frames, height, width, target_frame_num,
                )
                references = [reference]
                caption = TASK if input_prompt == TASK else f"{TASK}\n\nScene description: {input_prompt}"
                prompt_embeds, text_tags = self.conditioner.forward_ref2va(caption, self.device, references)
                if prompt_embeds is None or self._interrupt:
                    return None
            elif self.remake_mode is not None:
                from .viggle_remake import prepare_references as prepare_remake_references, text_presentation

                references = prepare_remake_references(
                    input_frames,
                    input_ref_images,
                    history_count,
                    frame_num,
                    height,
                    width,
                    aligned_guide=aligned_guide,
                )
                prompt_embeds, text_tags = self.conditioner(
                    text_presentation(
                        input_prompt,
                        target_frame_num,
                        len(input_ref_images),
                        aligned_guide=aligned_guide,
                    ),
                    self.device,
                )
                if prompt_embeds is None or self._interrupt:
                    return None
            elif self.viggle:
                from .viggle import prepare_window_references
                references = prepare_window_references(input_frames, input_ref_images,
                    history_count, frame_num, height, width)
                prompt_embeds, text_tags = self.conditioner.forward_ref2va('', self.device, references)
                print(f"[Viggle] Control window at frame {window_start_frame_no}: "
                      f"{frame_num} frames, {history_count} history; video then edited-frame conditioning.")
            else:
                minimax_h3_reference_detail = str(
                    minimax_h3_reference_detail or "match"
                ).strip().lower()
                if self.ptd_refasymopd:
                    from .ptd import PTD_REFERENCE_DETAIL

                    minimax_h3_reference_detail = PTD_REFERENCE_DETAIL
                if minimax_h3_reference_detail not in {"match", "max", "ptd768"}:
                    raise ValueError(
                        "MiniMax H3 reference detail must be 'match', 'max', or 'ptd768'."
                    )
                if self.ptd_refasymopd:
                    print(
                        "[MiniMax H3 PTD RefAsymOPD] Reference encoding uses "
                        "the fixed 768px short-edge recipe."
                    )
                elif self._pdd_lora_active:
                    reference_preparation = (
                        "official high detail (2048px short edge)"
                        if minimax_h3_reference_detail == "max"
                        else "Match output (no reference upscaling)"
                    )
                    print(
                        "[MiniMax H3 PDD] Runtime reference preparation: "
                        f"{reference_preparation}."
                    )
                if source_audio_mode:
                    input_prompt = apply_exact_drive_audio_prompt_contract(
                        input_prompt,
                        minimax_h3_exact_drive_audio_ordinal,
                    )
                handoff = compile_ref2va_prompt_handoff(
                    input_prompt, minimax_h3_references,
                    duration_seconds=target_frame_num / fps,
                    continuation=continuation_picture is not None,
                    audio_only=self.audio_only,
                    window_index=int(_kwargs.get("window_no") or 1),
                )
                input_prompt = handoff["scoped_prompt"]
                runtime_references = handoff["runtime_references"]
                reference_remap = handoff["alignment_remap"]
                if reference_remap:
                    mapping = "; ".join(
                        f"{kind} " + ", ".join(
                            f"{old} -> {new}" for old, new in sorted(remap.items())
                        )
                        for kind, remap in reference_remap.items()
                    )
                    print(
                        "[MiniMax H3 Ref2VA] Canonicalized physical reference order "
                        f"and prompt labels ({mapping})."
                    )
                voice_scope = handoff["voice_scope"]
                if voice_scope["voice_total"]:
                    kept = ", ".join(voice_scope["kept_roles"]) or "none"
                    print(
                        "[MiniMax H3 Ref2VA] Window-scoped voice references: "
                        f"kept {voice_scope['voice_kept']}/{voice_scope['voice_total']} "
                        f"({kept})."
                    )
                    if voice_scope["voice_omitted"]:
                        omitted = ", ".join(voice_scope["omitted_roles"])
                        print(
                            "[MiniMax H3 Ref2VA] Omitted non-speaking or over-limit "
                            f"voice references for this window: {omitted}."
                        )
                conditioned_prompt = handoff["compiled_prompt"]
                reference_handoff_trace = handoff["trace"]
                if conditioned_prompt != str(input_prompt or "").strip():
                    print(
                        "[MiniMax H3 Ref2VA] Applied canonical Subject/Speaker/Audio "
                        "bindings to the final model prompt."
                    )
                picture_no = video_no = audio_no = 0
                presentation_order = []
                for reference in runtime_references:
                    kind = reference.get("type")
                    role = str(
                        reference.get("character_name")
                        or reference.get("role")
                        or kind
                    ).strip()
                    if kind == "image":
                        picture_no += 1
                        presentation_order.append(f"Picture {picture_no}={role}")
                    elif kind == "video":
                        video_no += 1
                        presentation_order.append(f"Video {video_no}={role}")
                        if (
                            (reference.get("has_audio") or reference.get("audio_path"))
                            and reference.get("include_audio", True)
                        ):
                            audio_no += 1
                            presentation_order.append(f"Audio {audio_no}={role}")
                    elif kind == "audio":
                        audio_no += 1
                        presentation_order.append(f"Audio {audio_no}={role}")
                print(
                    "[MiniMax H3 Ref2VA] Runtime reference bindings: "
                    + "; ".join(presentation_order)
                )
                references = prepare_references(
                    runtime_references,
                    num_frames=frame_num,
                    target_height=height,
                    target_width=width,
                    audio_sample_rate=32000,
                    detail=minimax_h3_reference_detail,
                    timeline_start_frame=window_start_frame_no,
                    audio_only=self.audio_only,
                )
                presentation_references = list(references)
                if continuation_picture is not None:
                    presentation_references.insert(
                        0,
                        MiniMaxH3PreparedReference(
                            kind="image",
                            image=continuation_picture,
                            role="previous-window boundary",
                            image_intent="composition",
                        ),
                    )
                prompt_embeds, text_tags = self.conditioner.forward_ref2va(
                    conditioned_prompt,
                    self.device,
                    presentation_references,
                )
                if prompt_embeds is None or self._interrupt:
                    return None
            keyframe_rows, anchors = self._encode_visual_conditions(
                visual_conditions,
                latent_height,
                latent_width,
                generator,
                height=height,
                width=width,
            )
            if aligned_guide:
                expected_guide_latents = video_latent_num_frames(target_frame_num)
                if (
                    not anchors
                    or anchors[-1][0] != "first"
                    or anchors[-1][1] != expected_guide_latents
                    or aligned_guide_condition is None
                ):
                    raise ValueError(
                        "BFS Aligned Swap guide latents do not match the target frame grid."
                    )
            reference_rows, reference_audio_rows, reference_video_keep = self._encode_references(
                references,
                generator,
                compress_visual_references=(
                    getattr(self, "_h3_reference_compression_enabled", False)
                ),
            )
            condition_parts = [
                rows
                for rows in (keyframe_rows, reference_rows)
                if rows is not None
            ]
            condition_rows = (
                torch.cat(condition_parts)
                if condition_parts
                else None
            )
            continuation_audio_rows, audio_anchors, history_waveform = (
                self._encode_continuation_audio(
                    input_waveform,
                    input_waveform_sample_rate,
                    continuation_count,
                    history_count,
                    fps,
                )
                if continuation_count > 0
                else (None, (), None)
            )
            audio_parts = [
                rows
                for rows in (continuation_audio_rows, reference_audio_rows)
                if rows is not None
            ]
            audio_condition_rows = (
                torch.cat(audio_parts)
                if audio_parts
                else None
            )
            reference_handoff_trace = capture_reference_handoff(
                reference_handoff_trace, references,
                window_start_frame=window_start_frame_no,
                rendered_frames=target_frame_num,
                fps=fps,
                continuation_audio_rows=(
                    int(continuation_audio_rows.shape[0])
                    if continuation_audio_rows is not None else 0
                ),
            )
            if self._interrupt:
                return None
            layout = build_ref2va_packed_sequence(
                text_tags,
                references,
                num_latent_frames,
                latent_height,
                latent_width,
                num_audio_latents,
                self.patch_size,
                keyframe_anchors=anchors,
                audio_condition_anchors=audio_anchors,
                target_condition_audio_latents=target_audio_condition_latents,
                target_condition_video_frames=target_video_condition_frames,
            )
            if reference_video_keep is not None:
                layout, kept_reference_sequence_indices = compact_ref2va_packed_layout(
                    layout,
                    reference_video_keep,
                    keyframe_video_rows=(
                        int(keyframe_rows.shape[0])
                        if keyframe_rows is not None
                        else 0
                    ),
                )
                reference_lora_rows = offload.make_row_scoped_lora_rows(
                    self.transformer,
                    self._h3_reference_lora_name,
                    kept_reference_sequence_indices,
                    layout.sequence_length,
                )
                print(
                    "[MiniMax H3 CodecOPSD] Compacted packed Ref2VA layout to "
                    f"{layout.sequence_length:,} rows; audio and target rows retain their original roles and positions."
                )
            if continuation_count > 1:
                print(
                    "[MiniMax H3 Ref2VA] Continuing with canonical references, "
                    f"{history_count} motion-history frames + one boundary "
                    "frame"
                    + (
                        " and matching stereo audio."
                        if continuation_audio_rows is not None
                        else "."
                    )
                )
        else:
            try:
                (prompt_embeds, text_tags), cache_status = self._plain_prompt_cache.condition(
                    input_prompt,
                    conditioner=self.conditioner,
                    encoder_variant=self.text_encoder_variant,
                    dtype=self.dtype,
                    device=self.device,
                    keyframes=keyframes,
                    viggle=self.viggle,
                    interrupted=lambda: self._interrupt,
                )
            except H3PromptEncodingAborted:
                prompt_embeds, text_tags = None, None
                cache_status = None
            if cache_status is not None:
                print(f"[MiniMax H3 Prompt Cache] {cache_status}")
            if prompt_embeds is None or self._interrupt:
                return None
            condition_rows, anchors = self._encode_visual_conditions(
                visual_conditions,
                latent_height,
                latent_width,
                generator,
                height=height,
                width=width,
            )
            audio_condition_rows, audio_anchors, history_waveform = (
                self._encode_continuation_audio(
                    input_waveform,
                    input_waveform_sample_rate,
                    continuation_count,
                    history_count,
                    fps,
                )
                if continuation_count > 0
                else (None, (), None)
            )
            layout = build_packed_sequence(
                text_tags,
                num_latent_frames,
                latent_height,
                latent_width,
                num_audio_latents,
                self.patch_size,
                anchors,
                audio_condition_anchors=audio_anchors,
                target_condition_audio_latents=target_audio_condition_latents,
                target_condition_video_frames=target_video_condition_frames,
            )
            if continuation_count > 1:
                print(
                    "[MiniMax H3] Continuing with "
                    f"{history_count} motion-history frames + one boundary frame"
                    + (
                        " and matching stereo audio."
                        if audio_condition_rows is not None
                        else "."
                    )
                )
        if self._interrupt:
            return None

        if self.pika_flex:
            # Reference and visual-anchor augmentation use S+7919; target
            # initial video/audio noise keeps the native stream at seed S.
            generator = torch.Generator(device=self.device).manual_seed(
                request_seed
            )
        if _h3_initial_video_latents is not None:
            initial_video_latents = torch.as_tensor(_h3_initial_video_latents)
            expected_shape = (
                1,
                24,
                num_latent_frames,
                latent_height,
                latent_width,
            )
            if tuple(initial_video_latents.shape) != expected_shape:
                raise ValueError(
                    "H3 phase 2 latent handoff does not match the requested "
                    f"video grid ({tuple(initial_video_latents.shape)} versus {expected_shape})."
                )
            if target_video_condition_rows is not None:
                raise ValueError("H3 two-pass cannot refine a frozen Control Video.")
            initial_video_latents = initial_video_latents.to(
                device=self.device, dtype=torch.float32
            )
            video_rows = patchify_video_latents(
                initial_video_latents, self.patch_size
            )
        elif target_video_condition_rows is None:
            video_noise = randn_tensor(
                (1, 24, num_latent_frames, latent_height, latent_width),
                generator=generator,
                device=self.device,
                dtype=torch.float32,
            )
            video_rows = patchify_video_latents(video_noise, self.patch_size)
        else:
            video_rows = target_video_condition_rows
        if source_video_rows is not None:
            if tuple(source_video_rows.shape) != tuple(video_rows.shape):
                raise ValueError(
                    "MiniMax H3 Control Video rows do not match the generated "
                    f"target ({tuple(source_video_rows.shape)} versus "
                    f"{tuple(video_rows.shape)})."
                )
            source_noise_rows = video_rows.clone()
            source_buffer_rows = torch.empty_like(source_video_rows)
        else:
            source_noise_rows = source_buffer_rows = None
        audio_rows = randn_tensor(
            (num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS, 32),
            generator=generator,
            device=self.device,
            dtype=torch.float32,
        )
        if _h3_initial_audio_latents is not None:
            initial_audio_latents = torch.as_tensor(_h3_initial_audio_latents)
            expected_audio_shape = (MINIMAX_H3_AUDIO_CHANNELS, 32, num_audio_latents)
            if tuple(initial_audio_latents.shape) != expected_audio_shape:
                raise ValueError(
                    "H3 phase 2 audio handoff does not match the requested "
                    f"audio grid ({tuple(initial_audio_latents.shape)} versus {expected_audio_shape})."
                )
            packed_audio = initial_audio_latents.to(
                device=self.device, dtype=audio_rows.dtype
            ).permute(0, 2, 1).reshape(-1, audio_rows.shape[-1])
            audio_rows.copy_(packed_audio)
        if target_audio_condition_latents:
            conditioned = target_audio_condition[
                :, :target_audio_condition_latents
            ].to(audio_rows)
            audio_rows[:target_audio_condition_latents].copy_(conditioned[0])
            second_channel_start = num_audio_latents
            audio_rows[
                second_channel_start : second_channel_start
                + target_audio_condition_latents
            ].copy_(conditioned[1])
        target_audio_condition = None
        target_video_condition_rows = None
        if condition_rows is not None:
            video_rows = torch.cat([condition_rows, video_rows])
        if audio_condition_rows is not None:
            audio_rows = torch.cat([audio_condition_rows, audio_rows])

        schedule_steps = max(2, int(sampling_steps)) if hyperflow_flash_phase2 else int(sampling_steps)
        scheduler_points = h3_scheduler_grid_points(
            schedule_steps,
            turbo_active=self._turbo_lora_active,
        )
        # WanGP forwards flow_shift as `shift`, but also supplies a generic
        # hidden fallback when the model does not expose that control. Reset
        # both schedulers each job; only a manifest-owned standard accelerator
        # recipe or a model-enabled control may override the model default.
        fixed_schedule = bool(
            self.viggle
            or self.pika_flex
            or pi_steps
            or self._fused_turbo
            or self.fasth3
            or self.vdn
            or self._baked_turbo
            or self.dasiwa
            or self.audio_only
            or self._pdd_lora_active
            or self.ptd_refasymopd
            or hyperflow_flash
        )
        _set_h3_generation_shifts(
            self.scheduler,
            self.audio_scheduler,
            default_video_shift=self._default_video_shift,
            default_audio_shift=self._default_audio_shift,
            model_def=model_def,
            turbo_lora_paths=self._turbo_lora_paths,
            requested_video_shift=_kwargs.get("shift"),
            allow_video_shift_override=not fixed_schedule,
        )
        if dmad:
            self.scheduler.set_shift(12.0)
            self.audio_scheduler.set_shift(2.0)
        runtime_sample_solver = self.sample_solver
        try:
            refiner_setting = int(_kwargs.get("self_refiner_setting", 0) or 0)
        except (TypeError, ValueError) as error:
            raise ValueError("H3 Self Refiner setting must be Disabled, P1, or P2.") from error
        if refiner_setting not in (0, 1, 2):
            raise ValueError("H3 Self Refiner setting must be Disabled, P1, or P2.")
        fused_refiner_enabled = self._fused_turbo and refiner_setting > 0
        requested_solver = str(_kwargs.get("sample_solver") or "").strip().lower()
        if self._fused_turbo:
            if requested_solver in ("euler", "res_multistep"):
                runtime_sample_solver = requested_solver
            elif requested_solver not in ("", "default"):
                raise ValueError("H3 Fused supports the RES Multistep or Euler sampler.")
        if fused_refiner_enabled:
            if runtime_sample_solver != "euler":
                raise ValueError("H3 Fused Self Refiner requires the Euler sampler.")
            if _kwargs.get("skip_steps_cache_type") not in (None, ""):
                raise ValueError("H3 Fused Self Refiner requires No Skipping.")
            request_cache = getattr(self.transformer, "cache", None)
            if getattr(request_cache, "cache_type", "") not in (None, ""):
                raise ValueError("H3 Fused Self Refiner requires No Skipping.")
        self.scheduler.set_solver(
            "euler"
            if dmad or hyperflow_tables is not None or hyperflow_flash
            else runtime_sample_solver
        )
        self.scheduler.set_timesteps(scheduler_points, device=self.device)
        self.audio_scheduler.set_timesteps(scheduler_points, device=self.device)
        if pi_steps:
            self.scheduler.set_solver("euler")
            self.scheduler.set_shift(12.0)
            self.audio_scheduler.set_shift(3.0)
            self.scheduler.set_timesteps(
                sigmas=[*pi_h3_sigmas(pi_steps, 12.0), 0.0],
                device=self.device,
            )
            self.audio_scheduler.set_timesteps(
                sigmas=_map_pi_h3_audio_sigmas(
                    self.scheduler.sigmas,
                    video_shift=12.0,
                    audio_shift=3.0,
                ),
                device=self.device,
            )
            _scale_pi_h3_initial_noise(
                video_rows,
                audio_rows,
                layout,
                num_audio_latents=num_audio_latents,
                audio_channels=MINIMAX_H3_AUDIO_CHANNELS,
                video_sigma=self.scheduler.sigmas[0],
                audio_sigma=self.audio_scheduler.sigmas[0],
            )
            print(
                f"[pi-H3] Using the trained {pi_steps}-step FL2VA paired schedule "
                "(Euler, video/audio shifts 12/3; initial target noise scaled)."
            )
        if self.remake_mode is not None and not aligned_guide:
            from .viggle_remake import sigmas as remake_sigmas

            self.scheduler.set_solver("euler")
            self.scheduler.set_timesteps(sigmas=remake_sigmas(self.remake_mode), device=self.device)
            self.audio_scheduler.set_timesteps(sigmas=remake_sigmas(self.remake_mode, 3.0), device=self.device)
        if hyperflow_flash:
            from .hyperflow_flash import (
                HYPERFLOW_AUDIO_SHIFT,
                HYPERFLOW_VIDEO_SHIFT,
                phase2_tail_sigmas,
                schedule_sigmas,
            )

            self.scheduler.set_shift(HYPERFLOW_VIDEO_SHIFT)
            self.audio_scheduler.set_shift(HYPERFLOW_AUDIO_SHIFT)
            if hyperflow_flash_phase2:
                phase2_values = phase2_tail_sigmas(int(sampling_steps))
                self.scheduler.set_timesteps(sigmas=phase2_values, device=self.device)
                print(f"[MiniMax H3 HyperFlow Flash] Phase 2 uses {len(phase2_values) - 1} evaluations from the eight-step grid tail.")
            else:
                self.scheduler.set_timesteps(
                    sigmas=schedule_sigmas(int(sampling_steps), HYPERFLOW_VIDEO_SHIFT),
                    device=self.device,
                )
                self.audio_scheduler.set_timesteps(
                    sigmas=schedule_sigmas(int(sampling_steps), HYPERFLOW_AUDIO_SHIFT),
                    device=self.device,
                )
                print(f"[MiniMax H3 HyperFlow Flash] Phase 1 uses the native {int(sampling_steps)}-step Flash grids, shifts 12/3.")
        if hyperflow_tables is not None:
            steps = 3 if self.regenerate_ic else 8
            self.scheduler.set_shift(12.0)
            self.audio_scheduler.set_shift(3.0)
            self.scheduler.set_timesteps(sigmas=hyperflow_sigmas(12.0, tail=steps), device=self.device)
            self.audio_scheduler.set_timesteps(sigmas=hyperflow_sigmas(3.0, tail=steps), device=self.device)
            if regenerate_latents is not None:
                draft_rows = patchify_video_latents(regenerate_latents, self.patch_size).to(video_rows)
                target_rows = video_rows[layout.num_condition_video_rows:]
                if draft_rows.shape != target_rows.shape:
                    raise ValueError("The 2K latent grid does not match the source draft.")
                target_rows.copy_(torch.lerp(draft_rows, target_rows, float(self.scheduler.sigmas[0])))
                del draft_rows, regenerate_latents
            print(f"[MiniMax H3 HyperFlow] {steps} Ref2VA evaluations with two-time AdaLN offsets.")
        if _h3_initial_video_latents is not None:
            from .two_pass import phase2_sigmas

            if hyperflow_flash:
                from .hyperflow_flash import phase2_tail_sigmas

                phase2_values = phase2_tail_sigmas(int(sampling_steps))
                phase2_noise_level = float(phase2_values[0])
            else:
                phase2_values = phase2_sigmas(
                    int(sampling_steps), float(_h3_phase2_noise)
                )
                phase2_noise_level = float(_h3_phase2_noise)
            self.scheduler.set_solver("euler")
            self.scheduler.set_timesteps(sigmas=phase2_values, device=self.device)
            phase2_generator = torch.Generator(device="cpu").manual_seed(
                int(request_seed)
            )
            phase2_noise = torch.randn(
                tuple(int(item) for item in _h3_initial_video_latents.shape),
                generator=phase2_generator,
                device="cpu",
                dtype=torch.float32,
            ).to(self.device)
            phase2_base = torch.as_tensor(_h3_initial_video_latents).to(
                device=self.device, dtype=torch.float32
            )
            phase2_start = torch.lerp(
                phase2_base,
                phase2_noise,
                phase2_noise_level,
            )
            video_rows[layout.num_condition_video_rows :].copy_(
                patchify_video_latents(phase2_start, self.patch_size)
            )
        if getattr(self, "fasth3", False):
            self.scheduler.set_solver("euler")
            if getattr(self, "fasth3_omniref", False):
                from .fasth3_omniref import sigmas
                self.scheduler.set_timesteps(sigmas=sigmas(12.0), device=self.device)
                self.audio_scheduler.set_timesteps(sigmas=sigmas(3.0), device=self.device)
                video_rows[layout.num_condition_video_rows:] *= self.scheduler.sigmas[0]
                audio_rows[layout.num_condition_audio_rows:] *= self.audio_scheduler.sigmas[0]
                print("[FastH3] OmniRef: 32 PDD heads / 8 forwards, Euler, shifts 12/3, initial noise .999; VSA-H3 90%, tiles 4×4×8; ordered reference regions active.")
            else:
                from .fasth3 import fasth3_sigmas
                self.scheduler.set_timesteps(sigmas=fasth3_sigmas(10.0), device=self.device)
                self.audio_scheduler.set_timesteps(sigmas=fasth3_sigmas(3.0), device=self.device)
                print("[FastH3] V2 T2AV: 8 DMD forwards, Euler, shifts 10/3; required VSA-H3 80%, tiles 4×4×4; learned compression gates active.")
        # Both Pika and DMAD predict x0 and add fresh noise at the next sigma.
        pika_noise_generator = None
        if dmad:
            pika_noise_generator = torch.Generator(device=self.device).manual_seed(request_seed + 1)
            print(f"[MiniMax H3 DMAD] {sampling_steps} re-noise evaluations; video/audio shifts 12/2.")
        if self.pika_flex:
            _set_pika_flex_schedules(
                self.scheduler,
                self.audio_scheduler,
                self.device,
                steps=sampling_steps,
            )
            pika_noise_generator = torch.Generator(
                device=self.device
            ).manual_seed(request_seed + 1)
            print(
                "[Pika H3 Flex] Experimental Maestro native packed sampler: "
                f"{sampling_steps} evaluations, clean prediction with fresh target noise, "
                "video/audio shifts 12/3, adapter strength 1.0."
            )
        if _face_refinement is not None:
            from postprocessing.h3_face_refiner.runtime import refinement_sigmas
            if not self.omni_reference or self.audio_only or self._pdd_lora_active or input_masks is not None:
                raise ValueError("Face refinement requires ordinary H3 Ref2VA without PDD or edit masks")
            if source_video_rows is None:
                raise ValueError("Face refinement requires source video latents")
            video_sigmas, audio_sigmas = refinement_sigmas(int(sampling_steps),
                float(_face_refinement["denoising_strength"]), float(_face_refinement["strength"]),
                self.scheduler.shift, self.audio_scheduler.shift)
            self.scheduler.set_timesteps(sigmas=video_sigmas, device=self.device)
            self.audio_scheduler.set_timesteps(sigmas=audio_sigmas, device=self.device)
            start_row = layout.num_condition_video_rows
            video_rows[start_row:].copy_(torch.lerp(source_video_rows, source_noise_rows,
                self.scheduler.sigmas[0].to(source_video_rows)))
        timesteps = self.scheduler.timesteps
        audio_timesteps = (
            phase2_clean_audio_timesteps(timesteps)
            if _h3_freeze_audio
            else self.audio_scheduler.timesteps
        )
        model_steps = len(timesteps)
        lora_schedules = _kwargs.get("loras_slists")
        if isinstance(lora_schedules, dict):
            from shared.utils.loras_mutipliers import update_loras_slists

            update_loras_slists(
                self.transformer,
                lora_schedules,
                model_steps,
            )
            offload.set_step_no_for_lora(self.transformer, 0)
        if self._pdd_controller is not None:
            self._pdd_controller.configure_sigmas(
                self.scheduler.sigmas,
                self.audio_scheduler.sigmas,
            )
            if self._pdd_controller.num_steps != model_steps:
                raise ValueError(
                    "MiniMax H3 PDD produced "
                    f"{self._pdd_controller.num_steps} head plans for "
                    f"{model_steps} denoising evaluations."
                )
            print(
                "[MiniMax H3 PDD] Aligned interval heads to the exact "
                f"{model_steps}-evaluation video/audio sigma schedules."
            )
        denoising_start_step = int(
            round(model_steps * (1.0 - denoising_strength), 4)
        )
        mask_end_step = (
            min(
                model_steps,
                denoising_start_step
                + math.ceil(model_steps * masking_strength),
            )
            if editable_mask_rows is not None
            else 0
        )
        if self._turbo_lora_active:
            schedule_shifts = (
                "video shift 12 / audio shift 3 schedules"
                if self.scheduler.shift == 12.0
                and self.audio_scheduler.shift == 3.0
                else (
                    f"video shift {self.scheduler.shift:g} / audio shift "
                    f"{self.audio_scheduler.shift:g} schedules"
                )
            )
            print(
                "[MiniMax H3 Turbo] Using "
                f"{len(timesteps)} denoising evaluations with independent "
                f"{schedule_shifts}."
            )
        row_plan = [
            tuple(
                tensor.to(self.device)
                for tensor in build_row_timesteps(
                    layout,
                    float(video_timestep),
                    float(audio_timestep),
                    max(float(video_timestep), MINIMAX_H3_KEYFRAME_NOISE_AUG),
                    1.0,
                )
            )
            for video_timestep, audio_timestep in zip(timesteps, audio_timesteps)
        ]
        token_tags = layout.token_tags.to(self.device)
        group_order = group_inverse = None
        fixed_rows = 0
        if editable_mask_rows is not None and mask_mode == "grouped_rows":
            if self.vdn:
                raise ValueError("H3 grouped-mask editing uses ordinary H3 attention; select the First / Last model without VDN")
            if offload.shared_state.get("_attention") in ("sol", "sol3", "sla", "veda"):
                raise ValueError("H3 Grouped Rows requires dense attention; select SDPA or SageAttention")
            group_order, group_inverse, fixed_rows = grouped_rows(editable_mask_rows)
        position_ids = layout.position_ids.to(self.device)
        video_indices = layout.video_indices.to(self.device)
        audio_indices = layout.audio_indices.to(self.device)
        text_indices = layout.text_indices.to(self.device)

        veda_payload = None
        if getattr(self, "veda", False):
            from .veda_assets import geometry_payload
            veda_grid, veda_payload = geometry_payload(
                layout, (num_latent_frames, latent_height, latent_width), self.patch_size,
                anchors, references if self.omni_reference else (),
            )
            veda_payload["target_grid"] = veda_grid

        target_starts = []
        if audio_indices.numel() > layout.num_condition_audio_rows:
            target_starts.append(
                int(audio_indices[layout.num_condition_audio_rows].item())
            )
        if video_indices.numel() > layout.num_condition_video_rows:
            target_starts.append(
                int(video_indices[layout.num_condition_video_rows].item())
            )
        target_start_index = (
            min(target_starts) if target_starts else layout.sequence_length
        )
        video_sink_tokens = (
            int(video_indices[layout.num_condition_video_rows].item())
            if video_indices.numel() > layout.num_condition_video_rows
            else layout.sequence_length
        )
        target_video_row_count = (
            int(video_rows.shape[0]) - layout.num_condition_video_rows
        )
        generated_video_row_count = max(
            0,
            target_video_row_count - layout.num_target_condition_video_rows,
        )
        if fused_refiner_enabled and generated_video_row_count == 0:
            raise ValueError("H3 Fused Self Refiner requires generated video frames.")
        conditioned_audio_latents = min(
            num_audio_latents,
            layout.num_target_condition_audio_latents,
        )
        if self.pika_flex:
            generated_audio_local_indices = (
                _pika_flex_generated_audio_local_indices(
                    num_audio_latents,
                    conditioned_audio_latents,
                    self.device,
                )
            )
            if source_audio_mode:
                print(
                    "[Pika H3 Flex] Exact source audio locked: "
                    f"{conditioned_audio_latents}/{num_audio_latents} target "
                    f"latents per channel; clean rows excluded from all {model_steps} "
                    "sampler updates."
                )
        else:
            generated_audio_local_indices = torch.cat(
                [
                    torch.arange(
                        conditioned_audio_latents,
                        num_audio_latents,
                        device=self.device,
                    ),
                    torch.arange(
                        num_audio_latents + conditioned_audio_latents,
                        num_audio_latents * MINIMAX_H3_AUDIO_CHANNELS,
                        device=self.device,
                    ),
                ]
            )

        cache_config = getattr(self.transformer, "cache", None)
        first_block_cache = (
            MiniMaxH3FirstBlockCache(cache_config)
            if cache_config is not None
            and getattr(cache_config, "cache_type", "") == "first_block"
            and not getattr(self, "fasth3", False)
            and not self.pika_flex
            else None
        )
        if first_block_cache is not None:
            # WGP seeds num_steps with the per-window inference count before
            # generation. Replace that seed on the first H3 window, then
            # accumulate subsequent windows so the final skipped/total log is
            # accurate instead of double-counting window one.
            if not getattr(cache_config, "_h3_count_started", False):
                cache_config.num_steps = 0
                cache_config._h3_count_started = True
            cache_config.num_steps += len(timesteps)
            if not hasattr(cache_config, "skipped_steps"):
                cache_config.skipped_steps = 0

        # Emit one concise line with the actual path used. This makes slow
        # user reports actionable without restoring noisy per-request logs.
        from .hyperflow_flash import DroppedBlock

        first_block = next(
            block for block in self.transformer.blocks
            if not isinstance(block, DroppedBlock)
        )
        qkv_mode = (
            "split"
            if hasattr(first_block.attn, "q_proj")
            else "fused"
        )
        qkv_width = (
            first_block.attn.heads * first_block.attn.head_dim
            if qkv_mode == "split"
            else first_block.attn.heads * first_block.attn.head_dim * 3
        )
        qkv_chunk = _activation_chunk_tokens(
            layout.sequence_length,
            self.transformer.config.hidden_size,
            qkv_width,
        )
        mlp_chunk = _activation_chunk_tokens(
            layout.sequence_length,
            first_block.mlp.fc1.in_features,
            first_block.mlp.fc1.out_features,
        )
        attention_backend = str(
            offload.shared_state.get("_attention", "sdpa")
        )
        if getattr(self, "fasth3", False):
            attention_backend = "vsa-h3/90%-tile128-omniref-pdd" if getattr(self, "fasth3_omniref", False) else "vsa-h3/80%-tile64-learned-compression"
        cache_label = (
            f"first-block/{first_block_cache.threshold:g}"
            if first_block_cache is not None
            else "off"
        )
        print(
            "[MiniMax H3 Perf] "
            f"{width}x{height}, {frame_num} frames/{duration:.2f}s, "
            f"{layout.sequence_length:,} packed rows, {len(timesteps)} steps; "
            f"attention={attention_backend}, qkv={qkv_mode} "
            f"{(layout.sequence_length + qkv_chunk - 1) // qkv_chunk}x"
            f"{qkv_chunk:,}, mlp "
            f"{(layout.sequence_length + mlp_chunk - 1) // mlp_chunk}x"
            f"{mlp_chunk:,}, cache={cache_label}."
        )

        if callback is not None:
            callback(-1, None, True, override_num_inference_steps=len(timesteps))
        video_refiner = audio_refiner = refiner_generator = None
        refine_fused_h3_euler_step = replace_fused_h3_refiner_targets = None
        if fused_refiner_enabled:
            from .fused_turbo_self_refiner import (
                create_fused_h3_self_refiners,
                refine_fused_h3_euler_step,
                replace_fused_h3_refiner_targets,
            )

            video_refiner, audio_refiner = create_fused_h3_self_refiners(
                refiner_setting,
                _kwargs.get("self_refiner_plan"),
                float(_kwargs.get("self_refiner_f_uncertainty", 0.0) or 0.0),
                float(
                    0.999
                    if _kwargs.get("self_refiner_certain_percentage") is None
                    else _kwargs["self_refiner_certain_percentage"]
                ),
                model_steps,
            )
            refiner_generator = torch.Generator(device=video_rows.device).manual_seed(
                int(request_seed) + 2
            )
        old_audio_denoised = None
        res_multistep = (
            runtime_sample_solver == "res_multistep"
            and not dmad
            and hyperflow_tables is None
            and (self.remake_mode is None or aligned_guide)
        )
        audio_scale = float(self.scheduler.shift) / float(
            self.audio_scheduler.shift
        )
        dwd_video_pixels = None
        try:
            with tqdm(total=len(timesteps), desc="MiniMax H3 denoising") as progress:
                for index, (video_timestep, audio_timestep) in enumerate(zip(timesteps, audio_timesteps)):
                    if self._interrupt:
                        return None
                    # PTD RefAsymOPD requires a separate adapter at each hop.
                    # Ordinary H3 LoRA schedules use the same step index.
                    offload.set_step_no_for_lora(self.transformer, index)
                    if self._pdd_controller is not None:
                        self._pdd_controller.set_step(index)
                    if getattr(self, "fasth3_omniref", False):
                        self.transformer.final_layer.video_out.step = index
                        self.transformer.final_layer.audio_out.step = index
                    if first_block_cache is not None:
                        first_block_cache.begin_step(index)
                    self.transformer.sla_attention.begin_step(
                        index,
                        model_steps,
                    )
                    if (
                        not _h3_freeze_audio
                        and res_multistep
                        and generated_audio_local_indices.numel()
                    ):
                        audio_target = audio_rows[
                            layout.num_condition_audio_rows :
                        ]
                        audio_target[generated_audio_local_indices] = (
                            audio_target[generated_audio_local_indices]
                            * (
                                self.audio_scheduler.sigmas[index]
                                / self.scheduler.sigmas[index]
                            )
                        )
                    unique_timesteps, timestep_indices = row_plan[index]
                    grouped_active = group_order is not None and denoising_start_step <= index < mask_end_step
                    if grouped_active:
                        _reinject_video_source(video_rows[layout.num_condition_video_rows:], source_video_rows,
                            source_noise_rows, editable_mask_rows, self.scheduler.sigmas[index], source_buffer_rows,
                            preserved_sigma=1.0 - MINIMAX_H3_KEYFRAME_NOISE_AUG)
                        unique_timesteps, timestep_indices = grouped_timesteps(
                            unique_timesteps, timestep_indices, layout, fixed_rows)
                    hyperflow_args = {}
                    if hyperflow_flash:
                        endpoint_audio_sigma = (
                            0.0
                            if _h3_freeze_audio
                            else float(self.audio_scheduler.sigmas[index + 1])
                        )
                        hyperflow_args = {
                            "endpoint_sigmas": (
                                float(self.scheduler.sigmas[index + 1]),
                                endpoint_audio_sigma,
                            ),
                            "hyperflow_condition_video_timestep": max(
                                float(video_timestep), MINIMAX_H3_KEYFRAME_NOISE_AUG
                            ),
                        }
                    elif hyperflow_tables is not None:
                        unique_timesteps, timestep_indices, block_offsets, final_offset = step_conditioning(
                            hyperflow_tables, layout, unique_timesteps, timestep_indices,
                            next_video=1.0 - float(self.scheduler.sigmas[index + 1]),
                            next_audio=1.0 - float(self.audio_scheduler.sigmas[index + 1]),
                            condition_video=max(float(video_timestep), MINIMAX_H3_KEYFRAME_NOISE_AUG),
                        )
                        hyperflow_args = {
                            "hyperflow_block_offsets": block_offsets,
                            "hyperflow_final_offset": final_offset,
                        }
                    dwd_step_final = bool(
                        self.dwd_steps
                        and index == len(timesteps) - 1
                        and generated_video_row_count > 0
                        and frozen_target_video is None
                    )
                    prediction = self.transformer(
                        hidden_states=video_rows[None],
                        audio_hidden_states=audio_rows[None],
                        encoder_hidden_states=prompt_embeds,
                        timestep=unique_timesteps,
                        timestep_indices=timestep_indices,
                        token_tags=token_tags,
                        position_ids=position_ids,
                        video_indices=video_indices,
                        audio_indices=audio_indices,
                        text_indices=text_indices,
                        return_dict=dwd_step_final,
                        first_block_cache=first_block_cache,
                        target_start_index=target_start_index,
                        video_sink_tokens=video_sink_tokens,
                        packed_layout=layout,
                        prepared_references=references if getattr(self, "fasth3_omniref", False) else None,
                        latent_shape=(num_latent_frames, latent_height, latent_width),
                        target_video_order=group_order,
                        target_video_inverse_order=group_inverse,
                        condition_video_rows=layout.num_condition_video_rows,
                        reference_lora_rows=reference_lora_rows,
                        veda_payload=veda_payload,
                        dwd_convert=(
                            (lambda pixels: self.vae._prepare_decoded_chunk(pixels, "truncate"))
                            if dwd_step_final
                            else None
                        ),
                        **hyperflow_args,
                    )
                    if prediction is None or self._interrupt:
                        return None
                    if dwd_step_final:
                        video_velocity = prediction.sample
                        audio_velocity = prediction.audio_sample
                        dwd_video_pixels = prediction.dwd_video
                        if dwd_video_pixels is None:
                            raise RuntimeError("The pi-H3 DWD transformer did not return its decoded frames.")
                    else:
                        video_velocity, audio_velocity = prediction
                    preview_denoised_rows = None
                    video_start = layout.num_condition_video_rows
                    video_stop = video_start + generated_video_row_count
                    refiner_video_latents = (
                        video_rows[video_start:video_stop].clone()
                        if fused_refiner_enabled and generated_video_row_count
                        else None
                    )
                    refiner_audio_latents = None
                    if (
                        fused_refiner_enabled
                        and not _h3_freeze_audio
                        and generated_audio_local_indices.numel()
                    ):
                        refiner_audio_latents = audio_rows[
                            layout.num_condition_audio_rows :
                        ][generated_audio_local_indices].clone()
                    if generated_video_row_count:
                        updated_video_rows, preview_denoised_rows = _h3_video_scheduler_step(
                            self.scheduler,
                            video_velocity[0, video_start:video_stop].float(),
                            video_timestep,
                            video_rows[video_start:video_stop],
                            callback=callback,
                            index=index,
                            audio_only=self.audio_only,
                            frozen_target_video=frozen_target_video,
                            generated_video_row_count=generated_video_row_count,
                            pika_noise_generator=pika_noise_generator,
                        )
                        video_rows[video_start:video_stop] = updated_video_rows
                        del updated_video_rows
                        if source_video_rows is not None and (
                            index < denoising_start_step
                            or index < mask_end_step
                        ):
                            _reinject_video_source(
                                video_rows[video_start:video_stop],
                                source_video_rows,
                                source_noise_rows,
                                (
                                    None
                                    if index < denoising_start_step
                                    else editable_mask_rows
                                ),
                                self.scheduler.sigmas[index + 1],
                                source_buffer_rows,
                                preserved_sigma=(1.0 - MINIMAX_H3_KEYFRAME_NOISE_AUG
                                    if grouped_active and index + 1 < mask_end_step else None),
                            )
                    if (
                        not _h3_freeze_audio
                        and generated_audio_local_indices.numel()
                    ):
                        audio_target = audio_rows[layout.num_condition_audio_rows :]
                        audio_velocity_target = audio_velocity[
                            0, layout.num_condition_audio_rows :
                        ]
                        if pika_noise_generator is not None:
                            _pika_flex_update_generated_audio_rows(
                                audio_target,
                                audio_velocity_target,
                                generated_audio_local_indices,
                                self.audio_scheduler,
                                index,
                                pika_noise_generator,
                            )
                        elif res_multistep:
                            audio_sample = audio_target[
                                generated_audio_local_indices
                            ]
                            audio_sigma = self.audio_scheduler.sigmas[index].to(
                                device=audio_sample.device,
                                dtype=audio_sample.dtype,
                            )
                            audio_denoised = (
                                audio_velocity_target[
                                    generated_audio_local_indices
                                ].float()
                                * audio_sigma.float()
                                + audio_sample.float()
                            ).mul_(audio_scale)
                            audio_video_coordinate = audio_sample.mul(
                                self.scheduler.sigmas[index].to(audio_sample)
                                / self.audio_scheduler.sigmas[index].to(
                                    audio_sample
                                )
                            )
                            audio_target[generated_audio_local_indices] = (
                                res_multistep_update(
                                    audio_video_coordinate,
                                    audio_denoised,
                                    old_audio_denoised,
                                    self.scheduler.coefficients_for_step(index),
                                )
                            )
                            old_audio_denoised = audio_denoised.detach()
                        else:
                            audio_target[generated_audio_local_indices] = (
                                self.audio_scheduler.step(
                                audio_velocity_target[
                                    generated_audio_local_indices
                                ].float(),
                                audio_timestep,
                                audio_target[generated_audio_local_indices],
                                return_dict=False,
                                )[0]
                            )
                    if fused_refiner_enabled and refiner_video_latents is not None:
                        refiner_latents = [refiner_video_latents]
                        refiner_predictions = [
                            video_velocity[0, video_start:video_stop].float()
                        ]
                        refiner_sigmas = [
                            (
                                1.0 - video_timestep,
                                self.scheduler.sigmas[index + 1],
                            )
                        ]
                        refiner_sigma_ratios = [
                            self.scheduler.sigmas[index + 1]
                            / self.scheduler.sigmas[index]
                        ]
                        refiner_handlers = [video_refiner]
                        refiner_base_next = [
                            video_rows[video_start:video_stop].clone()
                        ]
                        refiner_base_original = [
                            refiner_video_latents
                            + refiner_sigmas[0][0] * refiner_predictions[0]
                        ]
                        if refiner_audio_latents is not None:
                            audio_target = audio_rows[
                                layout.num_condition_audio_rows :
                            ]
                            audio_velocity_target = audio_velocity[
                                0, layout.num_condition_audio_rows :
                            ]
                            audio_prediction = audio_velocity_target[
                                generated_audio_local_indices
                            ].float()
                            audio_sigma = 1.0 - audio_timestep
                            refiner_latents.append(refiner_audio_latents)
                            refiner_predictions.append(audio_prediction)
                            refiner_sigmas.append(
                                (audio_sigma, self.audio_scheduler.sigmas[index + 1])
                            )
                            refiner_sigma_ratios.append(
                                self.audio_scheduler.sigmas[index + 1]
                                / self.audio_scheduler.sigmas[index]
                            )
                            refiner_handlers.append(audio_refiner)
                            refiner_base_next.append(
                                audio_target[generated_audio_local_indices].clone()
                            )
                            refiner_base_original.append(
                                refiner_audio_latents + audio_sigma * audio_prediction
                            )

                        def denoise_refiner(perturbed_latents):
                            if self._interrupt:
                                return None
                            pass_video_rows, pass_audio_rows = (
                                replace_fused_h3_refiner_targets(
                                    video_rows,
                                    audio_rows,
                                    video_start=video_start,
                                    video_stop=video_stop,
                                    audio_condition_rows=layout.num_condition_audio_rows,
                                    generated_audio_indices=generated_audio_local_indices,
                                    target_latents=perturbed_latents,
                                )
                            )
                            if source_video_rows is not None and (
                                index < denoising_start_step
                                or index < mask_end_step
                            ):
                                _reinject_video_source(
                                    pass_video_rows[video_start:video_stop],
                                    source_video_rows,
                                    source_noise_rows,
                                    (
                                        None
                                        if index < denoising_start_step
                                        else editable_mask_rows
                                    ),
                                    self.scheduler.sigmas[index],
                                    source_buffer_rows,
                                    preserved_sigma=(
                                        1.0 - MINIMAX_H3_KEYFRAME_NOISE_AUG
                                        if grouped_active and index < mask_end_step
                                        else None
                                    ),
                                )
                            offload.set_step_no_for_lora(self.transformer, index)
                            self.transformer.sla_attention.begin_step(
                                index,
                                model_steps,
                            )
                            refiner_prediction = self.transformer(
                                hidden_states=pass_video_rows[None],
                                audio_hidden_states=pass_audio_rows[None],
                                encoder_hidden_states=prompt_embeds,
                                timestep=unique_timesteps,
                                timestep_indices=timestep_indices,
                                token_tags=token_tags,
                                position_ids=position_ids,
                                video_indices=video_indices,
                                audio_indices=audio_indices,
                                text_indices=text_indices,
                                return_dict=False,
                                first_block_cache=first_block_cache,
                                target_start_index=target_start_index,
                                video_sink_tokens=video_sink_tokens,
                                packed_layout=layout,
                                prepared_references=references if getattr(self, "fasth3_omniref", False) else None,
                                latent_shape=(num_latent_frames, latent_height, latent_width),
                                target_video_order=group_order,
                                target_video_inverse_order=group_inverse,
                                condition_video_rows=layout.num_condition_video_rows,
                                veda_payload=veda_payload,
                                **hyperflow_args,
                            )
                            if self._interrupt:
                                return None
                            if refiner_prediction is None:
                                raise RuntimeError(
                                    "H3 Fused Self Refiner did not receive a denoiser prediction."
                                )
                            refiner_video_velocity, refiner_audio_velocity = refiner_prediction
                            velocities = [
                                refiner_video_velocity[
                                    0, video_start:video_stop
                                ].float()
                            ]
                            if refiner_audio_latents is not None:
                                refiner_audio_target_velocity = refiner_audio_velocity[
                                    0, layout.num_condition_audio_rows :
                                ]
                                velocities.append(
                                    refiner_audio_target_velocity[
                                        generated_audio_local_indices
                                    ].float()
                                )
                            return velocities

                        refined_latents = refine_fused_h3_euler_step(
                            latents=refiner_latents,
                            noise_predictions=refiner_predictions,
                            sigmas=refiner_sigmas,
                            sigma_ratios=refiner_sigma_ratios,
                            handlers=refiner_handlers,
                            step_index=index,
                            generator=refiner_generator,
                            denoise=denoise_refiner,
                            base_latents_next=refiner_base_next,
                            base_pred_original=refiner_base_original,
                        )
                        if refined_latents is None:
                            return None
                        video_rows[video_start:video_stop] = refined_latents[0]
                        if refiner_audio_latents is not None:
                            audio_rows[
                                layout.num_condition_audio_rows :
                            ][generated_audio_local_indices] = refined_latents[1]
                        if source_video_rows is not None and (
                            index < denoising_start_step
                            or index < mask_end_step
                        ):
                            _reinject_video_source(
                                video_rows[video_start:video_stop],
                                source_video_rows,
                                source_noise_rows,
                                (
                                    None
                                    if index < denoising_start_step
                                    else editable_mask_rows
                                ),
                                self.scheduler.sigmas[index + 1],
                                source_buffer_rows,
                                preserved_sigma=(
                                    1.0 - MINIMAX_H3_KEYFRAME_NOISE_AUG
                                    if grouped_active and index + 1 < mask_end_step
                                    else None
                                ),
                            )
                    if callback is not None:
                        preview = _prepare_h3_clean_preview(
                            callback,
                            preview_denoised_rows,
                            video_rows,
                            condition_row_count=layout.num_condition_video_rows,
                            generated_row_count=generated_video_row_count,
                            index=index,
                            final_index=len(timesteps) - 1,
                            denoising_start_step=denoising_start_step,
                            mask_end_step=mask_end_step,
                            source_video_rows=source_video_rows,
                            editable_mask_rows=editable_mask_rows,
                            num_latent_frames=num_latent_frames,
                            latent_height=latent_height,
                            latent_width=latent_width,
                            patch_size=self.patch_size,
                        )
                        callback(index, preview)
                        del preview, preview_denoised_rows
                    progress.update()
        finally:
            if getattr(self.transformer, "veda_attention", None) is not None:
                self.transformer.veda_attention.reset()
            if first_block_cache is not None:
                first_block_cache.reset()
            if res_multistep and offload.shared_state.get("_attention") == "sla":
                print(
                    "[MiniMax H3 SLA] Run summary: "
                    f"{self.transformer.sla_attention.summary()}."
                )

        # During RES, generated audio is evolved on the video sigma schedule
        # so both modalities use the same second-order coefficients. Restore
        # H3's native audio latent scale before decoding. Reference/guide rows
        # are deliberately excluded, matching WanGP's ``audio_tail`` recipe.
        if (
            not _h3_freeze_audio
            and res_multistep
            and generated_audio_local_indices.numel()
        ):
            audio_target = audio_rows[layout.num_condition_audio_rows :]
            # Advanced indexing returns a copy, so ``.div_`` on that result
            # never updated the packed audio rows. Assign the restored scale
            # explicitly before decoding, matching WanGP's basic-slice path.
            audio_target[generated_audio_local_indices] = (
                audio_target[generated_audio_local_indices] / audio_scale
            )

        if self._interrupt:
            return None
        if refine_soundtrack:
            from .audio_refinement import refine_audio
            audio_rows = refine_audio(self, video_rows, audio_rows, layout, input_prompt,
                (num_latent_frames, latent_height, latent_width), num_audio_latents, request_seed,
                callback=callback, set_progress_status=set_progress_status)
            if audio_rows is None or self._interrupt:
                return None
        if _h3_capture_latents:
            if self.audio_only or frozen_target_video is not None:
                raise ValueError(
                    "H3 Two-Pass latent capture requires generated video and audio."
                )
            video_latents = unpatchify_video_tokens(
                video_rows[layout.num_condition_video_rows :],
                num_latent_frames,
                latent_height,
                latent_width,
                24,
                self.patch_size,
            )
            audio_latents = unpack_audio_tokens(
                audio_rows[layout.num_condition_audio_rows :],
                num_audio_latents,
            )
            return {
                "_h3_latents": True,
                "video_latents": video_latents.detach().to(
                    device="cpu", dtype=torch.float32, copy=True
                ),
                "audio_latents": audio_latents.detach().to(
                    device="cpu", dtype=torch.float32, copy=True
                ),
            }
        if not self.audio_only and frozen_target_video is None:
            if self.dwd_steps:
                if dwd_video_pixels is None:
                    raise RuntimeError("The pi-H3 DWD pixel head did not produce a video.")
                output_video = dwd_video_pixels[0, :, :target_frame_num]
            else:
                video_latents = unpatchify_video_tokens(
                    video_rows[layout.num_condition_video_rows :],
                    num_latent_frames,
                    latent_height,
                    latent_width,
                    24,
                    self.patch_size,
                )
                video_mean = torch.tensor(VIDEO_LATENTS_MEAN, device=self.device).view(1, -1, 1, 1, 1)
                video_std = torch.tensor(VIDEO_LATENTS_STD, device=self.device).view(1, -1, 1, 1, 1)
                video_latents = video_latents * video_std + video_mean
                autocast = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if self.device.type == "cuda"
                    else nullcontext()
                )
                with autocast:
                    output_video = self.vae.decode_to_cpu_uint8(video_latents)[
                        0, :, :target_frame_num
                    ]
        elif not self.audio_only:
            output_video = _normalized_video_to_cpu_uint8(
                frozen_target_video[:, :target_frame_num]
            )
        scale = 2 if self.VAE_upsampling == X2_VAE_VALUE else 1
        if outpaint_source_pixels is not None:
            inner_h, inner_w, top, left = outpaint_rect
            source_pixels = outpaint_source_pixels[:, :target_frame_num]
            if scale == 2:
                source_pixels = resize_video_canvas_uint8(
                    source_pixels,
                    int(source_pixels.shape[-2]) * scale,
                    int(source_pixels.shape[-1]) * scale,
                )
            else:
                source_pixels = _normalized_video_to_cpu_uint8(source_pixels)
            inner_h, inner_w, top, left = (
                int(inner_h) * scale,
                int(inner_w) * scale,
                int(top) * scale,
                int(left) * scale,
            )
            output_video[:, :, top:top + inner_h, left:left + inner_w] = source_pixels[
                :, :, top:top + inner_h, left:left + inner_w
            ]
        if not self.audio_only and history_video is not None:
            history = history_video
            if scale == 2:
                history = resize_video_canvas_uint8(
                    history,
                    int(output_video.shape[-2]),
                    int(output_video.shape[-1]),
                )
            else:
                history = _normalized_video_to_cpu_uint8(history)
            output_video = torch.cat([history, output_video], dim=1)

        if _face_refinement is not None or self.remake_mode is not None or self.regenerate_ic:
            # Refinement keeps the original recorded soundtrack. Audio may
            # condition the face performance, but must never be regenerated.
            return {"x": output_video}

        audio_latents = unpack_audio_tokens(
            audio_rows[layout.num_condition_audio_rows :],
            num_audio_latents,
        )
        audio_mean = torch.tensor(AUDIO_LATENTS_MEAN, device=self.device).view(1, -1, 1)
        audio_std = torch.tensor(AUDIO_LATENTS_STD, device=self.device).view(1, -1, 1)
        audio_latents = audio_latents * audio_std + audio_mean
        audio = self.audio_vae.decode(audio_latents, return_dict=False)[0]
        audio = audio.float()[:, 0]
        target_samples = int(
            round(target_frame_num / fps * MINIMAX_H3_AUDIO_SAMPLE_RATE)
        )
        audio = audio[..., :target_samples]
        if audio.shape[-1] < target_samples:
            audio = F.pad(audio, (0, target_samples - audio.shape[-1]))
        if history_count > 0:
            history_samples = int(
                round(history_count / fps * MINIMAX_H3_AUDIO_SAMPLE_RATE)
            )
            prefix_audio = (
                history_waveform.to(audio)
                if history_waveform is not None
                else torch.zeros(
                    (MINIMAX_H3_AUDIO_CHANNELS, history_samples),
                    dtype=audio.dtype,
                    device=audio.device,
                )
            )
            prefix_audio = prefix_audio[..., :history_samples]
            if prefix_audio.shape[-1] < history_samples:
                prefix_audio = F.pad(
                    prefix_audio,
                    (0, history_samples - prefix_audio.shape[-1]),
                )
            audio = torch.cat([prefix_audio, audio], dim=-1)
        total_samples = int(
            round((audio_only_duration if self.audio_only else frame_num / fps) * MINIMAX_H3_AUDIO_SAMPLE_RATE)
        )
        audio = audio[..., :total_samples].transpose(0, 1).cpu().numpy()
        if self.audio_only:
            return {"x": torch.from_numpy(audio.T.copy()), "audio_sampling_rate": MINIMAX_H3_AUDIO_SAMPLE_RATE,
                    "overridden_inputs": {"resolution": "32x32", "video_length": frame_num,
                                          "duration_seconds": audio_only_duration}}
        return {
            "x": output_video,
            "audio": audio,
            "audio_sampling_rate": MINIMAX_H3_AUDIO_SAMPLE_RATE,
            **({"artifact_metadata": {"h3_reference_handoffs": [reference_handoff_trace]}}
               if reference_handoff_trace is not None else {}),
        }
