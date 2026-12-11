"""Self Refiner helpers for the opt-in H3 Fused Euler path."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import torch


def fused_h3_self_refiner_default_plan(total_steps: int) -> list[dict[str, int]]:
    """Choose two early, nonterminal steps for the four-step fused recipe.

    The four-step default mirrors WanGP's accelerated H3 automatic plan:
    three predictions on step 1, then two on step 2 (zero-based indices).
    Longer user-selected schedules keep the same early-noise spacing.
    """

    count = max(0, int(total_steps))
    if count < 3:
        return []
    first = max(1, min(count - 2, int(round(count * 0.25))))
    second = min(count - 2, first + 1)
    plan = [{"start": first, "end": first, "steps": 3}]
    if second > first:
        plan.append({"start": second, "end": second, "steps": 2})
    return plan


def create_fused_h3_self_refiners(
    setting: int,
    plan: Any,
    uncertainty: float,
    certain_percentage: float,
    total_steps: int,
):
    """Create paired shared PnP handlers, with a H3-specific default plan."""

    if int(setting or 0) <= 0:
        return None, None
    if (
        plan is None
        or plan == []
        or (
            isinstance(plan, str)
            and (not plan.strip() or plan.strip().lower() == "default")
        )
    ):
        plan = fused_h3_self_refiner_default_plan(total_steps)

    from shared.utils.self_refiner import create_self_refiner_handler

    return tuple(
        create_self_refiner_handler(
            plan,
            uncertainty,
            int(setting),
            certain_percentage,
            channel_dim=1,
        )
        for _ in range(2)
    )


def replace_fused_h3_refiner_targets(
    video_rows: torch.Tensor,
    audio_rows: torch.Tensor,
    *,
    video_start: int,
    video_stop: int,
    audio_condition_rows: int,
    generated_audio_indices: torch.Tensor,
    target_latents: Sequence[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build transformer inputs with only generated target rows replaced."""

    if not target_latents:
        raise ValueError("H3 Self Refiner needs generated video target rows.")
    pass_video_rows = video_rows.clone()
    pass_video_rows[video_start:video_stop] = target_latents[0]
    pass_audio_rows = audio_rows.clone()
    if len(target_latents) > 1:
        audio_target = pass_audio_rows[audio_condition_rows:]
        audio_target[generated_audio_indices] = target_latents[1]
    return pass_video_rows, pass_audio_rows


def refine_fused_h3_euler_step(
    *,
    latents: Sequence[torch.Tensor],
    noise_predictions: Sequence[torch.Tensor],
    sigmas: Sequence[tuple[Any, Any]],
    sigma_ratios: Sequence[Any] | None = None,
    handlers: Sequence[Any],
    step_index: int,
    generator: torch.Generator,
    denoise: Callable[[Sequence[torch.Tensor]], Sequence[torch.Tensor] | None],
    base_latents_next: Sequence[torch.Tensor] | None = None,
    base_pred_original: Sequence[torch.Tensor] | None = None,
) -> list[torch.Tensor] | None:
    """Refine generated H3 rows around one already-computed Euler step.

    ``latents`` contain generated rows only. The caller owns condition/reference
    rows and rebuilds full transformer inputs for ``denoise`` without changing
    those rows. Once a comparison mask exists, only uncertain rows are
    re-noised for the next prediction.
    """

    if len(latents) != len(handlers) or len(latents) != len(noise_predictions):
        raise ValueError("H3 Self Refiner needs one handler and prediction per latent group.")
    if len(latents) != len(sigmas):
        raise ValueError("H3 Self Refiner needs one sigma pair per latent group.")
    if sigma_ratios is not None and len(latents) != len(sigma_ratios):
        raise ValueError("H3 Self Refiner needs one Euler ratio per latent group.")
    if not latents:
        return []

    ratios = (
        list(sigma_ratios)
        if sigma_ratios is not None
        else [sigma_next / sigma for sigma, sigma_next in sigmas]
    )
    if base_latents_next is None:
        base_latents_next = []
        for latent, prediction, (sigma, _), sigma_ratio in zip(
            latents, noise_predictions, sigmas, ratios
        ):
            pred_original = latent + sigma * prediction
            base_latents_next.append(
                sigma_ratio * latent + (1.0 - sigma_ratio) * pred_original
            )
    if base_pred_original is None:
        base_pred_original = [
            latent + sigma * prediction
            for latent, prediction, (sigma, _) in zip(latents, noise_predictions, sigmas)
        ]
    if len(base_latents_next) != len(latents) or len(base_pred_original) != len(latents):
        raise ValueError("H3 Self Refiner base Euler outputs must match the latent groups.")

    pass_counts = [handler.get_anneal_steps(step_index) for handler in handlers]
    if max(pass_counts, default=0) <= 1:
        return list(base_latents_next)

    for handler, latent, prediction, (sigma, sigma_next), latent_next, pred_original in zip(
        handlers,
        latents,
        noise_predictions,
        sigmas,
        base_latents_next,
        base_pred_original,
    ):
        handler.reset_buffer()
        handler.process_step(
            latent,
            prediction,
            sigma,
            sigma_next,
            latents_next=latent_next,
            pred_original_sample=pred_original,
        )

    max_passes = max(pass_counts)
    for pass_index in range(1, max_passes):
        active = [
            index
            for index, pass_count in enumerate(pass_counts)
            if pass_index < pass_count
        ]
        if not active or all(handlers[index].certain_flag for index in active):
            break

        perturbed = []
        for index, (handler, latent, (sigma, _)) in enumerate(
            zip(handlers, latents, sigmas)
        ):
            if index not in active:
                perturbed.append(latent)
                continue
            certain_mask = handler.buffer[-1][0]
            noise_mask = None
            if certain_mask is not None:
                channel_dim = handler.channel_dim
                if channel_dim < 0:
                    channel_dim += latent.ndim
                noise_mask = (~certain_mask).unsqueeze(channel_dim)
            perturbed.append(
                handler.perturb_latents(
                    latent,
                    handler.buffer[-1][1],
                    sigma,
                    generator=generator,
                    device=latent.device,
                    noise_mask=noise_mask,
                )
            )

        predictions = denoise(perturbed)
        if predictions is None:
            for handler in handlers:
                handler.reset_buffer()
            return None
        if len(predictions) != len(latents):
            raise RuntimeError("H3 Self Refiner denoising did not return every latent group.")
        for index in active:
            handler = handlers[index]
            sigma, sigma_next = sigmas[index]
            latent = perturbed[index]
            prediction = predictions[index]
            pred_original = latent + sigma * prediction
            sigma_ratio = ratios[index]
            latent_next = sigma_ratio * latent + (1.0 - sigma_ratio) * pred_original
            handler.process_step(
                latent,
                prediction,
                sigma,
                sigma_next,
                latents_next=latent_next,
                pred_original_sample=pred_original,
            )

    result = [
        handler.buffer[-1][2] if pass_count > 1 else base
        for handler, pass_count, base in zip(handlers, pass_counts, base_latents_next)
    ]
    for handler in handlers:
        handler.reset_buffer()
    return result


__all__ = [
    "create_fused_h3_self_refiners",
    "fused_h3_self_refiner_default_plan",
    "replace_fused_h3_refiner_targets",
    "refine_fused_h3_euler_step",
]
