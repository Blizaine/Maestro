"""CPU regression coverage for the opt-in H3 Fused Self Refiner path."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app"
if str(APP) not in sys.path:
    sys.path.insert(0, str(APP))


class TestFusedH3SelfRefiner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ModuleNotFoundError as error:
            raise unittest.SkipTest("H3 Self Refiner regression tests require PyTorch") from error
        cls.torch = torch

    def test_disabled_default_plan_and_native_solver_contract(self):
        from models.minimax_h3.fused_turbo_self_refiner import (
            create_fused_h3_self_refiners,
            fused_h3_self_refiner_default_plan,
        )
        from models.minimax_h3.minimax_h3_handler import family_handler

        self.assertEqual(create_fused_h3_self_refiners(0, "", 0.0, 0.999, 4), (None, None))
        self.assertEqual(
            fused_h3_self_refiner_default_plan(4),
            [
                {"start": 1, "end": 1, "steps": 3},
                {"start": 2, "end": 2, "steps": 2},
            ],
        )

        definition = family_handler.query_model_def(
            "minimax_h3", {"minimax_h3_fused_turbo": True}
        )
        references_definition = family_handler.query_model_def(
            "minimax_h3_ref2va", {"minimax_h3_fused_turbo": True}
        )
        self.assertTrue(definition["self_refiner"])
        self.assertTrue(references_definition["self_refiner"])
        self.assertEqual(definition["minimax_h3_sampler"], "res_multistep")
        self.assertEqual(references_definition["minimax_h3_sampler"], "res_multistep")
        self.assertEqual(
            family_handler.validate_generative_settings(
                "minimax_h3",
                definition,
                {"video_length": 243, "num_inference_steps": 4},
            ),
            None,
        )

    def test_validation_requires_euler_and_no_skipping_only_when_enabled(self):
        from models.minimax_h3.minimax_h3_handler import family_handler

        model_def = family_handler.query_model_def(
            "minimax_h3", {"minimax_h3_fused_turbo": True}
        )
        base = {
            "video_length": 243,
            "num_inference_steps": 4,
            "self_refiner_setting": 1,
            "self_refiner_plan": "default",
            "sample_solver": "euler",
        }
        self.assertIsNone(
            family_handler.validate_generative_settings("minimax_h3", model_def, base)
        )
        references_def = family_handler.query_model_def(
            "minimax_h3_ref2va", {"minimax_h3_fused_turbo": True}
        )
        self.assertIsNone(
            family_handler.validate_generative_settings(
                "minimax_h3_ref2va", references_def, base
            )
        )
        bad_solver = {**base, "sample_solver": "res_multistep"}
        self.assertIn(
            "Euler",
            family_handler.validate_generative_settings(
                "minimax_h3", model_def, bad_solver
            ),
        )
        skipped = {**base, "skip_steps_cache_type": "first_block"}
        self.assertIn(
            "No Skipping",
            family_handler.validate_generative_settings(
                "minimax_h3", model_def, skipped
            ),
        )
        malformed = {**base, "self_refiner_setting": "enabled"}
        self.assertIn(
            "setting",
            family_handler.validate_generative_settings(
                "minimax_h3", model_def, malformed
            ).lower(),
        )

    def test_unplanned_step_uses_exact_h3_euler_without_extra_prediction(self):
        from models.minimax_h3.fused_turbo_self_refiner import (
            create_fused_h3_self_refiners,
            refine_fused_h3_euler_step,
        )

        torch = self.torch
        video_refiner, _ = create_fused_h3_self_refiners(
            1, [{"start": 1, "end": 1, "steps": 3}], 0.0, 0.999, 4
        )
        latent = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
        prediction = torch.full_like(latent, 0.5)
        sigma, sigma_next = 0.8, 0.2
        calls = []
        result = refine_fused_h3_euler_step(
            latents=[latent],
            noise_predictions=[prediction],
            sigmas=[(sigma, sigma_next)],
            sigma_ratios=[0.5],
            handlers=[video_refiner],
            step_index=0,
            generator=torch.Generator(device="cpu").manual_seed(17),
            denoise=lambda _: calls.append(True),
        )

        pred_original = latent + sigma * prediction
        ratio = 0.5
        expected = ratio * latent + (1.0 - ratio) * pred_original
        self.assertTrue(torch.equal(result[0], expected))
        self.assertEqual(calls, [])

    def test_interruption_during_an_extra_prediction_stops_refining(self):
        from models.minimax_h3.fused_turbo_self_refiner import (
            create_fused_h3_self_refiners,
            refine_fused_h3_euler_step,
        )

        torch = self.torch
        video_refiner, _ = create_fused_h3_self_refiners(1, "", 0.0, 0.999, 4)
        latent = torch.zeros((2, 3))
        result = refine_fused_h3_euler_step(
            latents=[latent],
            noise_predictions=[torch.zeros_like(latent)],
            sigmas=[(0.8, 0.2)],
            handlers=[video_refiner],
            step_index=1,
            generator=torch.Generator(device="cpu").manual_seed(29),
            denoise=lambda _: None,
        )
        self.assertIsNone(result)

    def test_refining_is_seed_deterministic_and_uses_uncertainty_masks(self):
        from models.minimax_h3.fused_turbo_self_refiner import (
            create_fused_h3_self_refiners,
            refine_fused_h3_euler_step,
        )

        torch = self.torch

        class RecordingHandler:
            channel_dim = 1

            def __init__(self):
                self.buffer = [None]
                self.certain_flag = False
                self.noise_masks = []

            def get_anneal_steps(self, _step):
                return 3

            def reset_buffer(self):
                self.buffer = [None]
                self.certain_flag = False

            def process_step(self, _latent, _prediction, _sigma, _sigma_next,
                             *, latents_next, pred_original_sample):
                mask = None
                if self.buffer[-1] is not None:
                    mask = torch.tensor([True, False])
                self.buffer.append([mask, pred_original_sample, latents_next])

            def perturb_latents(self, latents, _buffer, _sigma, *, noise_mask, **_kwargs):
                self.noise_masks.append(None if noise_mask is None else noise_mask.clone())
                if noise_mask is None:
                    return latents + 1.0
                return latents + noise_mask.to(latents.dtype)

        def run(seed):
            handler = RecordingHandler()
            initial = torch.zeros((2, 3), dtype=torch.float32)
            calls = []

            def denoise(perturbed):
                calls.append(perturbed[0].clone())
                return [torch.zeros_like(perturbed[0])]

            result = refine_fused_h3_euler_step(
                latents=[initial],
                noise_predictions=[torch.zeros_like(initial)],
                sigmas=[(0.8, 0.2)],
                handlers=[handler],
                step_index=0,
                generator=torch.Generator(device="cpu").manual_seed(seed),
                denoise=denoise,
            )
            return result[0], calls, handler.noise_masks

        first, calls, masks = run(29)
        second, _, _ = run(29)
        self.assertEqual(len(calls), 2)
        self.assertTrue(torch.equal(first, second))
        self.assertIsNone(masks[0])
        self.assertTrue(
            torch.equal(masks[1], torch.tensor([[False], [True]]))
        )
        self.assertGreater(float(first.abs().sum()), 0.0)

    def test_refiner_replaces_only_generated_video_and_audio_rows(self):
        from models.minimax_h3.fused_turbo_self_refiner import (
            replace_fused_h3_refiner_targets,
        )

        torch = self.torch
        video = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        audio = torch.arange(30, dtype=torch.float32).reshape(10, 3)
        original_video, original_audio = video.clone(), audio.clone()
        generated_audio = torch.tensor([1, 2, 3, 5, 6, 7])
        replacement_video = torch.full((2, 3), -10.0)
        replacement_audio = torch.full((6, 3), -20.0)

        pass_video, pass_audio = replace_fused_h3_refiner_targets(
            video,
            audio,
            video_start=2,
            video_stop=4,
            audio_condition_rows=2,
            generated_audio_indices=generated_audio,
            target_latents=[replacement_video, replacement_audio],
        )

        self.assertTrue(torch.equal(pass_video[:2], original_video[:2]))
        self.assertTrue(torch.equal(pass_video[2:4], replacement_video))
        self.assertTrue(torch.equal(pass_video[4:], original_video[4:]))
        self.assertTrue(torch.equal(pass_audio[:2], original_audio[:2]))
        self.assertTrue(torch.equal(pass_audio[2], original_audio[2]))
        self.assertTrue(torch.equal(pass_audio[6], original_audio[6]))
        self.assertTrue(torch.equal(pass_audio[2 + generated_audio], replacement_audio))
        self.assertTrue(torch.equal(video, original_video))
        self.assertTrue(torch.equal(audio, original_audio))


if __name__ == "__main__":
    unittest.main()
