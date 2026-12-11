"""Ideogram 4 JSON caption validation and Studio enhancement coverage."""

import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from models.ideogram4.prompting import (
    clean_ideogram4_caption,
    clean_ideogram4_writer_caption,
    prepare_ideogram4_prompt,
    serialize_ideogram4_caption,
    validate_ideogram4_caption,
)
from services import llm_service
from services.enhance_guides import get_enhance_guide


NATIVE_CAPTION = '''{
  "high_level_description": "A poster reading 銀河",
  "style_description": {
    "aesthetics": "quiet, luminous",
    "lighting": "soft moonlight",
    "medium": "illustration",
    "art_style": "flat woodcut illustration",
    "color_palette": ["#18324A", "#E9D8A6"]
  },
  "compositional_deconstruction": {
    "background": "A deep blue night sky.",
    "elements": [
      {"type": "text", "bbox": [82, 140, 190, 860], "text": "銀河", "desc": "Large pale lettering centered near the top."},
      {"type": "obj", "bbox": [260, 280, 900, 740], "desc": "A small observatory beneath the stars."}
    ]
  }
}'''
WRITER_SINGLETON_PALETTES = '''{
  "high_level_description": "A digital illustration of a seahorse with black hair and eyeliner.",
  "style_description": {
    "aesthetics": "Moody blue underwater lighting",
    "lighting": "soft ambient light",
    "medium": "illustration",
    "art_style": "digital illustration",
    "color_palette": "#293254"
  },
  "compositional_deconstruction": {
    "background": "A dark underwater scene.",
    "elements": [
      {"type": "obj", "desc": "A seahorse with black curls, eyeliner, and silver earrings.", "bbox": [260, 280, 900, 740], "color_palette": "#FF8C00"},
      {"type": "text", "bbox": [82, 140, 190, 860], "text": "Moonlit Reef", "desc": "A wide, grungy title near the top.", "color_palette": "#FFFFFF"}
    ]
  }
}'''
POSTER_BRIEF = (
    'a digital illustration of a movie poster titled "Moonlit Reef", fictional underwater film poster, '
    "featuring a depressed cartoon seahorse with black curls, eyeliner, and silver earrings, bored expression, "
    "swimming in a dark underwater scene, in the background, movie title in a dripping, grungy font, "
    "moody blue and purple color palette."
)


class Ideogram4PromptingTests(unittest.TestCase):
    def test_native_caption_validation_preserves_copy_style_and_bbox_values(self):
        caption = validate_ideogram4_caption(NATIVE_CAPTION)
        text_element = caption["compositional_deconstruction"]["elements"][0]
        self.assertEqual(text_element["text"], "銀河")
        self.assertEqual(text_element["bbox"], [82, 140, 190, 860])
        self.assertEqual(caption["style_description"]["art_style"], "flat woodcut illustration")

    def test_compact_serialization_keeps_literal_unicode_and_bbox_values(self):
        caption = validate_ideogram4_caption(NATIVE_CAPTION)
        serialized = serialize_ideogram4_caption(caption)
        self.assertIn("銀河", serialized)
        self.assertNotIn("\\u9280", serialized)
        self.assertEqual(json.loads(serialized)["compositional_deconstruction"]["elements"][0]["bbox"], [82, 140, 190, 860])

    def test_plain_poster_brief_extracts_subject_scene_and_exact_title(self):
        brief = POSTER_BRIEF
        caption = json.loads(prepare_ideogram4_prompt(brief))
        self.assertEqual(caption["high_level_description"], brief)
        composition = caption["compositional_deconstruction"]
        self.assertEqual(composition["background"], "A dark underwater scene.")
        title, subject = composition["elements"]
        self.assertEqual(subject["type"], "obj")
        self.assertIn("depressed cartoon seahorse", subject["desc"])
        self.assertIn("black curls", subject["desc"])
        self.assertIn("bored expression", subject["desc"])
        self.assertEqual(title["type"], "text")
        self.assertEqual(title["text"], "Moonlit Reef")
        self.assertIn("dripping, grungy font", title["desc"])
        self.assertLess(title["bbox"][2], subject["bbox"][0])
        self.assertEqual(caption["style_description"], {
            "aesthetics": "Moody blue and purple color palette.",
            "lighting": "",
            "medium": "illustration",
            "art_style": "Digital illustration.",
        })
        validate_ideogram4_caption(json.dumps(caption))

    def test_trailing_style_keeps_the_main_subject_prominent(self):
        brief = POSTER_BRIEF.replace("a digital illustration of a movie poster", "a movie poster", 1) + " 3D Animation Style. "
        caption = validate_ideogram4_caption(prepare_ideogram4_prompt(brief))
        subject, title = caption["compositional_deconstruction"]["elements"]
        self.assertEqual(subject["type"], "obj")
        self.assertIn("seahorse with black curls, eyeliner, and silver earrings", subject["desc"])
        self.assertEqual(title["text"], "Moonlit Reef")
        self.assertLess(title["bbox"][2], subject["bbox"][0])
        self.assertEqual(caption["high_level_description"], f'{subject["desc"]} 3D Animation Style. {brief}')
        self.assertEqual(caption["style_description"]["medium"], "3D render")
        self.assertEqual(caption["style_description"]["art_style"], "3D Animation Style.")

    def test_writer_uses_the_default_poster_layout_for_a_narrow_title_box(self):
        subject = {"type": "obj", "desc": "A seahorse with black curls and silver earrings."}
        title = {"type": "text", "bbox": [100, 150, 850, 300], "text": "Moonlit Reef", "desc": "Grungy lettering."}
        draft = json.dumps({"compositional_deconstruction": {
            "background": "A dark underwater scene.", "elements": [subject, title],
        }})
        fixed = validate_ideogram4_caption(clean_ideogram4_writer_caption(draft, source_prompt=POSTER_BRIEF))
        elements = fixed["compositional_deconstruction"]["elements"]
        self.assertEqual(elements[0], {"type": "obj", "bbox": [350, 95, 910, 905], "desc": subject["desc"]})
        self.assertEqual(elements[1], {**title, "bbox": [100, 85, 280, 915]})
        for authored in (draft, POSTER_BRIEF + " Keep the title vertical."):
            self.assertEqual(clean_ideogram4_writer_caption(draft, source_prompt=authored), draft)

    def test_prose_keeps_explicit_placement_and_quoted_copy(self):
        brief = "A watercolor poster titled 'L'été arrive', with the title at the bottom."
        caption = json.loads(prepare_ideogram4_prompt(brief))
        elements = caption["compositional_deconstruction"]["elements"]
        self.assertEqual(caption["high_level_description"], brief)
        self.assertEqual(elements[1]["text"], "L'été arrive")
        self.assertNotIn("bbox", elements[1])

    def test_prose_builds_objects_and_keeps_only_explicit_visible_copy(self):
        caption = json.loads(prepare_ideogram4_prompt('A blue lighthouse with a sign that reads "OPEN".'))
        composition = caption["compositional_deconstruction"]
        self.assertIn("blue lighthouse", composition["elements"][0]["desc"])
        self.assertEqual(composition["elements"][1]["text"], "OPEN")
        self.assertEqual(composition["elements"][1]["desc"], "The exact visible wording on the sign.")
        self.assertEqual(composition["background"], "Unspecified background.")

        kite = json.loads(prepare_ideogram4_prompt("A red kite flying over a grassy hill."))
        self.assertEqual(kite["compositional_deconstruction"]["background"], "A grassy hill.")
        self.assertEqual(kite["compositional_deconstruction"]["elements"][0]["desc"], "A red kite.")

    def test_ordinary_or_spoken_quotes_do_not_create_text_elements(self):
        for brief in ('A "dreamlike" portrait of a cat.', 'A boy says "hi" and reads "a book".'):
            with self.subTest(brief=brief):
                elements = json.loads(prepare_ideogram4_prompt(brief))["compositional_deconstruction"]["elements"]
                self.assertFalse(any(element["type"] == "text" for element in elements))

    def test_native_json_is_compacted_but_invalid_ming_json_is_rejected(self):
        prepared = prepare_ideogram4_prompt(NATIVE_CAPTION)
        self.assertNotIn("\n", prepared)
        self.assertEqual(json.loads(prepared)["compositional_deconstruction"]["elements"][0]["bbox"], [82, 140, 190, 860])
        with self.assertRaisesRegex(ValueError, "unsupported key"):
            prepare_ideogram4_prompt('{"canvas_settings": {}, "layers": []}')

    def test_validator_rejects_invalid_bbox_without_rewriting_it(self):
        invalid = NATIVE_CAPTION.replace("[82, 140, 190, 860]", "[82, 140, 1001, 860]")
        with self.assertRaisesRegex(ValueError, "bbox"):
            validate_ideogram4_caption(invalid)

    def test_enhancer_cleanup_keeps_multiline_json_exact(self):
        self.assertEqual(clean_ideogram4_caption(NATIVE_CAPTION), NATIVE_CAPTION)
        self.assertEqual(clean_ideogram4_caption("```json\n" + NATIVE_CAPTION + "\n```"), NATIVE_CAPTION)


class Ideogram4StudioEnhancementTests(unittest.TestCase):
    def setUp(self):
        registry = mock.patch.dict(sys.modules, {"wgp": SimpleNamespace(get_model_def=lambda _: {})})
        registry.start()
        self.addCleanup(registry.stop)

    def test_model_selector_loads_ideogram4_guide(self):
        guide = get_enhance_guide("ideogram4_nf4", "image")
        self.assertIn("Ideogram 4 schema", guide)
        self.assertIn("Do not emit Ming's `canvas_settings`", guide)
        self.assertIn('"bbox": [100, 50, 200, 950]', guide)
        self.assertIn("even when there is only one color", guide)
        self.assertIn("without changing its species or identity", guide)

    def test_enhance_returns_multiline_native_caption(self):
        with mock.patch.object(llm_service, "generate", return_value=NATIVE_CAPTION) as generate:
            result = llm_service.enhance_prompt(
                "A woodcut poster titled 銀河.", mode="image", model_type="ideogram4_nf4",
                resolution="512x512",
            )
        self.assertEqual(result, NATIVE_CAPTION)
        self.assertIn("IDEOGRAM 4 OUTPUT CONTRACT", generate.call_args.kwargs["system_prompt"])
        self.assertIn("Selected Ideogram 4 canvas: 512x512", generate.call_args.kwargs["prompt"])
        self.assertGreaterEqual(generate.call_args.kwargs["max_new_tokens"], 2048)
        schema = generate.call_args.kwargs["json_schema"]
        self.assertEqual(schema["required"], ["compositional_deconstruction"])
        composition = schema["properties"]["compositional_deconstruction"]
        self.assertEqual(composition["required"], ["background", "elements"])

    def test_imported_checkpoint_uses_ideogram_writer_schema(self):
        registered = SimpleNamespace(get_model_def=lambda _: {"architecture": "ideogram4_fp8"})
        with (
            mock.patch.dict(sys.modules, {"wgp": registered}),
            mock.patch.object(llm_service, "generate", return_value=NATIVE_CAPTION) as generate,
        ):
            result = llm_service.enhance_prompt(
                "A woodcut poster titled 銀河.", mode="image", model_type="civitai_42_woodcut",
                raw_enhancer_mode=True,
            )
        self.assertEqual(result, NATIVE_CAPTION)
        self.assertIn("IDEOGRAM 4 OUTPUT CONTRACT", generate.call_args.kwargs["system_prompt"])
        self.assertEqual(generate.call_args.kwargs["json_schema"]["type"], "object")

    def test_writer_normalizes_logged_singleton_palettes_and_key_order_without_retry(self):
        with (
            mock.patch.object(llm_service, "generate", return_value=WRITER_SINGLETON_PALETTES) as generate,
            mock.patch("services.enhancement_diagnostics.record_rejection") as record_rejection,
        ):
            result = llm_service.enhance_prompt(
                "A digital illustration of a seahorse with black curls, eyeliner, and silver earrings.",
                mode="image", model_type="ideogram4_nf4",
            )

        self.assertEqual(generate.call_count, 1)
        record_rejection.assert_not_called()
        self.assertIn("\n", result)
        caption = validate_ideogram4_caption(result)
        self.assertEqual(caption["style_description"]["color_palette"], ["#293254"])
        obj, text = caption["compositional_deconstruction"]["elements"]
        self.assertEqual(list(obj), ["type", "bbox", "desc", "color_palette"])
        self.assertEqual(obj["bbox"], [260, 280, 900, 740])
        self.assertEqual(obj["color_palette"], ["#FF8C00"])
        self.assertEqual(text["text"], "Moonlit Reef")
        self.assertEqual(text["bbox"], [82, 140, 190, 860])
        self.assertEqual(text["color_palette"], ["#FFFFFF"])
        with self.assertRaisesRegex(ValueError, "expected a list"):
            clean_ideogram4_caption(WRITER_SINGLETON_PALETTES)

    def test_writer_uppercases_valid_lowercase_palette_list_only(self):
        lowercase = NATIVE_CAPTION.replace('"#18324A"', '"#18324a"').replace('"#E9D8A6"', '"#e9d8a6"')
        normalized = clean_ideogram4_writer_caption(lowercase)
        self.assertEqual(
            validate_ideogram4_caption(normalized)["style_description"]["color_palette"],
            ["#18324A", "#E9D8A6"],
        )
        self.assertEqual(clean_ideogram4_writer_caption(NATIVE_CAPTION), NATIVE_CAPTION)

    def test_writer_does_not_guess_invalid_palette_or_bbox_values(self):
        invalid_palette = WRITER_SINGLETON_PALETTES.replace('"#FF8C00"', '"orange"')
        with self.assertRaisesRegex(ValueError, "expected a list|uppercase #RRGGBB"):
            clean_ideogram4_writer_caption(invalid_palette)
        invalid_bbox = WRITER_SINGLETON_PALETTES.replace("[260, 280, 900, 740]", "[260, 280, 1001, 740]")
        with self.assertRaisesRegex(ValueError, "bbox"):
            clean_ideogram4_writer_caption(invalid_bbox)

    def test_malformed_nested_bbox_gets_one_format_repair(self):
        malformed = NATIVE_CAPTION.replace(
            '"bbox": [82, 140, 190, 860]',
            '"bbox": [[82, 140, 190, 860]]',
        )
        with (
            mock.patch.object(llm_service, "generate", side_effect=[malformed, NATIVE_CAPTION]) as generate,
            mock.patch("services.enhancement_diagnostics.record_rejection") as record_rejection,
            mock.patch("services.enhancement_diagnostics.record_advisory") as record_advisory,
            mock.patch("services.studio_enhancement.fidelity_retry_limit", return_value=1),
        ):
            result = llm_service.enhance_prompt(
                "A woodcut poster titled 銀河.", mode="image", model_type="ideogram4_nf4",
            )
        self.assertEqual(result, NATIVE_CAPTION)
        self.assertEqual(generate.call_count, 2)
        repair = generate.call_args_list[1].kwargs
        self.assertIn("PREVIOUS DRAFT TO REPAIR", repair["prompt"])
        self.assertIn("VALIDATION ISSUE", repair["prompt"])
        self.assertIn("Do not mechanically flatten or transpose", repair["system_prompt"])
        record_rejection.assert_called_once()
        record_advisory.assert_called_once_with(
            "ideogram4_format_repair",
            mock.ANY,
        )

    def test_truncated_caption_retries_from_the_original_with_more_room(self):
        source = 'Make a woodcut poster with the title "銀河" and a midnight-blue sky.'
        partial = '{"high_level_description":"A chopped-off caption'
        with (
            mock.patch.object(llm_service, "_last_generation_metrics", {}),
            mock.patch("services.enhancement_diagnostics.record_rejection") as rejection,
            mock.patch("services.studio_enhancement.fidelity_retry_limit", return_value=1),
        ):
            def writer(**kwargs):
                if kwargs["max_new_tokens"] == 2048:
                    llm_service._last_generation_metrics = {"finish_reason": "length", "truncated": True}
                    return partial
                llm_service._last_generation_metrics = {"finish_reason": "stop", "truncated": False}
                return NATIVE_CAPTION

            with mock.patch.object(llm_service, "generate", side_effect=writer) as generate:
                result = llm_service.enhance_prompt(
                    source, mode="image", model_type="ideogram4_fp8", max_new_tokens=512,
                    resolution="2048x1152",
                )
        self.assertEqual(result, NATIVE_CAPTION)
        self.assertEqual(generate.call_count, 2)
        initial, retry = [call.kwargs for call in generate.call_args_list]
        self.assertEqual(initial["max_new_tokens"], 2048)
        self.assertEqual(retry["max_new_tokens"], 3072)
        self.assertEqual(retry["prompt"], initial["prompt"])
        self.assertIn(source, retry["prompt"])
        self.assertNotIn(partial, retry["prompt"])
        self.assertEqual(retry["json_schema"], initial["json_schema"])
        rejection.assert_called_once()
        self.assertIn("2048-token limit", rejection.call_args.args[0][0])

    def test_exhausted_caption_reports_writer_limit(self):
        with (
            mock.patch.object(llm_service, "_last_generation_metrics", {"truncated": True}),
            mock.patch.object(llm_service, "generate", return_value='{"style_description":'),
            mock.patch("services.studio_enhancement.fidelity_retry_limit", return_value=1),
        ):
            with self.assertRaisesRegex(ValueError, "3072-token limit.*Your original prompt is unchanged"):
                llm_service.enhance_prompt(
                    "A poster with a blue lighthouse.", mode="image", model_type="ideogram4_fp8",
                )

    def test_double_invalid_draft_fails_actionably_after_one_repair(self):
        malformed = "A polished poster caption."
        with (
            mock.patch.object(llm_service, "generate", side_effect=[malformed, malformed]) as generate,
            mock.patch("services.enhancement_diagnostics.record_rejection") as record_rejection,
            mock.patch("services.studio_enhancement.fidelity_retry_limit", return_value=1),
        ):
            with self.assertRaisesRegex(
                ValueError,
                "Your original prompt is unchanged. Use Enhance Now to preview a new draft",
            ):
                llm_service.enhance_prompt(
                    "A woodcut poster titled 銀河.", mode="image", model_type="ideogram4_nf4",
                )
        self.assertEqual(generate.call_count, 2)
        self.assertEqual(record_rejection.call_count, 2)


if __name__ == "__main__":
    unittest.main()
