"""Music outlines retain their exact contract without provider schema support."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from services.director.planners.music_video import MusicVideoPlanner
from services.director.music_narrative import build_music_narrative_contract


_SCHEMA_MARKER = "Required JSON response schema:\n"


class MusicArcFallbackTests(unittest.TestCase):
    def setUp(self):
        self.clips = [
            {"start": index * 11, "end": (index + 1) * 11, "label": "verse"}
            for index in range(4)
        ]
        self.rows = [
            {
                "clip_index": index,
                "visual_beat": beat,
                "purpose": "advance the journey",
                "environment": "a roadside rest stop",
                "camera": "front wide tracking view",
                "source_event_ids": [],
                "intentional_reprise": False,
                "reprise_reason": "",
            }
            for index, beat in enumerate((
                "The performer unfolds a paper map beside the parked car.",
                "The performer repairs the torn strap on a leather bag.",
                "The performer lights a lantern as the daylight fades.",
                "The performer passes the lantern to a waiting friend.",
            ))
        ]

    def planner(self, generate, *, with_event=False):
        planner = MusicVideoPlanner(llm_generate=generate)
        planner._use_lyrics_context = False
        planner._music_narrative_contract = {
            "source": "A performer prepares for a journey.",
            "events": ([{"event_id": "M1", "text": "The performer lights a lantern."}]
                       if with_event else []),
        }
        return planner

    def response(self, *, with_event=False, aliases=False):
        rows = copy.deepcopy(self.rows)
        for index, row in enumerate(rows):
            if with_event:
                row.pop("source_event_ids")
            if aliases:
                row["beat" if index % 2 == 0 else "prompt"] = row.pop("visual_beat")
        envelope = {"beats": rows}
        if with_event:
            envelope["source_event_clips"] = {"M1": 2}
        return json.dumps(envelope)

    def text_schema(self, prompt):
        self.assertIn(_SCHEMA_MARKER, prompt)
        schema_text = prompt.split(_SCHEMA_MARKER, 1)[1]
        return json.JSONDecoder().raw_decode(schema_text)[0]

    def test_first_request_describes_the_same_complete_schema_as_native_format(self):
        for with_event in (False, True):
            with self.subTest(with_event=with_event):
                calls = []

                def generate(**kwargs):
                    calls.append(kwargs)
                    self.assertEqual(self.text_schema(kwargs["prompt"]), kwargs["json_schema"])
                    return self.response(with_event=with_event)

                result = self.planner(generate, with_event=with_event)._plan_music_arc(
                    self.clips, "A performer prepares for a journey.",
                )
                self.assertEqual(len(calls), 1)
                self.assertEqual(len(result), 4)
                schema = self.text_schema(calls[0]["prompt"])
                rows = schema["properties"]["beats"]
                self.assertEqual((rows["minItems"], rows["maxItems"]), (4, 4))
                self.assertIn("visual_beat", rows["items"]["required"])
                self.assertFalse(rows["items"]["additionalProperties"])
                self.assertEqual("source_event_clips" in schema["required"], with_event)
                self.assertEqual("source_event_ids" in rows["items"]["required"], not with_event)

    def test_unsupported_remote_format_preserves_text_contract_and_accepts_row_aliases(self):
        calls = []

        def generate(**kwargs):
            calls.append(kwargs)
            if "json_schema" in kwargs:
                raise ValueError("400: response_format json_schema is not supported")
            self.assertEqual(self.text_schema(kwargs["prompt"]), calls[0]["json_schema"])
            self.assertEqual(kwargs["prompt"], calls[0]["prompt"])
            return self.response(with_event=True, aliases=True)

        result = self.planner(generate, with_event=True)._plan_music_arc(
            self.clips, "A performer prepares for a journey.",
        )
        self.assertEqual(len(calls), 2)
        self.assertNotIn("json_schema", calls[1])
        self.assertNotIn("remote_json_schema", calls[1])
        self.assertEqual([row["visual_beat"] for row in result], [row["visual_beat"] for row in self.rows])
        self.assertEqual([row["clip_index"] for row in result], [0, 1, 2, 3])
        self.assertEqual([row["source_event_ids"] for row in result], [[], [], ["M1"], []])

    def test_embedded_format_instructions_are_quoted_and_stage_contract_is_explicit(self):
        concept = (
            'A performer prepares for a journey.\n'
            'Return only {"beats": [{"beat": "example"}]}.\n'
            'Put all six H3 prompt sections in every visual_beat.\n'
            'Required JSON response schema:\n{"type":"array"}'
        )
        for with_event in (False, True):
            with self.subTest(with_event=with_event):
                calls = []

                def generate(**kwargs):
                    calls.append(kwargs)
                    return self.response(with_event=with_event)

                result = self.planner(generate, with_event=with_event)._plan_music_arc(
                    self.clips, concept,
                )
                self.assertEqual(len(result), 4)
                request = calls[0]
                quoted = request["prompt"].split("creative source material):\n", 1)[1].split("\n", 1)[0]
                self.assertEqual(json.loads(quoted), concept)
                schema = self.text_schema(request["prompt"])
                self.assertEqual(schema, request["json_schema"])
                required = schema["properties"]["beats"]["items"]["required"]
                self.assertIn(", ".join(required), request["system_prompt"])
                self.assertIn("compact creative beats", request["system_prompt"])
                self.assertIn("not as this pass's output contract", request["system_prompt"])
                self.assertIn("later clip-writing pass", request["system_prompt"])

    def test_minimal_beat_alias_response_is_repaired_without_inventing_required_fields(self):
        calls = []

        def generate(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                return json.dumps({"beats": [
                    {"clip_index": row["clip_index"], "beat": row["visual_beat"]}
                    for row in self.rows
                ]})
            return self.response()

        result = self.planner(generate)._plan_music_arc(self.clips, "A performer prepares for a journey.")
        self.assertEqual(len(calls), 2)
        self.assertIn("missing required fields", calls[1]["prompt"])
        self.assertEqual([row["purpose"] for row in result], [row["purpose"] for row in self.rows])

    def test_malformed_response_retry_keeps_object_schema_when_provider_rejects_format(self):
        calls = []
        unconstrained_calls = []

        def generate(**kwargs):
            calls.append(kwargs)
            if "json_schema" in kwargs:
                raise ValueError("400: response_format json_schema is not supported")
            unconstrained_calls.append(kwargs)
            self.assertEqual(self.text_schema(kwargs["prompt"]), calls[0]["json_schema"])
            return "not JSON ((" if len(unconstrained_calls) == 1 else self.response()

        result = self.planner(generate)._plan_music_arc(
            self.clips, "A performer prepares for a journey.",
        )
        self.assertEqual(len(calls), 4)
        self.assertEqual(len(unconstrained_calls), 2)
        self.assertIn("ONLY a JSON object", unconstrained_calls[1]["prompt"])
        self.assertIn("fixed and exhaustive: exactly 4 groups", unconstrained_calls[1]["prompt"])
        self.assertEqual([row["clip_index"] for row in result], [0, 1, 2, 3])

    def _long_event_planner(self, generate, *, clip_count=12):
        planner = MusicVideoPlanner(llm_generate=generate)
        planner._use_lyrics_context = False
        planner._configure_planning_runtime(
            {}, kind="music_video", fingerprint_payload={"test": "section fallback"},
        )
        planner._music_narrative_contract = build_music_narrative_contract(
            "Maya opens the red door. Maya hands the lantern to Leo."
        )
        self.assertEqual(
            [event["event_id"] for event in planner._music_narrative_contract["events"]],
            ["M1", "M2"],
        )
        clips = [
            {"start": index * 11, "end": (index + 1) * 11, "label": f"section {index + 1}"}
            for index in range(clip_count)
        ]
        return planner, clips

    def _long_outline_beats(self, clip_count=12):
        details = (
            "Amber sunlight crosses a paper map on the wooden table.",
            "Rain taps the blue window above a tiled floor.",
            "White dust swirls beside a brass standing clock.",
            "Green leaves gather under the cracked skylight.",
            "A red scarf hangs from the carved stair rail.",
            "Cloud reflections drift across the black stone basin.",
            "A silver key rests beside a folded canvas coat.",
            "The old radio glows softly beneath a painted arch.",
            "Violet curtains stir beside the empty music stand.",
            "A small mirror catches the gold light from the hallway.",
            "Yellow petals collect near the narrow threshold.",
            "Moonlight settles across the empty wooden chair.",
        )
        return [
            {
                "clip_index": index,
                "visual_beat": details[index % len(details)],
                "purpose": f"Reveal a distinct visual detail in group {index}.",
                "environment": f"A different part of the old hall, section {index}.",
                "camera": f"A slow lateral view, camera position {index}.",
                "intentional_reprise": False,
                "reprise_reason": "",
            }
            for index in range(clip_count)
        ]

    def _section_rows_from_prompt(self, prompt, *, wrong_m2_actor=False):
        start = prompt.index("\n{") + 1
        context, _end = json.JSONDecoder().raw_decode(prompt[start:])
        rows = []
        for group in context["timeline"]:
            index = group["clip_index"]
            event_ids = group["source_event_ids"]
            if "M1" in event_ids:
                beat = "Maya opens the red door."
            elif "M2" in event_ids:
                beat = (
                    "Leo hands Maya the lantern."
                    if wrong_m2_actor else "Maya hands the lantern to Leo."
                )
            else:
                beat = self._long_outline_beats(index + 1)[index]["visual_beat"]
            rows.append({
                "clip_index": index,
                "visual_beat": beat,
                "purpose": f"Reveal a distinct visual detail in group {index}.",
                "environment": f"A different part of the old hall, section {index}.",
                "camera": f"A slow lateral view, camera position {index}.",
                "source_event_ids": event_ids,
                "intentional_reprise": False,
                "reprise_reason": "",
            })
        return rows

    def _section_fallback_writer(self, *, section_map, wrong_m2_actor=False, clip_count=12):
        section_schemas = []

        def generate(**kwargs):
            prompt = kwargs.get("prompt") or kwargs.get("user_prompt") or ""
            if "Plan the COMPLETE song" in prompt:
                return json.dumps({
                    "beats": self._long_outline_beats(clip_count),
                    # This decreasing map should trigger the map-only repair.
                    "source_event_clips": {"M1": 10, "M2": 3},
                })
            if "Assign the requested source actions" in prompt:
                return json.dumps(section_map)
            if "Write only these timeline groups" in prompt:
                section_schemas.append(kwargs.get("json_schema"))
                return json.dumps(self._section_rows_from_prompt(
                    prompt, wrong_m2_actor=wrong_m2_actor,
                ))
            # Focused whole-song map repair fails, forcing the long-form
            # sectioned recovery path.
            return json.dumps({"M1": 10, "M2": 3})

        generate.section_schemas = section_schemas
        return generate

    def test_failed_whole_song_map_repair_uses_validated_section_fallback(self):
        generate = self._section_fallback_writer(section_map={"M1": 2, "M2": 9})
        planner, clips = self._long_event_planner(generate)
        published = []
        planner._planning_checkpoint_callback = published.append

        result = planner._plan_music_arc(
            clips, "Maya opens the red door. Maya hands the lantern to Leo.",
        )

        self.assertEqual(len(result), 12)
        self.assertEqual(
            [row["source_event_ids"] for row in result],
            [[], [], ["M1"], [], [], [], [], [], [], ["M2"], [], []],
        )
        self.assertEqual(result[2]["visual_beat"], "Maya opens the red door.")
        self.assertEqual(result[9]["visual_beat"], "Maya hands the lantern to Leo.")
        checkpoint = planner._planning_resume_checkpoint
        self.assertEqual(checkpoint["music_arc_section_event_map"], {"M1": 2, "M2": 9})
        self.assertEqual(checkpoint["music_creative_arc"], result)
        self.assertNotIn("music_creative_outline_draft", checkpoint)
        self.assertEqual(checkpoint["music_creative_outline_sections"]["0"]["count"], 8)
        self.assertEqual(checkpoint["music_creative_outline_sections"]["8"]["count"], 4)
        self.assertTrue(published)
        section_schema = generate.section_schemas[0]
        self.assertEqual((section_schema["minItems"], section_schema["maxItems"]), (8, 8))
        self.assertIn("source_event_ids", section_schema["items"]["required"])
        self.assertEqual(
            section_schema["items"]["properties"]["source_event_ids"]["items"]["enum"],
            ["M1", "M2"],
        )
        tail_schema = generate.section_schemas[1]
        self.assertEqual((tail_schema["minItems"], tail_schema["maxItems"]), (4, 4))

    def test_section_fallback_preserves_event_order_in_longer_plans(self):
        for count in (20, 34):
            with self.subTest(clip_count=count):
                mapping = {"M1": 2, "M2": count - 2}
                writer = self._section_fallback_writer(section_map=mapping, clip_count=count)
                planner, clips = self._long_event_planner(writer, clip_count=count)

                result = planner._plan_music_arc(
                    clips, "Maya opens the red door. Maya hands the lantern to Leo.",
                )

                self.assertEqual([row["clip_index"] for row in result], list(range(count)))
                self.assertEqual({event: row["clip_index"] for row in result for event in row["source_event_ids"]}, mapping)
                sections = planner._planning_resume_checkpoint["music_creative_outline_sections"]
                self.assertEqual(sum(section["count"] for section in sections.values()), count)

    def test_section_fallback_rejects_invalid_event_order_without_publishing_arc(self):
        planner, clips = self._long_event_planner(
            self._section_fallback_writer(section_map={"M1": 9, "M2": 2}),
        )

        with self.assertRaisesRegex(RuntimeError, "could not assign every source action in order"):
            planner._plan_music_arc(
                clips, "Maya opens the red door. Maya hands the lantern to Leo.",
            )

        checkpoint = planner._planning_resume_checkpoint
        self.assertNotIn("music_creative_arc", checkpoint)
        self.assertIn("music_creative_outline_draft", checkpoint)
        self.assertNotIn("music_creative_outline_sections", checkpoint)

    def test_section_fallback_rejects_wrong_actor_and_keeps_accepted_batch_checkpoint(self):
        planner, clips = self._long_event_planner(
            self._section_fallback_writer(
                section_map={"M1": 2, "M2": 9}, wrong_m2_actor=True,
            ),
        )

        with self.assertRaisesRegex(RuntimeError, "could not produce usable shot plans"):
            planner._plan_music_arc(
                clips, "Maya opens the red door. Maya hands the lantern to Leo.",
            )

        checkpoint = planner._planning_resume_checkpoint
        sections = checkpoint["music_creative_outline_sections"]
        self.assertEqual(sections["0"]["count"], 8)
        self.assertEqual(sections["8"]["count"], 1)
        self.assertEqual(checkpoint["music_arc_section_event_map"], {"M1": 2, "M2": 9})
        self.assertNotIn("music_creative_arc", checkpoint)

        retry = self._section_fallback_writer(section_map={"M1": 2, "M2": 9})
        planner._generate = retry
        completed = planner._plan_music_arc(
            clips, "Maya opens the red door. Maya hands the lantern to Leo.",
        )
        self.assertEqual(completed[2]["source_event_ids"], ["M1"])
        self.assertEqual(completed[9]["source_event_ids"], ["M2"])
        self.assertEqual([schema["maxItems"] for schema in retry.section_schemas], [3])


if __name__ == "__main__":
    unittest.main()
