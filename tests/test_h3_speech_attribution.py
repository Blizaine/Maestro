"""Synthetic H3 speech attribution, independent of media and model loading."""
from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from models.minimax_h3.speakers import (
    _resolve_ref2va_dialogue_owner_name,
    _resolve_ref2va_dialogue_speaker,
    is_h3_spoken_quote,
    resolve_ref2va_dialogue_owners,
)


class SpeechAttributionTests(unittest.TestCase):
    def test_delivery_verbs_and_visible_text(self):
        for cue in (
            "screams", "screamed", "is screaming", "is shouting", "is yelling",
            "is whispering", "holds a poster reading",
        ):
            line = f'A guard {cue}, "Stop!"'
            self.assertEqual(
                is_h3_spoken_quote(line, re.search(r'".*?"', line)),
                "poster" not in cue,
                cue,
            )

    def test_listener_does_not_become_speaker(self):
        for marker in (1, 2):
            text = (
                f"<Subject 2> (Vera) turns toward <Subject 1> (Nora), and she says "
                f"<Subject {marker}> (S1) <d>[English] Welcome.</d>"
            )
            args = text, text.index("<d>"), len(text)
            self.assertEqual(_resolve_ref2va_dialogue_owner_name(*args), "Vera")
            self.assertEqual(
                _resolve_ref2va_dialogue_speaker(*args, {"vera": 2, "nora": 1}, {1, 2}),
                marker,
            )

    def test_compiler_still_rejects_wrong_explicit_owner(self):
        from models.minimax_h3.ref2va import _validate_ref2va_named_subject_cues
        from models.minimax_h3.speakers import H3SpeakerBindingError

        text = (
            "Vera looks toward <Subject 1> (Nora) and says <Subject 2> (S1) "
            "<d>[English] Go.</d>"
        )
        aliases = {"vera": 2, "nora": 1}
        _validate_ref2va_named_subject_cues(text, aliases, 2)
        with self.assertRaises(H3SpeakerBindingError):
            _validate_ref2va_named_subject_cues(
                text.replace("Subject 2", "Subject 1"), aliases, 2,
            )

    def test_named_and_bare_cues_count_one_bound_speaker(self):
        from models.minimax_h3.reference_handoff import compile_ref2va_prompt_handoff

        refs = [
            {
                "type": "image", "role": name, "library_character_id": name.lower(),
                "path": name + ".png",
            }
            for name in ("Vera", "Nora")
        ]
        text = (
            "Vera looks toward <Subject 2> (Nora) and says <Subject 1> (S1) "
            "<d>[English] Wait!</d> Then <Subject 1> (S1) "
            "<d>[English] Listen.</d>"
        )
        trace = compile_ref2va_prompt_handoff(text, refs, duration_seconds=8)["trace"]
        self.assertEqual(len(trace["speaker_bindings"]), 1)
        self.assertEqual(
            [row["subject"] for row in trace["dialogue_bindings"]],
            ["Subject 1"] * 2,
        )

    def test_only_listener_named(self):
        text = (
            "<Subject 2> looks at Nora and says <Subject 2> (S1) "
            "<d>[English] Wait.</d>"
        )
        args = text, text.index("<d>"), len(text)
        self.assertFalse(_resolve_ref2va_dialogue_owner_name(*args))
        self.assertEqual(
            _resolve_ref2va_dialogue_speaker(*args, {"nora": 1}, {1, 2}), 2,
        )

    def test_direct_recipient_verbs_are_recognized_as_speech(self):
        for verb in ("asks", "tells", "informs", "warns", "reminds", "advises", "instructs", "urges"):
            with self.subTest(verb=verb):
                text = f"Alex {verb} Sam a question and then says <d>Wait.</d>"
                match = re.search(r"<d(?:\s+[^>]*)?>(.*?)</d>", text, re.IGNORECASE | re.DOTALL)
                self.assertIsNotNone(match)
                self.assertEqual(
                    resolve_ref2va_dialogue_owners(
                        text, [(match.start(), match.end(), match.group(1))],
                        {"alex": 1, "sam": 2}, {1, 2},
                    ),
                    [(1, "Alex")],
                )


if __name__ == "__main__":
    unittest.main()
