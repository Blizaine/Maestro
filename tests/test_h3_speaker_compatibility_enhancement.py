"""Legacy H3 speaker ownership agrees in enhancement and final generation."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from models.minimax_h3.ref2va import ensure_ref2va_prompt_relationships
from models.minimax_h3.speakers import H3SpeakerBindingError
from services import llm_service


REFERENCES = [
    {"type": "image", "path": "alex.png", "role": "Alex", "library_character_id": "alex"},
    {"type": "image", "path": "sam.png", "role": "Sam", "library_character_id": "sam"},
    {"type": "audio", "path": "alex.wav", "role": "Alex", "audio_intent": "voice", "library_character_id": "alex"},
    {"type": "audio", "path": "sam.wav", "role": "Sam", "audio_intent": "voice", "library_character_id": "sam"},
]
INVENTORY = '\n'.join((
    'Saved character "Alex" is exactly <Subject 1>: <Picture 1> and <Audio 1> all define this one stable character.',
    'Saved character "Sam" is exactly <Subject 2>: <Picture 2> and <Audio 2> all define this one stable character.',
))
WORDS = ["C'est super, j'adore.", "Merci beaucoup.", "On recommence ?"]

SHORT_NAME_REFERENCES = [
    {"type": "image", "path": "steve_jobs.png", "role": "Steve Jobs", "library_character_id": "steve_jobs"},
    {"type": "audio", "path": "steve_jobs.wav", "role": "Steve Jobs", "audio_intent": "voice", "library_character_id": "steve_jobs"},
    {"type": "image", "path": "jensen.png", "role": "Jensen", "library_character_id": "jensen"},
]
SHORT_NAME_INVENTORY = '\n'.join((
    '<Subject 1> is Steve Jobs from <Picture 1>, preserving the saved visual identity.',
    '<Picture 1>: saved character identity for Steve Jobs.',
    '<Audio 1> is the voice-timbre reference for <Subject 1> (S1), preserving Steve Jobs’s saved voice.',
    '<Subject 2> is Jensen from <Picture 2>, preserving the image identity.',
    '<Picture 2>: image reference for Jensen.',
    '<Subject 3> is the environment and location for the stage.',
    '<Subject 4> is the visual treatment.',
))
SHORT_NAME_SOURCE = '\n'.join((
    'summary: Steve Jobs presents a new phone beside Jensen.',
    'detailed_description: Steve Jobs walks onstage.',
    'Steve continues walking past a display that reads “iJensen.”',
    'Steve says “and one more thing.”',
    'Steve continues “I’d like to present the iJensen.”',
    'Steve then says “the future is now.”',
    'Jensen says “chips.”',
    'Nia, the stagehand, says “The display is ready.”',
))

COLLIDING_STEVE_INVENTORY = '\n'.join((
    'Saved character "Steve Jobs" is exactly <Subject 1>: <Picture 1> and <Audio 1> all define this one stable character.',
    'Saved character "Steve Wozniak" is exactly <Subject 2>: <Picture 2> and <Audio 2> all define this one stable character.',
))


def legacy_prompt(*, outside_language=False, first_marker=1, second_marker=2):
    def line(words):
        return f'[French] <d>{words}</d>' if outside_language else f'<d>[French] {words}</d>'
    return '\n'.join((
        f'subject_definitions: <Subject 1> (S{second_marker}) is Alex from <Picture 1>. '
        f'<Subject 2> (S{first_marker}) is Sam from <Picture 2>. '
        f'<Audio 1> is the voice-timbre reference for <Subject 1> (S{second_marker}). '
        f'<Audio 2> is the voice-timbre reference for <Subject 2> (S{first_marker}).',
        'summary: [reference generation] Two friends talk at a table.',
        'retention_analysis: Preserve both visual identities and their paired voice timbres.',
        f'detailed_description: [Shot 1] (S{first_marker}) says: {line(WORDS[0])}\n'
        f'[Shot 2] At 00:03.000, (S{second_marker}) replies: {line(WORDS[1])}\n'
        f'[Shot 3] At 00:06.000, (S{first_marker}) asks: {line(WORDS[2])}',
        'overall_soundscape: Quiet room ambience.',
        'non_diegetic_music: N/A',
    ))


class EnhancementSpeakerCompatibilityTests(unittest.TestCase):
    def assert_owners(self, source, expected):
        entries = llm_service._extract_h3_source_dialogue_entries(source, INVENTORY)
        self.assertEqual([(entry.get('subject_id'), entry['speaker_id']) for entry in entries], expected)
        return entries

    def test_french_legacy_declarations_match_generation_and_keep_exact_words(self):
        for outside in (False, True):
            with self.subTest(outside_language=outside):
                source = legacy_prompt(outside_language=outside)
                entries = self.assert_owners(source, [(2, 1), (1, 2), (2, 1)])
                self.assertEqual([entry['words'] for entry in entries], WORDS)
                self.assertEqual([entry['language'] for entry in entries], ['French'] * 3)
                compiled = ensure_ref2va_prompt_relationships(source, REFERENCES)
                self.assert_owners(compiled, [(2, 1), (1, 2), (2, 1)])
                for words in WORDS:
                    self.assertEqual(compiled.count(words), 1)

    def test_sparse_input_ids_are_canonicalized_by_vocal_event_order(self):
        source = legacy_prompt(first_marker=4, second_marker=9)
        self.assert_owners(source, [(2, 1), (1, 2), (2, 1)])
        compiled = ensure_ref2va_prompt_relationships(source, REFERENCES)
        self.assert_owners(compiled, [(2, 1), (1, 2), (2, 1)])

    def test_enhancement_and_generation_follow_permuted_audio_associations(self):
        source = legacy_prompt().replace('<Audio 1>', '<Audio TEMP>').replace(
            '<Audio 2>', '<Audio 1>',
        ).replace('<Audio TEMP>', '<Audio 2>')
        inventory = INVENTORY.replace('<Audio 1>', '<Audio TEMP>').replace(
            '<Audio 2>', '<Audio 1>',
        ).replace('<Audio TEMP>', '<Audio 2>')
        references = [*REFERENCES[:2], REFERENCES[3], REFERENCES[2]]
        result = llm_service._canonicalize_h3_ref2va_reference_fields(source, inventory, source)
        result = llm_service._canonicalize_h3_ref2va_dialogue_speakers(result, source, inventory)
        self.assertTrue(llm_service._h3_ref2va_dialogue_binding_contract_satisfied(source, result, inventory))
        compiled = ensure_ref2va_prompt_relationships(result, references)
        self.assert_owners(compiled, [(2, 1), (1, 2), (2, 1)])
        self.assertRegex(compiled, r'<Subject 2>\s+\(S1\)[^<]*<Audio 1>')
        self.assertRegex(compiled, r'<Subject 1>\s+\(S2\)[^<]*<Audio 2>')

    def test_known_speaker_survives_later_shot_without_repeating_the_name(self):
        source = (
            'detailed_description: [Shot 1] Sam (S1) says <d>[French] Bonjour.</d>\n'
            '[Shot 2] At 00:02.000, (S1) says <d>[French] Encore une fois.</d>'
        )
        self.assert_owners(source, [(2, 1), (2, 1)])
        self.assert_owners(ensure_ref2va_prompt_relationships(source, REFERENCES), [(2, 1), (2, 1)])

    def test_relative_clause_keeps_the_named_speaker_in_enhancement_and_generation(self):
        for speaker, subject in (("Sam", 2), ("Jordan", None)):
            with self.subTest(speaker=speaker):
                source = (
                    f"detailed_description: Alex walks up to {speaker}, who softly replies, "
                    "<d>[English] I am ready.</d>"
                )
                self.assert_owners(source, [(subject, 1)])
                compiled = ensure_ref2va_prompt_relationships(source, REFERENCES)
                self.assert_owners(compiled, [(subject, 1)])

    def test_known_guest_marker_never_inherits_a_saved_portrait_or_voice(self):
        source = (
            'detailed_description: Jordan (S1) says <d>[French] Bonjour.</d>\n'
            '[Shot 2] (S1) says <d>[French] Encore une fois.</d> '
            'Alex (S2) replies <d>[French] Oui.</d>'
        )
        self.assert_owners(source, [(None, 1), (None, 1), (1, 2)])
        compiled = ensure_ref2va_prompt_relationships(source, REFERENCES)
        self.assert_owners(compiled, [(None, 1), (None, 1), (1, 2)])
        guest_lines = compiled.split('detailed_description:', 1)[1].split('Alex', 1)[0]
        self.assertNotIn('<Subject', guest_lines)
        self.assertNotIn('<Audio', guest_lines)

    def test_unique_short_name_continuation_and_prop_quote_keep_saved_voice_at_handoff(self):
        entries = llm_service._extract_h3_source_dialogue_entries(
            SHORT_NAME_SOURCE, SHORT_NAME_INVENTORY,
        )
        self.assertEqual(
            [(entry.get('subject_id'), entry['speaker_id'], entry['words']) for entry in entries],
            [
                (1, 1, 'and one more thing.'),
                (1, 1, 'I’d like to present the iJensen.'),
                (1, 1, 'the future is now.'),
                (2, 2, 'chips.'),
                (None, 3, 'The display is ready.'),
            ],
        )
        self.assertNotIn(3, [entry.get('subject_id') for entry in entries])
        self.assertNotIn(4, [entry.get('subject_id') for entry in entries])

        draft = '\n'.join((
            'subject_definitions: temporary definitions',
            'summary: Steve Jobs unveils a new phone.',
            'retention_analysis: Preserve Steve Jobs and Jensen.',
            'detailed_description: Steve says <d>[English] and one more thing.</d>',
            "Steve continues <d>[English] I'd like to present the iJensen</d>",
            'Steve then says <d>[English] the future is now.</d>',
            'Jensen says <d>[English] chips.</d>',
            'Nia says <d>[English] The display is ready.</d>',
            'overall_soundscape: Quiet auditorium.',
            'non_diegetic_music: N/A',
        ))
        handed_off = llm_service._canonicalize_h3_ref2va_reference_fields(
            draft, SHORT_NAME_INVENTORY, SHORT_NAME_SOURCE,
        )
        handed_off = llm_service._canonicalize_h3_ref2va_dialogue_speakers(
            handed_off, SHORT_NAME_SOURCE, SHORT_NAME_INVENTORY,
        )
        self.assertTrue(llm_service._h3_ref2va_dialogue_binding_contract_satisfied(
            SHORT_NAME_SOURCE, handed_off, SHORT_NAME_INVENTORY,
        ))
        self.assertIn('<d>[English] I’d like to present the iJensen.</d>', handed_off)

        compiled = ensure_ref2va_prompt_relationships(handed_off, SHORT_NAME_REFERENCES)
        compiled_entries = llm_service._extract_h3_source_dialogue_entries(
            compiled, SHORT_NAME_INVENTORY,
        )
        self.assertEqual(
            [(entry.get('subject_id'), entry['speaker_id']) for entry in compiled_entries],
            [(1, 1), (1, 1), (1, 1), (2, 2), (None, 3)],
        )
        self.assertRegex(compiled, r'<Subject 1>\s+\(S1\)[^<]*<Audio 1>')
        detail = compiled.split('detailed_description:', 1)[1].split('overall_soundscape:', 1)[0]
        guest_line = detail.split('Nia', 1)[1].split('</d>', 1)[0]
        self.assertNotIn('<Subject', guest_line)
        self.assertNotIn('<Audio', guest_line)

    def test_same_first_name_needs_full_name_or_subject_cue(self):
        ambiguous = 'detailed_description: Steve says “We are ready.”'
        with self.assertRaises(H3SpeakerBindingError):
            llm_service._extract_h3_source_dialogue_entries(
                ambiguous, COLLIDING_STEVE_INVENTORY,
            )

        disambiguated = '\n'.join((
            'detailed_description: Steve Jobs says “I am first.”',
            'Steve Wozniak says “I am second.”',
            '<Subject 1> says “First again.”',
            '<Subject 2> says “Second again.”',
        ))
        entries = llm_service._extract_h3_source_dialogue_entries(
            disambiguated, COLLIDING_STEVE_INVENTORY,
        )
        self.assertEqual(
            [(entry.get('subject_id'), entry['speaker_id']) for entry in entries],
            [(1, 1), (2, 2), (1, 1), (2, 2)],
        )

    def test_binding_contract_rejects_an_exact_line_given_to_the_other_subject(self):
        source = 'detailed_description: Steve Jobs says “Welcome to the launch.”'
        wrong_owner = '\n'.join((
            'subject_definitions: <Subject 1> (S1) is Steve Jobs. <Subject 2> (S2) is Jensen.',
            'summary: A product launch.',
            'retention_analysis: Keep both people distinct.',
            'detailed_description: Jensen says <Subject 2> (S1) <d>[English] Welcome to the launch.</d>',
        ))
        self.assertFalse(llm_service._h3_ref2va_dialogue_binding_contract_satisfied(
            source, wrong_owner, SHORT_NAME_INVENTORY,
        ))

    def test_listener_reaction_cannot_reassign_preceding_dialogue_at_handoff(self):
        source = '\n'.join((
            'subject_definitions: <Subject 1> (S1) is Steve Jobs from <Picture 1>. '
            '<Subject 2> (S2) is Jensen from <Picture 2>. '
            '<Audio 1> is the voice-timbre reference for <Subject 1> (S1).',
            'summary: A product launch.',
            'retention_analysis: Keep both characters distinct.',
            'detailed_description: Steve turns toward Jensen and says, '
            '<Subject 1> (S1) says in the voice referenced from <Audio 1>, '
            '<d>[English] Introduce yourself.</d> '
            'Jensen responds with a stiff wave, his elbow raised higher than his shoulder. '
            '<Subject 2> (S2) says <d>[English] Chips.</d>',
        ))
        compiled = ensure_ref2va_prompt_relationships(source, SHORT_NAME_REFERENCES)
        entries = llm_service._extract_h3_source_dialogue_entries(compiled, SHORT_NAME_INVENTORY)
        self.assertEqual(
            [(entry['subject_id'], entry['words']) for entry in entries],
            [(1, 'Introduce yourself.'), (2, 'Chips.')],
        )
        self.assertRegex(compiled, r'<Subject 1>\s+\(S1\)[^<]*<Audio 1>')

    def test_shot_labels_and_other_production_headers_are_not_guest_speakers(self):
        for heading in ('[Shot 2]', 'Shot 2:', '[Scene 3]', 'Camera:'):
            with self.subTest(heading=heading):
                source = f'detailed_description: {heading} (S1) says <d>[French] Bonjour.</d>'
                with self.assertRaises(H3SpeakerBindingError):
                    llm_service._extract_h3_source_dialogue_entries(source, INVENTORY)
                # Without attached identities, free-form enhancement can still
                # retain an event marker, but never invent a guest named Shot.
                entries = llm_service._extract_h3_source_dialogue_entries(source)
                self.assertEqual(len(entries), 1)
                self.assertNotIn(entries[0].get('speaker'), ('Shot', 'Shot 2', 'Scene', 'Camera'))

    def test_ambiguous_and_conflicting_declarations_still_require_ownership(self):
        ambiguous = 'detailed_description: (S1) says <d>[French] Bonjour.</d>'
        conflicting = (
            'subject_definitions: <Subject 1> (S1) is Alex. <Subject 2> (S1) is Sam.\n'
            'summary: Two friends.\ndetailed_description: (S1) says <d>[French] Bonjour.</d>'
        )
        for source in (ambiguous, conflicting):
            with self.subTest(source=source), self.assertRaises(H3SpeakerBindingError):
                llm_service._extract_h3_source_dialogue_entries(source, INVENTORY)

    def test_bindings_do_not_leak_between_enhancement_requests(self):
        self.assert_owners('Sam (S1) says <d>[French] Bonjour.</d>', [(2, 1)])
        with self.assertRaises(H3SpeakerBindingError):
            llm_service._extract_h3_source_dialogue_entries(
                'detailed_description: (S1) says <d>[French] Encore.</d>', INVENTORY,
            )

    def test_complete_first_pass_survives_a_partial_replay(self):
        source = legacy_prompt().replace('[Shot 2] ', '').replace('[Shot 3] ', '')
        authored = source.replace('Two friends talk at a table.', 'Two friends talk over tea.')
        prefix = authored.split(WORDS[1], 1)[0]
        replayed_output = f'{authored}\n\n{prefix}'
        different_draft = prefix.replace('over tea', 'in the garden')
        self.assertEqual(
            llm_service._discard_repeated_h3_ref2va_draft(f'{authored}\n\n{different_draft}'),
            f'{authored}\n\n{different_draft}',
        )
        with patch.object(llm_service, 'generate', side_effect=[replayed_output]) as writer:
            result = llm_service.enhance_prompt(
                source, mode='video', model_type='minimax_h3_ref2va_fused_turbo',
                reference_context=INVENTORY, duration_seconds=14, window_count=1,
                planning_style='faithful',
            )
        self.assertEqual(writer.call_count, 1)
        self.assertIn('over tea', result)
        self.assertTrue(llm_service._has_complete_h3_ref2va_structure(result))
        self.assert_owners(result, [(2, 1), (1, 2), (2, 1)])

    def test_full_enhancement_flow_compiles_legacy_prompts_for_each_h3_reference_model(self):
        source = legacy_prompt()
        for model in ('minimax_h3_ref2va', 'minimax_h3_ref2va_full', 'minimax_h3_ref2va_fused_turbo'):
            with self.subTest(model=model), patch.object(
                llm_service, 'generate', return_value=source,
            ) as writer, patch(
                'services.enhance_guides.get_enhance_guide', return_value='Write a six-field H3 reference prompt.',
            ), patch(
                'services.studio_enhancement.fidelity_retry_limit', return_value=0,
            ):
                result = llm_service.enhance_prompt(
                    source, mode='video', model_type=model, reference_context=INVENTORY,
                    duration_seconds=14, planning_style='faithful',
                )
                self.assertEqual(writer.call_count, 1)
                self.assert_owners(result, [(2, 1), (1, 2), (2, 1)])
                self.assertTrue(llm_service._h3_ref2va_dialogue_binding_contract_satisfied(source, result, INVENTORY))
                compiled = ensure_ref2va_prompt_relationships(result, REFERENCES)
                self.assert_owners(compiled, [(2, 1), (1, 2), (2, 1)])
                self.assertRegex(compiled, r'<Subject 2>\s+\(S1\)[^<]*<Audio 2>')
                self.assertRegex(compiled, r'<Subject 1>\s+\(S2\)[^<]*<Audio 1>')
                for words in WORDS:
                    self.assertEqual(compiled.count(words), 1)


if __name__ == '__main__':
    unittest.main()
