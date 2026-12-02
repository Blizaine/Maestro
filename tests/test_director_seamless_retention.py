"""Retained H3 seamless frame slices stay exact and rejoinable."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

_HERE = Path(__file__).resolve().parent
_APP_DIR = _HERE.parent / "app"
if str(_APP_DIR) not in sys.path:
    sys.path.insert(0, str(_APP_DIR))

from services import director_pipeline as pipeline  # noqa: E402
import test_director_cancellation as fixture_module  # noqa: E402


class TestDirectorSeamlessRetention(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture_module.TestDirectorCancellation(methodName="runTest")
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.directory = self.fixture.temp_dir.name

    def test_planned_music_frames_define_non_overlapping_shot_spans(self):
        planned = [
            {
                "music_timing_version": 1,
                "start": 2.0,
                "end": 3.25,
                "duration_sec": 1.25,
                "output_frames": 30,
            },
            {
                "music_timing_version": 1,
                "start": 3.25,
                "end": 4.75,
                "duration_sec": 1.5,
                "output_frames": 36,
            },
        ]

        spans = pipeline._director_h3_seamless_clip_spans(planned, 24)

        self.assertEqual(
            [(item["start_frame"], item["end_frame"], item["frame_count"])
             for item in spans],
            [(0, 30, 30), (30, 66, 36)],
        )
        self.assertEqual(pipeline._director_h3_seamless_clip_spans(
            [{**planned[0], "output_frames": 29}, planned[1]], 24,
        ), [])

    def test_config_only_enables_h3_frames_not_omni_or_other_models(self):
        frames = {
            "architecture": "minimax_h3_ref2va",
            "director_video_strategy": pipeline.BOUNDED_START_END,
            "sliding_window": True,
            "custom_frames_injection": True,
            "video_continuation": True,
            "fps": 24,
        }
        omni = {**frames, "director_video_strategy": pipeline.OMNI_REFERENCE}
        pipeline._wgp.get_model_def = lambda model: {
            "h3_frames": frames,
            "h3_omni": omni,
            "other": {**frames, "architecture": "other_video"},
        }[model]

        self.assertEqual(
            pipeline._director_h3_frames_seamless_config({
                "seamless": True, "video_model": "h3_frames",
            }),
            {"video_model": "h3_frames", "fps": 24.0},
        )
        self.assertIsNone(pipeline._director_h3_frames_seamless_config({
            "seamless": True, "video_model": "h3_omni",
        }))
        self.assertIsNone(pipeline._director_h3_frames_seamless_config({
            "seamless": True, "video_model": "other",
        }))

    def test_retention_extracts_and_records_exact_frame_ranges(self):
        source = self.fixture._write_media("master.mp4", b"master")
        planned = [
            {"duration_sec": 1.0},
            {"duration_sec": 1.5},
        ]
        commands = []

        def fake_run(command, **_kwargs):
            commands.append(command)
            if command[0] == "ffprobe":
                filename = command[-1]
                frames = (
                    60 if filename == source
                    else 24 if "_clip_01_" in filename
                    else 36
                )
                return SimpleNamespace(
                    returncode=0,
                    stdout=json.dumps({"streams": [
                        {
                            "codec_type": "video",
                            "nb_read_frames": str(frames),
                            "avg_frame_rate": "24/1",
                            "r_frame_rate": "24/1",
                        },
                        {"codec_type": "audio"},
                    ]}),
                    stderr="",
                )
            for output_path in command:
                if isinstance(output_path, str) and output_path.endswith(".part.mp4"):
                    Path(output_path).write_bytes(b"clip")
            return SimpleNamespace(returncode=0, stderr="")

        with (
            patch.object(pipeline, "_director_media_tools", return_value=("ffmpeg", "ffprobe")),
            patch.object(pipeline.subprocess, "run", side_effect=fake_run),
        ):
            filenames, spans = pipeline._retain_h3_seamless_clip_assets(
                pid="seamless-test",
                source_filename="master.mp4",
                planned_clips=planned,
                fps=24,
                out_dir=self.directory,
            )

        self.assertEqual(len(filenames), 2)
        self.assertEqual(
            [(item["start_frame"], item["end_frame"]) for item in spans],
            [(0, 24), (24, 60)],
        )
        self.assertTrue(all(os.path.isfile(os.path.join(self.directory, name)) for name in filenames))
        ffmpeg_commands = [command for command in commands if command[0] == "ffmpeg"]
        self.assertEqual(len(ffmpeg_commands), 1)
        filter_graph = ffmpeg_commands[0][ffmpeg_commands[0].index("-filter_complex") + 1]
        self.assertIn("trim=start_frame=0:end_frame=24", filter_graph)
        self.assertIn("trim=start_frame=24:end_frame=60", filter_graph)
        self.assertIn("atrim=start=0.000000000000:duration=1.000000000000", filter_graph)
        self.assertEqual(ffmpeg_commands[0][ffmpeg_commands[0].index("-c:a") + 1], "aac")

        sidecar = Path(self.directory, os.path.splitext(filenames[0])[0] + ".meta.json")
        metadata = json.loads(sidecar.read_text(encoding="utf-8"))
        self.assertEqual(metadata["director_artifact_kind"], "clip")
        self.assertEqual(metadata["director_clip_index"], 0)
        self.assertEqual(metadata["director_source_start_frame"], 0)
        self.assertEqual(metadata["director_source_end_frame"], 24)

    def test_retention_skips_master_when_frame_count_does_not_match_plan(self):
        source = self.fixture._write_media("short-master.mp4", b"master")
        probe = SimpleNamespace(
            returncode=0,
            stdout=json.dumps({"streams": [{
                "codec_type": "video",
                "nb_read_frames": "59",
                "avg_frame_rate": "24/1",
                "r_frame_rate": "24/1",
            }]}),
            stderr="",
        )
        with (
            patch.object(pipeline, "_director_media_tools", return_value=("ffmpeg", "ffprobe")),
            patch.object(pipeline.subprocess, "run", return_value=probe) as run,
        ):
            with self.assertRaisesRegex(ValueError, "does not match the saved plan"):
                pipeline._retain_h3_seamless_clip_assets(
                    pid="seamless-short",
                    source_filename="short-master.mp4",
                    planned_clips=[{"duration_sec": 1.0}, {"duration_sec": 1.5}],
                    fps=24,
                    out_dir=self.directory,
                )
        self.assertEqual(run.call_count, 1)
        self.assertEqual(os.listdir(self.directory), [os.path.basename(source)])

    def test_backfill_requires_matching_seamless_span_or_recorded_retake(self):
        source_span = {
            "source_filename": "master.mp4",
            "start_frame": 0,
            "end_frame": 24,
            "frame_count": 24,
            "fps": 24.0,
            "frame_rate": "24/1",
        }
        filename = "retained-shot.mkv"
        self.fixture._write_media(filename, b"clip")
        meta = {
            "director_pipeline_id": "seamless-backfill",
            "director_artifact_kind": "clip",
            "director_clip_index": 0,
            "director_source_filename": "master.mp4",
            "director_source_start_frame": 0,
            "director_source_end_frame": 24,
            "director_source_fps": 24.0,
            "director_clip_frame_count": 24,
            "output_filename": filename,
        }
        Path(self.directory, "retained-shot.meta.json").write_text(
            json.dumps(meta), encoding="utf-8",
        )
        state = {
            "pipeline_id": "seamless-backfill",
            "status": "completed",
            "seamless": True,
            "output_files": ["master.mp4"],
            "clips": [{"video_filename": None, "video_source_span": source_span}],
        }

        recovered = pipeline._backfill_clip_video_filenames(state, self.directory)

        self.assertEqual(recovered["clips"][0]["video_filename"], filename)

        legacy = {
            **state,
            "pipeline_id": "legacy-seamless",
            "clips": [{"video_filename": None}],
        }
        self.assertIsNone(
            pipeline._backfill_clip_video_filenames(legacy, self.directory)["clips"][0]["video_filename"]
        )

        self.fixture._write_media("retake-master.mp4", b"master")
        self.fixture._write_media("replacement.mp4", b"retake")
        Path(self.directory, "replacement.meta.json").write_text(
            json.dumps({
                "director_pipeline_id": "seamless-retake-backfill",
                "director_artifact_kind": "clip",
                "director_clip_index": 1,
                "output_filename": "replacement.mp4",
            }),
            encoding="utf-8",
        )
        retake_state = {
            "pipeline_id": "seamless-retake-backfill",
            "status": "completed",
            "seamless": True,
            "output_files": ["retake-master.mp4", "replacement.mp4"],
            "clips": [
                {"video_filename": None},
                {"video_filename": None},
            ],
        }
        recovered_retake = pipeline._backfill_clip_video_filenames(
            retake_state, self.directory,
        )
        self.assertIsNone(recovered_retake["clips"][0]["video_filename"])
        self.assertEqual(
            recovered_retake["clips"][1]["video_filename"],
            "replacement.mp4",
        )

    def test_saved_seamless_spans_rejoin_with_exact_source_song_timing(self):
        pid = "seamless-rejoin"
        record = self.fixture._add_pipeline(pid, "completed")
        audio_path = self.fixture._write_media("song.wav", b"audio")
        record["params"].update({
            "pipeline_type": "music_video",
            "seamless": True,
            "audio_path": audio_path,
            "_director_shot_image_policy": "prompt_only",
            "_director_video_execution_profile": {"fps": 24.0},
        })
        record["clip_plans"] = [
            {"image_prompt": "one", "video_prompt": "one"},
            {"image_prompt": "two", "video_prompt": "two"},
        ]
        record["_planned_clips"] = [
            {
                "music_timing_version": 1,
                "start": 2.0,
                "end": 2.25,
                "duration_sec": 0.25,
                "output_frames": 6,
            },
            {
                "music_timing_version": 1,
                "start": 2.25,
                "end": 2.5,
                "duration_sec": 0.25,
                "output_frames": 6,
            },
        ]
        record["_clip_video_files"] = ["one.mkv", "two.mkv"]
        record["_clip_video_source_spans"] = [
            {
                "source_filename": "master.mp4",
                "start_frame": 0,
                "end_frame": 6,
                "frame_count": 6,
                "fps": 24.0,
                "frame_rate": "24/1",
            },
            {
                "source_filename": "master.mp4",
                "start_frame": 6,
                "end_frame": 12,
                "frame_count": 6,
                "fps": 24.0,
                "frame_rate": "24/1",
            },
        ]
        record["output_files"] = ["master.mp4"]
        for filename in ("one.mkv", "two.mkv"):
            self.fixture._write_media(filename, b"clip")
        self.assertTrue(pipeline._save_pipeline_state(pid))

        def concatenate(_clips, output_path, _audio, **_kwargs):
            Path(output_path).write_bytes(b"joined")
            return True

        pipeline._wgp.concatenate_multi_clip_videos = Mock(side_effect=concatenate)
        with patch.object(pipeline, "normalize_director_title_cards", return_value=[]):
            pipeline.rejoin_clips(self.directory, pid)

        args, kwargs = pipeline._wgp.concatenate_multi_clip_videos.call_args
        self.assertEqual([os.path.basename(path) for path in args[0]], ["one.mkv", "two.mkv"])
        self.assertEqual(args[2], audio_path)
        self.assertEqual(kwargs["audio_start_sec"], 2.0)
        self.assertAlmostEqual(kwargs["video_duration_sec"], 0.5)
        self.assertAlmostEqual(kwargs["max_audio_pad_sec"], 1 / 24)
        saved = pipeline.load_pipeline_state(self.directory, pid)
        self.assertEqual(saved["clips"][0]["video_source_span"]["end_frame"], 6)


if __name__ == "__main__":
    unittest.main()
