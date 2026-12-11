"""Director Music Video forwards Auto and explicit singer counts to diarization."""

from pathlib import Path
from types import SimpleNamespace
import subprocess
import sys
from unittest.mock import Mock

import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from services import audio_analysis


@pytest.mark.parametrize(("value", "expected"), [(None, None), (1, 1), (2, 2), (6, 6)])
def test_singer_count_accepts_auto_and_supported_whole_numbers(value, expected):
    assert audio_analysis.validate_expected_singers(value) == expected


@pytest.mark.parametrize("value", [True, False, 0, 7, 2.5, "2", []])
def test_singer_count_rejects_invalid_options(value):
    with pytest.raises(ValueError, match="Singer count"):
        audio_analysis.validate_expected_singers(value)


@pytest.mark.parametrize(
    ("expected_singers", "constraints"),
    [(None, {"min_speakers": 1, "max_speakers": 3}), (2, {"num_speakers": 2})],
)
def test_diarization_uses_selected_count_and_keeps_separate_singer_labels(monkeypatch, expected_singers, constraints):
    import pandas  # noqa: F401
    import torch  # noqa: F401

    annotation = Mock()
    annotation.itertracks.return_value = [
        (SimpleNamespace(start=0.0, end=3.0), "track1", "SPEAKER_00"),
        (SimpleNamespace(start=4.0, end=7.0), "track2", "SPEAKER_01"),
    ]
    pipe = Mock(return_value=annotation)
    load_diarizer = Mock(return_value=pipe)
    monkeypatch.setattr(audio_analysis, "get_diarizer_pipeline", load_diarizer)
    monkeypatch.setattr(subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout=b"\x00\x00" * 16))
    lyrics = [
        audio_analysis.LyricSegment(0.5, 2.5, "Opening line"),
        audio_analysis.LyricSegment(4.5, 6.5, "Closing line"),
    ]

    result = audio_analysis._diarize("song.wav", lyrics, expected_singers=expected_singers)

    load_diarizer.assert_called_once_with(profile="music")
    assert pipe.call_args.kwargs == constraints
    assert [line.speaker for line in result] == ["SPEAKER_00", "SPEAKER_01"]
