"""ACE Flash's native request and simultaneous audio preview contract."""

import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))

from models.TTS import ace_music_flash_handler as ace
from services.generation_preview import LiveAudioPreviewCache


def test_song_options_keep_the_lyrics_verbatim_and_normalize_instrumental():
    lyrics = "[Verse]\nOne line\n\n[Outro]\nLast line"
    assert ace.song_options("Jazz", lyrics, 600, 42) == {
        "caption": "Jazz", "lyrics": lyrics, "duration": 600, "seed": 42, "streaming": True,
    }
    assert ace.song_options("Jazz", "[Instrumental]", None, -1)["lyrics"] == ""
    assert ace.song_options("Jazz", "", None, -1)["duration"] == 60


@pytest.mark.parametrize(
    ("style", "lyrics", "duration", "message"),
    [
        ("", "Sing this", 24, "Music Caption"),
        ("Jazz", "x" * 4094, 24, "4,096"),
        ("Jazz", "", 601, "between 5 seconds and 10 minutes"),
        ("Jazz", "", float("nan"), "between 5 seconds and 10 minutes"),
    ],
)
def test_song_options_reject_invalid_inputs(style, lyrics, duration, message):
    with pytest.raises(ValueError, match=message):
        ace.song_options(style, lyrics, duration, 0)


def test_live_audio_cache_requires_contiguous_same_revision_frames():
    cache = LiveAudioPreviewCache()
    job = {"id": "song", "status": "running"}
    frame_a, frame_b = b"12345678", b"87654321"
    try:
        cache.append("song", 1, frame_b)
        assert cache.fields(job)["audio_preview"] is None
        cache.append("song", 0, frame_a)
        cache.append("song", 0, frame_b)
        cache.append("song", 1, frame_b)
        preview = cache.fields(job)["audio_preview"]
        assert preview["frames"] == 2
        assert cache.read("song", preview["revision"], 0, 2) == frame_a + frame_b
        assert cache.read("other", preview["revision"], 0, 2) is None
        assert cache.read("song", preview["revision"], 0, 3) is None
        assert cache.fields({**job, "cancel_requested": True})["audio_preview"] is None
        cache.clear("song")
        cache.append("song", 0, frame_b)
        assert cache.read("song", preview["revision"], 0, 1) is None
    finally:
        cache.clear("song")


def test_renderer_streams_then_stops_and_keeps_partial_audio(monkeypatch):
    base = "http://127.0.0.1:23765"
    song = f"{base}/api/sessions/{'a' * 32}"
    emitted = []

    def response(json_data=None, content=b""):
        result = MagicMock(ok=True, content=content)
        result.__enter__.return_value = result
        result.json.return_value = json_data
        return result

    client = MagicMock()
    client.request.side_effect = [
        response({"id": "a" * 32}),
        response({"status": "running", "events": [
            {"seq": 1, "event": "metadata"},
            {"seq": 2, "event": "audio", "end": 2},
        ]}),
        response(content=b"abcdefgh" * 2),
        response(),
        response({"status": "stopped", "events": []}),
        response(),
    ]
    monkeypatch.setattr(ace.time, "sleep", lambda _: None)
    monkeypatch.setattr(ace, "_read_track", lambda *_: "saved waveform")
    result = ace.AceMusicFlashPipeline()._render(
        client, base, ace.song_options("Jazz", "", 60, 3), lambda _: None,
        lambda start, chunk: emitted.append((start, chunk)), lambda: True,
    )

    assert result == "saved waveform"
    assert emitted == [(0, b"abcdefgh" * 2)]
    requests = client.request.call_args_list
    assert requests[2].kwargs["params"] == {"start": 0, "end": 2, "mix": "preview"}
    assert requests[3].args == ("POST", f"{song}/stop")
    assert requests[4].kwargs["params"]["since"] == 2
    assert requests[5].args == ("GET", f"{song}/wav")
