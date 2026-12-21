"""CPU integration checks for Kandinsky VSR's bounded native video I/O."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
from services.video_encoding import ffmpeg_sync_args  # noqa: E402

from postprocessing.kandinsky_upscale.video import (  # noqa: E402
    VideoValidationError,
    upscale_video,
)


FFMPEG = shutil.which("ffmpeg")
FFPROBE = shutil.which("ffprobe")
pytestmark = pytest.mark.skipif(not (FFMPEG and FFPROBE), reason="FFmpeg/ffprobe are required")


def _ffprobe(path: Path, *args: str) -> dict:
    result = subprocess.run(
        [FFPROBE, "-v", "error", *args, "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def _make_video(path: Path, frames: int, fps: str, *, audio: bool = True) -> None:
    duration = frames * (float(fps.split("/")[1]) / float(fps.split("/")[0]) if "/" in fps else 1 / float(fps))
    command = [
        FFMPEG, "-v", "error", "-y",
        "-f", "lavfi", "-i", f"testsrc=size=8x6:rate={fps}:duration={duration:.9f}",
    ]
    if audio:
        command += ["-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration:.9f}"]
    command += ["-frames:v", str(frames), "-t", f"{duration:.9f}", "-c:v", "libx264", "-pix_fmt", "yuv420p"]
    if audio:
        command += ["-c:a", "aac", "-b:a", "64k"]
    command.append(str(path))
    subprocess.run(command, check=True, capture_output=True)


def _resize_inference(frames: list[Image.Image]) -> list[Image.Image]:
    return [frame.resize((18, 14), Image.Resampling.NEAREST) for frame in frames]


def test_short_cfr_preserves_rational_rate_geometry_and_audio(tmp_path: Path) -> None:
    source = tmp_path / "source.mp4"
    destination = tmp_path / "upscaled.mp4"
    _make_video(source, 3, "30000/1001")
    progress: list[tuple[str, int, int]] = []
    temporal_lengths: list[int] = []

    def infer(frames: list[Image.Image]) -> list[Image.Image]:
        temporal_lengths.append(len(frames))
        return _resize_inference(frames)

    result = upscale_video(
        source,
        destination,
        scale=2.25,
        infer=infer,
        progress=lambda *entry: progress.append(entry),
        ffmpeg=FFMPEG,
        ffprobe=FFPROBE,
        max_frames=17,
        max_window_pixels=8 * 6 * 9,
    )

    streams = _ffprobe(result, "-count_frames", "-show_streams")["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    audio = next(stream for stream in streams if stream["codec_type"] == "audio")
    source_streams = _ffprobe(source, "-show_streams")["streams"]
    source_audio = next(stream for stream in source_streams if stream["codec_type"] == "audio")

    assert (video["width"], video["height"]) == (18, 14)  # 13.5 rounds up.
    assert video["nb_read_frames"] == "3"
    assert video["avg_frame_rate"] == "30000/1001"
    assert audio["codec_name"] == source_audio["codec_name"] == "aac"
    assert float(audio["duration"]) == pytest.approx(float(source_audio["duration"]), abs=0.01)
    assert temporal_lengths == [5]  # 3 frames are edge-padded to 1 + 4k.
    assert progress[0] == ("Upscaling video", 0, 3)
    assert progress[-1] == ("Preserving source audio", 1, 1)


def test_long_clip_uses_overlapping_blended_chunks_and_keeps_every_frame(tmp_path: Path) -> None:
    source = tmp_path / "long.mp4"
    destination = tmp_path / "long-upscaled.mp4"
    _make_video(source, 17, "1", audio=True)
    calls = 0
    chunk_sizes: list[int] = []

    def infer(frames: list[Image.Image]) -> list[Image.Image]:
        nonlocal calls
        calls += 1
        chunk_sizes.append(len(frames))
        color = calls * 45
        return [Image.new("RGB", (12, 9), (color, 0, 0)) for _ in frames]

    upscale_video(
        source,
        destination,
        scale=1.5,
        infer=infer,
        progress=lambda *_: None,
        ffmpeg=FFMPEG,
        ffprobe=FFPROBE,
        max_frames=9,
    )

    streams = _ffprobe(destination, "-count_frames", "-show_streams")["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    audio = next(stream for stream in streams if stream["codec_type"] == "audio")
    assert video["nb_read_frames"] == "17"
    assert video["avg_frame_rate"] == "1/1"
    assert (video["width"], video["height"]) == (12, 9)
    assert audio["codec_name"] == "aac"
    assert float(video["duration"]) >= 16.99
    assert chunk_sizes == [9, 9, 9, 5]

    raw = subprocess.run(
        [FFMPEG, "-v", "error", "-i", str(destination), "-f", "rawvideo", "-pix_fmt", "rgb24",
         *ffmpeg_sync_args(FFMPEG, "passthrough"), "pipe:1"],
        check=True,
        capture_output=True,
    ).stdout
    decoded = np.frombuffer(raw, dtype=np.uint8).reshape(17, 9, 12, 3)
    red = decoded[:, 4, 6, 0]
    # Frames 5-8 overlap chunks 1 and 2. Their pixels must interpolate
    # monotonically between the two inference outputs, not hard-cut at frame 5.
    assert red[4] < red[5] < red[6] < red[7] < red[8] < red[9]
    assert 45 < red[5] < red[8] < 90


def test_incompatible_source_audio_is_transcoded_to_aac(tmp_path: Path) -> None:
    source = tmp_path / "adpcm-source.mkv"
    destination = tmp_path / "adpcm-upscaled.mp4"
    subprocess.run(
        [
            FFMPEG, "-v", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=8x6:rate=4:duration=1",
            "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=1",
            "-frames:v", "4",
            "-c:v", "ffv1",
            "-c:a", "adpcm_ima_wav",
            str(source),
        ],
        check=True,
        capture_output=True,
    )

    upscale_video(
        source,
        destination,
        scale=2,
        infer=lambda frames: [frame.resize((16, 12), Image.Resampling.NEAREST) for frame in frames],
        progress=lambda *_: None,
        ffmpeg=FFMPEG,
        ffprobe=FFPROBE,
        max_frames=9,
    )

    streams = _ffprobe(destination, "-show_streams")["streams"]
    video = next(stream for stream in streams if stream["codec_type"] == "video")
    audio = next(stream for stream in streams if stream["codec_type"] == "audio")
    source_audio = next(
        stream for stream in _ffprobe(source, "-show_streams")["streams"]
        if stream["codec_type"] == "audio"
    )
    assert video["nb_frames"] == "4"
    assert source_audio["codec_name"] == "adpcm_ima_wav"
    assert audio["codec_name"] == "aac"


def test_variable_frame_rate_is_rejected_before_inference(tmp_path: Path) -> None:
    source = tmp_path / "vfr.mkv"
    destination = tmp_path / "unused.mp4"
    subprocess.run(
        [
            FFMPEG, "-v", "error", "-y",
            "-f", "lavfi", "-i", "color=black:s=16x16:r=8:d=1",
            "-vf", "select='not(eq(n,1))'",
            "-fps_mode", "vfr",
            "-c:v", "ffv1",
            str(source),
        ],
        check=True,
        capture_output=True,
    )

    called = False

    def infer(frames: list[Image.Image]) -> list[Image.Image]:
        nonlocal called
        called = True
        return frames

    with pytest.raises(VideoValidationError, match="Variable-frame-rate"):
        upscale_video(
            source,
            destination,
            scale=2,
            infer=infer,
            progress=lambda *_: None,
            ffmpeg=FFMPEG,
            ffprobe=FFPROBE,
            max_frames=9,
        )
    assert called is False
