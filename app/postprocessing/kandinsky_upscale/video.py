"""Bounded FFmpeg video input/output for temporal Kandinsky VSR inference."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
from typing import Any

import numpy as np
from PIL import Image


class VideoValidationError(ValueError):
    """The input video cannot be processed without changing its timing."""


@dataclass(frozen=True)
class _VideoInfo:
    width: int
    height: int
    fps: Fraction
    time_base: Fraction
    video_start: float
    has_audio: bool


def _popen_options() -> dict[str, int]:
    """Keep FFmpeg subprocesses from opening a console window on Windows."""
    if os.name == "nt":
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return {"creationflags": creation_flags} if creation_flags else {}
    return {}


def _ratio(value: Any) -> Fraction | None:
    if value in (None, "", "N/A", "0/0", "0:1"):
        return None
    try:
        return Fraction(str(value).replace(":", "/"))
    except (ValueError, ZeroDivisionError):
        return None


def _round_half_up(value: Fraction | float) -> int:
    """Round positive pixel geometry to the nearest integer, ties upward."""
    if isinstance(value, Fraction):
        return max(1, (2 * value.numerator + value.denominator) // (2 * value.denominator))
    return max(1, math.floor(value + 0.5))


def _rotation_degrees(stream: dict[str, Any]) -> float:
    for item in stream.get("side_data_list") or []:
        rotation = item.get("rotation")
        if rotation not in (None, ""):
            try:
                return float(rotation) % 360
            except (TypeError, ValueError):
                pass
    try:
        return float((stream.get("tags") or {}).get("rotate", 0)) % 360
    except (TypeError, ValueError):
        return 0.0


def _log_tail(log_file: Any) -> str:
    try:
        log_file.flush()
        log_file.seek(0, os.SEEK_END)
        size = log_file.tell()
        log_file.seek(max(0, size - 8192))
        return log_file.read().decode("utf-8", errors="replace").strip()
    except (OSError, AttributeError):
        return ""


def _probe_json(ffprobe: str, args: list[str], subject: str) -> dict[str, Any]:
    command = [ffprobe, "-v", "error", *args, "-of", "json", subject]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            **_popen_options(),
        )
    except OSError as exc:
        raise RuntimeError(f"Unable to run ffprobe ({ffprobe}): {exc}") from exc
    if result.returncode != 0:
        detail = result.stderr.strip() or f"exit code {result.returncode}"
        raise RuntimeError(f"ffprobe failed for {subject}: {detail}")
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"ffprobe returned invalid metadata for {subject}") from exc


def _probe_video(ffprobe: str, source: str) -> _VideoInfo:
    data = _probe_json(ffprobe, ["-show_streams", "-show_format"], source)
    streams = data.get("streams") or []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if video is None:
        raise VideoValidationError("The source does not contain a video stream.")

    try:
        raw_width = int(video.get("width") or 0)
        raw_height = int(video.get("height") or 0)
    except (TypeError, ValueError):
        raw_width = raw_height = 0
    if raw_width <= 0 or raw_height <= 0:
        raise VideoValidationError("The source video has invalid frame dimensions.")

    sample_aspect = _ratio(video.get("sample_aspect_ratio")) or Fraction(1, 1)
    square_width = _round_half_up(Fraction(raw_width) * sample_aspect)
    rotation = _rotation_degrees(video)
    rotated = math.isclose(rotation, 90.0, abs_tol=0.1) or math.isclose(rotation, 270.0, abs_tol=0.1)
    if rotated:
        display_width, display_height = raw_height, square_width
    else:
        display_width, display_height = square_width, raw_height

    fps = _ratio(video.get("avg_frame_rate")) or _ratio(video.get("r_frame_rate"))
    time_base = _ratio(video.get("time_base"))
    if fps is None or fps <= 0:
        raise VideoValidationError("The source frame rate is missing or invalid.")
    if time_base is None or time_base <= 0:
        raise VideoValidationError("The source timestamp time base is missing or invalid.")
    try:
        video_start = float(video.get("start_time") or 0)
    except (TypeError, ValueError):
        video_start = 0.0

    return _VideoInfo(
        width=display_width,
        height=display_height,
        fps=fps,
        time_base=time_base,
        video_start=video_start,
        has_audio=any(stream.get("codec_type") == "audio" for stream in streams),
    )


def _terminate(process: subprocess.Popen[Any] | None) -> None:
    if process is None:
        return
    if process.poll() is None:
        process.kill()
    try:
        process.wait(timeout=5)
    except (subprocess.TimeoutExpired, OSError):
        pass
    for stream in (process.stdin, process.stdout, process.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def _count_cfr_frames(ffprobe: str, source: str, info: _VideoInfo) -> int:
    """Count frames while rejecting timestamp patterns that are not CFR."""
    command = [
        ffprobe,
        "-v", "error",
        "-select_streams", "v:0",
        "-show_frames",
        "-show_entries", "frame=best_effort_timestamp",
        "-of", "csv=p=0",
        source,
    ]
    count = 0
    first_timestamp: int | None = None
    valid_rounding_modes = {"floor", "nearest"}
    process: subprocess.Popen[Any] | None = None
    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        try:
            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=stderr_file,
                text=True,
                encoding="utf-8",
                errors="replace",
                **_popen_options(),
            )
            assert process.stdout is not None
            for raw_line in process.stdout:
                value = raw_line.strip().split(",", 1)[0].strip()
                if not value:
                    continue
                if value == "N/A":
                    raise VideoValidationError(
                        "The source has frames without presentation timestamps; safe CFR processing is unavailable."
                    )
                try:
                    timestamp = int(value)
                except ValueError as exc:
                    raise VideoValidationError(
                        "The source has unreadable frame timestamps; safe CFR processing is unavailable."
                    ) from exc

                if first_timestamp is None:
                    first_timestamp = timestamp
                else:
                    expected_timestamp = Fraction(count, 1) / (info.fps * info.time_base)
                    floor_timestamp = expected_timestamp.numerator // expected_timestamp.denominator
                    nearest_timestamp = _round_half_up(expected_timestamp)
                    relative_timestamp = timestamp - first_timestamp
                    matching_modes = set()
                    if relative_timestamp == floor_timestamp:
                        matching_modes.add("floor")
                    if relative_timestamp == nearest_timestamp:
                        matching_modes.add("nearest")
                    valid_rounding_modes.intersection_update(matching_modes)
                    if not valid_rounding_modes:
                        raise VideoValidationError(
                            "Variable-frame-rate video is not supported yet; use a constant-frame-rate source."
                        )
                count += 1

            return_code = process.wait()
            if return_code != 0:
                detail = _log_tail(stderr_file) or f"exit code {return_code}"
                raise RuntimeError(f"ffprobe could not read frame timestamps: {detail}")
        except OSError as exc:
            raise RuntimeError(f"Unable to run ffprobe ({ffprobe}): {exc}") from exc
        finally:
            if process is not None:
                if process.poll() is None:
                    _terminate(process)
                elif process.stdout is not None:
                    process.stdout.close()

    if count <= 0:
        raise VideoValidationError("The source video does not contain any decodable frames.")
    return count


def _read_exact(stream: Any, size: int) -> bytes | None:
    buffer = bytearray(size)
    view = memoryview(buffer)
    position = 0
    while position < size:
        chunk = stream.read(size - position)
        if not chunk:
            return None if position == 0 else bytes(view[:position])
        view[position:position + len(chunk)] = chunk
        position += len(chunk)
    return bytes(buffer)


def _read_rgb_frame(stream: Any, width: int, height: int, frame_index: int, source: str) -> Image.Image:
    frame_bytes = width * height * 3
    raw = _read_exact(stream, frame_bytes)
    if raw is None or len(raw) != frame_bytes:
        raise RuntimeError(f"ffmpeg decoded fewer frames than ffprobe reported for {source} (at frame {frame_index}).")
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 3).copy()
    return Image.fromarray(pixels)


def _output_frame(image: Any, width: int, height: int) -> np.ndarray:
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.asarray(image))
    image = image.convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8)


def _blend_frames(previous: np.ndarray, current: np.ndarray, index: int, count: int) -> np.ndarray:
    weight = (index + 1) / (count + 1)
    blended = previous.astype(np.float32) * (1.0 - weight) + current.astype(np.float32) * weight
    return np.clip(np.rint(blended), 0, 255).astype(np.uint8)


def _write_frame(encoder: subprocess.Popen[Any], frame: np.ndarray) -> None:
    if encoder.stdin is None:
        raise RuntimeError("ffmpeg encoder input pipe is unavailable.")
    payload = memoryview(np.ascontiguousarray(frame)).cast("B")
    while payload:
        written = encoder.stdin.write(payload)
        if not written:
            raise BrokenPipeError("ffmpeg stopped accepting upscaled video frames.")
        payload = payload[written:]


def _temp_video_path(destination: Path) -> Path:
    handle, name = tempfile.mkstemp(
        prefix=f".{destination.stem}.video-",
        suffix=destination.suffix or ".mp4",
        dir=str(destination.parent),
    )
    os.close(handle)
    return Path(name)


def _encode_command(
    ffmpeg: str,
    output: Path,
    width: int,
    height: int,
    fps: Fraction,
    frame_count: int,
    video_start: float,
) -> list[str]:
    command = [
        ffmpeg,
        "-v", "error",
        "-y",
        "-nostdin",
        "-f", "rawvideo",
        "-pixel_format", "rgb24",
        "-video_size", f"{width}x{height}",
        "-framerate", f"{fps.numerator}/{fps.denominator}",
        "-i", "pipe:0",
        "-an",
        "-frames:v", str(frame_count),
        "-fps_mode", "passthrough",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "18",
        "-pix_fmt", "yuv420p" if width % 2 == 0 and height % 2 == 0 else "yuv444p",
    ]
    if video_start:
        command += ["-output_ts_offset", f"{video_start:.12f}"]
    if output.suffix.lower() in {".mp4", ".m4v", ".mov"}:
        command += ["-video_track_timescale", str(fps.numerator)]
    command.append(str(output))
    return command


def _run_mux(
    ffmpeg: str,
    intermediate: Path,
    source: str,
    destination: Path,
    has_audio: bool,
    *,
    audio_codec: str,
) -> tuple[int, str]:
    command = [
        ffmpeg,
        "-v", "error",
        "-y",
        "-nostdin",
        "-i", str(intermediate),
        "-i", source,
        "-map", "0:v:0",
        "-map_metadata", "1",
        "-map_chapters", "1",
        "-c:v", "copy",
    ]
    if has_audio:
        command += ["-map", "1:a?", "-c:a", audio_codec]
        if audio_codec == "aac":
            command += ["-b:a", "192k"]
    else:
        command += ["-an"]
    if destination.suffix.lower() in {".mp4", ".m4v", ".mov"}:
        command += ["-movflags", "+faststart"]
    command.append(str(destination))

    with tempfile.TemporaryFile(mode="w+b") as stderr_file:
        try:
            result = subprocess.run(
                command,
                stdout=subprocess.DEVNULL,
                stderr=stderr_file,
                check=False,
                **_popen_options(),
            )
        except OSError as exc:
            raise RuntimeError(f"Unable to run ffmpeg ({ffmpeg}): {exc}") from exc
        return result.returncode, _log_tail(stderr_file)


def _verify_output(
    ffprobe: str,
    destination: Path,
    info: _VideoInfo,
    frame_count: int,
    output_width: int,
    output_height: int,
) -> None:
    data = _probe_json(
        ffprobe,
        [
            "-count_frames",
            "-show_streams",
            "-show_format",
        ],
        str(destination),
    )
    streams = data.get("streams") or []
    video = next((stream for stream in streams if stream.get("codec_type") == "video"), None)
    if video is None:
        raise RuntimeError("The completed output does not contain a video stream.")
    try:
        written_count = int(video.get("nb_read_frames") or video.get("nb_frames") or -1)
    except (TypeError, ValueError):
        written_count = -1
    if written_count != frame_count:
        raise RuntimeError(f"Output frame count changed during encoding ({written_count} of {frame_count}).")
    if int(video.get("width") or 0) != output_width or int(video.get("height") or 0) != output_height:
        raise RuntimeError("The completed output dimensions do not match the requested scale.")
    output_fps = _ratio(video.get("avg_frame_rate")) or _ratio(video.get("r_frame_rate"))
    if output_fps is None or output_fps != info.fps:
        raise RuntimeError(f"Output frame rate changed during encoding ({output_fps} vs {info.fps}).")
    if info.has_audio and not any(stream.get("codec_type") == "audio" for stream in streams):
        raise RuntimeError("The completed output is missing the source audio stream.")


def upscale_video(
    source: str | Path,
    destination: str | Path,
    *,
    scale: float,
    infer: Callable[[list[Image.Image]], list[Image.Image]],
    progress: Callable[[str, int, int], None],
    ffmpeg: str,
    ffprobe: str,
    max_frames: int = 121,
    max_window_pixels: int | None = None,
) -> Path:
    """Upscale a CFR video in bounded overlapping temporal chunks.

    ``infer`` receives RGB PIL frames padded to a ``1 + 4k`` count and must
    return one output PIL image for each input frame. Geometry uses nearest
    integer pixel dimensions with ties rounded upward. The optional pixel
    budget counts the input pixels across one temporal window.
    """
    source_path = Path(source)
    destination_path = Path(destination)
    source_string = os.fspath(source_path)
    if source_path.resolve() == destination_path.resolve():
        raise ValueError("Source and destination must be different files.")
    if not math.isfinite(float(scale)) or float(scale) <= 0:
        raise ValueError("scale must be a finite number greater than zero.")
    if max_frames < 5:
        raise ValueError("max_frames must be at least 5 for overlapping 1+4k temporal windows.")

    info = _probe_video(ffprobe, source_string)
    if max_window_pixels is not None:
        max_frames = min(max_frames, max(5, max_window_pixels // (info.width * info.height)))
    window_size = 1 + 4 * ((min(int(max_frames), 121) - 1) // 4)
    overlap = min(16, max(1, (window_size - 1) // 2))
    stride = window_size - overlap
    if stride <= 0:
        raise ValueError("max_frames does not allow a positive temporal chunk stride.")

    frame_count = _count_cfr_frames(ffprobe, source_string, info)
    output_width = _round_half_up(info.width * float(scale))
    output_height = _round_half_up(info.height * float(scale))
    decoder_command = [
        ffmpeg,
        "-v", "error",
        "-nostdin",
        "-i", source_string,
        "-an", "-sn", "-dn",
    ]
    decoder_command += [
        "-vf", f"scale={info.width}:{info.height}:flags=lanczos,setsar=1",
        "-fps_mode", "passthrough",
        "-frames:v", str(frame_count),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1",
    ]

    destination_path.parent.mkdir(parents=True, exist_ok=True)
    intermediate = _temp_video_path(destination_path)
    decoder: subprocess.Popen[Any] | None = None
    encoder: subprocess.Popen[Any] | None = None
    completed = 0
    progress("Upscaling video", 0, frame_count)
    try:
        with tempfile.TemporaryFile(mode="w+b") as decode_log, tempfile.TemporaryFile(mode="w+b") as encode_log:
            try:
                decoder = subprocess.Popen(
                    decoder_command,
                    stdout=subprocess.PIPE,
                    stderr=decode_log,
                    bufsize=0,
                    **_popen_options(),
                )
                encoder = subprocess.Popen(
                    _encode_command(
                        ffmpeg,
                        intermediate,
                        output_width,
                        output_height,
                        info.fps,
                        frame_count,
                        info.video_start,
                    ),
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    stderr=encode_log,
                    bufsize=0,
                    **_popen_options(),
                )
                assert decoder.stdout is not None

                source_frames: list[Image.Image] = []
                buffer_start = 0
                next_read = 0
                previous_tail: list[np.ndarray] = []

                for start in range(0, frame_count, stride):
                    if next_read < buffer_start:
                        raise RuntimeError("Internal video frame buffer moved past the decoder.")
                    while next_read < start:
                        _read_rgb_frame(decoder.stdout, info.width, info.height, next_read, source_string)
                        next_read += 1
                    if buffer_start > start:
                        raise RuntimeError("Internal video frame buffer skipped an overlapping chunk.")
                    if buffer_start + len(source_frames) < start:
                        buffer_start += len(source_frames)
                        source_frames = []
                    if buffer_start < start:
                        drop_count = start - buffer_start
                        source_frames = source_frames[drop_count:]
                        buffer_start = start

                    valid_count = min(window_size, frame_count - start)
                    while next_read < start + valid_count:
                        source_frames.append(_read_rgb_frame(
                            decoder.stdout, info.width, info.height, next_read, source_string,
                        ))
                        next_read += 1
                    if len(source_frames) < valid_count:
                        raise RuntimeError("The decoded frame buffer is shorter than the probed video.")

                    chunk = list(source_frames[:valid_count])
                    padded_count = 1 + 4 * ((len(chunk) - 1 + 3) // 4)
                    if len(chunk) < padded_count:
                        chunk.extend([chunk[-1]] * (padded_count - len(chunk)))
                    inferred = list(infer(chunk))
                    if len(inferred) != padded_count:
                        raise RuntimeError(
                            f"Inference returned {len(inferred)} frames for a {padded_count}-frame temporal chunk."
                        )

                    next_start = start + stride if start + stride < frame_count else None
                    emit_count = valid_count if next_start is None else min(valid_count, max(0, next_start - start))
                    if next_start is None:
                        source_frames = []
                        buffer_start = start + valid_count
                    else:
                        consumed = next_start - buffer_start
                        if consumed < 0:
                            raise RuntimeError("Internal video frame buffer lost the next chunk start.")
                        source_frames = source_frames[consumed:]
                        buffer_start = next_start

                    del chunk
                    overlap_count = min(len(previous_tail), valid_count)
                    current_tail: list[np.ndarray] = []
                    for index in range(valid_count):
                        frame = _output_frame(inferred[index], output_width, output_height)
                        inferred[index] = None
                        if index < overlap_count:
                            frame = _blend_frames(previous_tail[index], frame, index, overlap_count)
                        if index < emit_count:
                            _write_frame(encoder, frame)
                            completed += 1
                        else:
                            current_tail.append(frame)
                    del inferred
                    previous_tail = current_tail
                    if emit_count:
                        progress("Upscaling video", completed, frame_count)

                if completed != frame_count:
                    raise RuntimeError(f"Upscaling produced {completed} of {frame_count} source frames.")
                assert encoder.stdin is not None
                encoder.stdin.close()
                encoder.stdin = None
                encode_return = encoder.wait()
                if encode_return != 0:
                    detail = _log_tail(encode_log) or f"exit code {encode_return}"
                    raise RuntimeError(f"ffmpeg could not encode the upscaled video: {detail}")

                extra = decoder.stdout.read(1)
                if extra:
                    raise RuntimeError("ffmpeg decoded more frames than ffprobe reported.")
                decoder.stdout.close()
                decode_return = decoder.wait()
                if decode_return != 0:
                    detail = _log_tail(decode_log) or f"exit code {decode_return}"
                    raise RuntimeError(f"ffmpeg could not decode the source video: {detail}")
            except OSError as exc:
                raise RuntimeError(f"Unable to run ffmpeg ({ffmpeg}): {exc}") from exc
            finally:
                if decoder is not None and decoder.poll() is None:
                    _terminate(decoder)
                if encoder is not None and encoder.poll() is None:
                    _terminate(encoder)

        progress("Preserving source audio", 0, 1)
        mux_code, mux_error = _run_mux(
            ffmpeg,
            intermediate,
            source_string,
            destination_path,
            info.has_audio,
            audio_codec="copy",
        )
        if mux_code != 0 and info.has_audio:
            try:
                destination_path.unlink(missing_ok=True)
            except OSError:
                pass
            mux_code, mux_error = _run_mux(
                ffmpeg,
                intermediate,
                source_string,
                destination_path,
                info.has_audio,
                audio_codec="aac",
            )
        if mux_code != 0:
            raise RuntimeError(f"ffmpeg could not preserve source audio: {mux_error or f'exit code {mux_code}'}")

        _verify_output(
            ffprobe,
            destination_path,
            info,
            frame_count,
            output_width,
            output_height,
        )
        progress("Preserving source audio", 1, 1)
        return destination_path
    finally:
        if decoder is not None and decoder.poll() is None:
            _terminate(decoder)
        if encoder is not None and encoder.poll() is None:
            _terminate(encoder)
        try:
            intermediate.unlink(missing_ok=True)
        except OSError:
            pass
