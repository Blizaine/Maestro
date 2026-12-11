"""Bounded staging for public YouTube HLS media playlists."""

from __future__ import annotations

import re
import subprocess
import tempfile
import time
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlsplit

from services import web_media_source as _remote
from services.web_media_source import RemoteMediaError
from services.youtube_media import YouTubeSource


_HLS_HOSTS = ("googlevideo.com",)
_MAX_PLAYLIST_BYTES = 1024 * 1024
_MAX_SEGMENT_BYTES = 16 * 1024 * 1024
_MAX_TOTAL_BYTES = 256 * 1024 * 1024
_MAX_SEGMENTS = 512
_MAX_TARGET_DURATION = 120
_MAX_TRACK_DURATION = 2 * 60 * 60
_TOTAL_TIMEOUT_SECONDS = 180.0
_CHUNK_BYTES = 64 * 1024
_DURATION_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)(?:,(.*))?\Z")
_INTEGER_RE = re.compile(r"\d{1,9}\Z")


@dataclass(frozen=True, slots=True)
class _Segment:
    uri: str
    duration: str


@dataclass(frozen=True, slots=True)
class _Playlist:
    target_duration: int
    segments: tuple[_Segment, ...]


def stage_youtube_hls(
    source: YouTubeSource,
    staging: Path,
    *,
    kind: Literal["video", "audio"],
    ffmpeg: str,
) -> Path:
    """Fetch a public HLS VOD track, rewrite it locally, and remux it with FFmpeg.

    Every network hop uses the pinned remote-media request path, requires HTTPS,
    and is restricted to googlevideo.com. URLs and FFmpeg diagnostics are never
    included in errors because source and segment URLs can contain signatures.
    """
    if kind not in {"video", "audio"}:
        raise RemoteMediaError("Choose a supported YouTube HLS track.")
    if not isinstance(source, YouTubeSource) or not isinstance(source.url, str):
        raise RemoteMediaError("The YouTube HLS source is invalid.")
    if not isinstance(ffmpeg, str) or not ffmpeg.strip():
        raise RemoteMediaError("FFmpeg is not available to prepare this YouTube track.")

    directory = Path(staging)
    if not directory.is_dir():
        raise RemoteMediaError("The temporary YouTube media directory is unavailable.")
    request_headers = _remote._validate_request_headers(source.headers)
    deadline = time.monotonic() + _TOTAL_TIMEOUT_SECONDS
    destination = directory / ("youtube-video.mp4" if kind == "video" else "youtube-audio.m4a")
    destination.unlink(missing_ok=True)

    try:
        manifest, final_manifest_url, effective_headers = _fetch_bytes(
            source.url,
            request_headers,
            max_bytes=_MAX_PLAYLIST_BYTES,
            deadline=deadline,
        )
        total_bytes = len(manifest)
        playlist = _parse_playlist(manifest)
        if total_bytes > _MAX_TOTAL_BYTES:
            raise RemoteMediaError("The YouTube HLS track exceeds the allowed download size.")

        with tempfile.TemporaryDirectory(prefix=".youtube-hls-", dir=directory) as temporary:
            work = Path(temporary)
            local_entries: list[tuple[str, str]] = []
            manifest_origin = _origin(final_manifest_url)
            extension = ".ts" if kind == "video" else ".aac"

            for index, segment in enumerate(playlist.segments):
                segment_url = urljoin(final_manifest_url, segment.uri)
                segment_headers = effective_headers
                if _origin(segment_url) != manifest_origin:
                    segment_headers = tuple(
                        (name, value) for name, value in segment_headers
                        if name not in _remote._SENSITIVE_REQUEST_HEADERS
                    )
                remaining = _MAX_TOTAL_BYTES - total_bytes
                if remaining <= 0:
                    raise RemoteMediaError("The YouTube HLS track exceeds the allowed download size.")
                payload, _, _ = _fetch_bytes(
                    segment_url,
                    segment_headers,
                    max_bytes=min(_MAX_SEGMENT_BYTES, remaining),
                    deadline=deadline,
                )
                total_bytes += len(payload)
                if not payload:
                    raise RemoteMediaError("A YouTube HLS segment was empty.")
                filename = f"segment-{index:04d}{extension}"
                (work / filename).write_bytes(payload)
                local_entries.append((segment.duration, filename))

            local_playlist = work / "track.m3u8"
            _write_local_playlist(local_playlist, playlist.target_duration, local_entries)
            _run_ffmpeg(ffmpeg, local_playlist, destination, kind, deadline)
        return destination
    except RemoteMediaError:
        destination.unlink(missing_ok=True)
        raise
    except (OSError, subprocess.SubprocessError, TimeoutError):
        destination.unlink(missing_ok=True)
        raise RemoteMediaError("Maestro could not prepare the YouTube HLS track. Reopen the source and try again.") from None


def _fetch_bytes(
    url: str,
    request_headers: tuple[tuple[str, str], ...],
    *,
    max_bytes: int,
    deadline: float,
) -> tuple[bytes, str, tuple[tuple[str, str], ...]]:
    if max_bytes <= 0:
        raise RemoteMediaError("The YouTube HLS track exceeds the allowed download size.")
    if time.monotonic() >= deadline:
        raise RemoteMediaError("Reading the YouTube HLS track timed out. Reopen the source and try again.")

    context = None
    try:
        context = _remote._request_with_redirects(
            url,
            allowed_host_suffixes=_HLS_HOSTS,
            request_headers=request_headers,
            managed_headers={},
            deadline=deadline,
            require_https=True,
        )
        response = context.response
        status = int(response.status)
        if status != 200:
            if status in {403, 404, 410}:
                raise RemoteMediaError("YouTube could not serve this public HLS track. Reopen the source and try again.")
            raise RemoteMediaError("A YouTube HLS playlist or segment request failed. Reopen the source and try again.")

        headers = _remote._get_response_headers(response)
        _remote._validate_content_encoding(headers)
        declared_size = _declared_content_length(headers, max_bytes)
        chunks: list[bytes] = []
        size = 0
        while True:
            amount = min(_CHUNK_BYTES, max_bytes - size + 1)
            chunk = _remote._read_response(response, amount, deadline)
            if not chunk:
                break
            size += len(chunk)
            if size > max_bytes:
                raise RemoteMediaError("The YouTube HLS playlist or segment exceeds its size limit.")
            chunks.append(bytes(chunk))
        if declared_size is not None and size != declared_size:
            raise RemoteMediaError("A YouTube HLS response ended before its declared size.")
        return b"".join(chunks), context.target.url, context.request_headers
    except RemoteMediaError:
        raise
    except Exception:
        raise RemoteMediaError("A YouTube HLS playlist or segment could not be read. Reopen the source and try again.") from None
    finally:
        if context is not None:
            _remote._close_context(context)


def _declared_content_length(headers: dict[str, str], limit: int) -> int | None:
    value = headers.get("content-length")
    if value is None:
        return None
    if _INTEGER_RE.fullmatch(value.strip()) is None:
        raise RemoteMediaError("A YouTube HLS response declared an invalid size.")
    size = int(value)
    if size > limit:
        raise RemoteMediaError("The YouTube HLS playlist or segment exceeds its size limit.")
    return size


def _parse_playlist(data: bytes) -> _Playlist:
    if not data or len(data) > _MAX_PLAYLIST_BYTES:
        raise RemoteMediaError("The YouTube HLS playlist is empty or too large.")
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise RemoteMediaError("The YouTube HLS playlist is not valid UTF-8.") from None
    if "\x00" in text:
        raise RemoteMediaError("The YouTube HLS playlist contains invalid text.")

    lines = text.splitlines()
    if not lines or lines[0].strip() != "#EXTM3U":
        raise RemoteMediaError("Only a finished YouTube HLS media playlist is supported.")

    version: int | None = None
    target_duration: int | None = None
    playlist_type: str | None = None
    media_sequence_seen = False
    independent_segments_seen = False
    endlist_seen = False
    pending_duration: tuple[str, Decimal] | None = None
    segments: list[_Segment] = []
    total_duration = Decimal(0)

    for raw_line in lines[1:]:
        line = raw_line.strip()
        if not line:
            continue
        if endlist_seen:
            raise RemoteMediaError("The YouTube HLS playlist contains data after its end marker.")
        if pending_duration is not None and line.startswith("#"):
            raise RemoteMediaError("The YouTube HLS playlist has a segment without a media URL.")

        if line.startswith("#EXT-X-KEY") or line.startswith("#EXT-X-SESSION-KEY"):
            raise RemoteMediaError("Encrypted YouTube HLS playlists are not supported.")
        if line == "#EXT-X-ENDLIST":
            if pending_duration is not None:
                raise RemoteMediaError("The YouTube HLS playlist ends before its final segment URL.")
            endlist_seen = True
            continue
        if line.startswith("#EXTINF:"):
            if pending_duration is not None:
                raise RemoteMediaError("The YouTube HLS playlist has incomplete segment timing.")
            match = _DURATION_RE.fullmatch(line[len("#EXTINF:"):])
            if match is None:
                raise RemoteMediaError("The YouTube HLS playlist has invalid segment timing.")
            try:
                duration = Decimal(match.group(1))
            except InvalidOperation:
                raise RemoteMediaError("The YouTube HLS playlist has invalid segment timing.") from None
            if not duration.is_finite() or duration <= 0:
                raise RemoteMediaError("The YouTube HLS playlist has invalid segment timing.")
            pending_duration = (match.group(1), duration)
            continue
        if line.startswith("#EXT-X-VERSION:"):
            if version is not None:
                raise RemoteMediaError("The YouTube HLS playlist repeats its version marker.")
            value = line.partition(":")[2]
            if _INTEGER_RE.fullmatch(value) is None or not 1 <= int(value) <= 7:
                raise RemoteMediaError("The YouTube HLS playlist version is unsupported.")
            version = int(value)
            continue
        if line.startswith("#EXT-X-TARGETDURATION:"):
            if target_duration is not None:
                raise RemoteMediaError("The YouTube HLS playlist repeats its target duration.")
            value = line.partition(":")[2]
            if _INTEGER_RE.fullmatch(value) is None or not 1 <= int(value) <= _MAX_TARGET_DURATION:
                raise RemoteMediaError("The YouTube HLS playlist has an invalid target duration.")
            target_duration = int(value)
            continue
        if line.startswith("#EXT-X-PLAYLIST-TYPE:"):
            if playlist_type is not None:
                raise RemoteMediaError("The YouTube HLS playlist repeats its type marker.")
            playlist_type = line.partition(":")[2].upper()
            if playlist_type != "VOD":
                raise RemoteMediaError("Only finished YouTube HLS VOD playlists are supported.")
            continue
        if line.startswith("#EXT-X-MEDIA-SEQUENCE:"):
            if media_sequence_seen:
                raise RemoteMediaError("The YouTube HLS playlist repeats its media sequence.")
            value = line.partition(":")[2]
            if _INTEGER_RE.fullmatch(value) is None:
                raise RemoteMediaError("The YouTube HLS playlist has an invalid media sequence.")
            media_sequence_seen = True
            continue
        if line == "#EXT-X-INDEPENDENT-SEGMENTS":
            if independent_segments_seen:
                raise RemoteMediaError("The YouTube HLS playlist repeats an unsupported marker.")
            independent_segments_seen = True
            continue
        if line.startswith("#"):
            raise RemoteMediaError("The YouTube HLS playlist contains an unsupported directive.")
        if pending_duration is None:
            raise RemoteMediaError("The YouTube HLS playlist contains a media URL without timing.")
        if any(char.isspace() or ord(char) < 0x20 or ord(char) == 0x7F for char in line):
            raise RemoteMediaError("The YouTube HLS playlist contains an invalid media URL.")
        if len(line) > 16384 or urlsplit(line).fragment:
            raise RemoteMediaError("The YouTube HLS playlist contains an invalid media URL.")
        duration_text, duration = pending_duration
        total_duration += duration
        if not total_duration.is_finite() or total_duration > _MAX_TRACK_DURATION:
            raise RemoteMediaError("The YouTube HLS playlist exceeds the allowed track duration.")
        segments.append(_Segment(line, duration_text))
        if len(segments) > _MAX_SEGMENTS:
            raise RemoteMediaError("The YouTube HLS playlist contains too many segments.")
        pending_duration = None

    if pending_duration is not None:
        raise RemoteMediaError("The YouTube HLS playlist ends before its final segment URL.")
    if target_duration is None or not endlist_seen or not segments:
        raise RemoteMediaError("Only a finished YouTube HLS VOD playlist is supported.")
    return _Playlist(target_duration, tuple(segments))


def _write_local_playlist(path: Path, target_duration: int, entries: list[tuple[str, str]]) -> None:
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:3",
        f"#EXT-X-TARGETDURATION:{target_duration}",
        "#EXT-X-PLAYLIST-TYPE:VOD",
        "#EXT-X-MEDIA-SEQUENCE:0",
    ]
    for duration, filename in entries:
        lines.extend((f"#EXTINF:{duration},", filename))
    lines.append("#EXT-X-ENDLIST")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def _run_ffmpeg(ffmpeg: str, playlist: Path, destination: Path, kind: Literal["video", "audio"], deadline: float) -> None:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RemoteMediaError("Preparing the YouTube HLS track timed out. Reopen the source and try again.")
    if kind == "video":
        mapping = ["-map", "0:v:0", "-map", "0:a:0?", "-c:v", "copy", "-c:a", "copy"]
    else:
        mapping = ["-map", "0:a:0", "-c:a", "copy", "-vn"]
    command = [
        ffmpeg,
        "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-protocol_whitelist", "file",
        "-f", "hls", "-i", str(playlist),
        *mapping,
        "-movflags", "+faststart",
        str(destination),
    ]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            timeout=remaining,
            stdin=subprocess.DEVNULL,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.SubprocessError, TimeoutError):
        raise RemoteMediaError("FFmpeg could not prepare the YouTube HLS track. Reopen the source and try again.") from None
    if result.returncode != 0 or not destination.is_file() or destination.stat().st_size <= 0:
        raise RemoteMediaError("FFmpeg could not remux the YouTube HLS track. Reopen the source and try again.")


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlsplit(url)
    return parsed.scheme.lower(), (parsed.hostname or "").lower(), parsed.port or 443
