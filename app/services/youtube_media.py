"""Resolve public YouTube media with the pinned upstream standalone tool."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from services.web_media_extractor import MediaExtractorError, run_public_extractor

_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
_VIDEO_ID = re.compile(r"[A-Za-z0-9_-]{11}\Z")
_CLOCK = re.compile(r"(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?\Z")


class YouTubeMediaError(ValueError):
    """A YouTube link or public stream could not be resolved."""


@dataclass(frozen=True)
class YouTubeSource:
    url: str
    headers: dict[str, str]
    has_audio: bool


@dataclass(frozen=True)
class YouTubeVideo:
    title: str
    duration: float
    canonical_url: str
    preview: YouTubeSource | None
    video: YouTubeSource | None
    audio: YouTubeSource | None
    hls_video: YouTubeSource | None = None
    hls_audio: YouTubeSource | None = None


def link_start_time(url: str) -> float:
    """Read a start timestamp from a share link or an HTTP Media Fragment."""
    parsed = urlsplit(url)
    query = parse_qs(parsed.query)
    fragments = parse_qs(parsed.fragment)
    stamp = (query.get("t") or query.get("start") or fragments.get("t") or [""])[0]
    stamp = stamp.removeprefix("npt:").split(",", 1)[0].strip().lower()
    if re.fullmatch(r"\d{1,8}(?:\.\d{1,3})?", stamp):
        return float(stamp)
    match = _CLOCK.fullmatch(stamp)
    if match and stamp and len(stamp) <= 18:
        hours, minutes, seconds = (float(item or 0) for item in match.groups())
        return hours * 3600 + minutes * 60 + seconds
    return 0.0


def canonical_youtube_url(url: str) -> str | None:
    """Recognize one public watch/share/Shorts video and discard user query arguments."""
    parts = urlsplit(url)
    host = (parts.hostname or "").lower().rstrip(".")
    if host not in _YOUTUBE_HOSTS:
        return None
    if parts.scheme not in {"http", "https"} or parts.username or parts.password or parts.port not in {None, 80, 443}:
        raise YouTubeMediaError("Use a standard YouTube video link.")
    segments = parts.path.strip("/").split("/")
    if host == "youtu.be" and len(segments) == 1:
        video_id = segments[0]
    elif segments == ["watch"]:
        video_id = (parse_qs(parts.query).get("v") or [""])[0]
    elif len(segments) == 2 and segments[0] in {"shorts", "embed", "live"}:
        video_id = segments[1]
    else:
        video_id = ""
    if not _VIDEO_ID.fullmatch(video_id):
        raise YouTubeMediaError("Paste a YouTube watch, Shorts, or share link for a single video.")
    return f"https://www.youtube.com/watch?v={video_id}"


def _format_value(entry: dict, key: str) -> float:
    value = entry.get(key)
    return float(value) if isinstance(value, (int, float)) else 0.0


def _source(entry: dict, *, audio_only: bool = False) -> YouTubeSource:
    raw_headers = entry.get("http_headers")
    media_headers = {
        name: value for name, value in raw_headers.items()
        if isinstance(name, str) and name.lower() in {"user-agent", "referer"}
        and isinstance(value, str) and len(value) <= 512
    } if isinstance(raw_headers, dict) else {}
    return YouTubeSource(entry["url"], media_headers, audio_only or entry.get("acodec") not in {None, "", "none"})


def _public_formats(info: dict, protocols: set[str]) -> list[dict]:
    return [
        item for item in info.get("formats") or []
        if isinstance(item, dict) and item.get("protocol") in protocols
        and isinstance(item.get("url"), str) and not item.get("has_drm")
        and item.get("ext") in {"mp4", "m4a", "webm"}
        and "premium" not in str(item.get("format_note") or "").lower()
    ]


def _format_sets(info: dict) -> tuple[YouTubeSource | None, YouTubeSource | None, YouTubeSource | None]:
    formats = _public_formats(info, {"https"})
    videos = [item for item in formats if item.get("vcodec") not in {None, "", "none"}]
    muxed = [item for item in videos if item.get("acodec") not in {None, "", "none"}]
    audio = [
        item for item in formats if item.get("vcodec") == "none"
        and item.get("acodec") not in {None, "", "none"}
        and not str(item.get("format_note") or "").lower().endswith("drc")
    ]
    preview_candidates = muxed or [item for item in videos if 0 < _format_value(item, "height") <= 480] or videos
    preview = max(preview_candidates, default=None, key=lambda item: (
        item.get("ext") == "mp4", str(item.get("vcodec") or "").startswith("avc1"),
        _format_value(item, "height"), _format_value(item, "tbr"),
    ))
    # Keep the output practical for editing and generation while using the
    # smaller muxed stream for quick preview whenever YouTube provides one.
    video_candidates = [item for item in videos if 0 < _format_value(item, "height") <= 1080] or videos
    video = max(video_candidates, default=None, key=lambda item: (
        _format_value(item, "height"), _format_value(item, "fps"),
        str(item.get("vcodec") or "").startswith("avc1"), _format_value(item, "tbr"),
    ))
    if audio:
        audio_stream = max(audio, key=lambda item: (
            _format_value(item, "language_preference"), str(item.get("acodec") or "").startswith("mp4a"),
            item.get("ext") == "m4a", _format_value(item, "abr"),
        ))
    else:
        audio_stream = preview if muxed else None
    return (
        _source(preview) if preview else None,
        _source(video) if video else None,
        _source(audio_stream) if audio_stream else None,
    )


def _hls_formats(info: dict) -> tuple[YouTubeSource | None, YouTubeSource | None]:
    formats = _public_formats(info, {"m3u8", "m3u8_native"})
    videos = [item for item in formats if item.get("vcodec") not in {None, "", "none"}]
    video_candidates = [item for item in videos if 0 < _format_value(item, "height") <= 1080] or videos
    video = max(video_candidates, default=None, key=lambda item: (
        str(item.get("vcodec") or "").startswith("avc1"), _format_value(item, "height"),
        _format_value(item, "fps"), _format_value(item, "tbr"),
    ))
    # YouTube can leave acodec and bitrate unknown for separate audio playlists.
    audio = max(
        (item for item in formats if item.get("vcodec") == "none"),
        default=None,
        key=lambda item: (
            _format_value(item, "language_preference"),
            "default" in str(item.get("format_note") or "").lower(),
            _format_value(item, "quality"),
            "high" in str(item.get("format_note") or "").lower(),
        ),
    )
    return (
        _source(video) if video else None,
        _source(audio, audio_only=True) if audio else None,
    )


def resolve_youtube(canonical_url: str, cache: Path) -> YouTubeVideo:
    """Ask the built-in extractor for metadata, then select independently fetchable streams."""
    if canonical_youtube_url(canonical_url) != canonical_url:
        raise YouTubeMediaError("Use a standard YouTube video link.")
    node = shutil.which("node") or shutil.which("nodejs")
    if not node:
        raise YouTubeMediaError("YouTube imports require Node.js on the Maestro workstation.")
    try:
        result = run_public_extractor(canonical_url, cache, extractor="youtube", node=node)
    except MediaExtractorError as error:
        raise YouTubeMediaError(str(error)) from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise YouTubeMediaError("The YouTube preview could not be opened in time.") from error
    if result.returncode != 0:
        message = result.stderr.lower()
        if "sign in" in message or "private" in message or "members-only" in message:
            raise YouTubeMediaError("YouTube requires account access for this video. Try a publicly downloadable video.")
        raise YouTubeMediaError("YouTube could not open this video. Check the link and try again.")
    try:
        info = json.loads(result.stdout)
    except (ValueError, TypeError) as error:
        raise YouTubeMediaError("YouTube returned an unreadable preview response.") from error
    if not isinstance(info, dict) or info.get("live_status") in {"is_live", "is_upcoming", "post_live"}:
        raise YouTubeMediaError("Choose a finished YouTube video so Maestro can seek to your selection.")
    if info.get("availability") in {"private", "premium_only", "subscriber_only", "needs_auth"}:
        raise YouTubeMediaError("YouTube requires account access for this video. Try a publicly available video.")
    duration = _format_value(info, "duration")
    if not 0 < duration < float("inf"):
        raise YouTubeMediaError("YouTube did not report a readable duration for this video.")
    preview, video, audio = _format_sets(info)
    hls_video, hls_audio = _hls_formats(info)
    if not any((preview, video, audio, hls_video, hls_audio)):
        raise YouTubeMediaError("YouTube did not offer a usable public video or audio stream for this link.")
    title = str(info.get("title") or "YouTube video").strip()[:160]
    return YouTubeVideo(title, duration, canonical_url, preview, video, audio, hls_video, hls_audio)
