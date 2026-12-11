"""Preview and trim web media into ordinary Maestro workspace assets."""

from __future__ import annotations

import json
import logging
import math
import os
import secrets
import subprocess
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import BinaryIO, Literal
from urllib.parse import quote, unquote, urlencode, urlsplit, urlunsplit

from services.editor_projects import EditorProjectError, _safe_output_stem, probe_media, workspace_directory
from services.gallery_media_trim import _run_ffmpeg, _seconds
from services.web_media_source import (
    RemoteMediaError, RemoteMediaFile, _sniff_media, inspect_remote_media, open_remote_media,
)
from services.x_media import X_VIDEO_HOSTS, XMediaError, canonical_x_post_url, resolve_x_post
from services.youtube_hls import stage_youtube_hls
from services.youtube_media import YouTubeMediaError, YouTubeSource, canonical_youtube_url, link_start_time, resolve_youtube
from services.web_media_providers import (
    PublicVideoError, canonical_public_video_url, provider_name, resolve_public_video,
)

LOGGER = logging.getLogger(__name__)
SESSION_LIFETIME = 1800
SESSION_LIMIT = 12
SPOOL_LIMIT = 256 * 1024**2
CLIP_LIMIT = 2 * 1024**3
CDN_HOSTS = ("googlevideo.com",)
ROUTE = "/api/v1/editor/media/from-url"
ClipMode = Literal["video_audio", "video_only", "audio_only"]
VideoResolution = Literal["source", "1080p", "720p", "540p", "480p", "360p"]
_RESOLUTION_BOUNDS = (
    ("1080p", 1920, 1080),
    ("720p", 1280, 720),
    ("540p", 960, 540),
    ("480p", 854, 480),
    ("360p", 640, 360),
)


class WebClipError(ValueError):
    """A source, range, or workspace is unavailable."""


class WebClipBusy(RuntimeError):
    """The web media preparation or rendering slots are currently in use."""


class WebClipExpired(LookupError):
    """A preview no longer exists."""


@dataclass(frozen=True)
class MediaStream:
    remote: RemoteMediaFile
    local: Path | None = None
    video_geometry: VideoGeometry | None = None
    geometry_probed: bool = False

    def input_options(self) -> list[str]:
        protocols = "file" if self.local else "http,tcp"
        return ["-protocol_whitelist", protocols, "-f", self.remote.input_format]


@dataclass(frozen=True)
class VideoGeometry:
    width: int
    height: int
    sample_aspect_ratio: float
    rotated: bool


@dataclass
class WebClipSession:
    id: str
    title: str
    provider: str
    source_url: str
    duration: float
    start_time: float
    has_video: bool
    has_audio: bool
    preview: MediaStream
    preview_has_audio: bool
    video: MediaStream | None
    audio: MediaStream | None
    audio_preview: MediaStream | None
    staging: tempfile.TemporaryDirectory
    video_resolutions: list[dict] = field(default_factory=list)
    expires: float = field(default_factory=lambda: time.monotonic() + SESSION_LIFETIME)
    lock: threading.Lock = field(default_factory=threading.Lock)
    receipts: dict = field(default_factory=dict)
    characters: dict = field(default_factory=dict)

    def touch(self) -> None:
        self.expires = time.monotonic() + SESSION_LIFETIME

    def describe(self) -> dict:
        result = {
            "id": self.id, "title": self.title, "provider": self.provider,
            "duration": self.duration, "start_time": self.start_time,
            "has_video": self.has_video, "has_audio": self.has_audio,
            "preview_has_audio": self.preview_has_audio,
            "preview_url": f"{ROUTE}/{self.id}/preview",
            "audio_preview_url": f"{ROUTE}/{self.id}/preview?kind=audio" if self.audio_preview else None,
        }
        if self.video_resolutions:
            result["video_resolutions"] = [dict(option) for option in self.video_resolutions]
        return result


def _media_binary(kind: str) -> str:
    from shared.utils.video_decode import _resolve_media_binary

    binary = _resolve_media_binary(kind)
    if not binary:
        raise WebClipError(f"{kind} is unavailable on the Maestro workstation.")
    return binary


def _prepare_stream(remote: RemoteMediaFile, staging: Path) -> MediaStream:
    # Browsers and FFmpeg can seek directly through the relay when the source
    # supports byte ranges. Small linear sources get a bounded temporary copy.
    if remote.seekable:
        return MediaStream(remote)
    if remote.size > SPOOL_LIMIT:
        raise WebClipError("This source does not support seeking and is too large for a temporary download.")
    filename = staging / secrets.token_hex(12)
    body = open_remote_media(remote)
    try:
        written = 0
        with filename.open("xb") as file:
            for chunk in body.iter_bytes():
                written += len(chunk)
                if written > SPOOL_LIMIT:
                    raise WebClipError("The temporary media download exceeded its size limit.")
                file.write(chunk)
        if written != remote.size:
            raise WebClipError("The source disconnected before the preview could be prepared.")
    finally:
        body.close()
    return MediaStream(remote, filename)


def _sniff_uploaded_container(path: Path) -> tuple[str, str]:
    """Return a supported FFmpeg demuxer and preview MIME from container bytes."""
    try:
        with path.open("rb") as source:
            header = source.read(4096)
    except OSError as error:
        raise WebClipError("Maestro could not read the uploaded media file.") from error
    if not header:
        raise WebClipError("Choose a non-empty audio or video file.")

    detected = _sniff_media(header)
    if detected is None:
        raise WebClipError("Choose a supported MP4, MOV, WebM, AVI, FLV, MPEG-TS, MP3, WAV, FLAC, Ogg, or AAC file.")
    content_type, input_format = detected
    return input_format, content_type


def _uploaded_title(filename: str | None) -> str:
    basename = str(filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    title = Path(basename).stem
    title = "".join(character for character in title if ord(character) >= 32 and ord(character) != 127)
    return title.strip()[:160] or "Uploaded media"


def _range_headers(upstream: dict, stream: MediaStream) -> dict[str, str]:
    headers_by_name = {name.lower(): value for name, value in upstream.items()}
    response = {
        "Content-Type": stream.remote.content_type,
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
    }
    for header in ("Content-Length", "Content-Range", "Accept-Ranges"):
        if header.lower() in headers_by_name:
            response[header] = headers_by_name[header.lower()]
    return response


@contextmanager
def _media_inputs(streams: list[MediaStream]):
    """Give FFmpeg only a closed set of local files or one-time loopback URLs."""
    paths = {str(index): stream for index, stream in enumerate(streams) if not stream.local}
    if not paths:
        yield [str(stream.local) for stream in streams]
        return

    token = secrets.token_urlsafe(18)

    class Relay(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            prefix = f"/{token}/"
            source = paths.get(self.path.removeprefix(prefix)) if self.path.startswith(prefix) else None
            if source is None:
                self.send_error(404)
                return
            try:
                body = open_remote_media(source.remote, self.headers.get("Range"))
            except RemoteMediaError:
                self.send_error(502)
                return
            try:
                self.send_response(body.status)
                for name, value in _range_headers(body.headers, source).items():
                    self.send_header(name, value)
                self.end_headers()
                for chunk in body.iter_bytes():
                    self.wfile.write(chunk)
            except (OSError, RemoteMediaError):
                # Seeking can close the previous response before reading it.
                self.close_connection = True
            finally:
                body.close()

    relay = ThreadingHTTPServer(("127.0.0.1", 0), Relay)
    thread = threading.Thread(
        target=relay.serve_forever, kwargs={"poll_interval": 0.05},
        name="maestro-web-media-relay", daemon=True,
    )
    thread.start()
    try:
        port = relay.server_address[1]
        yield [
            str(stream.local) if stream.local else f"http://127.0.0.1:{port}/{token}/{index}"
            for index, stream in enumerate(streams)
        ]
    finally:
        relay.shutdown()
        relay.server_close()
        thread.join(timeout=1)


def _probe_stream(stream: MediaStream) -> tuple[float, bool, bool]:
    with _media_inputs([stream]) as paths:
        command = [
            _media_binary("ffprobe"), "-v", "error", "-rw_timeout", "12000000",
            "-show_format", "-show_streams", "-of", "json",
            *stream.input_options(), paths[0],
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, encoding="utf-8", errors="replace", timeout=35,
                check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                raise WebClipError("Could not read a playable audio or video stream at this link.")
            media = json.loads(result.stdout)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError) as error:
            raise WebClipError("Could not inspect the source media in time.") from error
    duration_value = (media.get("format") or {}).get("duration")
    try:
        duration = float(duration_value)
    except (TypeError, ValueError) as error:
        raise WebClipError("The source does not have a readable duration.") from error
    if not math.isfinite(duration) or duration <= 0:
        raise WebClipError("The source does not have a readable duration.")
    tracks = media.get("streams") or []
    video_track = next((
        track for track in tracks
        if track.get("codec_type") == "video" and not track.get("disposition", {}).get("attached_pic")
    ), None)
    video = video_track is not None
    audio = any(track.get("codec_type") == "audio" for track in tracks)
    if video_track is not None:
        object.__setattr__(stream, "geometry_probed", True)
        geometry = _video_geometry_from_track(video_track)
        if geometry is not None:
            object.__setattr__(stream, "video_geometry", geometry)
    if not (video or audio):
        raise WebClipError("The source does not contain audio or video.")
    return duration, video, audio


def _video_geometry_from_track(video: dict) -> VideoGeometry | None:
    try:
        width, height = int(video["width"]), int(video["height"])
    except (TypeError, ValueError, KeyError):
        return None
    if width <= 0 or height <= 0:
        return None

    sample_aspect_ratio = 1.0
    raw_sar = video.get("sample_aspect_ratio")
    if isinstance(raw_sar, str) and ":" in raw_sar:
        try:
            numerator, denominator = raw_sar.split(":", 1)
            parsed_sar = float(numerator) / float(denominator)
            if not math.isfinite(parsed_sar) or parsed_sar <= 0:
                return None
            sample_aspect_ratio = parsed_sar
        except (TypeError, ValueError, ZeroDivisionError):
            return None

    rotation = None
    for side_data in video.get("side_data_list", []):
        if "rotation" not in side_data or side_data.get("rotation") is None:
            continue
        try:
            candidate = float(side_data["rotation"])
        except (TypeError, ValueError):
            return None
        if not math.isfinite(candidate):
            return None
        rotation = candidate
        break
    if rotation is None:
        tags = video.get("tags") or {}
        if "rotate" in tags:
            try:
                rotation = float(tags["rotate"])
            except (TypeError, ValueError):
                return None
            if not math.isfinite(rotation):
                return None
        else:
            rotation = 0.0

    normalized_rotation = rotation % 360.0
    nearest_quarter_turn = round(normalized_rotation / 90.0) * 90.0 % 360.0
    distance = abs((normalized_rotation - nearest_quarter_turn + 180.0) % 360.0 - 180.0)
    if distance > 0.5:
        return None
    rotated = nearest_quarter_turn in {90.0, 270.0}
    return VideoGeometry(width, height, sample_aspect_ratio, rotated)


def _probe_video_geometry(stream: MediaStream) -> VideoGeometry | None:
    if stream.geometry_probed:
        return stream.video_geometry
    object.__setattr__(stream, "geometry_probed", True)
    with _media_inputs([stream]) as paths:
        command = [
            _media_binary("ffprobe"), "-v", "error", "-rw_timeout", "12000000",
            "-show_streams", "-of", "json", *stream.input_options(), paths[0],
        ]
        try:
            result = subprocess.run(
                command, capture_output=True, encoding="utf-8", errors="replace", timeout=35,
                check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if result.returncode:
                return None
            payload = json.loads(result.stdout)
        except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
            return None

    video = next((
        track for track in payload.get("streams", [])
        if track.get("codec_type") == "video" and not track.get("disposition", {}).get("attached_pic")
    ), None)
    geometry = _video_geometry_from_track(video) if video is not None else None
    if geometry is not None:
        object.__setattr__(stream, "video_geometry", geometry)
    return geometry


def _even_nearest(value: float) -> int:
    return max(2, int(math.floor(value / 2 + 0.5)) * 2)


def _even_ceil(value: int) -> int:
    return max(2, (value + 1) // 2 * 2)


def _video_resolution_options(geometry: VideoGeometry) -> list[dict]:
    if geometry.rotated:
        source_width, source_height = geometry.height, geometry.width
        display_width, display_height = float(geometry.height), geometry.width * geometry.sample_aspect_ratio
    else:
        source_width, source_height = geometry.width, geometry.height
        display_width, display_height = geometry.width * geometry.sample_aspect_ratio, float(geometry.height)

    source_width, source_height = _even_ceil(source_width), _even_ceil(source_height)
    aspect_ratio = display_width / display_height
    options = [{"id": "source", "width": source_width, "height": source_height}]
    seen = {(source_width, source_height)}
    for resolution_id, long_bound, short_bound in _RESOLUTION_BOUNDS:
        if aspect_ratio >= 1:
            bound_width, bound_height = long_bound, short_bound
        else:
            bound_width, bound_height = short_bound, long_bound
        max_width = min(source_width, bound_width)
        max_height = min(source_height, bound_height)
        scale = min(
            1.0,
            max_width / display_width,
            max_height / display_height,
        )
        width = _even_nearest(display_width * scale)
        height = _even_nearest(display_height * scale)
        if width > source_width or height > source_height or (width, height) in seen:
            continue
        if width == source_width and height == source_height:
            continue
        options.append({"id": resolution_id, "width": width, "height": height})
        seen.add((width, height))
    return options


def _source_address(url: str) -> str:
    parts = urlsplit(url)
    # Signed CDN queries can authorize source access. Keep only public provenance.
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))[:2048]


def _prepare_youtube_playlist(source: YouTubeSource, kind: Literal["video", "audio"], staging: Path):
    path = stage_youtube_hls(source, staging, kind=kind, ffmpeg=_media_binary("ffmpeg"))
    content_type = "video/mp4" if kind == "video" else "audio/mp4"
    stream = MediaStream(RemoteMediaFile(source.url, content_type, "mov", path.stat().st_size, True), path)
    duration, has_video, has_audio = _probe_stream(stream)
    if (kind == "video" and not has_video) or (kind == "audio" and not has_audio):
        raise WebClipError(f"The public YouTube playlist did not provide a playable {kind} track.")
    return stream, duration, has_audio


def _open_youtube_streams(url: str, cache: Path, staging: Path):
    video = resolve_youtube(url, cache)
    opened: dict[str, MediaStream | None] = {}
    failures: list[ValueError] = []
    duration = video.duration

    def prepare(source: YouTubeSource | None) -> MediaStream | None:
        if source is None:
            return None
        if source.url not in opened:
            try:
                remote = inspect_remote_media(source.url, allowed_host_suffixes=CDN_HOSTS, headers=source.headers)
                opened[source.url] = _prepare_stream(remote, staging)
            except (RemoteMediaError, WebClipError) as error:
                failures.append(error)
                opened[source.url] = None
        return opened[source.url]

    preview = prepare(video.preview)
    preview_has_audio = bool(preview and video.preview and video.preview.has_audio)
    best_picture = prepare(video.video)
    picture = best_picture or preview
    sound = prepare(video.audio)
    if sound is None and preview_has_audio:
        sound = preview
    if sound is None and best_picture and video.video and video.video.has_audio:
        sound = best_picture

    if picture is None and video.hls_video:
        try:
            picture, track_duration, has_audio = _prepare_youtube_playlist(video.hls_video, "video", staging)
            duration = min(duration, track_duration)
            if sound is None and has_audio:
                sound = picture
        except (RemoteMediaError, WebClipError) as error:
            failures.append(error)
    if sound is None and video.hls_audio:
        try:
            sound, track_duration, _ = _prepare_youtube_playlist(video.hls_audio, "audio", staging)
            duration = min(duration, track_duration)
        except (RemoteMediaError, WebClipError) as error:
            failures.append(error)

    if preview is None:
        preview = picture or sound
        preview_has_audio = preview is not None and preview is sound
    if preview is None:
        detail = str(failures[-1]) if failures else "YouTube offered no playable public tracks."
        raise YouTubeMediaError(f"Maestro could not open this YouTube video. {detail}")
    return video.title, duration, preview, preview_has_audio, picture, sound


def _open_x_video(url: str, cache: Path, staging: Path) -> tuple[str, float, MediaStream, bool]:
    post = resolve_x_post(url, cache)
    for source in post.sources:
        try:
            remote = inspect_remote_media(source, allowed_host_suffixes=X_VIDEO_HOSTS)
            stream = _prepare_stream(remote, staging)
            duration, has_video, has_audio = _probe_stream(stream)
        except (RemoteMediaError, WebClipError):
            continue
        if has_video:
            return post.title, duration, stream, has_audio
    raise XMediaError("X could not serve a playable video for this post. Reopen the link and try again.")


def _open_public_video(provider: str, url: str, cache: Path, staging: Path) -> tuple[str, float, MediaStream, bool]:
    video = resolve_public_video(provider, url, cache)
    for source in video.sources:
        try:
            remote = inspect_remote_media(
                source.url, allowed_host_suffixes=source.cdn_hosts, headers=source.headers,
            )
            stream = _prepare_stream(remote, staging)
            duration, has_video, has_audio = _probe_stream(stream)
        except (RemoteMediaError, WebClipError):
            continue
        if has_video:
            resolved_duration = min(video.duration, duration) if video.duration > 0 else duration
            return video.title, resolved_duration, stream, has_audio
    if video.provider == "tiktok":
        embed_error = video.embed_only_error()
        if embed_error is not None:
            raise embed_error
        raise PublicVideoError(
            "Maestro found the TikTok post. Direct import is unavailable. "
            "If TikTok offers Save video, save it there and upload the file to Maestro."
        )
    raise PublicVideoError(
        f"Maestro could not open a playable public {provider_name(provider)} MP4. "
        "This video may be region-limited or no longer publicly available."
    )


def _workspace_path(root: str, workspace: str) -> Path:
    if not isinstance(workspace, str) or not workspace.strip() or workspace.startswith("__"):
        raise WebClipError("Choose a workspace for the imported clip.")
    base = Path(root).resolve()
    candidate = Path(workspace_directory(str(base), workspace))
    resolved = candidate.resolve()
    if (
        os.path.normcase(str(resolved)) != os.path.normcase(str(candidate))
        or (resolved != base and resolved.parent != base)
    ):
        raise WebClipError("The selected workspace is outside Maestro’s outputs folder.")
    if resolved == base and workspace.strip() != "default":
        raise WebClipError("Choose an existing Maestro workspace.")
    if resolved != base and not resolved.is_dir():
        raise WebClipError("The selected workspace is no longer available.")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _clip_command(
    paths: list[str], streams: list[MediaStream], start: float, duration: float,
    *, with_video: bool, audio_input: int | None, destination: Path,
    resolution: VideoResolution = "source", resolution_dimensions: tuple[int, int] | None = None,
) -> list[str]:
    command = [
        _media_binary("ffmpeg"), "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
        "-filter_threads", "2",
    ]
    for source, stream in zip(paths, streams, strict=True):
        command.extend([
            "-threads", "2", "-rw_timeout", "12000000", "-ss", _seconds(start),
            *stream.input_options(), "-i", source,
        ])
    command += ["-t", _seconds(duration)]
    if with_video:
        video_filter = "pad=ceil(iw/2)*2:ceil(ih/2)*2"
        if resolution != "source":
            if resolution_dimensions is None:
                raise WebClipError("The chosen video resolution is not available for this source.")
            width, height = resolution_dimensions
            video_filter = f"scale={width}:{height}:flags=lanczos,setsar=1," + video_filter
        video_filter += ",setpts=PTS-STARTPTS"
        command += [
            "-map", "0:V:0", "-vf", video_filter,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-fps_mode", "passthrough", "-threads", "2", "-movflags", "+faststart",
        ]
    else:
        command += ["-vn"]
    if audio_input is None:
        command += ["-an"]
    else:
        command += ["-map", f"{audio_input}:a:0", "-af", f"atrim=duration={_seconds(duration)},asetpts=PTS-STARTPTS"]
        command += ["-c:a", "aac", "-b:a", "192k"] if with_video else ["-c:a", "pcm_s16le"]
    command += ["-fs", str(CLIP_LIMIT), str(destination)]
    return command


class WebClipLibrary:
    def __init__(self, tool_cache: Path):
        self.tool_cache = tool_cache
        self.sessions: dict[str, WebClipSession] = {}
        self._lock = threading.Lock()
        self._inspect_slots = threading.BoundedSemaphore(2)
        self._render_slots = threading.BoundedSemaphore(2)

    def _prune(self) -> None:
        now = time.monotonic()
        for key in [key for key, item in self.sessions.items() if item.expires <= now]:
            self.sessions.pop(key)

    def get(self, id: str) -> WebClipSession:
        with self._lock:
            self._prune()
            session = self.sessions.get(id)
            if session is None:
                raise WebClipExpired("This preview expired. Open the link again.")
            session.touch()
            return session

    def release(self, id: str) -> None:
        # A preview response or render retains its session until its files close.
        with self._lock:
            self.sessions.pop(id, None)
            self._prune()

    def _remember(self, session: WebClipSession) -> None:
        with self._lock:
            self._prune()
            while len(self.sessions) >= SESSION_LIMIT:
                self.sessions.pop(next(iter(self.sessions)))
            self.sessions[session.id] = session

    def inspect(self, url: str) -> dict:
        url = url.strip()
        if not url or len(url) > 8192:
            raise WebClipError(
                "Paste a direct media link, YouTube video link, public X post, "
                "Vimeo video, or Instagram Reel link."
            )
        if not self._inspect_slots.acquire(blocking=False):
            raise WebClipBusy("Maestro is preparing other web previews. Try again shortly.")
        staging = None
        try:
            staging = tempfile.TemporaryDirectory(prefix="maestro-web-media-")
            directory = Path(staging.name)
            youtube_url = canonical_youtube_url(url)
            x_url = canonical_x_post_url(url) if youtube_url is None else None
            public_video = canonical_public_video_url(url) if youtube_url is None and x_url is None else None
            if youtube_url:
                title, duration, preview, preview_has_audio, picture, sound = _open_youtube_streams(
                    youtube_url, self.tool_cache, directory,
                )
                provider, source_url = "youtube", youtube_url
                has_video, has_audio = picture is not None, sound is not None
            elif x_url:
                title, duration, preview, has_audio = _open_x_video(x_url, self.tool_cache, directory)
                provider, source_url = "x", x_url
                has_video = True
                picture, sound = preview, preview if has_audio else None
                preview_has_audio = has_audio
            elif public_video:
                provider, source_url = public_video
                title, duration, preview, has_audio = _open_public_video(
                    provider, source_url, self.tool_cache, directory,
                )
                has_video = True
                picture, sound = preview, preview if has_audio else None
                preview_has_audio = has_audio
            else:
                remote = inspect_remote_media(url)
                preview = _prepare_stream(remote, directory)
                duration, has_video, has_audio = _probe_stream(preview)
                title = Path(unquote(urlsplit(remote.url).path)).stem.strip()[:160] or "Web media"
                provider, source_url = "direct", _source_address(url)
                picture, sound = (preview if has_video else None), (preview if has_audio else None)
                preview_has_audio = has_audio

            start = link_start_time(url)
            geometry = _probe_video_geometry(picture) if has_video and picture else None
            video_resolutions = _video_resolution_options(geometry) if geometry is not None else []
            session = WebClipSession(
                id=secrets.token_urlsafe(24), title=title, provider=provider, source_url=source_url, duration=duration,
                start_time=start if start < duration else 0, has_video=has_video, has_audio=has_audio,
                preview=preview, preview_has_audio=preview_has_audio, video=picture, audio=sound,
                audio_preview=preview if preview_has_audio else sound, staging=staging,
                video_resolutions=video_resolutions,
            )
            self._remember(session)
            return session.describe()
        except BaseException:
            if staging is not None:
                staging.cleanup()
            raise
        finally:
            self._inspect_slots.release()

    def inspect_upload(self, filename: str | None, source: BinaryIO) -> dict:
        """Stage and inspect one explicitly uploaded, bounded local media file."""
        if not self._inspect_slots.acquire(blocking=False):
            raise WebClipBusy("Maestro is preparing other media previews. Try again shortly.")
        staging = None
        try:
            staging = tempfile.TemporaryDirectory(prefix="maestro-web-media-upload-")
            media_path = Path(staging.name) / secrets.token_hex(12)
            size = 0
            try:
                with media_path.open("xb") as destination:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > SPOOL_LIMIT:
                            raise WebClipError("The uploaded media file exceeds the temporary preview size limit.")
                        destination.write(chunk)
            except WebClipError:
                raise
            except (OSError, ValueError) as error:
                raise WebClipError("Maestro could not read the uploaded media file.") from error
            if size <= 0:
                raise WebClipError("Choose a non-empty audio or video file.")

            input_format, content_type = _sniff_uploaded_container(media_path)
            remote = RemoteMediaFile("", content_type, input_format, size, True, limit_bytes=SPOOL_LIMIT)
            preview = MediaStream(remote, media_path)
            duration, has_video, has_audio = _probe_stream(preview)
            title = _uploaded_title(filename)
            picture = preview if has_video else None
            sound = preview if has_audio else None
            geometry = preview.video_geometry if has_video else None
            session = WebClipSession(
                id=secrets.token_urlsafe(24), title=title, provider="upload", source_url="", duration=duration,
                start_time=0, has_video=has_video, has_audio=has_audio,
                preview=preview, preview_has_audio=has_audio, video=picture, audio=sound,
                audio_preview=preview if has_audio else None, staging=staging,
                video_resolutions=_video_resolution_options(geometry) if geometry is not None else [],
            )
            self._remember(session)
            return session.describe()
        except BaseException:
            if staging is not None:
                staging.cleanup()
            raise
        finally:
            self._inspect_slots.release()

    def import_clip(
        self, id: str, *, workspace: str, save_root: str, start: float, end: float,
        mode: ClipMode, resolution: VideoResolution = "source",
    ) -> dict:
        if resolution not in {"source", "1080p", "720p", "540p", "480p", "360p"}:
            raise WebClipError("Choose a supported video resolution.")
        session = self.get(id)
        if not all(math.isfinite(value) for value in (start, end)) or start < 0 or end <= start:
            raise WebClipError("Choose a valid in and out point.")
        if end > session.duration + 0.02:
            raise WebClipError("The end point is outside the source duration.")
        end = min(end, session.duration)
        if end <= start or end - start + 1e-9 < min(0.05, session.duration):
            raise WebClipError("Choose a longer selection.")
        if mode == "audio_only":
            if not session.audio:
                raise WebClipError("This source has no downloadable audio.")
            streams, with_video, audio_input = [session.audio], False, 0
        else:
            if not session.video:
                raise WebClipError("This source does not contain video.")
            streams, with_video, audio_input = [session.video], True, None
            if mode == "video_audio":
                if not session.audio:
                    raise WebClipError("This source has no downloadable audio.")
                audio_input = 0
                if session.audio is not session.video:
                    streams.append(session.audio)
                    audio_input = 1

        effective_resolution: VideoResolution = "source" if mode == "audio_only" else resolution
        dimensions = None
        if with_video and effective_resolution != "source":
            option = next(
                (item for item in session.video_resolutions if item["id"] == effective_resolution),
                None,
            )
            if option is None:
                raise WebClipError("The chosen video resolution is not available for this source.")
            dimensions = (option["width"], option["height"])

        if not session.lock.acquire(blocking=False):
            raise WebClipBusy("This selection is already being imported.")
        try:
            target = _workspace_path(save_root, workspace)
            key = (str(target), start, end, mode, effective_resolution)
            previous = session.receipts.get(key)
            if previous is not None and (target / previous["name"]).is_file():
                return previous
            if not self._render_slots.acquire(blocking=False):
                raise WebClipBusy("Maestro is importing other clips. Try again shortly.")
            try:
                asset = self._write_excerpt(
                    session, streams, with_video, audio_input, start, end, mode, target, workspace,
                    resolution=effective_resolution, resolution_dimensions=dimensions,
                )
                session.receipts[key] = asset
                return asset
            finally:
                self._render_slots.release()
        finally:
            session.lock.release()

    def create_character_from_clip(
        self, id: str, *, clip_id: str, name: str, use_video_voice: bool, save_root: str,
    ) -> dict:
        session = self.get(id)
        clean_name = " ".join(str(name or "").strip().split())[:120]
        if not clean_name:
            raise WebClipError("Give this character a name.")
        key = (clip_id, clean_name, bool(use_video_voice))
        if not session.lock.acquire(blocking=False):
            raise WebClipBusy("A web media action is already running for this preview.")
        try:
            previous = session.characters.get(key)
            if previous is not None:
                return previous

            receipt = next(
                (item for item in session.receipts.values() if item.get("id") == clip_id),
                None,
            )
            if receipt is None:
                raise WebClipError("Save this video clip before creating a character.")
            if receipt.get("type") != "video":
                raise WebClipError("Choose a saved video clip for this character.")

            workspace_path = _workspace_path(save_root, receipt.get("workspace"))
            try:
                visual_path = Path(str(receipt.get("source_path") or "")).resolve(strict=True)
                visual_path.relative_to(workspace_path.resolve(strict=True))
            except (OSError, ValueError) as error:
                raise WebClipError("The saved video clip is outside its workspace or no longer available.") from error
            if not visual_path.is_file():
                raise WebClipError("The saved video clip is no longer available.")

            if use_video_voice:
                try:
                    media_info = probe_media(str(visual_path), ffprobe=_media_binary("ffprobe"))
                except (OSError, EditorProjectError, subprocess.TimeoutExpired) as error:
                    raise WebClipError("Maestro could not verify the saved video audio track.") from error
                if media_info.get("type") != "video" or not media_info.get("has_audio"):
                    raise WebClipError("Choose a saved video clip with an audio track to use its voice.")

            from services import character_library

            try:
                character = character_library.create_character(
                    name=clean_name,
                    visual_path=str(visual_path),
                    visual_type="video",
                    use_video_voice=bool(use_video_voice),
                    visual_root=workspace_path,
                )
            except ValueError as error:
                raise WebClipError(str(error)) from error
            session.characters[key] = character
            return character
        finally:
            session.lock.release()

    @staticmethod
    def _write_excerpt(
        session, streams, with_video, audio_input, start, end, mode, target, workspace,
        *, resolution: VideoResolution, resolution_dimensions: tuple[int, int] | None,
    ):
        media_type = "video" if with_video else "audio"
        ext = ".mp4" if with_video else ".wav"
        token = secrets.token_hex(6)
        title = _safe_output_stem(session.title)
        filename = f"{title} - Web clip {token}{ext}"
        media_path = target / filename
        sidecar = media_path.with_suffix(".meta.json")
        with tempfile.TemporaryDirectory(prefix=".web-clip-", dir=target) as working:
            excerpt = Path(working) / f"excerpt{ext}"
            with _media_inputs(streams) as paths:
                command = _clip_command(
                    paths, streams, start, end - start, with_video=with_video,
                    audio_input=audio_input, destination=excerpt, resolution=resolution,
                    resolution_dimensions=resolution_dimensions,
                )
                try:
                    _run_ffmpeg(command, timeout=300)
                except (ValueError, RuntimeError, TimeoutError) as error:
                    LOGGER.warning("Web clip cut failed for provider %s (%s)", session.provider, type(error).__name__)
                    raise WebClipError("Maestro could not trim this selection. Try opening the source again.") from error
            try:
                size = excerpt.stat().st_size
                info = probe_media(str(excerpt), ffprobe=_media_binary("ffprobe"))
            except (OSError, EditorProjectError, subprocess.TimeoutExpired) as error:
                raise WebClipError("The imported excerpt could not be verified.") from error
            allowed_error = 0.04 + (1 / max(info["fps"], 1) if with_video else 0)
            if size <= 0 or size >= CLIP_LIMIT or info["duration"] <= 0:
                raise WebClipError("The selected range produced an empty or oversized clip.")
            if abs(info["duration"] - (end - start)) > allowed_error:
                raise WebClipError("The source ended before the selected range could be cut accurately.")
            if bool(info["has_audio"]) != (audio_input is not None) or (with_video and not info["width"]):
                raise WebClipError("The imported clip did not contain the requested tracks.")

            created_at = time.time()
            metadata_path = Path(working) / "excerpt.meta.json"
            metadata = {
                "timestamp": created_at,
                "web_import": {
                    "provider": session.provider, "title": session.title,
                    "start_time": start, "end_time": end, "mode": mode, "resolution": resolution,
                },
            }
            if session.provider != "upload":
                metadata["web_import"]["url"] = session.source_url
            metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
            os.replace(metadata_path, sidecar)
            try:
                os.replace(excerpt, media_path)
            except OSError:
                sidecar.unlink(missing_ok=True)
                raise

        resolved_media_path = media_path.resolve(strict=True)
        try:
            resolved_media_path.relative_to(target.resolve(strict=True))
        except (OSError, ValueError) as error:
            raise WebClipError("The imported clip is outside the selected workspace.") from error
        return {
            "id": f"web-clip-{token}", "name": filename, "display_name": f"{session.title} - Web clip",
            "type": media_type, "origin": "output", "workspace": workspace, "favorite": False,
            "source_path": str(resolved_media_path),
            "url": f"/api/v1/file/{quote(filename)}?{urlencode({'workspace': workspace})}",
            "duration": info["duration"], "width": info["width"], "height": info["height"],
            "fps": info["fps"], "has_audio": info["has_audio"],
            "size": size, "created_at": created_at,
        }
