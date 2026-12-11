from __future__ import annotations

import ipaddress
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(_ROOT / "app"))

from services import web_media_source, youtube_hls
from services.web_media_source import RemoteMediaError
from services.youtube_media import YouTubeSource


class FakeResponse:
    def __init__(self, body: bytes, *, status: int = 200, headers: dict[str, str] | None = None):
        self.status = status
        self.headers = headers or {}
        self._body = body
        self._position = 0
        self.closed = False

    def read(self, amount: int, decode_content: bool = False) -> bytes:
        chunk = self._body[self._position:self._position + amount]
        self._position += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


class FakePool:
    def __init__(self):
        self.cleared = False

    def clear(self) -> None:
        self.cleared = True


def _source(url: str = "https://rr1.googlevideo.com/playlist.m3u8") -> YouTubeSource:
    return YouTubeSource(url, {"User-Agent": "YouTubeFixture/1.0", "Referer": "https://www.youtube.com/"}, False)


def _hls_playlist(*uris: str) -> bytes:
    lines = [
        "#EXTM3U",
        "#EXT-X-VERSION:1",
        "#EXT-X-PLAYLIST-TYPE:VOD",
        "#EXT-X-TARGETDURATION:5",
    ]
    for index, uri in enumerate(uris):
        lines.extend((f"#EXTINF:{4.25 + index},", uri))
    lines.append("#EXT-X-ENDLIST")
    return ("\n".join(lines) + "\n").encode("utf-8")


def _install_http_fakes(monkeypatch, responses: dict[str, tuple]):
    monkeypatch.setattr(
        web_media_source,
        "_resolve_public_addresses",
        lambda host, port: (ipaddress.ip_address("93.184.216.34"),),
    )
    contexts = []
    calls = []

    def request(url, **kwargs):
        assert kwargs["require_https"] is True
        target = web_media_source._validate_target(url, kwargs["allowed_host_suffixes"])
        calls.append(target.url)
        if target.scheme != "https":
            raise RemoteMediaError("HTTPS is required for YouTube HLS media.")
        response_values = responses[urlsplit(target.path).path]
        payload, headers = response_values[:2]
        status = response_values[2] if len(response_values) > 2 else 200
        response = FakeResponse(payload, status=status, headers=headers)
        pool = FakePool()
        context = web_media_source._ResponseContext(
            response=response,
            pool=pool,
            target=target,
            request_headers=kwargs["request_headers"],
        )
        contexts.append(context)
        return context

    monkeypatch.setattr(web_media_source, "_request_with_redirects", request)
    return calls, contexts


def _install_fake_ffmpeg(monkeypatch, observations: list[dict]):
    def run(command, **kwargs):
        playlist = Path(command[command.index("-i") + 1])
        observations.append({
            "command": list(command),
            "playlist": playlist.read_text(encoding="utf-8"),
            "segment_files": tuple(sorted(item.name for item in playlist.parent.iterdir() if item.is_file())),
        })
        Path(command[-1]).write_bytes(b"browser-playable-track")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(youtube_hls.subprocess, "run", run)


def test_stages_video_hls_with_bounded_segments_and_local_file_only_ffmpeg(monkeypatch):
    manifest_url = "https://rr1.googlevideo.com/playlist.m3u8"
    segment_urls = (
        "https://rr1.googlevideo.com/video/seg0",
        "https://rr1.googlevideo.com/video/seg1",
    )
    responses = {
        "/playlist.m3u8": (_hls_playlist(*segment_urls), {}),
        "/video/seg0": (b"ts-first-segment", {}),
        "/video/seg1": (b"ts-second-segment", {}),
    }
    calls, contexts = _install_http_fakes(monkeypatch, responses)
    observations = []
    _install_fake_ffmpeg(monkeypatch, observations)

    with tempfile.TemporaryDirectory() as folder:
        staging = Path(folder)
        result = youtube_hls.stage_youtube_hls(_source(manifest_url), staging, kind="video", ffmpeg="ffmpeg")

        assert result.name == "youtube-video.mp4"
        assert result.read_bytes() == b"browser-playable-track"
        assert sorted(item.name for item in staging.iterdir()) == [result.name]

    assert calls == [manifest_url, *segment_urls]
    assert all(context.response.closed and context.pool.cleared for context in contexts)
    invocation = observations[0]
    assert invocation["playlist"].count("#EXTINF:") == 2
    assert "#EXTINF:4.25," in invocation["playlist"]
    assert "#EXTINF:5.25," in invocation["playlist"]
    assert "#EXT-X-VERSION:3" in invocation["playlist"]
    assert "segment-0000.ts" in invocation["playlist"]
    assert "segment-0001.ts" in invocation["playlist"]
    assert set(invocation["segment_files"]) == {"segment-0000.ts", "segment-0001.ts", "track.m3u8"}
    command = invocation["command"]
    assert command[command.index("-protocol_whitelist") + 1] == "file"
    assert command[command.index("-c:v") + 1] == "copy"
    assert command[command.index("-map", command.index("-map") + 1) + 1] == "0:a:0?"
    assert command[command.index("-c:a") + 1] == "copy"
    assert "http" not in command[command.index("-protocol_whitelist") + 1]


def test_stages_id3_prefixed_aac_hls_to_m4a_with_audio_copy(monkeypatch):
    manifest_url = "https://rr1.googlevideo.com/audio.m3u8?sig=private"
    segment_url = "https://rr1.googlevideo.com/audio/seg0?sig=private"
    responses = {
        "/audio.m3u8": (_hls_playlist(segment_url), {}),
        "/audio/seg0": (b"ID3\x04\x00\x00\x00aac-payload", {}),
    }
    _install_http_fakes(monkeypatch, responses)
    observations = []
    _install_fake_ffmpeg(monkeypatch, observations)

    with tempfile.TemporaryDirectory() as folder:
        result = youtube_hls.stage_youtube_hls(
            _source(manifest_url), Path(folder), kind="audio", ffmpeg="ffmpeg",
        )
        assert result.name == "youtube-audio.m4a"
        assert result.is_file()

    command = observations[0]["command"]
    assert command[command.index("-c:a") + 1] == "copy"
    assert "segment-0000.aac" in observations[0]["playlist"]
    assert "private" not in observations[0]["playlist"]


def test_rejects_http_source_before_fetching(monkeypatch):
    calls = []

    def request(*args, **kwargs):
        calls.append(args[0])
        raise RemoteMediaError("HTTPS is required for YouTube HLS media.")

    monkeypatch.setattr(web_media_source, "_request_with_redirects", request)
    with tempfile.TemporaryDirectory() as folder:
        with pytest.raises(RemoteMediaError, match="HTTPS"):
            youtube_hls.stage_youtube_hls(
                _source("http://rr1.googlevideo.com/playlist.m3u8"),
                Path(folder), kind="video", ffmpeg="ffmpeg",
            )
        assert list(Path(folder).iterdir()) == []
    assert calls == ["http://rr1.googlevideo.com/playlist.m3u8"]


def test_rejects_unallowlisted_segment_host_and_cleans_scratch(monkeypatch):
    manifest = "https://rr1.googlevideo.com/playlist.m3u8"
    playlist = _hls_playlist("https://media.attacker.test/segment.ts")
    calls, _ = _install_http_fakes(monkeypatch, {"/playlist.m3u8": (playlist, {})})
    observations = []
    _install_fake_ffmpeg(monkeypatch, observations)

    with tempfile.TemporaryDirectory() as folder:
        with pytest.raises(RemoteMediaError, match="host is not allowed"):
            youtube_hls.stage_youtube_hls(_source(manifest), Path(folder), kind="video", ffmpeg="ffmpeg")
        assert list(Path(folder).iterdir()) == []

    assert calls == [manifest]
    assert observations == []


def test_rejects_encrypted_playlist_without_leaving_scratch(monkeypatch):
    manifest = "https://rr1.googlevideo.com/playlist.m3u8"
    body = b"\n".join((
        b"#EXTM3U", b"#EXT-X-VERSION:1", b"#EXT-X-PLAYLIST-TYPE:VOD",
        b"#EXT-X-TARGETDURATION:5", b'#EXT-X-KEY:METHOD=AES-128,URI="key.bin"',
        b"#EXTINF:5,", b"https://rr1.googlevideo.com/segment.ts", b"#EXT-X-ENDLIST",
    ))
    calls, _ = _install_http_fakes(monkeypatch, {"/playlist.m3u8": (body, {})})
    observations = []
    _install_fake_ffmpeg(monkeypatch, observations)

    with tempfile.TemporaryDirectory() as folder:
        with pytest.raises(RemoteMediaError, match="Encrypted"):
            youtube_hls.stage_youtube_hls(_source(manifest), Path(folder), kind="video", ffmpeg="ffmpeg")
        assert list(Path(folder).iterdir()) == []

    assert calls == [manifest]
    assert observations == []


def test_total_size_limit_applies_without_content_length(monkeypatch):
    manifest = "https://rr1.googlevideo.com/playlist.m3u8"
    segment = "https://rr1.googlevideo.com/segment.ts"
    playlist = _hls_playlist(segment)
    responses = {
        "/playlist.m3u8": (playlist, {}),
        "/segment.ts": (b"segment-too-large", {}),
    }
    _install_http_fakes(monkeypatch, responses)
    monkeypatch.setattr(youtube_hls, "_MAX_TOTAL_BYTES", len(playlist) + 4)
    observations = []
    _install_fake_ffmpeg(monkeypatch, observations)

    with tempfile.TemporaryDirectory() as folder:
        with pytest.raises(RemoteMediaError, match="size limit"):
            youtube_hls.stage_youtube_hls(_source(manifest), Path(folder), kind="video", ffmpeg="ffmpeg")
        assert list(Path(folder).iterdir()) == []

    assert observations == []


def test_rejects_unknown_playlist_extras_before_downloading_segments(monkeypatch):
    manifest = "https://rr1.googlevideo.com/playlist.m3u8"
    body = b"\n".join((
        b"#EXTM3U", b"#EXT-X-VERSION:1", b"#EXT-X-PLAYLIST-TYPE:VOD",
        b"#EXT-X-TARGETDURATION:5", b"#EXT-X-MAP:URI=\"init.mp4\"",
        b"#EXTINF:5,", b"https://rr1.googlevideo.com/segment.ts", b"#EXT-X-ENDLIST",
    ))
    calls, _ = _install_http_fakes(monkeypatch, {"/playlist.m3u8": (body, {})})

    with tempfile.TemporaryDirectory() as folder:
        with pytest.raises(RemoteMediaError, match="unsupported directive"):
            youtube_hls.stage_youtube_hls(_source(manifest), Path(folder), kind="video", ffmpeg="ffmpeg")
        assert list(Path(folder).iterdir()) == []
    assert calls == [manifest]


def test_accepts_finished_playlist_without_optional_version_or_type():
    body = b"\n".join((
        b"#EXTM3U", b"#EXT-X-TARGETDURATION:5", b"#EXTINF:4.25,",
        b"https://rr1.googlevideo.com/segment.ts", b"#EXT-X-ENDLIST",
    ))
    parsed = youtube_hls._parse_playlist(body)
    assert parsed.target_duration == 5
    assert parsed.segments[0].duration == "4.25"


def test_http_error_is_safe_and_leaves_no_partial_output(monkeypatch):
    manifest = "https://rr1.googlevideo.com/playlist.m3u8?sig=private"
    _install_http_fakes(monkeypatch, {"/playlist.m3u8": (b"private-url-body", {}, 403)})
    observations = []
    _install_fake_ffmpeg(monkeypatch, observations)

    with tempfile.TemporaryDirectory() as folder:
        with pytest.raises(RemoteMediaError) as error:
            youtube_hls.stage_youtube_hls(_source(manifest), Path(folder), kind="video", ffmpeg="ffmpeg")
        assert "private" not in str(error.value)
        assert list(Path(folder).iterdir()) == []
    assert observations == []
