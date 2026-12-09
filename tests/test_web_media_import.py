"""Exercise the Editor web clip routes and real FFmpeg range trims."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(_ROOT / "app"))

from fastapi import FastAPI
from fastapi.testclient import TestClient

from services import web_media_import, web_media_routes, x_media
from services.web_media_import import ROUTE, WebClipLibrary
from services.web_media_source import RemoteMediaError, RemoteMediaFile
from services.x_media import XMediaError, XPostVideo, canonical_x_post_url, resolve_x_post
from services.youtube_media import (
    YouTubeMediaError, YouTubeSource, YouTubeVideo, _format_sets, _hls_formats, canonical_youtube_url, link_start_time,
)
from services.web_media_providers import PublicVideo, PublicVideoSource


class WebClipBody:
    def __init__(self, data: bytes, range_header: str | None):
        self.data = data
        self.status = 200
        self.headers = {"Content-Length": str(len(data)), "Accept-Ranges": "bytes"}
        if range_header is not None:
            start, end = re.fullmatch(r"bytes=(\d+)-(\d*)", range_header).groups()
            first = int(start)
            last = int(end) if end else len(data) - 1
            self.data = data[first:last + 1]
            self.status = 206
            self.headers = {
                "Content-Range": f"bytes {first}-{last}/{len(data)}",
                "Content-Length": str(len(self.data)), "Accept-Ranges": "bytes",
            }

    def iter_bytes(self):
        for first in range(0, len(self.data), 64 * 1024):
            yield self.data[first:first + 64 * 1024]

    def close(self):
        pass


class XImportSelectionTests(unittest.TestCase):
    def test_post_and_individual_video_links(self):
        link = "https://mobile.twitter.com/sample/status/2129252453170499973/video/2?s=20"
        self.assertEqual(
            canonical_x_post_url(link),
            "https://x.com/sample/status/2129252453170499973/video/2",
        )
        self.assertEqual(
            canonical_x_post_url("https://x.com/i/web/status/2129252453170499973"),
            "https://x.com/i/web/status/2129252453170499973",
        )
        self.assertIsNone(canonical_x_post_url("https://example.test/sample/status/123"))
        for link in ("https://x.com/sample", "https://user@x.com/i/status/123", "https://x.com:8443/i/status/123"):
            with self.subTest(link=link), self.assertRaises(XMediaError):
                canonical_x_post_url(link)

    def test_public_native_sources_allow_missing_codec_metadata(self):
        post = "https://x.com/sample/status/123"
        muxed = "https://video.twimg.com/clip.mp4"
        small = "https://video.twimg.com/small.mp4"
        native_formats = [
            {"url": muxed, "ext": "mp4", "protocol": "https", "height": 1376},
            {"url": small, "ext": "mp4", "protocol": "https", "height": 480},
            {"url": "https://example.test/clip.mp4", "ext": "mp4", "protocol": "https", "height": 2160},
            {"url": "https://video.twimg.com/protected.mp4", "ext": "mp4", "protocol": "https", "has_drm": True},
        ]
        result = subprocess.CompletedProcess([], 0, json.dumps({
            "entries": [
                {"title": "Restricted attachment", "availability": "private", "formats": native_formats},
                {"title": "Public attachment", "formats": native_formats},
            ],
        }), "")
        with patch.object(x_media, "run_public_extractor", return_value=result) as extractor:
            video = resolve_x_post(post, Path("unused"))
        extractor.assert_called_once_with(post, Path("unused"), extractor="twitter")
        self.assertEqual(video, XPostVideo("Public attachment", (muxed, small)))

    def test_private_post_and_post_without_mp4_are_distinct_errors(self):
        post = "https://x.com/sample/status/123"
        for metadata, message in [
            ({"availability": "private"}, "requires account access"),
            ({"title": "Photo post"}, "did not provide an importable public MP4"),
        ]:
            with self.subTest(metadata=metadata), patch.object(
                x_media, "run_public_extractor",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(metadata), ""),
            ), self.assertRaisesRegex(XMediaError, message):
                resolve_x_post(post, Path("unused"))


class YouTubeImportSelectionTests(unittest.TestCase):
    def test_single_video_and_timestamps(self):
        link = "https://youtu.be/YE7VzlLtp-4?t=1m23s"
        self.assertEqual(canonical_youtube_url(link), "https://www.youtube.com/watch?v=YE7VzlLtp-4")
        self.assertEqual(link_start_time(link), 83)
        self.assertEqual(link_start_time("https://sample.example/movie.mp4#t=12.5,17"), 12.5)
        self.assertEqual(
            canonical_youtube_url("https://m.youtube.com/shorts/YE7VzlLtp-4"),
            "https://www.youtube.com/watch?v=YE7VzlLtp-4",
        )
        self.assertIsNone(canonical_youtube_url("https://youtube.example/watch?v=YE7VzlLtp-4"))
        with self.assertRaises(YouTubeMediaError):
            canonical_youtube_url("https://www.youtube.com/playlist?list=123")
        with self.assertRaises(YouTubeMediaError):
            canonical_youtube_url("https://user@www.youtube.com/watch?v=YE7VzlLtp-4")

    def test_prefers_muxed_preview_and_independent_original_audio(self):
        def track(name, *, v="none", a="none", size=0, drm=False, ext="mp4"):
            return {
                "protocol": "https", "ext": ext, "url": f"https://rr1.googlevideo.com/{name}",
                "vcodec": v, "acodec": a, "height": size, "has_drm": drm,
            }

        preview, video, audio = _format_sets({"formats": [
            track("muxed", v="avc1", a="mp4a", size=360),
            track("1080", v="av01", size=1080),
            track("protected", v="avc1", size=1080, drm=True),
            track("audio", a="mp4a", ext="m4a"),
        ]})
        self.assertTrue(preview.has_audio)
        self.assertTrue(preview.url.endswith("/muxed"))
        self.assertTrue(video.url.endswith("/1080"))
        self.assertTrue(audio.url.endswith("/audio"))

    def test_public_hls_tracks_with_unknown_audio_codec_are_selectable(self):
        def playlist(name, *, codec="none", height=None, note=""):
            return {
                "protocol": "m3u8_native", "ext": "mp4", "url": f"https://manifest.googlevideo.com/{name}",
                "vcodec": codec, "acodec": None, "height": height, "format_note": note,
            }

        info = {"formats": [
            playlist("audio-low", note="Default, low"),
            playlist("audio-high", note="Default, high"),
            playlist("avc", codec="avc1.640028", height=1080),
            playlist("paid", codec="avc1.640028", height=1080, note="Premium"),
        ]}
        self.assertEqual(_format_sets(info), (None, None, None))
        video, audio = _hls_formats(info)
        self.assertTrue(video.url.endswith("/avc"))
        self.assertTrue(audio.url.endswith("/audio-high"))
        self.assertTrue(audio.has_audio)


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "FFmpeg and FFprobe are required.")
class WebClipRouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ffmpeg = shutil.which("ffmpeg")
        cls.ffprobe = shutil.which("ffprobe")
        def create_fixture(path, size, duration):
            subprocess.run([
                cls.ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin",
                "-f", "lavfi", "-i", f"testsrc2=size={size}:rate=30:duration={duration}",
                "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=48000:duration={duration}",
                "-c:v", "libx264", "-threads", "2", "-g", "60", "-c:a", "aac",
                "-movflags", "+faststart", str(path),
            ], check=True, timeout=45, capture_output=True)

        with tempfile.TemporaryDirectory() as folder:
            fixture = Path(folder) / "fixture.mp4"
            create_fixture(fixture, "192x108", 8)
            cls.media = fixture.read_bytes()
            landscape = Path(folder) / "landscape.mp4"
            create_fixture(landscape, "1280x720", 4)
            cls.landscape_media = landscape.read_bytes()
            portrait = Path(folder) / "portrait.mp4"
            create_fixture(portrait, "720x1280", 4)
            cls.portrait_media = portrait.read_bytes()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.workspace = Path(self.directory.name) / "outputs"
        self.workspace.mkdir()
        (self.workspace / "Web Clips").mkdir()
        self.library = WebClipLibrary(Path(self.directory.name) / "tools")
        app = FastAPI()
        app.include_router(web_media_routes.create_web_media_router(lambda: str(self.workspace), library=self.library))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.calls = []
        self.seekable = True
        test_patches = (
            patch.object(web_media_import, "inspect_remote_media", side_effect=self.inspect_file),
            patch.object(web_media_import, "open_remote_media", side_effect=self.open_file),
            patch.object(web_media_routes, "open_remote_media", side_effect=self.open_file),
            patch.object(web_media_import, "_media_binary", side_effect={"ffmpeg": self.ffmpeg, "ffprobe": self.ffprobe}.get),
        )
        for patcher in test_patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def inspect_file(self, url, *, allowed_host_suffixes=(), headers=None):
        return RemoteMediaFile(url, "video/mp4", "mov", len(self.media), self.seekable)

    def open_file(self, media, range_header=None):
        self.calls.append(range_header)
        return WebClipBody(self.media, range_header)

    def inspect(self):
        response = self.client.post(ROUTE, json={"url":"https://example.test/fixture.mp4?secret=temporary#t=1.25"})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def test_preview_range_trim_modes_and_repeatable_save(self):
        source = self.inspect()
        self.assertEqual(source["start_time"], 1.25)
        self.assertTrue(source["has_video"] and source["has_audio"])
        self.assertEqual(source["video_resolutions"], [{"id": "source", "width": 192, "height": 108}])
        preview = self.client.get(source["preview_url"], headers={"Range":"bytes=100-199"})
        self.assertEqual(preview.status_code, 206)
        self.assertEqual(preview.content, self.media[100:200])
        self.assertEqual(preview.headers["X-Content-Type-Options"], "nosniff")
        request = {
            "workspace": "Web Clips", "start_time": 2.1, "end_time": 5.1, "mode": "video_audio",
        }
        endpoint = f"{ROUTE}/{source['id']}/import"
        response = self.client.post(endpoint, json=request)
        self.assertEqual(response.status_code, 200, response.text)
        saved = response.json()
        self.assertAlmostEqual(saved["duration"], 3.0, delta=0.04)
        self.assertTrue(saved["has_audio"])
        self.assertEqual(saved["width"], 192)
        self.assertEqual(saved["origin"], "output")
        path = self.workspace / "Web Clips" / saved["name"]
        self.assertEqual(Path(saved["source_path"]).resolve(), path.resolve())
        self.assertTrue(Path(saved["source_path"]).resolve().is_relative_to((self.workspace / "Web Clips").resolve()))
        self.assertTrue(path.is_file())
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))["web_import"]
        self.assertEqual(meta["url"], "https://example.test/fixture.mp4")
        self.assertEqual(meta["start_time"], 2.1)
        self.assertEqual(self.client.post(endpoint, json=request).json(), saved)
        silence = self.client.post(endpoint, json={**request, "mode": "video_only"})
        self.assertEqual(silence.status_code, 200, silence.text)
        self.assertFalse(silence.json()["has_audio"])
        audio = self.client.post(endpoint, json={**request, "mode": "audio_only"})
        self.assertEqual(audio.status_code, 200, audio.text)
        self.assertEqual(audio.json()["type"], "audio")
        self.assertTrue(audio.json()["name"].endswith(".wav"))
        self.assertAlmostEqual(audio.json()["duration"], 3.0, places=3)
        self.assertIn("bytes=0-", self.calls)
        self.assertEqual(self.client.delete(f"{ROUTE}/{source['id']}").status_code, 204)
        self.assertEqual(self.client.get(source["preview_url"]).status_code, 404)

    def test_linear_source_is_spooled_for_seekable_preview(self):
        self.seekable = False
        source = self.inspect()
        preview = self.client.get(source["preview_url"], headers={"Range":"bytes=80-119"})
        self.assertEqual(preview.status_code, 206)
        self.assertEqual(preview.content, self.media[80:120])
        self.assertEqual(self.calls, [None])
        self.client.delete(f"{ROUTE}/{source['id']}")

    def test_unknown_geometry_omits_size_choices_but_keeps_source_import(self):
        with patch.object(web_media_import, "_video_geometry_from_track", return_value=None):
            source = self.inspect()
        self.assertNotIn("video_resolutions", source)
        imported = self.client.post(f"{ROUTE}/{source['id']}/import", json={
            "workspace": "Web Clips", "start_time": 1, "end_time": 3, "mode": "video_audio",
        })
        self.assertEqual(imported.status_code, 200, imported.text)
        self.assertEqual((imported.json()["width"], imported.json()["height"]), (192, 108))
        self.client.delete(f"{ROUTE}/{source['id']}")

    def test_landscape_resolution_options_and_full_source_save(self):
        self.media = self.landscape_media
        source = self.client.post(ROUTE, json={"url": "https://example.test/landscape.mp4"})
        self.assertEqual(source.status_code, 200, source.text)
        details = source.json()
        self.assertEqual(details["video_resolutions"], [
            {"id": "source", "width": 1280, "height": 720},
            {"id": "540p", "width": 960, "height": 540},
            {"id": "480p", "width": 854, "height": 480},
            {"id": "360p", "width": 640, "height": 360},
        ])

        endpoint = f"{ROUTE}/{details['id']}/import"
        request = {
            "workspace": "Web Clips", "start_time": 0, "end_time": details["duration"],
            "mode": "video_audio", "resolution": "540p",
        }
        response = self.client.post(endpoint, json=request)
        self.assertEqual(response.status_code, 200, response.text)
        saved = response.json()
        self.assertEqual((saved["width"], saved["height"]), (960, 540))
        self.assertTrue(saved["has_audio"])
        self.assertAlmostEqual(saved["duration"], details["duration"], delta=0.04)

        probe = subprocess.run([
            self.ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,sample_aspect_ratio",
            "-of", "json", saved["source_path"],
        ], check=True, capture_output=True, text=True, timeout=20)
        stream = json.loads(probe.stdout)["streams"][0]
        self.assertEqual((stream["width"], stream["height"]), (960, 540))
        self.assertEqual(stream["sample_aspect_ratio"], "1:1")

        repeated = self.client.post(endpoint, json=request)
        self.assertEqual(repeated.status_code, 200, repeated.text)
        self.assertEqual(repeated.json(), saved)

        smaller = self.client.post(endpoint, json={**request, "resolution": "360p"})
        self.assertEqual(smaller.status_code, 200, smaller.text)
        self.assertNotEqual(smaller.json()["id"], saved["id"])
        self.assertEqual((smaller.json()["width"], smaller.json()["height"]), (640, 360))
        metadata = json.loads(
            (self.workspace / "Web Clips" / saved["name"]).with_suffix(".meta.json").read_text(encoding="utf-8")
        )["web_import"]
        self.assertEqual(metadata["resolution"], "540p")
        self.client.delete(f"{ROUTE}/{details['id']}")

    def test_rotation_metadata_accepts_only_finite_quarter_turns(self):
        base = {"codec_type": "video", "width": 640, "height": 360, "sample_aspect_ratio": "1:1"}
        self.assertIsNone(web_media_import._video_geometry_from_track({
            **base, "side_data_list": [{"rotation": "nan"}],
        }))
        self.assertIsNone(web_media_import._video_geometry_from_track({
            **base, "tags": {"rotate": "45"},
        }))
        rotated = web_media_import._video_geometry_from_track({
            **base, "side_data_list": [{"rotation": "-90"}],
        })
        self.assertIsNotNone(rotated)
        self.assertTrue(rotated.rotated)
        self.assertEqual(web_media_import._video_resolution_options(rotated)[0], {
            "id": "source", "width": 360, "height": 640,
        })

    def test_portrait_resolution_bounds_keep_portrait_pixels_square(self):
        self.media = self.portrait_media
        source = self.client.post(ROUTE, json={"url": "https://example.test/portrait.mp4"})
        self.assertEqual(source.status_code, 200, source.text)
        details = source.json()
        self.assertEqual(details["video_resolutions"], [
            {"id": "source", "width": 720, "height": 1280},
            {"id": "540p", "width": 540, "height": 960},
            {"id": "480p", "width": 480, "height": 854},
            {"id": "360p", "width": 360, "height": 640},
        ])
        response = self.client.post(f"{ROUTE}/{details['id']}/import", json={
            "workspace": "Web Clips", "start_time": 0, "end_time": details["duration"],
            "mode": "video_audio", "resolution": "540p",
        })
        self.assertEqual(response.status_code, 200, response.text)
        saved = response.json()
        self.assertEqual((saved["width"], saved["height"]), (540, 960))
        self.assertTrue(saved["has_audio"])
        probe = subprocess.run([
            self.ffprobe, "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height,sample_aspect_ratio",
            "-of", "json", saved["source_path"],
        ], check=True, capture_output=True, text=True, timeout=20)
        stream = json.loads(probe.stdout)["streams"][0]
        self.assertEqual((stream["width"], stream["height"]), (540, 960))
        self.assertEqual(stream["sample_aspect_ratio"], "1:1")
        self.client.delete(f"{ROUTE}/{details['id']}")

    def test_saved_video_can_create_a_character_from_its_receipt(self):
        source = self.inspect()
        imported = self.client.post(f"{ROUTE}/{source['id']}/import", json={
            "workspace": "Web Clips", "start_time": 1, "end_time": 5, "mode": "video_audio",
        })
        self.assertEqual(imported.status_code, 200, imported.text)
        saved = imported.json()
        endpoint = f"{ROUTE}/{source['id']}/character"
        body = {
            "clip_id": saved["id"], "name": "  Mina   Vale ", "use_video_voice": True,
            "visual_path": "C:/outside/must-not-be-used.mp4",
        }

        with patch.object(web_media_import, "probe_media", return_value={"type": "video", "has_audio": False}):
            no_audio = self.client.post(endpoint, json=body)
        self.assertEqual(no_audio.status_code, 400, no_audio.text)

        character = {"id": "character-1", "name": "Mina Vale", "visual": {"type": "video"}}
        with patch("services.character_library.create_character", return_value=character) as create:
            response = self.client.post(endpoint, json=body)
            repeated = self.client.post(endpoint, json=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(repeated.status_code, 200, repeated.text)
        self.assertEqual(response.json(), character)
        self.assertEqual(repeated.json(), character)
        create.assert_called_once()
        arguments = create.call_args.kwargs
        expected_path = (self.workspace / "Web Clips" / saved["name"]).resolve()
        self.assertEqual(Path(arguments["visual_path"]).resolve(), expected_path)
        self.assertEqual(Path(arguments["visual_root"]).resolve(), (self.workspace / "Web Clips").resolve())
        self.assertEqual(arguments["visual_type"], "video")
        self.assertEqual(arguments["name"], "Mina Vale")
        self.assertTrue(arguments["use_video_voice"])
        invalid = self.client.post(endpoint, json={**body, "clip_id": "unknown"})
        self.assertEqual(invalid.status_code, 400)
        self.client.delete(f"{ROUTE}/{source['id']}")

    def test_x_post_preview_and_trims_preserve_public_post_provenance(self):
        canonical = "https://x.com/sample/status/123"
        video = "https://video.twimg.com/fixture.mp4?expires=123"
        blocked = "https://video.twimg.com/unavailable.mp4"

        def inspect_x(url, *, allowed_host_suffixes):
            self.assertEqual(allowed_host_suffixes, ("video.twimg.com",))
            if url == blocked:
                raise RemoteMediaError("Remote media server returned HTTP 403.")
            return self.inspect_file(url)

        with (
            patch.object(web_media_import, "resolve_x_post", return_value=XPostVideo("Public clip", (blocked, video))) as resolve,
            patch.object(web_media_import, "inspect_remote_media", side_effect=inspect_x) as probe,
        ):
            response = self.client.post(ROUTE, json={"url": canonical + "?s=20#t=2"})
            self.assertEqual(response.status_code, 200, response.text)
            source = response.json()
        resolve.assert_called_once_with(canonical, self.library.tool_cache)
        self.assertEqual(probe.call_count, 2)
        self.assertEqual(source["provider"], "x")
        self.assertEqual(source["start_time"], 2)
        self.assertTrue(source["preview_has_audio"] and source["has_video"] and source["has_audio"])
        preview = self.client.get(source["preview_url"], headers={"Range": "bytes=0-99"})
        self.assertEqual(preview.status_code, 206)
        self.assertEqual(preview.content, self.media[:100])
        for mode in ("video_audio", "audio_only", "video_only"):
            with self.subTest(mode=mode):
                result = self.client.post(f"{ROUTE}/{source['id']}/import", json={
                    "workspace": "Web Clips", "start_time": 2, "end_time": 5, "mode": mode,
                })
                self.assertEqual(result.status_code, 200, result.text)
                asset = result.json()
                self.assertAlmostEqual(asset["duration"], 3, delta=0.04)
                self.assertEqual(asset["has_audio"], mode != "video_only")
                self.assertEqual(asset["type"], "audio" if mode == "audio_only" else "video")
                path = (self.workspace / "Web Clips" / asset["name"]).with_suffix(".meta.json")
                saved = json.loads(path.read_text(encoding="utf-8"))["web_import"]
                self.assertEqual(saved["provider"], "x")
                self.assertEqual(saved["url"], canonical)
        self.assertEqual(self.client.delete(f"{ROUTE}/{source['id']}").status_code, 204)

    def test_youtube_uses_public_playlists_when_progressive_streams_return_403(self):
        published_url = "https://www.youtube.com/watch?v=YE7VzlLtp-4"
        blocked = YouTubeSource("https://rr1.googlevideo.com/file", {}, True)
        video_playlist = YouTubeSource("https://manifest.googlevideo.com/video", {}, False)
        audio_playlist = YouTubeSource("https://manifest.googlevideo.com/audio", {}, True)
        youtube = YouTubeVideo("Playlist source", 8, published_url, blocked, blocked, blocked, video_playlist, audio_playlist)

        def stage(source, directory, *, kind, ffmpeg):
            original = Path(self.directory.name) / "fixture.mp4"
            original.write_bytes(self.media)
            path = directory / ("video.mp4" if kind == "video" else "audio.m4a")
            mapping = "0:v:0" if kind == "video" else "0:a:0"
            subprocess.run(
                [ffmpeg, "-v", "error", "-i", str(original), "-map", mapping, "-c", "copy", str(path)],
                check=True, timeout=15, capture_output=True,
            )
            return path

        with (
            patch.object(web_media_import, "resolve_youtube", return_value=youtube),
            patch.object(web_media_import, "inspect_remote_media", side_effect=RemoteMediaError("Remote media server returned HTTP 403.")) as inspection,
            patch.object(web_media_import, "stage_youtube_hls", side_effect=stage) as staging,
        ):
            response = self.client.post(ROUTE, json={"url": published_url + "&t=2"})
            self.assertEqual(response.status_code, 200, response.text)
            source = response.json()
            self.assertTrue(source["has_video"] and source["has_audio"])
            self.assertFalse(source["preview_has_audio"])
            self.assertEqual(source["start_time"], 2)
            self.assertEqual(self.client.get(source["audio_preview_url"], headers={"Range": "bytes=0-1023"}).status_code, 206)
            result = self.client.post(f"{ROUTE}/{source['id']}/import", json={
                "workspace": "Web Clips", "start_time": 2, "end_time": 5, "mode": "video_audio",
            })
            self.assertEqual(result.status_code, 200, result.text)
            self.assertTrue(result.json()["has_audio"])
            self.assertAlmostEqual(result.json()["duration"], 3, delta=0.04)
            self.assertEqual(inspection.call_count, 1)
            self.assertEqual([call.kwargs["kind"] for call in staging.call_args_list], ["video", "audio"])
            self.client.delete(f"{ROUTE}/{source['id']}")

    def test_tiktok_vimeo_and_instagram_use_the_existing_trim_and_receipt_flow(self):
        examples = (
            ("tiktok", "https://www.tiktok.com/@sample/video/1234567890123456789", ("tiktokcdn.com",)),
            ("vimeo", "https://vimeo.com/76979871", ("vimeocdn.com",)),
            ("instagram", "https://www.instagram.com/reel/CdTVzexgb9s", ("cdninstagram.com",)),
        )
        for provider, url, hosts in examples:
            with self.subTest(provider=provider):
                stream_url = f"https://media.{hosts[0]}/fixture.mp4?token=temporary"
                video = PublicVideo(
                    provider, f"{provider.title()} fixture", 8, url,
                    (PublicVideoSource(stream_url, {"User-Agent": "fixture"}, hosts),),
                )
                with (
                    patch.object(web_media_import, "resolve_public_video", return_value=video),
                    patch.object(web_media_import, "inspect_remote_media", side_effect=self.inspect_file) as inspect,
                    patch.object(web_media_import, "_probe_stream", return_value=(8.0, True, True)),
                ):
                    response = self.client.post(ROUTE, json={"url": url + "?utm_source=share"})
                    self.assertEqual(response.status_code, 200, response.text)
                    source = response.json()
                    self.assertEqual(source["provider"], provider)
                    self.assertTrue(source["has_video"] and source["has_audio"])
                    self.assertEqual(inspect.call_args.kwargs["allowed_host_suffixes"], hosts)
                    self.assertEqual(inspect.call_args.kwargs["headers"], {"User-Agent": "fixture"})

                    imported = self.client.post(f"{ROUTE}/{source['id']}/import", json={
                        "workspace": "Web Clips", "start_time": 2, "end_time": 5, "mode": "video_audio",
                    })
                    self.assertEqual(imported.status_code, 200, imported.text)
                    receipt = imported.json()
                    media_path = Path(receipt["source_path"]).resolve()
                    metadata = json.loads(media_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
                    self.assertEqual(metadata["web_import"]["provider"], provider)
                    expected_url = "https://player.vimeo.com/video/76979871" if provider == "vimeo" else url
                    self.assertEqual(metadata["web_import"]["url"], expected_url)
                    self.assertTrue(media_path.is_file())
                    self.assertTrue(media_path.is_relative_to((self.workspace / "Web Clips").resolve()))
                    self.assertAlmostEqual(receipt["duration"], 3, delta=0.04)
                    self.client.delete(f"{ROUTE}/{source['id']}")

    def test_tiktok_post_with_unreadable_video_suggests_file_upload(self):
        short_link = "https://www.tiktok.com/t/ZSexample"
        hosts = ("tiktokcdn.com",)
        post_id = "7698919516109065486"
        video = PublicVideo(
            "tiktok", "Public post", 7, short_link,
            (PublicVideoSource("https://media.tiktokcdn.com/clip.mp4", {}, hosts),),
            post_id, f"https://www.tiktok.com/@nflonprime/video/{post_id}",
        )
        with (
            patch.object(web_media_import, "resolve_public_video", return_value=video),
            patch.object(
                web_media_import, "inspect_remote_media",
                side_effect=web_media_import.RemoteMediaError("Remote media server returned HTTP 403."),
            ),
        ):
            response = self.client.post(ROUTE, json={"url": short_link})
        self.assertEqual(response.status_code, 400, response.text)
        detail = response.json()["detail"]
        self.assertEqual(detail["code"], "tiktok_embed_only")
        self.assertEqual(detail["provider"], "tiktok")
        self.assertEqual(detail["post_id"], post_id)
        self.assertEqual(detail["title"], "Public post")
        self.assertEqual(detail["post_url"], f"https://www.tiktok.com/@nflonprime/video/{post_id}")
        self.assertIn("Save video", detail["message"])

    def test_uploaded_media_uses_real_local_preview_and_trim_flow(self):
        response = self.client.post(
            f"{ROUTE}/upload",
            files={"file": (r"C:\fake\Sunday Night.mp4", self.portrait_media, "text/plain")},
        )
        self.assertEqual(response.status_code, 200, response.text)
        source = response.json()
        self.assertEqual(source["provider"], "upload")
        self.assertEqual(source["title"], "Sunday Night")
        self.assertAlmostEqual(source["duration"], 4, delta=0.04)
        self.assertTrue(source["has_video"] and source["has_audio"] and source["preview_has_audio"])
        self.assertIn({"id": "480p", "width": 480, "height": 854}, source["video_resolutions"])
        session = self.library.get(source["id"])
        staging = Path(session.staging.name)
        self.assertEqual(session.preview.input_options(), ["-protocol_whitelist", "file", "-f", "mp4"])
        preview = self.client.get(source["preview_url"])
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.headers["content-type"], "video/mp4")
        self.assertEqual(preview.content, self.portrait_media)

        imported = self.client.post(f"{ROUTE}/{source['id']}/import", json={
            "workspace": "Web Clips", "start_time": 1, "end_time": 3, "mode": "video_audio",
        })
        self.assertEqual(imported.status_code, 200, imported.text)
        asset = imported.json()
        self.assertAlmostEqual(asset["duration"], 2, delta=0.04)
        self.assertTrue(asset["has_audio"])
        metadata = json.loads(
            (self.workspace / "Web Clips" / asset["name"]).with_suffix(".meta.json").read_text(encoding="utf-8")
        )["web_import"]
        self.assertEqual(metadata["provider"], "upload")
        self.assertEqual(metadata["title"], "Sunday Night")
        self.assertNotIn("url", metadata)
        self.assertEqual(self.client.delete(f"{ROUTE}/{source['id']}").status_code, 204)
        self.assertEqual(self.client.get(source["preview_url"]).status_code, 404)
        del session
        self.assertFalse(staging.exists())

    def test_empty_or_unsupported_uploads_do_not_create_preview_sessions(self):
        for name, data in (("empty.mp4", b""), ("not-video.mp4", b"not media bytes")):
            with self.subTest(name=name):
                response = self.client.post(
                    f"{ROUTE}/upload", files={"file": (name, data, "video/mp4")},
                )
                self.assertEqual(response.status_code, 400, response.text)
                self.assertEqual(self.library.sessions, {})

        with patch.object(web_media_import, "SPOOL_LIMIT", 8):
            oversized = self.client.post(
                f"{ROUTE}/upload", files={"file": ("large.mp4", self.media, "video/mp4")},
            )
        self.assertEqual(oversized.status_code, 400, oversized.text)
        self.assertEqual(self.library.sessions, {})

    def test_invalid_ranges_and_destination_are_rejected(self):
        source = self.inspect()
        endpoint = f"{ROUTE}/{source['id']}/import"
        request = {"workspace": "Web Clips", "start_time": 1, "end_time": 4, "mode": "audio_only"}
        self.assertEqual(self.client.post(endpoint, json={**request, "end_time": 12}).status_code, 400)
        self.assertEqual(self.client.post(endpoint, json={**request, "workspace": "../Outside"}).status_code, 400)
        self.assertEqual(self.client.post(endpoint, json={**request, "start_time": True}).status_code, 422)
        self.assertEqual(list((self.workspace / "Web Clips").iterdir()), [])
        self.client.delete(f"{ROUTE}/{source['id']}")


if __name__ == "__main__":
    unittest.main()
