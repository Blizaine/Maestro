"""Public social video URL and yt-dlp format selection fixtures."""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "app") not in sys.path:
    sys.path.insert(0, str(_ROOT / "app"))

from services import web_media_providers as providers


class PublicVideoProviderTests(unittest.TestCase):
    def test_canonical_urls_cover_video_and_common_share_links(self):
        examples = (
            ("https://www.tiktok.com/@scout2015/video/6718335390845095173?is_from_webapp=1", (
                "tiktok", "https://www.tiktok.com/@scout2015/video/6718335390845095173",
            )),
            ("https://vm.tiktok.com/ZMexample/", ("tiktok", "https://vm.tiktok.com/ZMexample")),
            ("https://vt.tiktok.com/ZSexample/", ("tiktok", "https://vt.tiktok.com/ZSexample")),
            ("https://www.tiktok.com/t/ZSexample/", ("tiktok", "https://www.tiktok.com/t/ZSexample")),
            ("https://vimeo.com/channels/staffpicks/76979871", (
                "vimeo", "https://player.vimeo.com/video/76979871",
            )),
            ("https://vimeo.com/76979871", (
                "vimeo", "https://player.vimeo.com/video/76979871",
            )),
            ("https://player.vimeo.com/video/76979871?h=abcdef", (
                "vimeo", "https://player.vimeo.com/video/76979871",
            )),
            ("https://www.instagram.com/reel/CdTVzexgb9s/?igsh=share", (
                "instagram", "https://www.instagram.com/reel/CdTVzexgb9s",
            )),
            ("https://www.instagram.com/share/reel/CdTVzexgb9s/", (
                "instagram", "https://www.instagram.com/share/reel/CdTVzexgb9s",
            )),
        )
        for url, expected in examples:
            with self.subTest(url=url):
                self.assertEqual(providers.canonical_public_video_url(url), expected)

    def test_existing_direct_vimeo_media_urls_stay_in_the_direct_importer(self):
        for url in (
            "https://player.vimeo.com/progressive_redirect/playback/76979871/rendition/720p/file.mp4",
            "https://player.vimeo.com/external/76979871.hd.mp4",
        ):
            with self.subTest(url=url):
                self.assertIsNone(providers.canonical_public_video_url(url))
        self.assertEqual(
            providers.canonical_public_video_url("https://vimeo.com/1234"),
            ("vimeo", "https://player.vimeo.com/video/1234"),
        )

    def test_rejects_invalid_paths_credentials_and_unexpected_ports(self):
        for url in (
            "https://www.tiktok.com/@person/photo/6718335390845095173",
            "https://user@vimeo.com/76979871",
            "https://@vimeo.com/76979871",
            "https://vimeo.com:8443/76979871",
            "https://www.instagram.com/p/CdTVzexgb9s/",
            "https://www.instagram.com/reel/not%2Fa%2Fshortcode/",
        ):
            with self.subTest(url=url):
                with self.assertRaises(providers.PublicVideoError):
                    providers.canonical_public_video_url(url)
        self.assertIsNone(providers.canonical_public_video_url("https://vm.tiktok.com.evil.test/ZMexample"))

    def test_selects_only_provider_cdn_https_progressive_mp4(self):
        def item(name, url, *, protocol="https", ext="mp4", vcodec="avc1", drm=False, height=720):
            return {
                "format_id": name, "url": url, "protocol": protocol, "ext": ext,
                "vcodec": vcodec, "acodec": "mp4a", "has_drm": drm, "height": height,
            }

        formats = [
            item("tiktok", "https://v16-webapp-prime.us.tiktok.com/video.mp4"),
            item("other-site", "https://cdn.example.test/video.mp4", height=2160),
            item("wrong-provider", "https://scontent.cdninstagram.com/video.mp4", height=2160),
            item("http", "http://v16m.tiktokcdn.com/video.mp4", protocol="http", height=2160),
            item("hls", "https://v16m.tiktokcdn.com/index.m3u8", ext="mp4", protocol="m3u8_native"),
            item("drm", "https://v16m.tiktokcdn.com/locked.mp4", drm=True),
            item("audio", "https://v16m.tiktokcdn.com/audio.mp4", vcodec="none"),
        ]
        selected = providers._video_sources({"formats": formats}, "tiktok")
        self.assertEqual([source.url for source in selected], ["https://v16-webapp-prime.us.tiktok.com/video.mp4"])
        self.assertEqual(selected[0].cdn_hosts, providers._CDN_HOSTS["tiktok"])

    def test_extractor_is_site_specific_and_private_or_hls_only_results_fail_clearly(self):
        canonical = "https://player.vimeo.com/video/17395430"
        public = {"title": "A public video", "duration": 12, "formats": [{
            "url": "https://vod-progressive.akamaized.net/clip.mp4", "protocol": "https", "ext": "mp4",
            "vcodec": "avc1", "acodec": "mp4a", "height": 720,
        }]}
        with patch.object(
            providers, "run_public_extractor",
            return_value=subprocess.CompletedProcess([], 0, json.dumps(public), ""),
        ) as extract:
            video = providers.resolve_public_video("vimeo", canonical, Path("unused"))
        extract.assert_called_once_with(canonical, Path("unused"), extractor="Vimeo")
        self.assertEqual(video.title, "A public video")
        self.assertEqual(len(video.sources), 1)

        private = {"availability": "private", "duration": 12, "formats": public["formats"]}
        hls_only = {"duration": 12, "formats": [{
            "url": "https://vod-progressive.akamaized.net/clip.m3u8", "protocol": "m3u8_native",
            "ext": "mp4", "vcodec": "avc1",
        }]}
        for metadata, message in ((private, "requires account access"), (hls_only, "progressive MP4")):
            with self.subTest(metadata=metadata), patch.object(
                providers, "run_public_extractor",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(metadata), ""),
            ), self.assertRaisesRegex(providers.PublicVideoError, message):
                providers.resolve_public_video("vimeo", canonical, Path("unused"))

    def test_tiktok_share_links_enable_the_post_and_short_link_extractors(self):
        urls = (
            "https://www.tiktok.com/t/ZSexample",
            "https://vm.tiktok.com/ZMexample",
            "https://vt.tiktok.com/ZSexample",
        )
        public_video = {"title": "Share link", "duration": 7, "formats": [{
            "url": "https://v16-webapp-prime.us.tiktok.com/video.mp4",
            "protocol": "https", "ext": "mp4", "vcodec": "h264",
        }]}
        for url in urls:
            with self.subTest(url=url), patch.object(
                providers, "run_public_extractor",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(public_video), ""),
            ) as extract:
                video = providers.resolve_public_video("tiktok", url, Path("unused"))
                self.assertEqual(video.provider, "tiktok")
                self.assertEqual(video.duration, 7)
                extract.assert_called_once_with(url, Path("unused"), extractor="TikTok,vm.tiktok")

    def test_public_tiktok_without_playable_mp4_returns_canonical_embed_details(self):
        post_id = "7698919516109065486"
        canonical = "https://www.tiktok.com/t/ZMaestroQa1"
        info = {
            "id": post_id,
            "title": "Sunday Night Football",
            "duration": 14,
            "webpage_url": f"https://www.tiktok.com/@nflonprime/video/{post_id}",
            "formats": [{
                "url": "https://cdn.example.test/video.mp4", "protocol": "https", "ext": "mp4",
                "vcodec": "h264",
            }],
        }
        with patch.object(
            providers, "run_public_extractor",
            return_value=subprocess.CompletedProcess([], 0, json.dumps(info), ""),
        ), self.assertRaises(providers.TikTokEmbedOnlyError) as caught:
            providers.resolve_public_video("tiktok", canonical, Path("unused"))
        self.assertEqual(caught.exception.detail, {
            "code": "tiktok_embed_only",
            "provider": "tiktok",
            "post_id": post_id,
            "title": "Sunday Night Football",
            "post_url": f"https://www.tiktok.com/@nflonprime/video/{post_id}",
            "message": caught.exception.detail["message"],
        })
        self.assertTrue(caught.exception.detail["message"].startswith(
            "Maestro found the TikTok post. Direct import is unavailable."
        ))
        self.assertIn("Save video", caught.exception.detail["message"])

        share_info = {"id": post_id, "title": "Shared post", "formats": []}
        with patch.object(
            providers, "run_public_extractor",
            return_value=subprocess.CompletedProcess([], 0, json.dumps(share_info), ""),
        ), self.assertRaises(providers.TikTokEmbedOnlyError) as shared:
            providers.resolve_public_video("tiktok", canonical, Path("unused"))
        self.assertEqual(shared.exception.detail["post_url"], canonical)

    def test_private_tiktok_and_invalid_ids_stay_plain_errors(self):
        canonical = "https://www.tiktok.com/t/ZSexample"
        private = {"id": "1234567890", "availability": "private", "formats": []}
        invalid_id = {"id": "１２３４５６７８９０", "formats": []}
        for metadata, message in ((private, "requires account access"), (invalid_id, "progressive MP4")):
            with self.subTest(metadata=metadata), patch.object(
                providers, "run_public_extractor",
                return_value=subprocess.CompletedProcess([], 0, json.dumps(metadata), ""),
            ), self.assertRaises(providers.PublicVideoError) as caught:
                providers.resolve_public_video("tiktok", canonical, Path("unused"))
            self.assertNotIsInstance(caught.exception, providers.TikTokEmbedOnlyError)
            self.assertIn(message, str(caught.exception))

    def test_extractor_failures_are_friendly_and_do_not_attempt_authentication(self):
        canonical = "https://www.instagram.com/reel/CdTVzexgb9s"
        with patch.object(
            providers, "run_public_extractor",
            return_value=subprocess.CompletedProcess([], 1, "", "login required"),
        ) as extract, self.assertRaisesRegex(providers.PublicVideoError, "requires account access"):
            providers.resolve_public_video("instagram", canonical, Path("unused"))
        extract.assert_called_once_with(canonical, Path("unused"), extractor="Instagram")

    def test_instagram_duration_can_be_read_from_the_selected_mp4(self):
        canonical = "https://www.instagram.com/reel/CdTVzexgb9s"
        metadata = {"title": "Public Reel", "duration": None, "formats": [{
            "url": "https://scontent.cdninstagram.com/reel.mp4", "protocol": "https", "ext": "mp4",
            "vcodec": "avc1", "acodec": "mp4a", "duration": 9.5,
        }]}
        with patch.object(
            providers, "run_public_extractor",
            return_value=subprocess.CompletedProcess([], 0, json.dumps(metadata), ""),
        ):
            video = providers.resolve_public_video("instagram", canonical, Path("unused"))
        self.assertEqual(video.duration, 9.5)


if __name__ == "__main__":
    unittest.main()
