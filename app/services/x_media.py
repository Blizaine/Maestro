"""Resolve native video attached to public X posts."""

from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from services.web_media_extractor import MediaExtractorError, run_public_extractor


_POST_HOSTS = {"x.com", "www.x.com", "mobile.x.com", "twitter.com", "www.twitter.com", "mobile.twitter.com"}
_POST_PATH = re.compile(r"/(?:[A-Za-z0-9_]{1,15}|i/web)/status/[1-9][0-9]{0,19}(?:/video/[1-9][0-9]?)?/?")
X_VIDEO_HOSTS = ("video.twimg.com",)
_RESTRICTED = {"private", "premium_only", "subscriber_only", "needs_auth"}


class XMediaError(ValueError):
    """An X post did not provide an accessible video."""


@dataclass(frozen=True)
class XPostVideo:
    title: str
    sources: tuple[str, ...]


def canonical_x_post_url(url: str) -> str | None:
    """Recognize a single X post or its individual video link."""
    parts = urlsplit(url)
    if (parts.hostname or "").lower().rstrip(".") not in _POST_HOSTS:
        return None
    if (
        parts.scheme not in {"http", "https"} or parts.username is not None
        or parts.password is not None or "\\" in parts.netloc
        or parts.port not in {None, 80 if parts.scheme == "http" else 443}
        or any(ord(character) < 32 or ord(character) == 127 for character in url)
        or not _POST_PATH.fullmatch(parts.path)
    ):
        raise XMediaError("Paste a public X post link that contains an uploaded video.")
    return "https://x.com" + parts.path.rstrip("/")


def _video_sources(entry: dict) -> tuple[str, ...]:
    def is_public_mp4(item):
        if (
            not isinstance(item, dict) or item.get("ext") != "mp4" or item.get("protocol") != "https"
            or item.get("has_drm") or item.get("vcodec") == "none"
            or not isinstance(item.get("url"), str)
        ):
            return False
        try:
            parts = urlsplit(item["url"])
            return (
                parts.scheme == "https" and parts.hostname in X_VIDEO_HOSTS
                and parts.username is None and parts.password is None and parts.port in {None, 443}
            )
        except ValueError:
            return False

    def quality(item):
        def number(key):
            value = item.get(key)
            return value if isinstance(value, (int, float)) else 0

        return (item.get("acodec") != "none", number("height"), number("tbr"))

    candidates = sorted(filter(is_public_mp4, entry.get("formats") or []), key=quality, reverse=True)
    return tuple(dict.fromkeys(item["url"] for item in candidates))[:4]


def resolve_x_post(canonical_url: str, cache: Path) -> XPostVideo:
    if canonical_x_post_url(canonical_url) != canonical_url:
        raise XMediaError("Paste a standard public X post link.")
    try:
        result = run_public_extractor(canonical_url, cache, extractor="twitter")
    except MediaExtractorError as error:
        raise XMediaError(str(error)) from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise XMediaError("The X preview could not be opened in time.") from error
    if result.returncode != 0:
        message = result.stderr.lower()
        if any(indicator in message for indicator in ("log in", "login", "sign in", "protected", "private")):
            raise XMediaError("This X post requires account access. Paste a publicly available video post.")
        if "no video" in message or "no media" in message:
            raise XMediaError("This X post does not contain a playable public video.")
        raise XMediaError("X could not open this post. Check the link and try again.")
    try:
        info = json.loads(result.stdout)
    except (TypeError, ValueError) as error:
        raise XMediaError("X returned an unreadable preview response.") from error
    if not isinstance(info, dict):
        raise XMediaError("X returned an unreadable preview response.")
    if info.get("availability") in _RESTRICTED:
        raise XMediaError("This X post requires account access. Paste a publicly available video post.")
    entries = info.get("entries")
    if not isinstance(entries, list):
        entries = [info]
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("availability") in _RESTRICTED:
            continue
        sources = _video_sources(entry)
        if sources:
            title = str(entry.get("title") or info.get("title") or "X video").strip()[:160]
            return XPostVideo(title or "X video", sources)
    raise XMediaError("This X post did not provide an importable public MP4 video.")
