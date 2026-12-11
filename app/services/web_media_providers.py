"""Resolve public TikTok, Vimeo, and Instagram Reels MP4 sources."""

from __future__ import annotations

import json
import math
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from services.web_media_extractor import MediaExtractorError, run_public_extractor


Provider = Literal["tiktok", "vimeo", "instagram"]

_TIKTOK_HOSTS = {
    "tiktok.com", "www.tiktok.com", "m.tiktok.com", "vm.tiktok.com", "vt.tiktok.com",
}
_VIMEO_HOSTS = {"vimeo.com", "www.vimeo.com", "m.vimeo.com", "player.vimeo.com"}
_INSTAGRAM_HOSTS = {
    "instagram.com", "www.instagram.com", "m.instagram.com", "instagr.am", "www.instagr.am",
}
_HANDLE = re.compile(r"@[A-Za-z0-9._]{1,50}\Z")
_VIDEO_ID = re.compile(r"[0-9]{6,20}\Z")
_VIMEO_ID = re.compile(r"[1-9][0-9]{0,19}\Z")
_SHORT_CODE = re.compile(r"[A-Za-z0-9_-]{3,64}\Z")
_SLUG = re.compile(r"[A-Za-z0-9_-]{1,80}\Z")
_RESTRICTED = {"private", "premium_only", "subscriber_only", "needs_auth", "unlisted"}
_DISPLAY_NAME = {"tiktok": "TikTok", "vimeo": "Vimeo", "instagram": "Instagram"}

# These are the only remote media hosts handed to Maestro's SSRF-resistant
# broker. The exact CDN set is selected only after the page URL identifies its
# provider, and the broker revalidates every redirect against the same suffixes.
_CDN_HOSTS: dict[Provider, tuple[str, ...]] = {
    "tiktok": (
        "tiktokcdn.com", "tiktokcdn-us.com", "byteoversea.com", "ibytedtos.com", "tiktokv.com",
        "v16-webapp-prime.us.tiktok.com", "v19-webapp-prime.us.tiktok.com",
    ),
    "vimeo": ("vimeocdn.com", "vod-progressive.akamaized.net", "player.vimeo.com"),
    "instagram": ("cdninstagram.com", "fbcdn.net"),
}
_EXTRACTOR: dict[Provider, str] = {
    # yt-dlp uses a separate resolver for the vm, vt, and /t/ share links.
    "tiktok": "TikTok,vm.tiktok",
    "vimeo": "Vimeo",
    "instagram": "Instagram",
}


class PublicVideoError(ValueError):
    """A supported public video link could not provide a usable source."""


class TikTokEmbedOnlyError(PublicVideoError):
    """A public TikTok post is available but has no playable direct MP4."""

    def __init__(self, post_id: str, title: str, post_url: str):
        self.detail = {
            "code": "tiktok_embed_only",
            "provider": "tiktok",
            "post_id": post_id,
            "title": title,
            "post_url": post_url,
            "message": (
                "Maestro found the TikTok post. Direct import is unavailable. "
                "If TikTok offers Save video, save it there and upload the file to Maestro."
            ),
        }
        super().__init__(self.detail["message"])


def provider_name(provider: Provider) -> str:
    return _DISPLAY_NAME[provider]


@dataclass(frozen=True)
class PublicVideoSource:
    url: str
    headers: dict[str, str]
    cdn_hosts: tuple[str, ...]


@dataclass(frozen=True)
class PublicVideo:
    provider: Provider
    title: str
    duration: float
    canonical_url: str
    sources: tuple[PublicVideoSource, ...]
    post_id: str | None = None
    post_url: str | None = None

    def embed_only_error(self) -> TikTokEmbedOnlyError | None:
        if self.provider != "tiktok" or self.post_id is None or self.post_url is None:
            return None
        return TikTokEmbedOnlyError(self.post_id, self.title, self.post_url)


def canonical_public_video_url(url: str) -> tuple[Provider, str] | None:
    """Recognize one TikTok video, Vimeo video, or Instagram Reel link."""
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().rstrip(".")
        port = parts.port
    except ValueError:
        return None

    provider: Provider | None = None
    if host in _TIKTOK_HOSTS:
        provider = "tiktok"
    elif host in _VIMEO_HOSTS:
        provider = "vimeo"
    elif host in _INSTAGRAM_HOSTS:
        provider = "instagram"
    else:
        return None

    def invalid() -> PublicVideoError:
        messages = {
            "tiktok": "Paste a public TikTok video or vm.tiktok.com/vt.tiktok.com share link.",
            "vimeo": "Paste a public Vimeo video link.",
            "instagram": "Paste a public Instagram Reel link.",
        }
        return PublicVideoError(messages[provider])

    if (
        parts.scheme not in {"http", "https"}
        or parts.username is not None or parts.password is not None
        or port not in {None, 80 if parts.scheme == "http" else 443}
        or "\\" in parts.netloc
        or any(ord(character) < 32 or ord(character) == 127 for character in url)
    ):
        raise invalid()

    segments = parts.path.strip("/").split("/") if parts.path.strip("/") else []
    if provider == "tiktok":
        if host in {"vm.tiktok.com", "vt.tiktok.com"}:
            valid = len(segments) == 1 and bool(_SHORT_CODE.fullmatch(segments[0]))
        elif len(segments) == 3 and _HANDLE.fullmatch(segments[0]) and segments[1] == "video":
            valid = bool(_VIDEO_ID.fullmatch(segments[2]))
        elif len(segments) == 2 and segments[0] == "t":
            valid = bool(_SHORT_CODE.fullmatch(segments[1]))
        else:
            valid = False
        canonical = f"https://{host}{parts.path.rstrip('/')}" if valid and host in {"vm.tiktok.com", "vt.tiktok.com"} else (
            f"https://www.tiktok.com{parts.path.rstrip('/')}" if valid else ""
        )
    elif provider == "vimeo":
        if host == "player.vimeo.com" and parts.path.startswith(("/progressive_redirect/", "/external/")):
            # Vimeo also serves direct media links on its player host. The
            # existing media broker can validate and import those as files.
            return None
        valid = False
        video_id = ""
        if host == "player.vimeo.com":
            valid = len(segments) == 2 and segments[0] == "video" and bool(_VIMEO_ID.fullmatch(segments[1]))
            video_id = segments[1] if valid else ""
        elif len(segments) == 1:
            valid = bool(_VIMEO_ID.fullmatch(segments[0]))
            video_id = segments[0] if valid else ""
        elif len(segments) == 3 and segments[0] == "channels":
            valid = bool(_SLUG.fullmatch(segments[1]) and _VIMEO_ID.fullmatch(segments[2]))
            video_id = segments[2] if valid else ""
        elif len(segments) == 4 and segments[0] == "groups" and segments[2] == "videos":
            valid = bool(_SLUG.fullmatch(segments[1]) and _VIMEO_ID.fullmatch(segments[3]))
            video_id = segments[3] if valid else ""
        elif len(segments) == 4 and segments[0] == "showcase" and segments[2] == "video":
            valid = bool(_VIMEO_ID.fullmatch(segments[1]) and _VIMEO_ID.fullmatch(segments[3]))
            video_id = segments[3] if valid else ""
        # Vimeo's normal web client now requires sign-in. For a numeric public
        # video route, use the same video's official public player endpoint;
        # that endpoint must independently expose a public progressive MP4.
        canonical = f"https://player.vimeo.com/video/{video_id}" if valid else ""
    else:
        if len(segments) == 2 and segments[0] in {"reel", "reels"}:
            valid = bool(_SHORT_CODE.fullmatch(segments[1]))
        elif len(segments) == 3 and segments[:2] == ["share", "reel"]:
            valid = bool(_SHORT_CODE.fullmatch(segments[2]))
        else:
            valid = False
        canonical = f"https://www.instagram.com{parts.path.rstrip('/')}" if valid else ""

    if not valid:
        raise invalid()
    return provider, canonical


def _finite_number(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    result = float(value)
    return result if math.isfinite(result) and result > 0 else 0.0


def _source(entry: dict, provider: Provider) -> PublicVideoSource | None:
    if (
        entry.get("ext") != "mp4" or entry.get("protocol") != "https"
        or entry.get("has_drm") or entry.get("vcodec") == "none"
        or not isinstance(entry.get("url"), str)
    ):
        return None
    try:
        parts = urlsplit(entry["url"])
        host = (parts.hostname or "").lower().rstrip(".")
        if (
            parts.scheme != "https" or parts.username is not None or parts.password is not None
            or parts.port not in {None, 443}
            or not any(host == suffix or host.endswith("." + suffix) for suffix in _CDN_HOSTS[provider])
        ):
            return None
    except ValueError:
        return None

    raw_headers = entry.get("http_headers")
    headers = {
        name: value for name, value in raw_headers.items()
        if isinstance(raw_headers, dict) and isinstance(name, str) and name.lower() in {"user-agent", "referer"}
        and isinstance(value, str) and len(value) <= 512
    } if isinstance(raw_headers, dict) else {}
    return PublicVideoSource(entry["url"], headers, _CDN_HOSTS[provider])


def _video_sources(info: dict, provider: Provider) -> tuple[PublicVideoSource, ...]:
    entries = list(info.get("formats") or [])
    # Some extractors put the selected progressive MP4 only on the top-level
    # result, while others expose it in `formats`.
    if _source(info, provider):
        entries.append(info)
    candidates: list[tuple[tuple[bool, float, float], PublicVideoSource]] = []
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        source = _source(entry, provider)
        if source is None or source.url in seen:
            continue
        seen.add(source.url)
        candidates.append((
            (isinstance(entry.get("acodec"), str) and entry["acodec"] not in {"", "none"},
             _finite_number(entry.get("height")),
             _finite_number(entry.get("tbr"))),
            source,
        ))
    candidates.sort(key=lambda item: item[0], reverse=True)
    return tuple(source for _, source in candidates[:4])


def _tiktok_post_details(info: dict, fallback_url: str) -> tuple[str | None, str | None]:
    post_id = info.get("id")
    if not isinstance(post_id, str) or not _VIDEO_ID.fullmatch(post_id):
        return None, None

    for candidate in (info.get("webpage_url"), info.get("original_url"), info.get("url"), fallback_url):
        if not isinstance(candidate, str):
            continue
        try:
            canonical = canonical_public_video_url(candidate)
        except PublicVideoError:
            continue
        if canonical and canonical[0] == "tiktok":
            parts = urlsplit(canonical[1])
            segments = parts.path.strip("/").split("/")
            if len(segments) == 3 and segments[1] == "video" and segments[2] == post_id:
                return post_id, canonical[1]

    # The resolver only receives URLs that already passed canonical TikTok
    # validation. Keep its original HTTPS share/post URL when yt-dlp does not
    # return a trusted long-form video URL; the numeric ID is used for embeds.
    canonical = canonical_public_video_url(fallback_url)
    if canonical and canonical[0] == "tiktok":
        return post_id, canonical[1]
    return post_id, None


def resolve_public_video(provider: Provider, canonical_url: str, cache: Path) -> PublicVideo:
    """Extract only an allowlisted progressive MP4 from the chosen public site."""
    canonical = canonical_public_video_url(canonical_url)
    if canonical != (provider, canonical_url):
        raise PublicVideoError("Use a standard public video link for this provider.")
    try:
        result = run_public_extractor(canonical_url, cache, extractor=_EXTRACTOR[provider])
    except MediaExtractorError as error:
        raise PublicVideoError(str(error)) from error
    except (OSError, subprocess.TimeoutExpired) as error:
        raise PublicVideoError(f"The {provider_name(provider)} preview could not be opened in time.") from error

    if result.returncode != 0:
        message = result.stderr.lower()
        if any(word in message for word in ("sign in", "login", "private", "members-only", "not authorized")):
            raise PublicVideoError(f"This {provider_name(provider)} video requires account access. Paste a public video link.")
        raise PublicVideoError(f"{provider_name(provider)} could not open this video. Check the link and try again.")
    try:
        info = json.loads(result.stdout)
    except (TypeError, ValueError) as error:
        raise PublicVideoError(f"{provider_name(provider)} returned an unreadable preview response.") from error
    if not isinstance(info, dict):
        raise PublicVideoError(f"{provider_name(provider)} returned an unreadable preview response.")
    if info.get("availability") in _RESTRICTED:
        raise PublicVideoError(f"This {provider_name(provider)} video requires account access. Paste a public video link.")
    if info.get("live_status") in {"is_live", "is_upcoming", "post_live"}:
        raise PublicVideoError("Choose a finished video so Maestro can seek to your selection.")

    duration = _finite_number(info.get("duration"))
    if duration <= 0:
        duration = max(
            (_finite_number(item.get("duration")) for item in info.get("formats") or [] if isinstance(item, dict)),
            default=0.0,
        )
    title = str(info.get("title") or f"{provider_name(provider)} video").strip()[:160] or f"{provider_name(provider)} video"
    post_id, post_url = _tiktok_post_details(info, canonical_url) if provider == "tiktok" else (None, None)
    sources = _video_sources(info, provider)
    if not sources:
        if provider == "tiktok" and post_id and post_url:
            raise TikTokEmbedOnlyError(post_id, title, post_url)
        raise PublicVideoError(
            f"{provider_name(provider)} did not offer a public progressive MP4 for this video. "
            "Choose a video with public MP4 playback and try again."
        )
    # Some public Reel extractors omit duration in metadata. The import flow
    # will read it from the validated MP4 with ffprobe before creating a clip.
    return PublicVideo(provider, title, duration, canonical_url, sources, post_id, post_url)
