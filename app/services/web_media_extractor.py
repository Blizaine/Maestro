"""Run Maestro's pinned standalone extractor for supported media sites."""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Literal
from urllib.error import URLError
from urllib.request import urlopen


RELEASE = "2026.11.23"
_RELEASE_FILES = {
    ("Windows", "x64"): (
        "yt-dlp.exe",
        "622ed48023cac1daa52a3bf3a6ac38f03514de214b5f0fa069389fd0f6d17e5c",
    ),
    ("Windows", "arm64"): (
        "yt-dlp_arm64.exe",
        "9bb324203d02970b70dab6c9f6a48bd5ff185db7859d562cdacd1dc655ccb72a",
    ),
    ("Linux", "x64"): (
        "yt-dlp_linux",
        "249ddb058234276bc449b9cd9492aad9f133bda5923c61a9e39983ae114ef17d",
    ),
    ("Linux", "arm64"): (
        "yt-dlp_linux_aarch64",
        "fb847a2e4a9ddc8cf5fcfb4bb7f42ba8969ecf72068def0278074f9d300bd13c",
    ),
}
_DOWNLOAD_LOCK = threading.Lock()


class MediaExtractorError(ValueError):
    """The pinned media import tool could not be prepared."""


def _valid_binary(path: Path, digest: str) -> bool:
    try:
        if not path.is_file() or path.stat().st_size > 90 * 1024**2:
            return False
        checksum = hashlib.sha256()
        with path.open("rb") as file:
            for chunk in iter(lambda: file.read(1024**2), b""):
                checksum.update(chunk)
        return checksum.hexdigest() == digest
    except OSError:
        return False


def media_extractor_binary(cache: Path) -> Path:
    architecture = platform.machine().lower()
    arch = {"amd64": "x64", "x86_64": "x64", "aarch64": "arm64"}.get(architecture, architecture)
    spec = _RELEASE_FILES.get((platform.system(), arch))
    if spec is None:
        raise MediaExtractorError("The media import tool is unavailable for this workstation platform.")
    asset, digest = spec
    destination = cache / RELEASE / asset
    with _DOWNLOAD_LOCK:
        if _valid_binary(destination, digest):
            return destination
        url = f"https://github.com/yt-dlp/yt-dlp/releases/download/{RELEASE}/{asset}"
        temporary = None
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            deadline = time.monotonic() + 90
            with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".download-", delete=False) as target:
                temporary = Path(target.name)
                checksum = hashlib.sha256()
                size = 0
                with urlopen(url, timeout=15) as response:
                    while chunk := response.read(1024**2):
                        size += len(chunk)
                        if size > 90 * 1024**2 or time.monotonic() > deadline:
                            raise MediaExtractorError("The media import tool download exceeded its allowance.")
                        checksum.update(chunk)
                        target.write(chunk)
            if checksum.hexdigest() != digest:
                raise MediaExtractorError("The media import tool failed its release checksum.")
            if os.name != "nt":
                temporary.chmod(0o755)
            os.replace(temporary, destination)
            return destination
        except (OSError, URLError) as error:
            raise MediaExtractorError("Could not prepare the media import tool on this workstation.") from error
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)


def run_public_extractor(
    canonical_url: str,
    cache: Path,
    *,
    extractor: Literal["youtube", "twitter", "TikTok,vm.tiktok", "Vimeo", "Instagram"],
    node: str | None = None,
) -> subprocess.CompletedProcess[str]:
    """Read metadata for a validated link without downloading the selected media."""
    command = [
        str(media_extractor_binary(cache)),
        "--ignore-config", "--no-cache-dir", "--no-plugin-dirs", "--no-playlist",
        "--no-remote-components", "--no-js-runtimes",
    ]
    if node:
        command.extend(("--js-runtimes", f"node:{node}"))
    command.extend((
        "--use-extractors", extractor, "--socket-timeout", "10",
        "--retries", "1", "--extractor-retries", "1", "--skip-download",
        "--dump-single-json", "--", canonical_url,
    ))
    return subprocess.run(
        command, capture_output=True, encoding="utf-8", errors="replace", timeout=45,
        stdin=subprocess.DEVNULL, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
