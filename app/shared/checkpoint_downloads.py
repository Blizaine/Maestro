"""Verified downloads for named model checkpoints."""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


_CIVITAI_HOSTS = {"civitai.com", "civitai.red"}
_CIVITAI_DOWNLOAD_CDN_HOSTS = {
    "civitai-delivery-worker-prod.5ac0637cfd0766c97916cefa3764fbdf.r2.cloudflarestorage.com",
}
_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{number}" for number in range(1, 10)),
    *(f"LPT{number}" for number in range(1, 10)),
}
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_CHUNK_SIZE = 1024 * 1024
_RESUME_CHECKPOINT_BYTES = 8 * 1024 * 1024
_MAX_CIVITAI_ATTEMPTS = 5
_CIVITAI_RETRYABLE_STATUS = {408, 425, 429, 500, 502, 503, 504}
_CIVITAI_RESUME_LOCKS: dict[str, threading.Lock] = {}
_CIVITAI_RESUME_LOCKS_LOCK = threading.Lock()


class CheckpointDownloadError(ValueError):
    """A named checkpoint could not be downloaded and verified."""

    def __init__(self, message, *, status_code=None, retryable=False, preserve_partial=False):
        super().__init__(message)
        self.status_code = status_code
        self.retryable = bool(retryable)
        self.preserve_partial = bool(preserve_partial)


def _safe_filename(filename: object) -> str:
    if not isinstance(filename, str) or not filename:
        raise CheckpointDownloadError("Checkpoint filename must be a plain filename.")
    if filename in {".", ".."} or "/" in filename or "\\" in filename:
        raise CheckpointDownloadError("Checkpoint filename must not contain a path.")
    if any(ord(char) < 32 or char in '<>:"|?*' for char in filename):
        raise CheckpointDownloadError("Checkpoint filename contains unsupported characters.")
    if filename.endswith((".", " ")):
        raise CheckpointDownloadError("Checkpoint filename must not end with a dot or space.")
    device_name = filename.split(".", 1)[0].rstrip(" .").upper()
    if device_name in _WINDOWS_RESERVED_NAMES:
        raise CheckpointDownloadError("Checkpoint filename is reserved by Windows.")
    return filename


def find_named_checkpoint_source(model_def: object, model_filename: object) -> dict | None:
    """Return only the source registered for this exact clean model filename."""
    if not isinstance(model_def, dict):
        return None
    try:
        filename = _safe_filename(model_filename)
    except CheckpointDownloadError:
        return None
    sources = model_def.get("download_sources")
    if not isinstance(sources, dict):
        return None
    source = sources.get(filename)
    return source if isinstance(source, dict) else None


def _validate_source(source: object) -> tuple[str, str, int, str]:
    if not isinstance(source, dict):
        raise CheckpointDownloadError("Checkpoint download source is missing or invalid.")
    url = source.get("url")
    expected_sha256 = source.get("sha256")
    expected_size = source.get("size_bytes")
    if not isinstance(url, str) or not url or any(char in url for char in "\r\n\x00"):
        raise CheckpointDownloadError("Checkpoint download source has an invalid URL.")
    try:
        parsed_url = urlsplit(url)
        hostname = (parsed_url.hostname or "").lower().rstrip(".")
        # Accessing .port also validates malformed port syntax.
        _ = parsed_url.port
    except ValueError:
        raise CheckpointDownloadError("Checkpoint download source has an invalid URL.") from None
    if parsed_url.scheme.lower() != "https" or not hostname or parsed_url.username or parsed_url.password:
        raise CheckpointDownloadError("Checkpoint source must use a valid HTTPS URL.")
    if not isinstance(expected_sha256, str) or not _SHA256_PATTERN.fullmatch(expected_sha256):
        raise CheckpointDownloadError("Checkpoint source must include a lowercase SHA-256 digest.")
    if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size <= 0:
        raise CheckpointDownloadError("Checkpoint source must include a positive byte size.")
    return url, expected_sha256, expected_size, hostname


def _authenticated_request(url: str, hostname: str, api_key: str | None, *, use_hf_token: bool = True) -> tuple[str, dict[str, str]]:
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/121.0.0.0 Safari/537.36"
        ),
        "Accept": "*/*",
        "Accept-Encoding": "gzip, deflate",
    }
    if hostname == "huggingface.co":
        if not use_hf_token:
            return url, headers
        # Named official checkpoints may have a generic upstream filename.
        # Keep their verified local names while using the same cached Hub
        # credentials as Maestro's regular hf_hub_download path. Requests
        # strips Authorization on redirects to a different host.
        from huggingface_hub import get_token
        token = get_token()
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return url, headers
    if not isinstance(api_key, str) or not api_key or hostname not in _CIVITAI_HOSTS:
        return url, headers

    parts = urlsplit(url)
    query_items = parse_qsl(parts.query, keep_blank_values=True)
    # A source URL may already carry a Civitai per-download token. Preserve it
    # and avoid adding a second token or sending a different key in a header.
    if any(key.casefold() == "token" for key, _ in query_items):
        return url, headers

    query_items.append(("token", api_key))
    headers["Authorization"] = f"Bearer {api_key}"
    return urlunsplit(parts._replace(query=urlencode(query_items))), headers


def _validate_safetensors_header(path: Path, expected_size: int) -> None:
    if expected_size < 8:
        raise CheckpointDownloadError("Downloaded file is too small to be a safetensors checkpoint.")
    with path.open("rb") as handle:
        encoded_length = handle.read(8)
        if len(encoded_length) != 8:
            raise CheckpointDownloadError("Downloaded file has no safetensors header.")
        header_size = int.from_bytes(encoded_length, "little", signed=False)
        if header_size <= 0 or header_size > _MAX_SAFETENSORS_HEADER_BYTES:
            raise CheckpointDownloadError("Downloaded file has an invalid safetensors header size.")
        if 8 + header_size > expected_size:
            raise CheckpointDownloadError("Downloaded file has a truncated safetensors header.")
        try:
            header = json.loads(handle.read(header_size).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise CheckpointDownloadError("Downloaded file does not have a valid safetensors header.") from None

    if not isinstance(header, dict):
        raise CheckpointDownloadError("Downloaded file does not have a valid safetensors header.")
    metadata = header.get("__metadata__")
    if metadata is not None and (
        not isinstance(metadata, dict)
        or any(not isinstance(key, str) or not isinstance(value, str) for key, value in metadata.items())
    ):
        raise CheckpointDownloadError("Downloaded file has invalid safetensors metadata.")

    tensors = {key: value for key, value in header.items() if key != "__metadata__"}
    payload_size = expected_size - 8 - header_size
    if not tensors:
        raise CheckpointDownloadError("Downloaded safetensors checkpoint contains no tensors.")
    data_ranges = []
    for name, descriptor in tensors.items():
        if not isinstance(name, str) or not name or not isinstance(descriptor, dict):
            raise CheckpointDownloadError("Downloaded file has an invalid safetensors tensor entry.")
        dtype = descriptor.get("dtype")
        shape = descriptor.get("shape")
        offsets = descriptor.get("data_offsets")
        if not isinstance(dtype, str) or not dtype:
            raise CheckpointDownloadError("Downloaded file has an invalid safetensors tensor dtype.")
        if not isinstance(shape, list) or any(
            isinstance(dimension, bool) or not isinstance(dimension, int) or dimension < 0
            for dimension in shape
        ):
            raise CheckpointDownloadError("Downloaded file has an invalid safetensors tensor shape.")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or any(isinstance(offset, bool) or not isinstance(offset, int) for offset in offsets)
            or offsets[0] < 0
            or offsets[1] < offsets[0]
            or offsets[1] > payload_size
        ):
            raise CheckpointDownloadError("Downloaded file has invalid safetensors data offsets.")
        data_ranges.append((offsets[0], offsets[1]))

    data_cursor = 0
    for start, end in sorted(data_ranges):
        if start != data_cursor:
            raise CheckpointDownloadError("Downloaded file has non-contiguous safetensors data offsets.")
        data_cursor = end
    if data_cursor != payload_size:
        raise CheckpointDownloadError("Downloaded file has non-contiguous safetensors data offsets.")


def civitai_resume_paths(target: str | os.PathLike[str]) -> tuple[Path, Path]:
    """Return stable, hidden staging paths for one final target path."""
    target_path = Path(os.path.abspath(os.fspath(target)))
    normalized = os.path.normcase(str(target_path))
    key = hashlib.sha256(normalized.encode("utf-8", errors="surrogatepass")).hexdigest()[:20]
    return (
        target_path.with_name(f".maestro-civitai-{key}.part"),
        target_path.with_name(f".maestro-civitai-{key}.resume.json"),
    )


def clear_civitai_resume(target: str | os.PathLike[str]) -> None:
    """Remove the saved CivitAI transfer state for ``target``."""
    partial_path, sidecar_path = civitai_resume_paths(target)
    for path in (partial_path, sidecar_path, sidecar_path.with_suffix(sidecar_path.suffix + ".tmp")):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _resume_identity(url: str, target_path: Path, identity: object) -> dict:
    parts = urlsplit(url)
    ephemeral = {
        "token", "api_key", "apikey", "authorization", "signature", "sig",
        "expires", "expiry", "policy", "key-pair-id", "x-amz-signature",
        "x-amz-credential", "x-amz-security-token", "x-amz-date",
        "x-goog-signature", "x-goog-credential", "x-goog-security-token",
    }
    source_identity = {
        "host": (parts.hostname or "").lower().rstrip("."),
        "path": parts.path,
        "query": [
            [key, value] for key, value in sorted(parse_qsl(parts.query, keep_blank_values=True))
            if key.casefold() not in ephemeral and not key.casefold().startswith(("x-amz-", "x-goog-"))
        ],
    }
    if isinstance(identity, dict):
        clean = {}
        for key, value in identity.items():
            if not isinstance(key, str) or any(secret in key.casefold() for secret in (
                "token", "authorization", "password", "secret", "signature", "signed_url",
            )):
                continue
            if value is None or isinstance(value, (str, int, float, bool)):
                clean[key] = value
        clean.setdefault("filename", target_path.name)
        clean["source"] = source_identity
        return clean

    # Some curated CivitAI sources predate explicit model/version/file IDs.
    # Keep stable URL parameters such as fileId, while omitting credentials
    # and expiring CDN signatures from the on-disk identity.
    return {
        **source_identity,
        "filename": target_path.name,
    }


def _header_value(headers, name: str):
    if not hasattr(headers, "items"):
        return None
    wanted = name.casefold()
    for key, value in headers.items():
        if str(key).casefold() == wanted:
            return value
    return None


def _positive_header_int(headers, name: str) -> int:
    value = _header_value(headers, name)
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return 0


def _declared_content_length(headers) -> int | None:
    value = _header_value(headers, "Content-Length")
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return -1


def _content_range(value) -> tuple[int, int, int] | None:
    match = re.fullmatch(r"\s*bytes\s+(\d+)-(\d+)/(\d+)\s*", str(value or ""), flags=re.IGNORECASE)
    if not match:
        return None
    start, end, total = map(int, match.groups())
    return (start, end, total) if total > 0 and start <= end < total else None


def _resume_validators(headers) -> tuple[str | None, str | None]:
    etag = _header_value(headers, "ETag")
    modified = _header_value(headers, "Last-Modified")
    etag = str(etag).strip()[:512] if isinstance(etag, str) else None
    modified = str(modified).strip()[:256] if isinstance(modified, str) else None
    # Weak ETags are not legal If-Range validators.
    if etag and etag.casefold().startswith("w/"):
        etag = None
    return etag or None, modified or None


def _read_resume_state(
    partial_path: Path,
    sidecar_path: Path,
    identity: dict,
    expected_size: int | None,
) -> dict | None:
    try:
        with sidecar_path.open("r", encoding="utf-8") as handle:
            state = json.load(handle)
        byte_range = state.get("range")
        validators = state.get("validators")
        offset = byte_range.get("end") + 1
        total = byte_range.get("total")
        if (
            state.get("version") != 1
            or state.get("identity") != identity
            or not isinstance(byte_range, dict)
            or byte_range.get("start") != 0
            or type(offset) is not int
            or type(total) is not int
            or total <= 0
            or offset <= 0
            or offset > total
            or (expected_size is not None and total != expected_size)
            or not isinstance(validators, dict)
        ):
            raise ValueError("invalid resume state")
        etag, modified = validators.get("etag"), validators.get("last_modified")
        if not (isinstance(etag, str) and etag) and not (isinstance(modified, str) and modified):
            raise ValueError("no stable validator")
        actual_size = partial_path.stat().st_size
        if actual_size < offset:
            raise ValueError("partial is shorter than its saved range")
        if actual_size > offset:
            # Only resume bytes known to have reached disk before the atomic
            # sidecar update. A crash may have left a newer file tail.
            with partial_path.open("r+b") as handle:
                handle.truncate(offset)
        return {
            "offset": offset,
            "total": total,
            "etag": etag,
            "last_modified": modified,
        }
    except (OSError, TypeError, ValueError, KeyError, AttributeError, json.JSONDecodeError):
        return None


def _write_resume_state(
    sidecar_path: Path,
    identity: dict,
    offset: int,
    total: int,
    etag: str | None,
    modified: str | None,
) -> bool:
    if not (etag or modified) or total <= 0 or not 0 <= offset <= total:
        return False
    temporary = sidecar_path.with_suffix(sidecar_path.suffix + ".tmp")
    payload = {
        "version": 1,
        "identity": identity,
        "range": {"start": 0, "end": offset - 1, "total": total},
        "validators": {"etag": etag, "last_modified": modified},
    }
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"))
            handle.flush()
        os.replace(temporary, sidecar_path)
        return True
    except OSError:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        return False


def _discard_resume_paths(partial_path: Path, sidecar_path: Path) -> None:
    for path in (partial_path, sidecar_path, sidecar_path.with_suffix(sidecar_path.suffix + ".tmp")):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass


def _resume_lock(target_path: Path) -> threading.Lock:
    key = os.path.normcase(str(target_path))
    with _CIVITAI_RESUME_LOCKS_LOCK:
        return _CIVITAI_RESUME_LOCKS.setdefault(key, threading.Lock())


def _is_signed_download_response(response, request_url: str) -> bool:
    try:
        final_host = (urlsplit(str(getattr(response, "url", "") or request_url)).hostname or "").lower().rstrip(".")
        request_host = (urlsplit(request_url).hostname or "").lower().rstrip(".")
    except ValueError:
        return False
    return bool(
        final_host
        and (
            final_host != request_host
            or request_host not in {"civitai.com", "www.civitai.com"}
        )
    )


def download_resumable_civitai(
    url: str,
    target: str | os.PathLike[str],
    *,
    identity: object = None,
    headers: dict | None = None,
    civitai_api_key: str | None = None,
    expected_size: int | None = None,
    expected_sha256: str | None = None,
    progress_hook=None,
    response_hook=None,
    refresh_url=None,
    request_get=None,
    max_attempts: int = _MAX_CIVITAI_ATTEMPTS,
    retry_delay: float = 0.5,
) -> Path:
    """Stream one CivitAI file to a resumable sidecar-backed staging file.

    Only partial bytes accompanied by an exact range total and a strong ETag
    or Last-Modified validator survive a failed attempt. The caller must
    verify the complete staging file and atomically publish it before clearing
    the resume state with :func:`clear_civitai_resume`.
    """
    try:
        target_path = Path(os.path.abspath(os.fspath(target)))
    except (TypeError, ValueError):
        raise CheckpointDownloadError("Checkpoint target path is invalid.") from None
    if ".." in target_path.parts:
        raise CheckpointDownloadError("Checkpoint target path must not contain parent traversal.")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        parsed = urlsplit(url)
        hostname = (parsed.hostname or "").lower().rstrip(".")
        _ = parsed.port
    except (TypeError, ValueError):
        raise CheckpointDownloadError("CivitAI download source has an invalid URL.") from None
    if (
        parsed.scheme.lower() != "https"
        or not hostname
        or not (hostname in _CIVITAI_HOSTS or hostname.endswith((".civitai.com", ".civitai.red"))
                or hostname in _CIVITAI_DOWNLOAD_CDN_HOSTS)
    ):
        raise CheckpointDownloadError("CivitAI download source must use a valid HTTPS URL.")
    if expected_size is not None and (type(expected_size) is not int or expected_size <= 0):
        raise CheckpointDownloadError("CivitAI download source has an invalid byte size.")
    if expected_sha256 is not None and (
        not isinstance(expected_sha256, str) or not _SHA256_PATTERN.fullmatch(expected_sha256)
    ):
        raise CheckpointDownloadError("CivitAI download source has an invalid SHA-256 digest.")

    try:
        from services.download_control import DownloadCancelled, check_download_cancelled
    except ModuleNotFoundError:
        from app.services.download_control import DownloadCancelled, check_download_cancelled

    import requests
    if request_get is None:
        request_get = requests.get
    partial_path, sidecar_path = civitai_resume_paths(target_path)
    resume_identity = _resume_identity(url, target_path, identity)
    try:
        attempts = max(1, min(8, int(max_attempts)))
    except (TypeError, ValueError, OverflowError):
        attempts = _MAX_CIVITAI_ATTEMPTS
    attempts = max(1, attempts)
    delay = max(0.0, min(30.0, float(retry_delay or 0)))
    current_url = url
    refresh_count = 0
    signed_retry_count = 0
    last_failure = None

    for attempt in range(attempts):
        check_download_cancelled()
        state = _read_resume_state(partial_path, sidecar_path, resume_identity, expected_size)
        if state is None:
            _discard_resume_paths(partial_path, sidecar_path)
            offset = 0
            total = expected_size or 0
            etag = modified = None
        else:
            offset, total = state["offset"], state["total"]
            etag, modified = state["etag"], state["last_modified"]
            if offset == total:
                if partial_path.stat().st_size == total:
                    if expected_sha256:
                        digest = hashlib.sha256()
                        with partial_path.open("rb") as handle:
                            for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
                                digest.update(block)
                        if digest.hexdigest() != expected_sha256:
                            _discard_resume_paths(partial_path, sidecar_path)
                            raise CheckpointDownloadError("Checkpoint download SHA-256 verification failed.")
                    if progress_hook is not None:
                        progress_hook(total, total)
                    keep_stage = True
                    return partial_path
                _discard_resume_paths(partial_path, sidecar_path)
                offset = total = 0
                etag = modified = None

        request_headers = dict(headers or {})
        request_headers["Accept-Encoding"] = "identity"
        if offset:
            request_headers["Range"] = f"bytes={offset}-"
            request_headers["If-Range"] = etag or modified
        else:
            request_headers.pop("Range", None)
            request_headers.pop("If-Range", None)
        request_url, authenticated_headers = _authenticated_request(
            current_url, hostname=(urlsplit(current_url).hostname or "").lower().rstrip("."),
            api_key=civitai_api_key,
        )
        authenticated_headers.update(request_headers)
        response = None
        handle = None
        keep_stage = False
        try:
            response = request_get(
                request_url,
                headers=authenticated_headers,
                stream=True,
                timeout=30,
                allow_redirects=True,
            )
            status = int(getattr(response, "status_code", 0) or 0)
            response_headers = getattr(response, "headers", {}) or {}

            if status in (401, 403) and refresh_url is not None and refresh_count < 2:
                response.close()
                refreshed_url = refresh_url()
                if isinstance(refreshed_url, str) and refreshed_url.startswith("https://") and refreshed_url != current_url:
                    current_url = refreshed_url
                    refresh_count += 1
                    continue

            if status in (401, 403) and _is_signed_download_response(response, request_url):
                if refresh_url is None and signed_retry_count < 2 and attempt + 1 < attempts:
                    # The public API URL issues a short-lived CDN link on
                    # each redirect. Re-request that stable API URL to obtain
                    # a fresh link instead of treating one expired redirect
                    # as a permanent authentication failure.
                    signed_retry_count += 1
                    response.close()
                    response = None
                    check_download_cancelled()
                    if delay:
                        time.sleep(delay * (2 ** min(attempt, 3)))
                    continue

            if status in _CIVITAI_RETRYABLE_STATUS:
                retry_after = _header_value(response_headers, "Retry-After")
                try:
                    sleep_seconds = min(30.0, max(delay, float(retry_after)))
                except (TypeError, ValueError, OverflowError):
                    sleep_seconds = delay
                last_failure = f"HTTP {status}"
                if attempt + 1 < attempts:
                    response.close()
                    response = None
                    check_download_cancelled()
                    if sleep_seconds:
                        time.sleep(sleep_seconds * (2 ** min(attempt, 3)))
                    continue
                raise CheckpointDownloadError(
                    f"CivitAI temporarily failed to serve this file (HTTP {status}). Retry to resume the saved partial download.",
                    status_code=status,
                    retryable=True,
                    preserve_partial=state is not None,
                )

            if status == 416 and offset:
                content_range = str(_header_value(response_headers, "Content-Range") or "")
                match = re.fullmatch(r"\s*bytes\s+\*/(\d+)\s*", content_range, flags=re.IGNORECASE)
                if match and int(match[1]) == total and offset == total and partial_path.stat().st_size == total:
                    response.close()
                    response = None
                    if progress_hook is not None:
                        progress_hook(total, total)
                    keep_stage = True
                    return partial_path
                _discard_resume_paths(partial_path, sidecar_path)
                if attempt + 1 < attempts:
                    response.close()
                    response = None
                    continue
                raise CheckpointDownloadError("CivitAI rejected the saved byte range; the partial file was discarded.", status_code=416)

            if status >= 400:
                preserve = state is not None
                raise CheckpointDownloadError(
                    f"CivitAI could not serve this file (HTTP {status}).",
                    status_code=status,
                    retryable=status in (401, 403),
                    preserve_partial=preserve,
                )

            response_etag, response_modified = _resume_validators(response_headers)
            content_encoding = str(_header_value(response_headers, "Content-Encoding") or "identity").strip().casefold()
            response_total = expected_size or _positive_header_int(response_headers, "Content-Length")
            declared_length = _declared_content_length(response_headers)
            write_offset = 0

            if status == 206:
                parsed_range = _content_range(_header_value(response_headers, "Content-Range"))
                valid_range = bool(parsed_range)
                if parsed_range:
                    range_start, range_end, range_total = parsed_range
                    valid_range = (
                        range_start == offset
                        and range_end == range_total - 1
                        and (not expected_size or range_total == expected_size)
                        and (not offset or range_total == total)
                    )
                    if declared_length is not None and declared_length != range_total - range_start:
                        valid_range = False
                if offset:
                    # Validate the exact strong validator sent in If-Range.
                    # A server may omit Last-Modified on a partial response
                    # even when the saved strong ETag still matches.
                    validator_matches = (
                        response_etag == etag if etag else response_modified == modified
                    )
                    if not validator_matches:
                        valid_range = False
                if content_encoding not in ("", "identity"):
                    valid_range = False
                if not valid_range:
                    _discard_resume_paths(partial_path, sidecar_path)
                    if attempt + 1 < attempts:
                        response.close()
                        response = None
                        continue
                    raise CheckpointDownloadError("CivitAI returned a changed or invalid byte range; the partial file was discarded.", status_code=206)
                response_total = parsed_range[2]
                write_offset = offset
            elif status == 200:
                # A server that ignores Range or fails If-Range starts a new
                # complete representation. Never append a full body to a part.
                if offset:
                    _discard_resume_paths(partial_path, sidecar_path)
                    offset = 0
                if content_encoding not in ("", "identity"):
                    response_total = expected_size or 0
                else:
                    if declared_length is not None and (
                        declared_length < 0 or (expected_size and declared_length != expected_size)
                    ):
                        _discard_resume_paths(partial_path, sidecar_path)
                        raise CheckpointDownloadError("CivitAI returned a file with a different byte size than expected.")
                    if not expected_size and declared_length and declared_length > 0:
                        response_total = declared_length
            else:
                raise CheckpointDownloadError(f"CivitAI returned an unsupported download response (HTTP {status}).", status_code=status)

            if expected_size and response_total and response_total != expected_size:
                _discard_resume_paths(partial_path, sidecar_path)
                raise CheckpointDownloadError("CivitAI returned a file with a different byte size than expected.")
            if response_total and response_total <= 0:
                response_total = expected_size or 0
            can_resume = (
                bool(response_etag or response_modified)
                and response_total > 0
                and content_encoding in ("", "identity")
            )
            if response_hook is not None:
                response_hook(response_headers)
            if write_offset == 0:
                handle = partial_path.open("wb")
            else:
                handle = partial_path.open("ab")
            if can_resume:
                _write_resume_state(sidecar_path, resume_identity, write_offset, response_total, response_etag, response_modified)
            else:
                try:
                    sidecar_path.unlink(missing_ok=True)
                except OSError:
                    pass
            if progress_hook is not None:
                progress_hook(write_offset, response_total)

            bytes_written = write_offset
            last_checkpoint = write_offset
            digest = hashlib.sha256() if expected_sha256 else None
            if digest is not None and write_offset:
                with partial_path.open("rb") as prior:
                    for block in iter(lambda: prior.read(4 * 1024 * 1024), b""):
                        digest.update(block)
            try:
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                    check_download_cancelled()
                    if not chunk:
                        continue
                    bytes_written += len(chunk)
                    if response_total and bytes_written > response_total:
                        raise CheckpointDownloadError("CivitAI sent more bytes than the declared file size.")
                    handle.write(chunk)
                    if digest is not None:
                        digest.update(chunk)
                    if progress_hook is not None:
                        progress_hook(bytes_written, response_total)
                    if can_resume and bytes_written - last_checkpoint >= _RESUME_CHECKPOINT_BYTES:
                        handle.flush()
                        _write_resume_state(sidecar_path, resume_identity, bytes_written, response_total, response_etag, response_modified)
                        last_checkpoint = bytes_written
            except DownloadCancelled:
                _discard_resume_paths(partial_path, sidecar_path)
                raise
            except CheckpointDownloadError:
                _discard_resume_paths(partial_path, sidecar_path)
                raise
            except Exception as exc:
                check_download_cancelled()
                handle.flush()
                actual = handle.tell()
                saved = can_resume and _write_resume_state(
                    sidecar_path, resume_identity, actual, response_total, response_etag, response_modified,
                )
                if not saved:
                    _discard_resume_paths(partial_path, sidecar_path)
                last_failure = type(exc).__name__
                if attempt + 1 < attempts:
                    response.close()
                    response = None
                    handle.close()
                    handle = None
                    check_download_cancelled()
                    if refresh_url is not None and refresh_count < 2:
                        refreshed_url = refresh_url()
                        if isinstance(refreshed_url, str) and refreshed_url.startswith("https://") and refreshed_url != current_url:
                            current_url = refreshed_url
                            refresh_count += 1
                    if delay:
                        time.sleep(delay * (2 ** min(attempt, 3)))
                    continue
                raise CheckpointDownloadError(
                    f"CivitAI transfer stopped after a network error ({last_failure})."
                    + (" The partial download was saved; retry to resume." if saved else " Retry to start again."),
                    retryable=True,
                    preserve_partial=saved,
                ) from None

            handle.flush()
            final_size = handle.tell()
            if can_resume:
                _write_resume_state(sidecar_path, resume_identity, final_size, response_total, response_etag, response_modified)
            if final_size <= 0:
                _discard_resume_paths(partial_path, sidecar_path)
                raise CheckpointDownloadError("CivitAI returned an empty file.")
            if response_total and final_size != response_total:
                last_failure = "truncated response"
                if attempt + 1 < attempts and (can_resume or final_size < response_total):
                    if not can_resume:
                        _discard_resume_paths(partial_path, sidecar_path)
                    response.close()
                    response = None
                    handle.close()
                    handle = None
                    check_download_cancelled()
                    if delay:
                        time.sleep(delay * (2 ** min(attempt, 3)))
                    continue
                raise CheckpointDownloadError(
                    f"CivitAI returned an incomplete transfer ({final_size} of {response_total} bytes)."
                    + (" The partial download was saved; retry to resume." if can_resume else " Retry to start again."),
                    retryable=True,
                    preserve_partial=can_resume,
                )
            if not response_total:
                response_total = final_size
            if digest is not None and digest.hexdigest() != expected_sha256:
                _discard_resume_paths(partial_path, sidecar_path)
                raise CheckpointDownloadError("Checkpoint download SHA-256 verification failed.")
            if progress_hook is not None:
                progress_hook(final_size, response_total)
            keep_stage = True
            return partial_path
        except DownloadCancelled:
            _discard_resume_paths(partial_path, sidecar_path)
            raise
        except CheckpointDownloadError as exc:
            if not exc.preserve_partial:
                # A transient failure may keep only the sidecar-validated
                # prefix. Authentication failures can also be retried later.
                if not exc.retryable and exc.status_code not in (401, 403):
                    _discard_resume_paths(partial_path, sidecar_path)
                elif state is None:
                    _discard_resume_paths(partial_path, sidecar_path)
            raise
        except Exception as exc:
            check_download_cancelled()
            last_failure = type(exc).__name__
            state_after = _read_resume_state(partial_path, sidecar_path, resume_identity, expected_size)
            if state_after is None:
                _discard_resume_paths(partial_path, sidecar_path)
            if attempt + 1 < attempts:
                check_download_cancelled()
                if delay:
                    time.sleep(delay * (2 ** min(attempt, 3)))
                continue
            raise CheckpointDownloadError(
                f"CivitAI transfer failed because of a network error ({last_failure})."
                + (" The partial download was saved; retry to resume." if state_after else " Retry to start again."),
                retryable=True,
                preserve_partial=state_after is not None,
            ) from None
        finally:
            if handle is not None:
                try:
                    handle.close()
                except Exception:
                    pass
            if response is not None:
                close = getattr(response, "close", None)
                if callable(close):
                    try:
                        close()
                    except Exception:
                        pass
            if not keep_stage and _read_resume_state(
                partial_path, sidecar_path, resume_identity, expected_size,
            ) is None:
                _discard_resume_paths(partial_path, sidecar_path)

    state_after = _read_resume_state(partial_path, sidecar_path, resume_identity, expected_size)
    raise CheckpointDownloadError(
        f"CivitAI transfer did not complete ({last_failure or 'transient server error'})."
        + (" The partial download was saved; retry to resume." if state_after else " Retry to start again."),
        retryable=True,
        preserve_partial=state_after is not None,
    )


def _download_named_checkpoint_impl(
    source: object,
    target: str | os.PathLike[str],
    *,
    civitai_api_key: str | None = None,
    progress_hook=None,
    validate_checkpoint=None,
    file_format="safetensors",
    before_publish=None,
) -> str:
    """Download a named checkpoint to ``target`` after validating its bytes.

    The target filename and directory come only from the caller. A temporary
    file is created alongside the target and the final rename is atomic.
    """
    url, expected_sha256, expected_size, hostname = _validate_source(source)
    if file_format not in {"safetensors", "gguf"} or (file_format == "gguf" and not callable(validate_checkpoint)):
        raise CheckpointDownloadError("GGUF downloads require a verified architecture-specific importer.")
    try:
        target_path = Path(os.fspath(target))
    except (TypeError, ValueError):
        raise CheckpointDownloadError("Checkpoint target path is invalid.") from None
    if ".." in target_path.parts:
        raise CheckpointDownloadError("Checkpoint target path must not contain parent traversal.")
    _safe_filename(target_path.name)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    # requests is already part of the runtime, but keep this module safe to
    # import in CPU-only tooling and model metadata tests.
    import requests
    from tqdm import tqdm
    try:
        from services.download_control import DownloadCancelled, check_download_cancelled, download_publication
    except ModuleNotFoundError:
        from app.services.download_control import DownloadCancelled, check_download_cancelled, download_publication

    request_url, headers = _authenticated_request(url, hostname, civitai_api_key, use_hf_token=source.get("anonymous") is not True)
    temp_path: Path | None = None
    response = None
    progress_bar = None
    resumable = hostname in _CIVITAI_HOSTS or hostname.endswith((".civitai.com", ".civitai.red"))
    try:
        check_download_cancelled()
        progress_bar = tqdm(total=expected_size, desc=target_path.name,
                            unit="B", unit_scale=True, leave=False)
        if resumable:
            previous = {"bytes": 0}

            def report_progress(count, total):
                check_download_cancelled()
                if total and progress_bar.total != total:
                    progress_bar.total = total
                if count < previous["bytes"]:
                    progress_bar.n = 0
                    progress_bar.refresh()
                if count > progress_bar.n:
                    progress_bar.update(count - progress_bar.n)
                previous["bytes"] = count
                if progress_hook is not None:
                    # The legacy hook computes block_num * block_size, so
                    # pass one block whose size is the cumulative byte count.
                    progress_hook(1, count, total or expected_size)

            identity = {
                "provider": "civitai",
                "model_id": source.get("modelId", source.get("model_id")),
                "version_id": source.get("versionId", source.get("version_id")),
                "file_id": source.get("fileId", source.get("file_id")),
                "filename": target_path.name,
                "sha256": expected_sha256,
                "size_bytes": expected_size,
            }
            try:
                temp_path = download_resumable_civitai(
                    url, target_path,
                    identity=identity,
                    headers=headers,
                    civitai_api_key=civitai_api_key,
                    expected_size=expected_size,
                    expected_sha256=expected_sha256,
                    progress_hook=report_progress,
                )
            except CheckpointDownloadError as exc:
                if exc.status_code in (401, 403):
                    raise CheckpointDownloadError(
                        "Civitai rejected this checkpoint download. Add or verify the key in "
                        "Settings > Services > Civitai API key, then confirm your Civitai account "
                        "has authorized access to the official creator file, including any required "
                        "terms acceptance or download gate.",
                        status_code=exc.status_code,
                        retryable=exc.retryable,
                        preserve_partial=exc.preserve_partial,
                    ) from None
                raise
            temp_path = Path(temp_path)
            bytes_written = temp_path.stat().st_size
        else:
            try:
                response = requests.get(
                    request_url,
                    headers=headers,
                    stream=True,
                    timeout=30,
                    allow_redirects=True,
                )
            except Exception as exc:
                check_download_cancelled()
                raise CheckpointDownloadError(
                    f"Checkpoint download failed because of a network error ({type(exc).__name__})."
                ) from None

            if response.status_code in (401, 403) and hostname == "huggingface.co":
                raise CheckpointDownloadError(
                    "Hugging Face rejected this checkpoint download. Open the model's "
                    "official Hugging Face page and grant your account access, then "
                    "sign into that same account through Maestro's Hugging Face login."
                )
            if response.status_code >= 400:
                raise CheckpointDownloadError(
                    f"Checkpoint download failed with HTTP {response.status_code} from {hostname}.",
                    status_code=response.status_code,
                )

            fd, temp_name = tempfile.mkstemp(
                prefix=f".{target_path.name}.",
                suffix=".download",
                dir=str(target_path.parent),
            )
            temp_path = Path(temp_name)
            digest = hashlib.sha256()
            bytes_written = 0
            with os.fdopen(fd, "wb") as handle:
                for chunk in response.iter_content(chunk_size=_CHUNK_SIZE):
                    check_download_cancelled()
                    if not chunk:
                        continue
                    bytes_written += len(chunk)
                    if bytes_written > expected_size:
                        raise CheckpointDownloadError("Checkpoint download exceeded its expected byte size.")
                    handle.write(chunk)
                    digest.update(chunk)
                    progress_bar.update(len(chunk))
                    if progress_hook is not None:
                        progress_hook(1, bytes_written, expected_size)

        check_download_cancelled()
        if bytes_written != expected_size:
            raise CheckpointDownloadError(
                f"Checkpoint download size mismatch: received {bytes_written} of {expected_size} bytes."
            )
        if not resumable and digest.hexdigest() != expected_sha256:
            raise CheckpointDownloadError("Checkpoint download SHA-256 verification failed.")
        if file_format == "gguf":
            from services.h3_gguf_import import read_gguf_index
            with temp_path.open("rb") as handle:
                read_gguf_index(handle, expected_size)
        else:
            _validate_safetensors_header(temp_path, expected_size)
        if validate_checkpoint is not None:
            validate_checkpoint(str(temp_path))
        with download_publication():
            if before_publish is not None:
                before_publish()
            check_download_cancelled()
            os.replace(temp_path, target_path)
            if resumable:
                clear_civitai_resume(target_path)
        temp_path = None
        return str(target_path)
    except DownloadCancelled:
        if resumable:
            clear_civitai_resume(target_path)
        raise
    except CheckpointDownloadError:
        raise
    except Exception as exc:
        check_download_cancelled()
        # requests exceptions can include the original URL, whose query may
        # contain a Civitai token. Keep details local to the exception type.
        raise CheckpointDownloadError(
            f"Checkpoint download failed ({type(exc).__name__})."
        ) from None
    finally:
        if progress_bar is not None:
            try:
                progress_bar.close()
            except Exception:
                pass
        if response is not None:
            close = getattr(response, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:
                    pass
        if temp_path is not None:
            if resumable:
                clear_civitai_resume(target_path)
            else:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    pass


def download_named_checkpoint(
    source: object,
    target: str | os.PathLike[str],
    *,
    civitai_api_key: str | None = None,
    progress_hook=None,
    validate_checkpoint=None,
    file_format="safetensors",
    before_publish=None,
) -> str:
    """Download a named checkpoint, serializing resumable target writes."""
    try:
        target_path = Path(os.path.abspath(os.fspath(target)))
    except (TypeError, ValueError):
        return _download_named_checkpoint_impl(
            source, target,
            civitai_api_key=civitai_api_key,
            progress_hook=progress_hook,
            validate_checkpoint=validate_checkpoint,
            file_format=file_format,
            before_publish=before_publish,
        )
    with _resume_lock(target_path):
        return _download_named_checkpoint_impl(
            source, target,
            civitai_api_key=civitai_api_key,
            progress_hook=progress_hook,
            validate_checkpoint=validate_checkpoint,
            file_format=file_format,
            before_publish=before_publish,
        )
