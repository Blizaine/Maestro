"""Bounded, SSRF-resistant reads of progressive media over public HTTP(S)."""

from __future__ import annotations

import ipaddress
import re
import socket
import ssl
import time
from dataclasses import dataclass, field
from typing import Iterator, Mapping
from urllib.parse import urljoin, urlsplit, urlunsplit

from urllib3 import HTTPConnectionPool, HTTPSConnectionPool
from urllib3.util import Timeout


_DEFAULT_LIMIT_BYTES = 2 * 1024 * 1024 * 1024
_PROBE_BYTES = 4096
_CHUNK_BYTES = 64 * 1024
_TOTAL_TIMEOUT_SECONDS = 45.0
_CONNECT_TIMEOUT_SECONDS = 5.0
_READ_TIMEOUT_SECONDS = 5.0
_MAX_REDIRECTS = 5
_MAX_HEADER_BYTES = 8192

_ALLOWED_REQUEST_HEADERS = frozenset({
    "accept", "accept-language", "referer", "user-agent",
})
_SENSITIVE_REQUEST_HEADERS = frozenset({"referer"})
_SAFE_RESPONSE_HEADERS = frozenset({
    "accept-ranges", "cache-control", "content-length", "content-range", "content-type",
    "etag", "expires", "last-modified",
})
_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})
_FORBIDDEN_CONTENT_TYPES = frozenset({
    "text/html", "application/xhtml+xml", "application/vnd.apple.mpegurl",
    "application/x-mpegurl", "audio/mpegurl", "application/dash+xml",
})
_CONTENT_RANGE_RE = re.compile(r"bytes\s+(\d+)-(\d+)/(\d+|\*)\Z", re.IGNORECASE)
_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)\Z", re.IGNORECASE)
_HEADER_NAME_RE = re.compile(r"[!#$%&'*+\-.^_|~0-9A-Za-z]+\Z")
_SUPPORTED_FORMATS = frozenset({
    "mp4", "mov", "webm", "matroska", "avi", "flv", "mpegts",
    "mp3", "wav", "flac", "ogg", "aac",
})
_TRANSITION_IPV6_NETWORKS = tuple(
    ipaddress.ip_network(prefix)
    for prefix in ("::ffff:0:0/96", "2002::/16", "2001::/32", "64:ff9b::/96", "64:ff9b:1::/48")
)


class RemoteMediaError(ValueError):
    """A remote media source was invalid, unsupported, or unavailable."""


@dataclass(frozen=True, slots=True)
class RemoteMediaFile:
    """Validated metadata needed to reopen one bounded remote media object."""

    url: str = field(repr=False)
    content_type: str
    input_format: str
    size: int
    seekable: bool
    request_headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    allowed_host_suffixes: tuple[str, ...] = ()
    limit_bytes: int = _DEFAULT_LIMIT_BYTES

    def __post_init__(self) -> None:
        if not isinstance(self.size, int) or isinstance(self.size, bool) or self.size <= 0:
            raise RemoteMediaError("Remote media has an invalid size.")
        if self.input_format not in _SUPPORTED_FORMATS:
            raise RemoteMediaError("Remote media has an unsupported format.")
        if (
            not isinstance(self.limit_bytes, int)
            or isinstance(self.limit_bytes, bool)
            or self.limit_bytes <= 0
            or self.size > self.limit_bytes
        ):
            raise RemoteMediaError("Remote media exceeds the allowed size.")


@dataclass(frozen=True, slots=True)
class _Target:
    url: str
    scheme: str
    host: str
    port: int
    path: str
    host_header: str


@dataclass(slots=True)
class _ResponseContext:
    response: object
    pool: HTTPConnectionPool | HTTPSConnectionPool
    target: _Target
    request_headers: tuple[tuple[str, str], ...]


class RemoteMediaBody:
    """A one-shot bounded response body returned by open_remote_media."""

    def __init__(
        self,
        response: object | None,
        pool: HTTPConnectionPool | HTTPSConnectionPool | None,
        *,
        status: int,
        headers: Mapping[str, str],
        expected_bytes: int,
        deadline: float,
    ) -> None:
        self.status = int(status)
        self.headers = dict(headers)
        self._response = response
        self._pool = pool
        self._expected_bytes = expected_bytes
        self._deadline = deadline
        self._iterated = False
        self._closed = False

    def iter_bytes(self) -> Iterator[bytes]:
        """Yield the response once in small chunks, enforcing size and deadline."""
        if self._iterated:
            raise RemoteMediaError("Remote media response has already been read.")
        self._iterated = True
        if self._response is None:
            return

        response = self._response
        remaining = self._expected_bytes
        try:
            while remaining:
                chunk = _read_response(response, min(_CHUNK_BYTES, remaining + 1), self._deadline)
                if not chunk:
                    break
                if len(chunk) > remaining:
                    raise RemoteMediaError("Remote media exceeded its declared size.")
                remaining -= len(chunk)
                yield bytes(chunk)
            if remaining:
                raise RemoteMediaError("Remote media ended before its declared size.")
            if _read_response(response, 1, self._deadline):
                raise RemoteMediaError("Remote media exceeded its declared size.")
        except RemoteMediaError:
            raise
        except Exception:
            raise RemoteMediaError("Remote media transfer failed.") from None
        finally:
            self.close()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        response, pool = self._response, self._pool
        self._response = None
        self._pool = None
        try:
            if response is not None:
                response.close()
        except Exception:
            pass
        try:
            if pool is not None:
                pool.clear()
        except Exception:
            pass


def inspect_remote_media(
    url: str,
    *,
    allowed_host_suffixes: tuple[str, ...] | list[str] = (),
    headers: Mapping[str, str] | None = None,
    limit_bytes: int = _DEFAULT_LIMIT_BYTES,
) -> RemoteMediaFile:
    """Probe a short prefix and identify a supported progressive media file."""
    if not isinstance(limit_bytes, int) or isinstance(limit_bytes, bool) or limit_bytes <= 0:
        raise RemoteMediaError("Remote media size limit is invalid.")
    suffixes = _normalize_allowed_host_suffixes(allowed_host_suffixes)
    extra_headers = _validate_request_headers(headers)
    deadline = time.monotonic() + _TOTAL_TIMEOUT_SECONDS
    try:
        context = _request_with_redirects(
            url,
            allowed_host_suffixes=suffixes,
            request_headers=extra_headers,
            managed_headers={"range": f"bytes=0-{_PROBE_BYTES - 1}"},
            deadline=deadline,
        )
        response = context.response
        try:
            status = int(response.status)
            if status not in (200, 206):
                raise RemoteMediaError(f"Remote media server returned HTTP {status}.")
            raw_headers = _get_response_headers(response)
            _validate_content_encoding(raw_headers)
            _reject_disallowed_mime(raw_headers)
            if status == 206:
                start, end, total = _parse_content_range(raw_headers.get("content-range"))
                if start != 0 or total is None or end >= _PROBE_BYTES:
                    raise RemoteMediaError("Remote media returned an invalid range response.")
                if total > limit_bytes:
                    raise RemoteMediaError("Remote media exceeds the allowed size.")
                probe_size = end + 1
                _validate_content_length(raw_headers, probe_size, required=False)
                prefix = _read_response(response, probe_size + 1, deadline)
                if len(prefix) != probe_size or _read_response(response, 1, deadline):
                    raise RemoteMediaError("Remote media returned an invalid probe.")
                size, seekable = total, True
            else:
                size = _validate_content_length(raw_headers, limit_bytes=limit_bytes, required=True)
                probe_size = min(size, _PROBE_BYTES)
                prefix = _read_response(response, probe_size, deadline)
                if len(prefix) != probe_size:
                    raise RemoteMediaError("Remote media returned an incomplete probe.")
                seekable = False

            detected = _sniff_media(prefix)
            if detected is None:
                raise RemoteMediaError("The URL does not contain a supported media file.")
            content_type, input_format = detected
            return RemoteMediaFile(
                url=context.target.url,
                content_type=content_type,
                input_format=input_format,
                size=size,
                seekable=seekable,
                request_headers=context.request_headers,
                allowed_host_suffixes=suffixes,
                limit_bytes=limit_bytes,
            )
        finally:
            _close_context(context)
    except RemoteMediaError:
        raise
    except Exception:
        raise RemoteMediaError("Remote media could not be inspected.") from None


def open_remote_media(media: RemoteMediaFile, range_header: str | None = None) -> RemoteMediaBody:
    """Open a validated source, optionally requesting one standard byte range."""
    if not isinstance(media, RemoteMediaFile):
        raise RemoteMediaError("Remote media metadata is invalid.")
    if media.size <= 0 or media.size > media.limit_bytes:
        raise RemoteMediaError("Remote media exceeds the allowed size.")
    deadline = time.monotonic() + _TOTAL_TIMEOUT_SECONDS

    requested_range = None
    if range_header is not None:
        requested_range = _parse_requested_range(range_header, media.size)
        if requested_range is None:
            return RemoteMediaBody(
                None,
                None,
                status=416,
                headers={
                    "content-range": f"bytes */{media.size}",
                    "content-length": "0",
                    "content-type": media.content_type,
                },
                expected_bytes=0,
                deadline=deadline,
            )
        if not media.seekable:
            raise RemoteMediaError("Remote media does not support byte ranges.")

    suffixes = _normalize_allowed_host_suffixes(media.allowed_host_suffixes)
    extra_headers = _validate_request_headers(dict(media.request_headers))
    managed_headers: dict[str, str] = {}
    expected_bytes = media.size
    expected_status = 200
    if requested_range is not None:
        start, end = requested_range
        managed_headers["range"] = f"bytes={start}-{end}"
        expected_bytes = end - start + 1
        expected_status = 206

    context = None
    try:
        context = _request_with_redirects(
            media.url,
            allowed_host_suffixes=suffixes,
            request_headers=extra_headers,
            managed_headers=managed_headers,
            deadline=deadline,
        )
        response = context.response
        raw_headers = _get_response_headers(response)
        _validate_content_encoding(raw_headers)
        status = int(response.status)

        if expected_status == 200:
            if status != 200:
                _close_context(context)
                raise RemoteMediaError("Remote media could not be opened.")
            declared_size = _validate_content_length(
                raw_headers, limit_bytes=media.size, required=True
            )
            if declared_size != media.size:
                _close_context(context)
                raise RemoteMediaError("Remote media changed after inspection.")
        else:
            start_expected, end_expected = requested_range
            if status != 206:
                _close_context(context)
                raise RemoteMediaError("Remote media did not honor the requested byte range.")
            start, end, total = _parse_content_range(raw_headers.get("content-range"))
            if total != media.size or (start, end) != (start_expected, end_expected):
                _close_context(context)
                raise RemoteMediaError("Remote media changed after inspection.")
            _validate_content_length(raw_headers, expected_bytes, required=False)

        response_headers = _safe_response_headers(raw_headers, media.content_type)
        if requested_range is not None:
            response_headers["content-range"] = f"bytes {start_expected}-{end_expected}/{media.size}"
            response_headers["content-length"] = str(expected_bytes)
        return RemoteMediaBody(
            response,
            context.pool,
            status=status,
            headers=response_headers,
            expected_bytes=expected_bytes,
            deadline=deadline,
        )
    except RemoteMediaError:
        if context is not None:
            _close_context(context)
        raise
    except Exception:
        if context is not None:
            _close_context(context)
        raise RemoteMediaError("Remote media could not be opened.") from None


def _request_with_redirects(
    url: str,
    *,
    allowed_host_suffixes: tuple[str, ...],
    request_headers: tuple[tuple[str, str], ...],
    managed_headers: Mapping[str, str],
    deadline: float,
    require_https: bool = False,
) -> _ResponseContext:
    current = _validate_target(url, allowed_host_suffixes)
    previous_origin: tuple[str, str, int] | None = None
    current_headers = request_headers

    for redirect_count in range(_MAX_REDIRECTS + 1):
        if time.monotonic() >= deadline:
            raise RemoteMediaError("Remote media request timed out.")
        if require_https and current.scheme != "https":
            raise RemoteMediaError("This media source requires HTTPS.")
        if previous_origin is not None and _origin(current) != previous_origin:
            current_headers = tuple(
                (name, value) for name, value in current_headers
                if name not in _SENSITIVE_REQUEST_HEADERS
            )
        response, pool = _open_pinned_request(
            current,
            request_headers=current_headers,
            managed_headers=managed_headers,
            deadline=deadline,
        )
        if int(response.status) not in _REDIRECT_STATUSES:
            return _ResponseContext(response, pool, current, current_headers)

        location = _get_response_headers(response).get("location")
        _close_response(response, pool)
        if not location or redirect_count >= _MAX_REDIRECTS:
            raise RemoteMediaError("Remote media redirect could not be followed.")
        previous_origin = _origin(current)
        current = _validate_target(urljoin(current.url, location), allowed_host_suffixes)

    raise RemoteMediaError("Remote media redirect could not be followed.")


def _open_pinned_request(
    target: _Target,
    *,
    request_headers: tuple[tuple[str, str], ...],
    managed_headers: Mapping[str, str],
    deadline: float,
) -> tuple[object, HTTPConnectionPool | HTTPSConnectionPool]:
    addresses = _resolve_public_addresses(target.host, target.port)
    for address in addresses:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RemoteMediaError("Remote media request timed out.")
        timeout = Timeout(
            total=remaining,
            connect=min(_CONNECT_TIMEOUT_SECONDS, remaining),
            read=min(_READ_TIMEOUT_SECONDS, remaining),
        )
        if target.scheme == "https":
            pool: HTTPConnectionPool | HTTPSConnectionPool = HTTPSConnectionPool(
                host=address.compressed,
                port=target.port,
                timeout=timeout,
                maxsize=1,
                block=True,
                cert_reqs=ssl.CERT_REQUIRED,
                assert_hostname=target.host,
                server_hostname=target.host,
            )
        else:
            pool = HTTPConnectionPool(
                host=address.compressed,
                port=target.port,
                timeout=timeout,
                maxsize=1,
                block=True,
            )
        headers = {
            "user-agent": "Maestro/1.0",
            "accept": "*/*",
            "accept-encoding": "identity",
        }
        headers.update(dict(request_headers))
        headers["host"] = target.host_header
        headers["accept-encoding"] = "identity"
        headers.update({name.lower(): value for name, value in managed_headers.items()})
        try:
            response = pool.urlopen(
                "GET",
                target.path,
                headers=headers,
                retries=False,
                redirect=False,
                assert_same_host=False,
                timeout=timeout,
                pool_timeout=max(0.01, remaining),
                preload_content=False,
                decode_content=False,
            )
            return response, pool
        except Exception:
            pool.clear()
    raise RemoteMediaError("Remote media host could not be reached.")


def _validate_target(url: str, allowed_host_suffixes: tuple[str, ...]) -> _Target:
    if not isinstance(url, str) or not url or len(url) > 16384:
        raise RemoteMediaError("Remote media URL is invalid.")
    if any(ord(char) < 0x20 or ord(char) == 0x7F for char in url):
        raise RemoteMediaError("Remote media URL is invalid.")
    try:
        parsed = urlsplit(url)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            raise RemoteMediaError("Only public HTTP(S) media URLs are supported.")
        if parsed.username is not None or parsed.password is not None or "\\" in parsed.netloc:
            raise RemoteMediaError("Remote media URL is invalid.")
        if not parsed.hostname:
            raise RemoteMediaError("Remote media URL is invalid.")
        host = _normalize_host(parsed.hostname)
        port = parsed.port if parsed.port is not None else (80 if scheme == "http" else 443)
        if port != (80 if scheme == "http" else 443):
            raise RemoteMediaError("Remote media URL uses an unsupported port.")
    except RemoteMediaError:
        raise
    except Exception:
        raise RemoteMediaError("Remote media URL is invalid.") from None

    _check_allowed_host(host, allowed_host_suffixes)
    _resolve_public_addresses(host, port)
    path = parsed.path or "/"
    if not path.startswith("/"):
        raise RemoteMediaError("Remote media URL is invalid.")
    return _Target(
        url=_compose_url(scheme, host, port, path, parsed.query),
        scheme=scheme,
        host=host,
        port=port,
        path=f"{path}?{parsed.query}" if parsed.query else path,
        host_header=f"[{host}]" if ":" in host else host,
    )


def _normalize_host(host: str) -> str:
    if "%" in host:
        raise RemoteMediaError("Remote media URL is invalid.")
    try:
        return ipaddress.ip_address(host).compressed.lower()
    except ValueError:
        pass
    try:
        ascii_host = host.rstrip(".").encode("idna").decode("ascii").lower()
    except Exception:
        raise RemoteMediaError("Remote media URL is invalid.") from None
    if not ascii_host or len(ascii_host) > 253:
        raise RemoteMediaError("Remote media URL is invalid.")
    labels = ascii_host.split(".")
    if any(
        not label or len(label) > 63 or label.startswith("-") or label.endswith("-")
        or re.fullmatch(r"[a-z0-9-]+", label) is None
        for label in labels
    ):
        raise RemoteMediaError("Remote media URL is invalid.")
    return ascii_host


def _normalize_allowed_host_suffixes(suffixes: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if suffixes is None:
        return ()
    if isinstance(suffixes, str):
        suffixes = (suffixes,)
    try:
        result = []
        for suffix in suffixes:
            if not isinstance(suffix, str) or not suffix.strip():
                raise RemoteMediaError("Remote media host policy is invalid.")
            result.append(_normalize_host(suffix.strip().lstrip(".")))
        return tuple(dict.fromkeys(result))
    except RemoteMediaError:
        raise
    except Exception:
        raise RemoteMediaError("Remote media host policy is invalid.") from None


def _check_allowed_host(host: str, suffixes: tuple[str, ...]) -> None:
    if suffixes and not any(host == suffix or host.endswith("." + suffix) for suffix in suffixes):
        raise RemoteMediaError("Remote media host is not allowed.")


def _resolve_public_addresses(
    host: str, port: int
) -> tuple[ipaddress.IPv4Address | ipaddress.IPv6Address, ...]:
    try:
        addresses = (ipaddress.ip_address(host),)
    except ValueError:
        try:
            results = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except Exception:
            raise RemoteMediaError("Remote media host could not be resolved.") from None
        found = []
        for result in results:
            try:
                address = ipaddress.ip_address(result[4][0])
            except Exception:
                continue
            if address not in found:
                found.append(address)
        addresses = tuple(found)
    if not addresses:
        raise RemoteMediaError("Remote media host could not be resolved.")
    for address in addresses:
        transition = (
            isinstance(address, ipaddress.IPv6Address)
            and any(address in network for network in _TRANSITION_IPV6_NETWORKS)
        )
        if (
            not address.is_global or address.is_multicast or address.is_unspecified
            or address.is_loopback or address.is_link_local or transition
        ):
            raise RemoteMediaError("Remote media host must resolve to public unicast addresses.")
    return addresses


def _validate_request_headers(headers: Mapping[str, str] | None) -> tuple[tuple[str, str], ...]:
    if headers is None:
        return ()
    if not isinstance(headers, Mapping):
        raise RemoteMediaError("Remote media request headers are invalid.")
    result: dict[str, str] = {}
    total = 0
    for raw_name, raw_value in headers.items():
        if not isinstance(raw_name, str) or not isinstance(raw_value, str):
            raise RemoteMediaError("Remote media request headers are invalid.")
        name, value = raw_name.strip().lower(), raw_value.strip()
        if (
            not _HEADER_NAME_RE.fullmatch(name) or name not in _ALLOWED_REQUEST_HEADERS
            or any(ord(char) < 0x20 or ord(char) == 0x7F for char in value)
        ):
            raise RemoteMediaError("Remote media request headers are invalid.")
        total += len(name) + len(value)
        if total > _MAX_HEADER_BYTES:
            raise RemoteMediaError("Remote media request headers are too large.")
        result[name] = value
    return tuple(sorted(result.items()))


def _origin(target: _Target) -> tuple[str, str, int]:
    return target.scheme, target.host, target.port


def _compose_url(scheme: str, host: str, port: int, path: str, query: str) -> str:
    authority = f"[{host}]" if ":" in host else host
    default_port = 80 if scheme == "http" else 443
    if port != default_port:
        authority = f"{authority}:{port}"
    return urlunsplit((scheme, authority, path or "/", query, ""))


def _get_response_headers(response: object) -> dict[str, str]:
    try:
        values = {}
        for name, value in response.headers.items():
            lower_name = str(name).strip().lower()
            if _HEADER_NAME_RE.fullmatch(lower_name):
                values[lower_name] = str(value).strip()
        return values
    except Exception:
        raise RemoteMediaError("Remote media returned invalid headers.") from None


def _safe_response_headers(headers: Mapping[str, str], content_type: str) -> dict[str, str]:
    result = {key: str(headers[key]) for key in _SAFE_RESPONSE_HEADERS if key in headers}
    result["content-type"] = content_type
    return result


def _validate_content_encoding(headers: Mapping[str, str]) -> None:
    if headers.get("content-encoding", "").strip().lower() not in {"", "identity"}:
        raise RemoteMediaError("Remote media used unsupported content encoding.")
    if headers.get("transfer-encoding") and headers.get("content-length"):
        raise RemoteMediaError("Remote media returned conflicting size headers.")


def _reject_disallowed_mime(headers: Mapping[str, str]) -> None:
    mime = headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if mime in _FORBIDDEN_CONTENT_TYPES:
        raise RemoteMediaError("The URL does not contain a supported media file.")


def _validate_content_length(
    headers: Mapping[str, str],
    expected: int | None = None,
    *,
    limit_bytes: int | None = None,
    required: bool,
) -> int:
    value = headers.get("content-length")
    if value is None:
        if required:
            raise RemoteMediaError("Remote media did not declare its size.")
        if expected is not None:
            return expected
        raise RemoteMediaError("Remote media did not declare its size.")
    if re.fullmatch(r"\d{1,20}", value.strip()) is None:
        raise RemoteMediaError("Remote media returned an invalid size.")
    size = int(value)
    if limit_bytes is not None and size > limit_bytes:
        raise RemoteMediaError("Remote media exceeds the allowed size.")
    if expected is not None and size != expected:
        raise RemoteMediaError("Remote media returned an invalid range size.")
    return size


def _parse_content_range(value: str | None) -> tuple[int, int, int | None]:
    match = _CONTENT_RANGE_RE.fullmatch(value.strip()) if value else None
    if not match:
        raise RemoteMediaError("Remote media returned an invalid range.")
    start, end = int(match.group(1)), int(match.group(2))
    total = None if match.group(3) == "*" else int(match.group(3))
    if end < start or (total is not None and (total <= 0 or end >= total)):
        raise RemoteMediaError("Remote media returned an invalid range.")
    return start, end, total


def _parse_requested_range(value: str, size: int) -> tuple[int, int] | None:
    match = _RANGE_RE.fullmatch(value.strip()) if isinstance(value, str) and len(value) <= 128 else None
    if not match or (not match.group(1) and not match.group(2)):
        raise RemoteMediaError("The requested byte range is invalid.")
    first, last = match.groups()
    if not first:
        suffix = int(last)
        return (max(0, size - suffix), size - 1) if suffix > 0 and size else None
    start = int(first)
    if start >= size:
        return None
    if last:
        end = int(last)
        if end < start:
            return None
        return start, min(end, size - 1)
    return start, size - 1


def _sniff_media(data: bytes) -> tuple[str, str] | None:
    if len(data) >= 12 and data[4:8] == b"ftyp":
        if data[8:12].lower() == b"qt  ":
            return "video/quicktime", "mov"
        return "video/mp4", "mp4"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        ebml = data[:512].lower()
        if b"webm" in ebml:
            return "video/webm", "webm"
        if b"matroska" in ebml:
            return "video/x-matroska", "matroska"
        return None
    if len(data) >= 12 and data.startswith(b"RIFF"):
        if data[8:12] == b"WAVE":
            return "audio/wav", "wav"
        if data[8:12] == b"AVI ":
            return "video/x-msvideo", "avi"
    if len(data) >= 12 and data.startswith(b"RF64") and data[8:12] == b"WAVE":
        return "audio/wav", "wav"
    if data.startswith(b"fLaC"):
        return "audio/flac", "flac"
    if data.startswith(b"OggS"):
        return "audio/ogg", "ogg"
    if data.startswith(b"FLV\x01"):
        return "video/x-flv", "flv"
    if data.startswith(b"ID3"):
        return "audio/mpeg", "mp3"
    if len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xF6) == 0xF0:
        return "audio/aac", "aac"
    if len(data) >= 4 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        layer = (data[1] >> 1) & 0x03
        bitrate = (data[2] >> 4) & 0x0F
        sample_rate = (data[2] >> 2) & 0x03
        if layer and bitrate not in {0, 15} and sample_rate != 3:
            return "audio/mpeg", "mp3"
    if len(data) >= 3 * 188 and data[0] == data[188] == data[376] == 0x47:
        return "video/mp2t", "mpegts"
    return None


def _read_response(response: object, amount: int, deadline: float) -> bytes:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RemoteMediaError("Remote media request timed out.")
    _set_response_socket_timeout(response, min(_READ_TIMEOUT_SECONDS, remaining))
    try:
        data = response.read(amount, decode_content=False)
    except TypeError:
        data = response.read(amount)
    except Exception:
        raise RemoteMediaError("Remote media transfer failed.") from None
    if time.monotonic() > deadline:
        raise RemoteMediaError("Remote media request timed out.")
    return bytes(data or b"")


def _set_response_socket_timeout(response: object, timeout: float) -> None:
    pending, seen = [response], set()
    while pending:
        current = pending.pop()
        identity = id(current)
        if identity in seen:
            continue
        seen.add(identity)
        setter = getattr(current, "settimeout", None)
        if callable(setter):
            try:
                setter(max(0.01, timeout))
                return
            except Exception:
                pass
        for name in ("_fp", "fp", "raw", "_sock", "sock"):
            try:
                child = getattr(current, name, None)
            except Exception:
                child = None
            if child is not None and id(child) not in seen:
                pending.append(child)


def _close_response(response: object, pool: HTTPConnectionPool | HTTPSConnectionPool) -> None:
    try:
        response.close()
    except Exception:
        pass
    try:
        pool.clear()
    except Exception:
        pass


def _close_context(context: _ResponseContext) -> None:
    _close_response(context.response, context.pool)
