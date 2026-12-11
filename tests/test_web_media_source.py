from __future__ import annotations

import importlib.util
import ipaddress
from pathlib import Path
from types import SimpleNamespace

import pytest


_MODULE_PATH = Path(__file__).resolve().parents[1] / "app" / "services" / "web_media_source.py"
_SPEC = importlib.util.spec_from_file_location("web_media_source_under_test", _MODULE_PATH)
assert _SPEC and _SPEC.loader
source = importlib.util.module_from_spec(_SPEC)
import sys
sys.modules[_SPEC.name] = source
_SPEC.loader.exec_module(source)


class FakeResponse:
    def __init__(self, body: bytes, *, status: int, headers: dict[str, str]):
        self.status = status
        self.headers = headers
        self._body = body
        self._position = 0
        self.closed = False

    def read(self, amount: int, decode_content: bool = False) -> bytes:
        result = self._body[self._position:self._position + amount]
        self._position += len(result)
        return result

    def close(self) -> None:
        self.closed = True


class FakePool:
    def __init__(self):
        self.cleared = False

    def clear(self) -> None:
        self.cleared = True


def _context(body: bytes, *, status: int, headers: dict[str, str], url: str = "https://cdn.example.test/video"):
    response = FakeResponse(body, status=status, headers=headers)
    pool = FakePool()
    return source._ResponseContext(
        response=response,
        pool=pool,
        target=SimpleNamespace(url=url),
        request_headers=(),
    )


def _mp4_prefix() -> bytes:
    return b"\x00\x00\x00\x18ftypisom" + b"\x00" * 20


def _media(*, seekable: bool = True) -> source.RemoteMediaFile:
    return source.RemoteMediaFile(
        url="https://cdn.example.test/video",
        content_type="video/mp4",
        input_format="mp4",
        size=10,
        seekable=seekable,
    )


@pytest.mark.parametrize(
    ("prefix", "expected"),
    [
        (b"\x00\x00\x00\x18ftypisom" + b"\x00" * 20, ("video/mp4", "mp4")),
        (b"\x00\x00\x00\x18ftypqt  " + b"\x00" * 20, ("video/quicktime", "mov")),
        (b"\x1a\x45\xdf\xa3" + b"\x00" * 4 + b"webm", ("video/webm", "webm")),
        (b"ID3" + b"\x00" * 20, ("audio/mpeg", "mp3")),
        (b"fLaC" + b"\x00" * 20, ("audio/flac", "flac")),
        (b"OggS" + b"\x00" * 20, ("audio/ogg", "ogg")),
        (b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 20, ("audio/wav", "wav")),
    ],
)
def test_sniffs_supported_progressive_media(prefix, expected):
    assert source._sniff_media(prefix) == expected


def test_inspect_remote_media_accepts_verified_range_and_sniffs_signature(monkeypatch):
    prefix = _mp4_prefix()
    context = _context(
        prefix,
        status=206,
        headers={
            "Content-Range": "bytes 0-31/1000",
            "Content-Length": "32",
            "Content-Type": "application/octet-stream",
        },
    )
    calls = []

    def fake_request(*args, **kwargs):
        calls.append(kwargs)
        return context

    monkeypatch.setattr(source, "_request_with_redirects", fake_request)
    media = source.inspect_remote_media("https://cdn.example.test/video?sig=private")
    assert media.content_type == "video/mp4"
    assert media.input_format == "mp4"
    assert media.size == 1000
    assert media.seekable is True
    assert calls[0]["managed_headers"] == {"range": "bytes=0-4095"}
    assert context.response.closed
    assert context.pool.cleared
    assert "private" not in repr(media)


def test_inspect_remote_media_accepts_bounded_nonrange_server(monkeypatch):
    prefix = _mp4_prefix()[:20]
    context = _context(
        prefix,
        status=200,
        headers={"Content-Length": "20", "Content-Type": "video/mp4"},
    )
    monkeypatch.setattr(source, "_request_with_redirects", lambda *args, **kwargs: context)
    media = source.inspect_remote_media("https://cdn.example.test/video")
    assert media.size == 20
    assert media.seekable is False


def test_inspect_requires_declared_size_when_server_ignores_range(monkeypatch):
    context = _context(_mp4_prefix(), status=200, headers={"Content-Type": "video/mp4"})
    monkeypatch.setattr(source, "_request_with_redirects", lambda *args, **kwargs: context)
    with pytest.raises(source.RemoteMediaError, match="did not declare its size"):
        source.inspect_remote_media("https://cdn.example.test/video")


def test_inspect_rejects_html_even_if_size_is_declared(monkeypatch):
    context = _context(
        b"<html>" + b"x" * 20,
        status=200,
        headers={"Content-Length": "26", "Content-Type": "text/html"},
    )
    monkeypatch.setattr(source, "_request_with_redirects", lambda *args, **kwargs: context)
    with pytest.raises(source.RemoteMediaError, match="supported media"):
        source.inspect_remote_media("https://cdn.example.test/video")


def test_inspect_reports_status_for_rejected_stream(monkeypatch):
    context = _context(b"<html>", status=403, headers={"Content-Type": "text/html"})
    monkeypatch.setattr(source, "_request_with_redirects", lambda *args, **kwargs: context)
    with pytest.raises(source.RemoteMediaError, match=r"HTTP 403\.$"):
        source.inspect_remote_media("https://cdn.example.test/video")
    assert context.response.closed


def test_https_only_request_stops_before_following_a_downgrade(monkeypatch):
    context = _context(
        b"", status=302, headers={"Location": "http://cdn.example.test/segment"},
    )
    calls = []

    def open_response(target, **kwargs):
        calls.append(target.scheme)
        return context.response, context.pool

    monkeypatch.setattr(source, "_resolve_public_addresses", lambda *args: (ipaddress.ip_address("8.8.8.8"),))
    monkeypatch.setattr(source, "_open_pinned_request", open_response)
    with pytest.raises(source.RemoteMediaError, match="requires HTTPS"):
        source._request_with_redirects(
            "https://cdn.example.test/segment", allowed_host_suffixes=("cdn.example.test",),
            request_headers=(), managed_headers={}, deadline=source.time.monotonic() + 10, require_https=True,
        )
    assert calls == ["https"]
    assert context.response.closed


@pytest.mark.parametrize(
    "url",
    [
        "file:///tmp/video.mp4",
        "https://user:password@example.com/video.mp4",
        "https://cdn.example.com:8443/video.mp4",
    ],
)
def test_target_rejects_unsupported_urls_before_resolution(monkeypatch, url):
    monkeypatch.setattr(
        source,
        "_resolve_public_addresses",
        lambda *args: pytest.fail("invalid URL should not trigger resolution"),
    )
    with pytest.raises(source.RemoteMediaError):
        source._validate_target(url, ())


def test_target_applies_exact_or_domain_suffix_policy_and_strips_fragment(monkeypatch):
    monkeypatch.setattr(
        source,
        "_resolve_public_addresses",
        lambda *args: (ipaddress.ip_address("93.184.216.34"),),
    )
    target = source._validate_target(
        "https://sub.example.com/video?sig=secret#ignored",
        ("example.com",),
    )
    assert target.host == "sub.example.com"
    assert target.url == "https://sub.example.com/video?sig=secret"
    with pytest.raises(source.RemoteMediaError, match="host is not allowed"):
        source._validate_target("https://example.com.attacker.test/video", ("example.com",))


def test_dns_rejects_private_and_mixed_public_private_answers(monkeypatch):
    monkeypatch.setattr(
        source.socket,
        "getaddrinfo",
        lambda *args, **kwargs: [
            (2, 1, 6, "", ("93.184.216.34", 443)),
            (2, 1, 6, "", ("10.0.0.12", 443)),
        ],
    )
    with pytest.raises(source.RemoteMediaError, match="public unicast"):
        source._resolve_public_addresses("media.example.test", 443)


@pytest.mark.parametrize(
    ("requested", "expected_range", "payload"),
    [
        ("bytes=2-5", "bytes=2-5", b"2345"),
        ("bytes=-3", "bytes=7-9", b"789"),
    ],
)
def test_open_remote_media_forwards_standard_and_suffix_ranges(monkeypatch, requested, expected_range, payload):
    start, end = (int(value) for value in expected_range.removeprefix("bytes=").split("-"))
    context = _context(
        payload,
        status=206,
        headers={
            "Content-Range": f"bytes {start}-{end}/10",
            "Content-Length": str(len(payload)),
            "Content-Type": "video/mp4",
        },
    )
    calls = []

    def fake_request(*args, **kwargs):
        calls.append(kwargs)
        return context

    monkeypatch.setattr(source, "_request_with_redirects", fake_request)
    body = source.open_remote_media(_media(), requested)
    assert body.status == 206
    assert body.headers["content-range"] == f"bytes {start}-{end}/10"
    assert calls[0]["managed_headers"] == {"range": expected_range}
    assert list(body.iter_bytes()) == [payload]
    assert context.response.closed
    assert context.pool.cleared


def test_unsatisfiable_range_returns_local_416_shape_without_network():
    body = source.open_remote_media(_media(), "bytes=10-")
    assert body.status == 416
    assert body.headers["content-range"] == "bytes */10"
    assert body.headers["content-length"] == "0"
    assert list(body.iter_bytes()) == []


def test_nonseekable_source_rejects_satisfiable_range():
    with pytest.raises(source.RemoteMediaError, match="does not support byte ranges"):
        source.open_remote_media(_media(seekable=False), "bytes=0-1")


def test_open_rejects_server_that_ignores_requested_range(monkeypatch):
    context = _context(
        b"0123456789",
        status=200,
        headers={"Content-Length": "10", "Content-Type": "video/mp4"},
    )
    monkeypatch.setattr(source, "_request_with_redirects", lambda *args, **kwargs: context)
    with pytest.raises(source.RemoteMediaError, match="did not honor"):
        source.open_remote_media(_media(), "bytes=0-1")
    assert context.response.closed
    assert context.pool.cleared


def test_request_header_allowlist_accepts_only_feature_headers():
    assert source._validate_request_headers(
        {
            "User-Agent": "Mozilla/5.0",
            "Referer": "https://www.youtube.com/",
            "Accept": "video/mp4",
            "Accept-Language": "en-US",
        }
    ) == (
        ("accept", "video/mp4"),
        ("accept-language", "en-US"),
        ("referer", "https://www.youtube.com/"),
        ("user-agent", "Mozilla/5.0"),
    )
    for name in ("Host", "Authorization", "Cookie", "Origin", "X-YouTube-Client-Name"):
        with pytest.raises(source.RemoteMediaError):
            source._validate_request_headers({name: "not allowed"})


def test_request_header_allowlist_rejects_header_injection():
    with pytest.raises(source.RemoteMediaError):
        source._validate_request_headers({"Referer": "https://youtube.com/\r\nHost: attacker"})


@pytest.mark.parametrize(
    "address",
    [
        "192.0.2.1",
        "2002:5db8:d822::1",
        "2001:0::1",
        "64:ff9b::5db8:d822",
        "64:ff9b:1::5db8:d822",
    ],
)
def test_dns_rejects_transition_addresses(address):
    with pytest.raises(source.RemoteMediaError):
        source._resolve_public_addresses(address, 443)


def test_dns_allows_ordinary_global_ipv6():
    resolved = source._resolve_public_addresses("2606:4700:4700::1111", 443)
    assert resolved == (ipaddress.ip_address("2606:4700:4700::1111"),)


def test_redirect_revalidates_target_and_strips_referer_cross_origin(monkeypatch):
    origin = source._Target(
        url="https://origin.example/video",
        scheme="https",
        host="origin.example",
        port=443,
        path="/video",
        host_header="origin.example",
    )
    cdn = source._Target(
        url="https://cdn.example/video",
        scheme="https",
        host="cdn.example",
        port=443,
        path="/video",
        host_header="cdn.example",
    )
    targets = {origin.url: origin, cdn.url: cdn}
    monkeypatch.setattr(source, "_validate_target", lambda url, suffixes: targets[url])
    responses = [
        FakeResponse(b"", status=302, headers={"Location": cdn.url}),
        FakeResponse(b"data", status=200, headers={}),
    ]
    captured = []

    def fake_open(target, *, request_headers, managed_headers, deadline):
        captured.append(tuple(request_headers))
        return responses.pop(0), FakePool()

    monkeypatch.setattr(source, "_open_pinned_request", fake_open)
    context = source._request_with_redirects(
        origin.url,
        allowed_host_suffixes=("example",),
        request_headers=(("accept", "*/*"), ("referer", "https://origin.example/"), ("user-agent", "ua")),
        managed_headers={},
        deadline=source.time.monotonic() + 10,
    )
    assert context.target is cdn
    assert ("referer", "https://origin.example/") in captured[0]
    assert ("referer", "https://origin.example/") not in captured[1]
    assert ("accept", "*/*") in captured[1]
    assert ("user-agent", "ua") in captured[1]


def test_https_connection_is_pinned_and_keeps_original_host_for_tls(monkeypatch):
    target = source._Target(
        url="https://cdn.example/video",
        scheme="https",
        host="cdn.example",
        port=443,
        path="/video",
        host_header="cdn.example",
    )
    captured = {}

    class PinnedPool:
        def __init__(self, **kwargs):
            captured["pool"] = kwargs

        def urlopen(self, method, path, **kwargs):
            captured["request"] = (method, path, kwargs)
            return FakeResponse(b"", status=200, headers={})

        def clear(self):
            pass

    monkeypatch.setattr(
        source,
        "_resolve_public_addresses",
        lambda host, port: (ipaddress.ip_address("93.184.216.34"),),
    )
    monkeypatch.setattr(source, "HTTPSConnectionPool", PinnedPool)
    response, pool = source._open_pinned_request(
        target,
        request_headers=(("user-agent", "ua"),),
        managed_headers={},
        deadline=source.time.monotonic() + 10,
    )
    try:
        assert captured["pool"]["host"] == "93.184.216.34"
        assert captured["pool"]["assert_hostname"] == "cdn.example"
        assert captured["pool"]["server_hostname"] == "cdn.example"
        assert captured["request"][2]["headers"]["host"] == "cdn.example"
    finally:
        response.close()
        pool.clear()
