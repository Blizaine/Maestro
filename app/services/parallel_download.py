"""Parallel, resumable Hugging Face file downloads.

Why this exists
---------------
Hugging Face's CDN (and TLS-inspecting antivirus proxies in front of it)
often caps a *single* HTTP connection at roughly 1 MB/s, while the same
line delivers many times that across several connections. The stock
`hf_hub_download` path fetches one file over one stream, and its Xet path
can stall entirely behind such proxies, so a 5 GB GGUF took 10+ minutes
and a 1 GB projector over 20 minutes.

This module splits one large file into fixed-size byte ranges and fetches
them over several connections at once. Finished ranges are recorded in a
sidecar file so an interrupted download resumes instead of restarting.
The result is verified against the SHA-256 Hugging Face publishes for
LFS/Xet files before it is moved into place.

Progress is reported through a `tqdm` bar with `unit="B"`, so the
`safe_download` hook shows it in the UI download banner like any other
model download, and cooperative cancellation from `download_control`
is honored in every worker.
"""
from __future__ import annotations

import contextvars
import hashlib
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

from .download_control import DownloadCancelled, current_download_control

_DEFAULT_CONNECTIONS = 8
_CHUNK_SIZE = 16 * 1024 * 1024
# Below this size the extra connections are not worth the setup cost.
_MIN_PARALLEL_SIZE = 64 * 1024 * 1024
_READ_SIZE = 1024 * 1024
_CHUNK_ATTEMPTS = 6
_TIMEOUT = (10, 30)
_STATE_SAVE_INTERVAL = 2.0
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class RangeNotSupported(RuntimeError):
    """The server ignored the Range header; parallel download is impossible."""


def _connections() -> int:
    try:
        value = int(os.environ.get("MAESTRO_DOWNLOAD_CONNECTIONS", _DEFAULT_CONNECTIONS))
    except ValueError:
        value = _DEFAULT_CONNECTIONS
    return max(1, min(value, 32))


def _check_cancelled() -> None:
    control = current_download_control()
    if control is not None:
        control.check()


def _load_state(state_path: str, size: int, etag: str | None) -> tuple[set[int], dict[int, int]]:
    """Return finished chunk indices and bytes already written per unfinished chunk."""
    try:
        with open(state_path, "r", encoding="utf-8") as f:
            state = json.load(f)
    except (OSError, ValueError):
        return set(), {}
    if state.get("size") != size or state.get("etag") != etag or state.get("chunk_size") != _CHUNK_SIZE:
        return set(), {}
    done = {int(i) for i in state.get("done", [])}
    partial = {
        int(i): int(n)
        for i, n in (state.get("partial") or {}).items()
        if int(i) not in done and 0 < int(n) < _CHUNK_SIZE
    }
    return done, partial


def _save_state(state_path: str, size: int, etag: str | None, done: set[int], partial: dict[int, int]) -> None:
    tmp = state_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({
            "size": size,
            "etag": etag,
            "chunk_size": _CHUNK_SIZE,
            "done": sorted(done),
            "partial": {str(i): n for i, n in partial.items() if n > 0},
        }, f)
    os.replace(tmp, state_path)


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            _check_cancelled()
            block = f.read(8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _cleanup(*paths: str) -> None:
    for path in paths:
        try:
            os.remove(path)
        except FileNotFoundError:
            pass


def hf_parallel_download(
    repo_id: str,
    filename: str,
    local_dir: str,
    *,
    revision: str | None = None,
) -> str | None:
    """Download `filename` from `repo_id` into `local_dir` over parallel ranges.

    Returns the local path, or None when the file is too small to benefit
    (the caller should then use `hf_hub_download`). Raises on failure so the
    caller can fall back to the stock downloader.
    """
    from huggingface_hub import get_hf_file_metadata, hf_hub_url
    from huggingface_hub.utils import build_hf_headers

    url = hf_hub_url(repo_id, filename, revision=revision)
    headers = build_hf_headers()
    metadata = get_hf_file_metadata(url, headers=headers)
    size = metadata.size
    if not size or size < _MIN_PARALLEL_SIZE:
        return None
    etag = (metadata.etag or "").strip('"').lower() or None
    expected_sha = etag if etag and _SHA256_RE.match(etag) else None

    final_path = os.path.join(local_dir, filename)
    os.makedirs(os.path.dirname(final_path) or local_dir, exist_ok=True)
    part_path = final_path + ".part"
    state_path = final_path + ".part.json"

    chunk_count = (size + _CHUNK_SIZE - 1) // _CHUNK_SIZE
    done, partial = _load_state(state_path, size, etag) if os.path.isfile(part_path) else (set(), {})
    if not done and not partial:
        with open(part_path, "wb") as f:
            f.truncate(size)
        _save_state(state_path, size, etag, done, partial)
    pending = [i for i in range(chunk_count) if i not in done]

    def chunk_bounds(index: int) -> tuple[int, int]:
        start = index * _CHUNK_SIZE
        return start, min(start + _CHUNK_SIZE, size) - 1

    done_bytes = sum(chunk_bounds(i)[1] - chunk_bounds(i)[0] + 1 for i in done) + sum(partial.values())
    workers = min(_connections(), max(1, len(pending)))
    if done or partial:
        print(f"[Download] Resuming {filename}: {done_bytes / 1e6:.0f} / {size / 1e6:.0f} MB already on disk")
    print(f"[Download] {filename}: {size / 1e6:.0f} MB over {workers} parallel connections")

    from tqdm import tqdm

    lock = threading.Lock()
    local = threading.local()
    stop = threading.Event()
    last_save = [time.monotonic()]

    def save_state(force: bool = False) -> None:
        # Caller holds `lock`. Throttled: progress is recorded only after the
        # bytes were flushed, so a crash never marks unwritten data as done.
        now = time.monotonic()
        if force or now - last_save[0] >= _STATE_SAVE_INTERVAL:
            _save_state(state_path, size, etag, done, partial)
            last_save[0] = now

    def session() -> requests.Session:
        if not hasattr(local, "session"):
            local.session = requests.Session()
        return local.session

    started = time.time()
    with tqdm(total=size, initial=done_bytes, unit="B", unit_scale=True, unit_divisor=1024, desc=filename) as bar:

        def fetch(index: int) -> int:
            start, end = chunk_bounds(index)
            with lock:
                written = partial.get(index, 0)
            for attempt in range(_CHUNK_ATTEMPTS):
                if stop.is_set():
                    raise DownloadCancelled("Download aborted.")
                _check_cancelled()
                offset = start + written
                try:
                    with session().get(
                        url,
                        headers={**headers, "Range": f"bytes={offset}-{end}"},
                        stream=True,
                        timeout=_TIMEOUT,
                    ) as response:
                        if response.status_code != 206:
                            if response.status_code == 200:
                                raise RangeNotSupported(f"{url} ignored the Range header")
                            response.raise_for_status()
                            raise requests.HTTPError(f"Unexpected status {response.status_code}")
                        content_range = response.headers.get("Content-Range", "")
                        if not content_range.startswith(f"bytes {offset}-"):
                            raise RangeNotSupported(f"Unexpected Content-Range {content_range!r}")
                        with open(part_path, "r+b") as f:
                            f.seek(offset)
                            for block in response.iter_content(_READ_SIZE):
                                if stop.is_set():
                                    raise DownloadCancelled("Download aborted.")
                                if not block:
                                    continue
                                remaining = end + 1 - (start + written)
                                block = block[:remaining]
                                f.write(block)
                                f.flush()
                                written += len(block)
                                with lock:
                                    bar.update(len(block))
                                    partial[index] = written
                                    save_state()
                                if start + written > end:
                                    break
                    if start + written > end:
                        return index
                except (DownloadCancelled, RangeNotSupported):
                    raise
                except (requests.RequestException, OSError) as e:
                    if attempt + 1 >= _CHUNK_ATTEMPTS:
                        raise
                    wait = min(2 ** attempt, 30)
                    print(f"[Download] {filename} range {index + 1}/{chunk_count} failed ({e}); retrying in {wait}s")
                    time.sleep(wait)
            raise RuntimeError(f"Range {index + 1}/{chunk_count} of {filename} did not complete")

        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="maestro-dl") as pool:
            # Each worker runs in a copy of this context so the active
            # download control (cancellation, UI ownership) follows it.
            futures = [pool.submit(contextvars.copy_context().run, fetch, i) for i in pending]
            try:
                for future in as_completed(futures):
                    index = future.result()
                    with lock:
                        done.add(index)
                        partial.pop(index, None)
                        save_state(force=True)
            except BaseException:
                stop.set()
                for future in futures:
                    future.cancel()
                # Wait for workers to unwind, then keep their progress.
                pool.shutdown(wait=True)
                with lock:
                    try:
                        save_state(force=True)
                    except OSError:
                        pass
                raise

    elapsed = max(time.time() - started, 0.001)
    print(f"[Download] {filename}: {(size - done_bytes) / 1e6 / elapsed:.1f} MB/s average")

    if expected_sha:
        print(f"[Download] Verifying SHA-256 of {filename}...")
        actual = _sha256(part_path)
        if actual != expected_sha:
            _cleanup(part_path, state_path)
            raise RuntimeError(f"SHA-256 mismatch for {filename}: expected {expected_sha}, got {actual}")

    control = current_download_control()
    if control is not None:
        with control.publication():
            os.replace(part_path, final_path)
    else:
        os.replace(part_path, final_path)
    _cleanup(state_path)
    return final_path
