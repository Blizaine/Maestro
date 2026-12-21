"""Private, pinned Windows runtime for ACE Music V1 Flash.

The upstream executable is kept under app/cache/ace_music_flash, with a private
uv-managed Python environment, private settings, and a pinned Hugging Face
snapshot. Importing this module has no download or GPU side effects.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import logging
import os
import platform
import queue
import re
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator


_LOGGER = logging.getLogger(__name__)


RELEASE = "v0.1.0"
RUNTIME_VERSION = "0.1.0"
MODEL_REPOSITORY = "ACE-Music/ACE-Music-V1-Flash"
MODEL_REVISION = "6b621b4961ba8f2a276079ca3b179924eb6ac5ca"
MODEL_LICENSE_ID = "ace-music-v1-flash-community-license"

_RUNTIME_ASSET_NAME = "acemusic-windows-amd64.zip"
_RUNTIME_ASSET_URL = (
    "https://github.com/ACE-Music/ACE-Music-V1-Flash/releases/download/"
    f"{RELEASE}/{_RUNTIME_ASSET_NAME}"
)
_RUNTIME_ASSET_SHA256 = "a51fa915f6fea56f34108bffb97d4d723f653d4cd276d5a19baed089f04093d4"
_RUNTIME_ASSET_SIZE = 4_122_111
# Upstream replaced the v0.1.0 Windows archive. Only download the current
# revision. Keep working installations of the original verified binary.
_RUNTIME_EXECUTABLES = {
    _RUNTIME_ASSET_SHA256: "85d3a1cfd2a9169bef4a7fb6f54b675fe93350a59846ecc6d6580f704e30db03",
    "1a1982e825ebe60ac4088f393bdfd11f14eb8864d9f640ed6420a7e033697475":
        "081633e8b17a1eb5688065e3e17846509a4a1ab03767c56e2471a6affe29ab17",
}

_UV_VERSION = "0.13.12"
_UV_ASSET_NAME = "uv-x86_64-pc-windows-msvc.zip"
_UV_ASSET_URL = f"https://github.com/astral-sh/uv/releases/download/{_UV_VERSION}/{_UV_ASSET_NAME}"
_UV_ASSET_SHA256 = "12c4aa5774d2924cbc8b9b7a6b351951f9dfc5d7f11995742ed558434114bd1d"
_UV_ASSET_SIZE = 15_723_714

_READY_FILE = ".ace-music-flash-ready.json"
_LOCK_FILE = ".ace-music-flash.lock"
_DOWNLOAD_CHUNK_BYTES = 1024 * 1024
_HASH_CHUNK_BYTES = 4 * 1024 * 1024
_PROCESS_POLL_SECONDS = 0.25
_STARTUP_TIMEOUT_SECONDS = 15 * 60
_SHUTDOWN_GRACE_SECONDS = 30
# Owned only for a single operation. A later queue thread can release the
# resident process and the file lock without having to own the original thread.
_THREAD_LOCK = threading.Lock()

ProgressCallback = Callable[[str], object]
CancellationCallback = Callable[[], object]


class AceMusicFlashRuntimeError(RuntimeError):
    """The pinned ACE Music V1 Flash runtime could not be prepared or started."""


class AceMusicFlashCancelled(AceMusicFlashRuntimeError):
    """The caller cancelled ACE Music runtime preparation or startup."""


class AceMusicFlashIntegrityError(AceMusicFlashRuntimeError):
    """A downloaded runtime or model file did not match its pinned digest."""


@dataclass(frozen=True)
class _ModelFile:
    path: str
    size: int
    sha256: str | None = None
    git_blob_sha1: str | None = None


# File sizes and Hub object hashes are from MODEL_REVISION. LFS files use their
# published SHA-256; the smaller Git objects use Git's blob SHA-1.
_MODEL_FILES = (
    _ModelFile("LICENSE", 14_145, git_blob_sha1="4ea9ab62f103705c740649634144bb37dbcfd033"),
    _ModelFile("decoder/config.json", 144, git_blob_sha1="b3663dca2e9ad1a70c56600c5ed70e7507fe1fb7"),
    _ModelFile(
        "decoder/weights.safetensors",
        724_341_928,
        sha256="e36eb8810b8eb80ab82de01996c911a3633eeb4b7ddb0c54c7ca469219790d77",
    ),
    _ModelFile("dit/config.json", 2_580, git_blob_sha1="4c90aef41a8641daaf941dd71bc6654818bd0d93"),
    _ModelFile("dit/tokenizer/merges.txt", 3_353_259, git_blob_sha1="a494e019ca1502219fd0128658b979e5f05ae8e8"),
    _ModelFile(
        "dit/tokenizer/tokenizer_config.json",
        16_709,
        git_blob_sha1="fae3ce993e07c092ad024dde45e592379fde91bb",
    ),
    _ModelFile(
        "dit/tokenizer/tokenizer.json",
        12_807_982,
        sha256="5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    ),
    _ModelFile("dit/tokenizer/vocab.json", 6_722_759, git_blob_sha1="0aa0ce0658d60ac4a5d609f4eadb0e8e43514176"),
    _ModelFile(
        "dit/weights.safetensors",
        5_875_962_576,
        sha256="338b34787ac0dd4b35310de62f6025bd0a1fd4a33e89daf0aa602cc2f1252db9",
    ),
    _ModelFile("lm/chat_template.jinja", 7_755, git_blob_sha1="0ef09f214eaa6d9bca297988afc1454b5827b2c7"),
    _ModelFile("lm/config.json", 2_671, git_blob_sha1="4c53a47c4a3270b951241d7ad3791b70264e06bd"),
    _ModelFile("lm/loop/config.json", 105, git_blob_sha1="d10d3adcb9294f326674211774561e873c45e861"),
    _ModelFile(
        "lm/loop/weights.safetensors",
        8_397_032,
        sha256="c89242cc2f040dc5c845f7c200cc2eb699a5158362968727b1d09ee0beb42c75",
    ),
    _ModelFile(
        "lm/model.safetensors",
        3_896_914_424,
        sha256="f0349b60748138c2fb4cfade8c14ef9bfb6cb42336664b50470fef64fd213f88",
    ),
    _ModelFile("lm/preprocessor_config.json", 390, git_blob_sha1="2ea84a437d448ff71b08df68fdd949d5cc4ebb64"),
    _ModelFile("lm/processor_config.json", 1_192, git_blob_sha1="4498e844510b82e4f7ae9cf8490b3058c34e96df"),
    _ModelFile("lm/tokenizer_config.json", 1_167, git_blob_sha1="7e83666efc127b1b3af6a980a0d775562238ebe7"),
    _ModelFile(
        "lm/tokenizer.json",
        26_084_173,
        sha256="180dc437638af067d84fa6fc44cc14a0073785b6451684dd2a0c25115b4814e9",
    ),
)
_MODEL_TOTAL_BYTES = sum(item.size for item in _MODEL_FILES)
_MODEL_PATTERNS = ["LICENSE", "lm/**", "dit/**", "decoder/**"]
_MODEL_MANIFEST_SHA256 = hashlib.sha256(
    json.dumps(
        [
            {
                "path": item.path,
                "size": item.size,
                "sha256": item.sha256,
                "git_blob_sha1": item.git_blob_sha1,
            }
            for item in _MODEL_FILES
        ],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
).hexdigest()


def _cache_root() -> Path:
    return Path(__file__).resolve().parents[1] / "cache" / "ace_music_flash"


def _paths() -> dict[str, Path]:
    root = _cache_root()
    return {
        "root": root,
        "binary": root / "bin" / "acemusic.exe",
        "runtime_archive": root / _RUNTIME_ASSET_NAME,
        "uv_binary": root / "uv" / "uv.exe",
        "uv_archive": root / _UV_ASSET_NAME,
        "runtime": root / "runtime",
        "models": root / "models",
        "songs": root / "songs",
        "localappdata": root / "localappdata",
        "appdata": root / "appdata",
        "userprofile": root / "userprofile",
        "hf_home": root / "hf_home",
        "uv_cache": root / "uv_cache",
        "marker": root / _READY_FILE,
        "lock": root / _LOCK_FILE,
    }


def _is_link_or_reparse(path: Path) -> bool:
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    if stat.S_ISLNK(info.st_mode):
        return True
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(info, "st_file_attributes", 0) & reparse_flag)


def _ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    if _is_link_or_reparse(path) or not path.is_dir():
        raise AceMusicFlashRuntimeError(f"Refusing to use a linked or non-directory runtime path: {path}")


def _ensure_cache_root() -> dict[str, Path]:
    paths = _paths()
    app_dir = paths["root"].parent.parent
    cache_dir = paths["root"].parent
    for directory in (app_dir, cache_dir, paths["root"]):
        _ensure_directory(directory)
    return paths


def _check_cancelled(cancelled: CancellationCallback | None) -> None:
    if cancelled is not None and cancelled():
        raise AceMusicFlashCancelled("ACE Music V1 Flash preparation or startup was cancelled.")


def _report(progress: ProgressCallback | None, message: str) -> None:
    if progress is not None:
        progress(message)


def _assert_supported_platform() -> None:
    machine = platform.machine().lower().replace("-", "_")
    if sys.platform != "win32" or machine not in {"amd64", "x86_64", "x64"}:
        raise AceMusicFlashRuntimeError(
            f"ACE Music V1 Flash v0.1.0 bootstrap currently supports Windows x64; "
            f"found {sys.platform}/{machine or 'unknown architecture'}."
        )


@contextmanager
def _exclusive_runtime_lock(
    cancelled: CancellationCallback | None,
    *,
    wait: bool = True,
) -> Iterator[None]:
    """Keep other Maestro processes out of the same private runtime directory."""
    paths = _ensure_cache_root()
    lock_path = paths["lock"]
    if _is_link_or_reparse(lock_path):
        raise AceMusicFlashRuntimeError(f"Refusing to use a linked ACE Music lock file: {lock_path}")
    with lock_path.open("a+b") as handle:
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        import msvcrt

        start = time.monotonic()
        while True:
            _check_cancelled(cancelled)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError as error:
                if not wait:
                    raise AceMusicFlashRuntimeError(
                        "Another Maestro instance is using ACE Music. Unload it there and retry."
                    ) from error
                if time.monotonic() - start > 10 and is_ace_music_flash_installed():
                    raise AceMusicFlashRuntimeError(
                        "Another Maestro instance is using ACE Music. Unload it there and retry."
                    ) from error
                time.sleep(_PROCESS_POLL_SECONDS)
        try:
            # The lock outlives the job. Don't retain its callbacks or media.
            del cancelled
            yield
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def _hash_file(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _download_asset(
    *,
    url: str,
    name: str,
    target: Path,
    expected_size: int,
    expected_sha256: str,
    progress: ProgressCallback | None,
    cancelled: CancellationCallback | None,
) -> Path:
    if _is_link_or_reparse(target):
        raise AceMusicFlashRuntimeError(f"Refusing to replace a linked runtime download: {target}")
    if target.is_file() and target.stat().st_size == expected_size:
        if _hash_file(target, "sha256") == expected_sha256:
            return target
    _ensure_directory(target.parent)
    part = target.with_name(target.name + ".part")
    if _is_link_or_reparse(part):
        raise AceMusicFlashRuntimeError(f"Refusing to replace a linked partial download: {part}")
    try:
        part.unlink(missing_ok=True)
        request = urllib.request.Request(url, headers={"User-Agent": "Maestro-ACE-Music-Flash/1.0"})
        digest = hashlib.sha256()
        received = 0
        next_report = 0
        with urllib.request.urlopen(request, timeout=30) as response, part.open("wb") as handle:
            while True:
                _check_cancelled(cancelled)
                chunk = response.read(_DOWNLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                received += len(chunk)
                if received > expected_size:
                    raise AceMusicFlashIntegrityError(f"{name} exceeded its pinned size.")
                handle.write(chunk)
                digest.update(chunk)
                if received >= next_report:
                    _report(progress, f"Downloading {name}: {received:,} of {expected_size:,} bytes")
                    next_report = received + 8 * _DOWNLOAD_CHUNK_BYTES
        if received != expected_size:
            raise AceMusicFlashIntegrityError(
                f"{name} size mismatch: received {received:,} of {expected_size:,} bytes."
            )
        if digest.hexdigest() != expected_sha256:
            raise AceMusicFlashIntegrityError(f"{name} SHA-256 verification failed.")
        _check_cancelled(cancelled)
        os.replace(part, target)
        return target
    except urllib.error.URLError as error:
        raise AceMusicFlashRuntimeError(f"Could not download official asset {name}: {error}") from error
    finally:
        part.unlink(missing_ok=True)


def _install_archive_executable(
    archive: Path,
    executable: Path,
    *,
    expected_version: str,
    progress: ProgressCallback | None,
    cancelled: CancellationCallback | None,
) -> None:
    _report(progress, "Installing the verified ACE Music command line.")
    _ensure_directory(executable.parent)
    if _is_link_or_reparse(executable):
        raise AceMusicFlashRuntimeError(f"Refusing to replace a linked executable: {executable}")
    staging = executable.with_name(f".{executable.stem}.{os.getpid()}.staging.exe")
    staging.unlink(missing_ok=True)
    try:
        with zipfile.ZipFile(archive, "r") as bundle:
            entries = [entry for entry in bundle.infolist() if entry.filename == "acemusic.exe"]
            if len(entries) != 1 or entries[0].is_dir() or entries[0].file_size > 32 * 1024 * 1024:
                raise AceMusicFlashIntegrityError("The pinned Windows archive must contain one acemusic.exe.")
            entry = entries[0]
            with bundle.open(entry, "r") as source, staging.open("wb") as target:
                while True:
                    _check_cancelled(cancelled)
                    chunk = source.read(_DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    target.write(chunk)
            if staging.stat().st_size != entry.file_size:
                raise AceMusicFlashIntegrityError("The extracted acemusic.exe has an unexpected size.")
        if _hash_file(staging, "sha256") != _RUNTIME_EXECUTABLES[_RUNTIME_ASSET_SHA256]:
            raise AceMusicFlashIntegrityError("The extracted acemusic.exe failed SHA-256 verification.")
        output = _run_command(
            [str(staging), "--version"],
            env=_subprocess_environment(_paths()),
            cwd=executable.parent,
            progress=progress,
            cancelled=cancelled,
            stage="Checking the ACE Music runtime",
        )
        if not re.search(rf"\bacemusic {re.escape(expected_version)}(?:\s|$)", output.lower()):
            raise AceMusicFlashIntegrityError(
                f"The official executable did not report ACE Music version {expected_version}."
            )
        _check_cancelled(cancelled)
        os.replace(staging, executable)
    except (zipfile.BadZipFile, KeyError) as error:
        raise AceMusicFlashIntegrityError("The pinned ACE Music runtime archive is invalid.") from error
    finally:
        staging.unlink(missing_ok=True)


def _install_uv(
    paths: dict[str, Path],
    *,
    progress: ProgressCallback | None,
    cancelled: CancellationCallback | None,
) -> Path:
    archive = _download_asset(
        url=_UV_ASSET_URL,
        name=_UV_ASSET_NAME,
        target=paths["uv_archive"],
        expected_size=_UV_ASSET_SIZE,
        expected_sha256=_UV_ASSET_SHA256,
        progress=progress,
        cancelled=cancelled,
    )
    uv_dir = paths["uv_binary"].parent
    _ensure_directory(uv_dir)
    if _is_link_or_reparse(paths["uv_binary"]):
        raise AceMusicFlashRuntimeError(f"Refusing to replace a linked uv executable: {paths['uv_binary']}")
    staging_dir = uv_dir / f".uv-{os.getpid()}.staging"
    if staging_dir.exists():
        shutil.rmtree(staging_dir)
    staging_dir.mkdir()
    try:
        with zipfile.ZipFile(archive, "r") as bundle:
            matches = [item for item in bundle.infolist() if PurePosixPath(item.filename).name == "uv.exe"]
            if len(matches) != 1 or matches[0].is_dir() or matches[0].file_size > 64 * 1024 * 1024:
                raise AceMusicFlashIntegrityError("The pinned uv archive must contain one uv.exe.")
            item = matches[0]
            with bundle.open(item, "r") as source, (staging_dir / "uv.exe").open("wb") as target:
                shutil.copyfileobj(source, target, _DOWNLOAD_CHUNK_BYTES)
        if not (staging_dir / "uv.exe").is_file():
            raise AceMusicFlashIntegrityError("The pinned uv archive did not extract uv.exe.")
        os.replace(staging_dir / "uv.exe", paths["uv_binary"])
    except zipfile.BadZipFile as error:
        raise AceMusicFlashIntegrityError("The pinned uv archive is invalid.") from error
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)

    output = _run_command(
        [str(paths["uv_binary"]), "--version"],
        env=_subprocess_environment(paths),
        cwd=uv_dir,
        progress=progress,
        cancelled=cancelled,
        stage="Checking private uv",
    )
    if not re.search(rf"\buv\s+{re.escape(_UV_VERSION)}(?:\s|$)", output):
        raise AceMusicFlashIntegrityError(f"The private uv executable is not version {_UV_VERSION}.")
    return paths["uv_binary"]


def _subprocess_environment(paths: dict[str, Path], *, port: int | None = None) -> dict[str, str]:
    env = os.environ.copy()
    # ACE supplies --managed-python to its own uv. Inherited Pinokio
    # preferences would give uv mutually exclusive Python selection flags.
    for name in ("UV_PYTHON_PREFERENCE", "UV_MANAGED_PYTHON", "UV_NO_MANAGED_PYTHON"):
        env.pop(name, None)
    private_values = {
        "ACEMUSIC_RUNTIME_DIR": paths["runtime"],
        "LOCALAPPDATA": paths["localappdata"],
        "APPDATA": paths["appdata"],
        "USERPROFILE": paths["userprofile"],
        "HF_HOME": paths["hf_home"],
        "HF_HUB_CACHE": paths["hf_home"] / "hub",
        "UV_CACHE_DIR": paths["uv_cache"],
        "XDG_DATA_HOME": paths["root"] / "xdg_data",
        "XDG_CACHE_HOME": paths["root"] / "xdg_cache",
        "TORCH_HOME": paths["root"] / "torch_home",
        "MODELSCOPE_CACHE": paths["root"] / "modelscope_cache",
    }
    for key, value in private_values.items():
        path = Path(value)
        _ensure_directory(path)
        env[key] = str(path)
    env["ACEMUSIC_UV"] = str(paths["uv_binary"])
    env["HF_HUB_DISABLE_TELEMETRY"] = "1"
    env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if port is not None:
        env["ACEMUSIC_HOST"] = f"http://127.0.0.1:{port}"
    return env


def _read_process_output(
    stream,
    output_queue: queue.Queue[str | None],
    tail: list[str],
    tail_lock: threading.Lock,
) -> None:
    pending = b""
    try:
        read_chunk = getattr(stream, "read1", stream.read)
        while True:
            chunk = read_chunk(16 * 1024)
            if not chunk:
                break
            pending += chunk
            while pending:
                separators = [index for index in (pending.find(b"\n"), pending.find(b"\r")) if index >= 0]
                if not separators:
                    if len(pending) > 64 * 1024:
                        line = pending[:64 * 1024]
                        pending = pending[64 * 1024:]
                    else:
                        break
                else:
                    index = min(separators)
                    line = pending[:index]
                    consumed = index + 1
                    if pending[index:index + 1] == b"\r" and pending[consumed:consumed + 1] == b"\n":
                        consumed += 1
                    pending = pending[consumed:]
                message = line.decode("utf-8", errors="replace").strip()
                if message:
                    with tail_lock:
                        tail.append(message)
                        del tail[:-80]
                    _LOGGER.debug("ACE Music subprocess output: %s", message)
                    output_queue.put(message)
        if pending:
            message = pending.decode("utf-8", errors="replace").strip()
            if message:
                with tail_lock:
                    tail.append(message)
                    del tail[:-80]
                _LOGGER.debug("ACE Music subprocess output: %s", message)
                output_queue.put(message)
    finally:
        output_queue.put(None)
        try:
            stream.close()
        except Exception:
            pass


def _start_logged_process(
    command: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
) -> tuple[subprocess.Popen[bytes], queue.Queue[str | None], list[str], threading.Lock, threading.Thread]:
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    process = subprocess.Popen(
        command,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=4096,
        creationflags=creationflags,
        close_fds=True,
    )
    output_queue: queue.Queue[str | None] = queue.Queue()
    tail: list[str] = []
    tail_lock = threading.Lock()
    reader = threading.Thread(
        target=_read_process_output,
        args=(process.stdout, output_queue, tail, tail_lock),
        name="ace-music-flash-output",
        daemon=True,
    )
    reader.start()
    return process, output_queue, tail, tail_lock, reader


def _terminate_process_tree(process: subprocess.Popen[bytes], *, grace_seconds: float = 3.0) -> None:
    if process.poll() is not None:
        return
    try:
        taskkill = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "taskkill.exe"
        subprocess.run(
            [str(taskkill), "/PID", str(process.pid), "/T", "/F"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=max(2.0, grace_seconds),
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except Exception:
        try:
            process.kill()
        except OSError:
            pass
    try:
        process.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            pass
        try:
            process.wait(timeout=grace_seconds)
        except subprocess.TimeoutExpired:
            pass


def _run_command(
    command: list[str],
    *,
    env: dict[str, str],
    cwd: Path,
    progress: ProgressCallback | None,
    cancelled: CancellationCallback | None,
    stage: str,
) -> str:
    process, output_queue, tail, tail_lock, reader = _start_logged_process(command, env=env, cwd=cwd)
    captured: list[str] = []
    last_progress = 0.0
    try:
        finished_reading = False
        while process.poll() is None or not finished_reading:
            _check_cancelled(cancelled)
            try:
                message = output_queue.get(timeout=_PROCESS_POLL_SECONDS)
            except queue.Empty:
                continue
            if message is None:
                finished_reading = True
                continue
            captured.append(message)
            now = time.monotonic()
            if now - last_progress >= 5:
                _report(progress, f"{stage} is in progress.")
                last_progress = now
        return_code = process.wait()
        reader.join(timeout=2)
        output = "\n".join(captured)
        if return_code:
            with tail_lock:
                details = "\n".join(tail[-30:])
            raise AceMusicFlashRuntimeError(
                f"{stage} failed with exit code {return_code}."
                + (f"\n{details}" if details else "")
            )
        return output
    except AceMusicFlashCancelled:
        _terminate_process_tree(process)
        reader.join(timeout=5)
        raise
    except Exception:
        if process.poll() is None:
            _terminate_process_tree(process)
        reader.join(timeout=5)
        raise


def _extract_python_path(setup_output: str, paths: dict[str, Path]) -> Path:
    decoder = json.JSONDecoder()
    for line in reversed(setup_output.splitlines()):
        start = line.find("{")
        if start < 0:
            continue
        try:
            payload, _ = decoder.raw_decode(line[start:])
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and payload.get("ready") and payload.get("python"):
            candidate = Path(str(payload["python"])).resolve()
            try:
                candidate.relative_to(paths["runtime"].resolve())
            except ValueError:
                raise AceMusicFlashRuntimeError(
                    "ACE setup selected a Python interpreter outside the private runtime directory."
                ) from None
            if candidate.is_file():
                return candidate
    candidates = sorted(paths["runtime"].glob("*/venv/Scripts/python.exe"))
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise AceMusicFlashRuntimeError("ACE setup did not report a usable private Python interpreter.")


def _git_blob_sha1(path: Path, size: int) -> str:
    digest = hashlib.sha1()
    digest.update(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(_HASH_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _verify_model_snapshot(models_dir: Path, *, progress: ProgressCallback | None) -> None:
    for index, item in enumerate(_MODEL_FILES, start=1):
        path = models_dir.joinpath(*PurePosixPath(item.path).parts)
        if _is_link_or_reparse(path) or not path.is_file():
            raise AceMusicFlashIntegrityError(f"Pinned model file is missing or linked: {item.path}")
        actual_size = path.stat().st_size
        if actual_size != item.size:
            raise AceMusicFlashIntegrityError(
                f"Pinned model file {item.path} has {actual_size:,} bytes; expected {item.size:,}."
            )
        if item.sha256 and _hash_file(path, "sha256") != item.sha256:
            raise AceMusicFlashIntegrityError(f"Pinned model file SHA-256 failed: {item.path}")
        if item.git_blob_sha1 and _git_blob_sha1(path, item.size) != item.git_blob_sha1:
            raise AceMusicFlashIntegrityError(f"Pinned model Git object digest failed: {item.path}")
        _report(progress, f"Verified pinned model artifact {index} of {len(_MODEL_FILES)}.")


def _models_complete(models_dir: Path) -> bool:
    paths = _paths()
    if os.path.normcase(os.path.abspath(models_dir)) != os.path.normcase(os.path.abspath(paths["models"])):
        return False
    for item in _MODEL_FILES:
        path, reason = _ace_model_file_path(paths, item)
        try:
            if reason or path is None or path.stat().st_size != item.size:
                return False
        except OSError:
            return False
    return True


def _read_ready_marker(paths: dict[str, Path]) -> dict[str, object] | None:
    marker = paths["marker"]
    if _is_link_or_reparse(marker) or not marker.is_file():
        return None
    try:
        payload = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict):
        return None
    asset = payload.get("runtime_asset_sha256")
    expected = _RUNTIME_EXECUTABLES.get(asset) if isinstance(asset, str) else None
    if (
        payload.get("release") != RELEASE
        or not expected
        or payload.get("runtime_executable_sha256") != expected
        or payload.get("uv_version") != _UV_VERSION
        or payload.get("model_repository") != MODEL_REPOSITORY
        or payload.get("model_revision") != MODEL_REVISION
        or payload.get("model_manifest_sha256") != _MODEL_MANIFEST_SHA256
    ):
        return None
    binary = paths["binary"]
    try:
        if _is_link_or_reparse(binary) or not binary.is_file() or _hash_file(binary, "sha256") != expected:
            return None
    except OSError:
        return None
    return payload


def _installed_status(paths: dict[str, Path]) -> dict[str, object]:
    marker = _read_ready_marker(paths)
    if marker is None or not paths["binary"].is_file() or not paths["uv_binary"].is_file():
        return {
            "installed": False,
            "runtime_installed": paths["binary"].is_file(),
            "environment_installed": False,
            "models_installed": _models_complete(paths["models"]),
            "version": RUNTIME_VERSION,
            "model_repository": MODEL_REPOSITORY,
            "model_revision": MODEL_REVISION,
            "models_directory": str(paths["models"]),
        }
    python_path = Path(str(marker.get("python_path") or ""))
    if not python_path.is_absolute():
        python_path = paths["root"] / python_path
    environment_installed = python_path.is_file()
    models_installed = _models_complete(paths["models"])
    return {
        "installed": bool(environment_installed and models_installed),
        "runtime_installed": True,
        "environment_installed": environment_installed,
        "models_installed": models_installed,
        "version": RUNTIME_VERSION,
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "models_directory": str(paths["models"]),
        "python": str(python_path) if environment_installed else None,
    }


def _ace_model_file_path(paths: dict[str, Path], item: _ModelFile) -> tuple[Path | None, str | None]:
    """Resolve one pinned snapshot file without following linked paths."""
    relative = PurePosixPath(item.path)
    if (
        relative.is_absolute()
        or "\\" in item.path
        or ":" in item.path
        or not relative.parts
        or any(part in {"", ".", ".."} for part in relative.parts)
    ):
        return None, "invalid manifest path"

    root = paths["root"]
    models = paths["models"]
    expected_models = root / "models"
    if os.path.normcase(os.path.abspath(models)) != os.path.normcase(os.path.abspath(expected_models)):
        return None, "model directory is outside the ACE cache"
    if os.path.normcase(os.path.abspath(root)) != os.path.normcase(os.path.realpath(root)):
        return None, "ACE cache has a linked parent directory"
    try:
        root_resolved = root.resolve(strict=False)
        models_resolved = models.resolve(strict=False)
        models_resolved.relative_to(root_resolved)
    except (OSError, ValueError):
        return None, "model directory is outside the ACE cache"

    candidate = models.joinpath(*relative.parts)
    # Check every existing parent, including the app/cache boundary. A linked
    # directory could redirect even a manifest-approved filename elsewhere.
    parents = [root.parent.parent, root.parent, root, models]
    parent = models
    for part in relative.parts[:-1]:
        parent = parent / part
        parents.append(parent)
    try:
        for parent in parents:
            if _is_link_or_reparse(parent):
                return None, "linked or reparse path"
        if _is_link_or_reparse(candidate):
            return None, "linked or reparse file"
    except OSError as error:
        return None, f"cannot inspect path: {error}"
    try:
        candidate.resolve(strict=False).relative_to(models_resolved)
    except (OSError, ValueError):
        return None, "file is outside the ACE model directory"
    try:
        info = os.lstat(candidate)
    except FileNotFoundError:
        return None, None
    except OSError as error:
        return None, f"cannot inspect file: {error}"
    if not stat.S_ISREG(info.st_mode):
        return None, "not a regular file"
    return candidate, None


def _ace_model_storage_snapshot(paths: dict[str, Path]) -> dict[str, object]:
    files: list[dict[str, object]] = []
    blocked: list[dict[str, str]] = []
    for item in _MODEL_FILES:
        path, reason = _ace_model_file_path(paths, item)
        if reason:
            blocked.append({"path": item.path, "reason": reason})
            continue
        if path is None:
            continue
        try:
            info = os.lstat(path)
        except FileNotFoundError:
            continue
        except OSError as error:
            blocked.append({"path": item.path, "reason": f"cannot inspect file: {error}"})
            continue
        try:
            linked = _is_link_or_reparse(path)
        except OSError as error:
            blocked.append({"path": item.path, "reason": f"cannot inspect file: {error}"})
            continue
        if linked or not stat.S_ISREG(info.st_mode):
            blocked.append({"path": item.path, "reason": "linked, reparse, or non-regular file"})
            continue
        files.append({
            "path": item.path,
            "size_bytes": info.st_size,
            "modified_ns": info.st_mtime_ns,
            "weight": item.path.lower().endswith(".safetensors"),
        })

    token_payload = {
        "model_revision": MODEL_REVISION,
        "files": files,
        "blocked": blocked,
    }
    preview_token = hashlib.sha256(
        json.dumps(token_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "model_bytes": sum(int(entry["size_bytes"]) for entry in files),
        "weight_bytes": sum(int(entry["size_bytes"]) for entry in files if entry["weight"]),
        "files": files,
        "weight_files": [entry["path"] for entry in files if entry["weight"]],
        "blocked_files": blocked,
        "can_delete": not blocked,
        "preview_token": preview_token,
    }


def get_ace_music_flash_storage() -> dict[str, object]:
    """Report actual bytes in the pinned model snapshot, excluding runtime and user songs."""
    paths = _paths()
    try:
        snapshot = _ace_model_storage_snapshot(paths)
    except OSError as error:
        snapshot = {
            "model_bytes": 0,
            "weight_bytes": 0,
            "files": [],
            "weight_files": [],
            "blocked_files": [{"path": "models", "reason": f"cannot inspect storage: {error}"}],
            "can_delete": False,
            "preview_token": "",
        }
    return {
        **_installed_status(paths),
        **snapshot,
        "models_directory": str(paths["models"]),
    }


def delete_ace_music_flash_weights(*, expected_preview_token: str) -> dict[str, object]:
    """Remove only manifest-pinned safetensors; preserve runtime, settings, and songs."""
    if not _THREAD_LOCK.acquire(blocking=False):
        raise AceMusicFlashRuntimeError("ACE Music is busy. Wait for the current song to finish, then retry.")
    try:
        resident = _resident
        if resident is not None and resident.process.poll() is None:
            raise AceMusicFlashRuntimeError("ACE Music is resident. Unload it before deleting its model weights.")
        if resident is not None:
            _close_resident()

        with _exclusive_runtime_lock(None, wait=False):
            paths = _paths()
            snapshot = _ace_model_storage_snapshot(paths)
            if snapshot["blocked_files"]:
                reasons = ", ".join(
                    f"{entry['path']} ({entry['reason']})" for entry in snapshot["blocked_files"]
                )
                raise AceMusicFlashRuntimeError(f"Refusing ACE Music weight deletion because paths are unsafe: {reasons}")
            if not expected_preview_token or expected_preview_token != snapshot["preview_token"]:
                raise AceMusicFlashRuntimeError("ACE Music storage changed after review. Refresh storage and confirm again.")

            weight_items = [item for item in _MODEL_FILES if item.path.lower().endswith(".safetensors")]
            targets: list[tuple[_ModelFile, Path]] = []
            for item in weight_items:
                path, reason = _ace_model_file_path(paths, item)
                if reason:
                    raise AceMusicFlashRuntimeError(f"Refusing to delete {item.path}: {reason}.")
                if path is not None:
                    targets.append((item, path))

            # Validate the entire target set before removing any file, then
            # recheck each path immediately before unlinking it.
            for item, path in targets:
                checked, reason = _ace_model_file_path(paths, item)
                if reason or checked != path:
                    raise AceMusicFlashRuntimeError(f"Refusing to delete {item.path}: {reason or 'path changed'}.")

            deleted: list[str] = []
            freed_bytes = 0
            errors: list[str] = []
            for item, path in targets:
                checked, reason = _ace_model_file_path(paths, item)
                if reason or checked != path:
                    errors.append(f"{item.path}: {reason or 'path changed'}")
                    continue
                try:
                    size = os.lstat(path).st_size
                    path.unlink()
                    deleted.append(item.path)
                    freed_bytes += size
                except OSError as error:
                    errors.append(f"{item.path}: {error}")
            return {
                "deleted": deleted,
                "freed_bytes": freed_bytes,
                "errors": errors,
                "storage": get_ace_music_flash_storage(),
            }
    finally:
        _THREAD_LOCK.release()


def is_ace_music_flash_installed() -> bool:
    """Return a cheap file-only readiness check; this never imports the model or uses the GPU."""
    try:
        return bool(_installed_status(_paths()).get("installed"))
    except OSError:
        return False


def get_ace_music_flash_status() -> dict[str, object]:
    """Return local runtime, environment, and pinned-model presence without downloading."""
    try:
        return _installed_status(_paths())
    except OSError:
        return {
            "installed": False,
            "runtime_installed": False,
            "environment_installed": False,
            "models_installed": False,
            "version": RUNTIME_VERSION,
            "model_repository": MODEL_REPOSITORY,
            "model_revision": MODEL_REVISION,
            "models_directory": str(_paths()["models"]),
        }


def _ensure_models(
    python: Path,
    models_dir: Path,
    *,
    env: dict[str, str],
    progress: ProgressCallback | None,
    cancelled: CancellationCallback | None,
) -> None:
    _ensure_directory(models_dir)
    if _models_complete(models_dir):
        _verify_model_snapshot(models_dir, progress=progress)
        return
    missing_bytes = sum(
        item.size
        for item in _MODEL_FILES
        if not (
            models_dir.joinpath(*PurePosixPath(item.path).parts).is_file()
            and models_dir.joinpath(*PurePosixPath(item.path).parts).stat().st_size == item.size
        )
    )
    free_bytes = shutil.disk_usage(models_dir).free
    reserve_bytes = 2 * 1024 * 1024 * 1024
    if free_bytes < missing_bytes + reserve_bytes:
        raise AceMusicFlashRuntimeError(
            f"ACE Music needs about {missing_bytes / (1024 ** 3):.1f} GiB for its pinned models plus "
            f"a {reserve_bytes / (1024 ** 3):.0f} GiB working reserve; only "
            f"{free_bytes / (1024 ** 3):.1f} GiB is free."
        )
    script = (
        "from huggingface_hub import snapshot_download; "
        f"snapshot_download(repo_id={MODEL_REPOSITORY!r}, repo_type='model', "
        f"revision={MODEL_REVISION!r}, local_dir={str(models_dir)!r}, "
        f"allow_patterns={_MODEL_PATTERNS!r}); "
        "print('Pinned ACE Music model snapshot downloaded.', flush=True)"
    )
    _report(
        progress,
        f"Downloading {MODEL_REPOSITORY} at {MODEL_REVISION} "
        f"({missing_bytes / (1024 ** 3):.1f} GiB remaining).",
    )
    _run_command(
        [str(python), "-u", "-c", script],
        env=env,
        cwd=models_dir,
        progress=progress,
        cancelled=cancelled,
        stage="Downloading pinned ACE Music model files",
    )
    _check_cancelled(cancelled)
    _verify_model_snapshot(models_dir, progress=progress)


def _write_ready_marker(paths: dict[str, Path], python: Path) -> None:
    marker = {
        "schema": 1,
        "release": RELEASE,
        "runtime_asset_sha256": _RUNTIME_ASSET_SHA256,
        "runtime_executable_sha256": _hash_file(paths["binary"], "sha256"),
        "uv_version": _UV_VERSION,
        "uv_asset_sha256": _UV_ASSET_SHA256,
        "model_repository": MODEL_REPOSITORY,
        "model_revision": MODEL_REVISION,
        "model_license_id": MODEL_LICENSE_ID,
        "model_manifest_sha256": _MODEL_MANIFEST_SHA256,
        "python_path": str(python.relative_to(paths["root"])),
        "installed_at": time.time(),
    }
    temporary = paths["marker"].with_name(paths["marker"].name + ".part")
    temporary.write_text(json.dumps(marker, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, paths["marker"])


def _prepare_unlocked(
    *,
    progress: ProgressCallback | None,
    cancelled: CancellationCallback | None,
) -> dict[str, object]:
    _assert_supported_platform()
    _check_cancelled(cancelled)
    paths = _ensure_cache_root()
    for key in (
        "runtime",
        "models",
        "songs",
        "localappdata",
        "appdata",
        "userprofile",
        "hf_home",
        "uv_cache",
    ):
        _ensure_directory(paths[key])
    if is_ace_music_flash_installed():
        _report(progress, "ACE Music V1 Flash runtime, environment, and pinned models are ready.")
        return _installed_status(paths)

    runtime_archive = _download_asset(
        url=_RUNTIME_ASSET_URL,
        name=_RUNTIME_ASSET_NAME,
        target=paths["runtime_archive"],
        expected_size=_RUNTIME_ASSET_SIZE,
        expected_sha256=_RUNTIME_ASSET_SHA256,
        progress=progress,
        cancelled=cancelled,
    )
    _install_archive_executable(
        runtime_archive,
        paths["binary"],
        expected_version=RUNTIME_VERSION,
        progress=progress,
        cancelled=cancelled,
    )
    uv_binary = _install_uv(paths, progress=progress, cancelled=cancelled)
    env = _subprocess_environment(paths)

    _report(progress, "Preparing the private ACE Music Python 3.13 CUDA environment.")
    setup_output = _run_command(
        [str(paths["binary"]), "setup", "--json"],
        env=env,
        cwd=paths["root"],
        progress=progress,
        cancelled=cancelled,
        stage="Setting up ACE Music dependencies",
    )
    python = _extract_python_path(setup_output, paths)
    _ensure_models(
        python,
        paths["models"],
        env=env,
        progress=progress,
        cancelled=cancelled,
    )
    _check_cancelled(cancelled)
    _write_ready_marker(paths, python)
    status = _installed_status(paths)
    if not status.get("installed"):
        raise AceMusicFlashRuntimeError("ACE Music preparation completed without a complete ready marker.")
    return status


def prepare_ace_music_flash(
    *,
    progress: ProgressCallback | None = None,
    cancelled: CancellationCallback | None = None,
) -> dict[str, object]:
    """Install the pinned runtime, isolated dependencies, and model files without loading the GPU."""
    _assert_supported_platform()
    _check_cancelled(cancelled)
    status = get_ace_music_flash_status()
    if status.get("installed"):
        return status
    with _THREAD_LOCK:
        _close_resident()
        with _exclusive_runtime_lock(cancelled):
            return _prepare_unlocked(progress=progress, cancelled=cancelled)


def _allocate_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _request_json(url: str, *, method: str = "GET", timeout: float = 2.5) -> dict[str, object]:
    data = b"{}" if method == "POST" else None
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("The ACE Music API returned a non-object JSON response.")
    return payload


def _tail_text(tail: list[str], tail_lock: threading.Lock) -> str:
    with tail_lock:
        return "\n".join(tail[-25:])


def _drain_process_output(output_queue: queue.Queue[str | None]) -> None:
    while output_queue.get() is not None:
        pass


def _wait_until_ready(
    base_url: str,
    process: subprocess.Popen[bytes],
    output_queue: queue.Queue[str | None],
    tail: list[str],
    tail_lock: threading.Lock,
    *,
    command: list[str],
    progress: ProgressCallback | None,
    cancelled: CancellationCallback | None,
    timeout_seconds: float,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_progress = 0.0
    identity_seen = False
    last_readiness = ""
    while time.monotonic() < deadline:
        _check_cancelled(cancelled)
        if process.poll() is not None:
            # The process can exit before the pipe reader gets scheduled. Wait
            # briefly for its EOF/sentinel so startup diagnostics are not lost.
            reader_deadline = time.monotonic() + 2.0
            while time.monotonic() < reader_deadline:
                try:
                    message = output_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if message is None:
                    break
            details = _tail_text(tail, tail_lock)
            _LOGGER.error(
                "ACE Music service exited before readiness (command: %s). Output tail:\n%s",
                subprocess.list2cmdline(command),
                details or "<no output>",
            )
            raise AceMusicFlashRuntimeError(
                "The ACE Music service exited before becoming ready. See the server diagnostic log for details."
            )
        while True:
            try:
                message = output_queue.get_nowait()
            except queue.Empty:
                break
            if message is None:
                continue
            now = time.monotonic()
            if now - last_progress >= 10:
                _report(progress, "Loading ACE Music models on the CUDA device.")
                last_progress = now
        try:
            if not identity_seen:
                identity = _request_json(f"{base_url}/api/identity", timeout=1.0)
                if identity.get("service") != "acemusic" or identity.get("version") != RUNTIME_VERSION:
                    raise AceMusicFlashRuntimeError(
                        "The loopback port answered, but it was not ACE Music V1 Flash v0.1.0."
                    )
                identity_seen = True
            info = _request_json(f"{base_url}/api/info", timeout=2.0)
            readiness = str(info.get("readiness") or "").lower()
            if readiness and readiness != last_readiness:
                _report(progress, f"ACE service readiness: {readiness}")
                last_readiness = readiness
            if readiness == "ready":
                _report(progress, "ACE Music V1 Flash is ready on its private loopback service.")
                return
            if readiness == "failed":
                try:
                    startup = _request_json(f"{base_url}/api/startup", timeout=2.0)
                except Exception:
                    startup = {}
                _LOGGER.error("ACE Music model startup failed: %s", json.dumps(startup or info, ensure_ascii=False))
                raise AceMusicFlashRuntimeError(
                    "ACE Music model startup failed. See the server diagnostic log for details."
                )
        except AceMusicFlashRuntimeError:
            raise
        except (OSError, ValueError, urllib.error.URLError):
            pass
        now = time.monotonic()
        if now - last_progress >= 10:
            _report(progress, "Loading ACE Music models on the CUDA device.")
            last_progress = now
        time.sleep(_PROCESS_POLL_SECONDS)
    details = _tail_text(tail, tail_lock)
    _LOGGER.error("ACE Music service readiness timed out. Output tail:\n%s", details or "<no output>")
    raise AceMusicFlashRuntimeError(
        f"ACE Music did not become ready within {timeout_seconds / 60:.0f} minutes. "
        "See the server diagnostic log for details."
    )


def _service_identity(base_url: str) -> bool:
    try:
        identity = _request_json(f"{base_url}/api/identity", timeout=1.0)
        return identity.get("service") == "acemusic" and identity.get("version") == RUNTIME_VERSION
    except (OSError, ValueError):
        return False


def _stop_service(base_url: str, process: subprocess.Popen[bytes]) -> None:
    # Never send shutdown to a reused port after our process has exited.
    if process.poll() is not None:
        return
    if _service_identity(base_url):
        try:
            _request_json(f"{base_url}/api/shutdown", method="POST", timeout=3.0)
            process.wait(timeout=_SHUTDOWN_GRACE_SECONDS)
            return
        except (OSError, ValueError, subprocess.TimeoutExpired):
            pass
    _terminate_process_tree(process, grace_seconds=5.0)


def _guard_process_tree(process, resources: ExitStack) -> None:
    """On Windows also reclaim ACE's CUDA children if the launcher kills Maestro."""
    if sys.platform != "win32":
        return
    import ctypes as ct
    from ctypes import wintypes as wt

    # JOBOBJECT_EXTENDED_LIMIT_INFORMATION from winnt.h. No pywin32
    # dependency in the SOL environment. All limits except kill-on-close
    # stay zero and the private job handle is never inherited by workers.
    class Limits(ct.Structure):
        _fields_ = [
            ("time_limits", ct.c_int64 * 2), ("flags", wt.DWORD),
            ("working_set", ct.c_size_t * 2), ("process_limit", wt.DWORD),
            ("affinity", ct.c_size_t), ("priority", wt.DWORD), ("scheduling", wt.DWORD),
            ("io_counters", ct.c_uint64 * 6), ("memory_limits", ct.c_size_t * 4),
        ]

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.CreateJobObjectW.argtypes = (wt.LPVOID, wt.LPCWSTR)
    kernel.CreateJobObjectW.restype = wt.HANDLE
    kernel.SetInformationJobObject.argtypes = (wt.HANDLE, ct.c_int, wt.LPVOID, wt.DWORD)
    kernel.AssignProcessToJobObject.argtypes = (wt.HANDLE, wt.HANDLE)
    kernel.CloseHandle.argtypes = (wt.HANDLE,)
    job = kernel.CreateJobObjectW(None, None)
    if job:
        resources.callback(kernel.CloseHandle, job)
        limits = Limits(flags=0x2000)  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if (kernel.SetInformationJobObject(job, 9, ct.byref(limits), ct.sizeof(limits))
                and kernel.AssignProcessToJobObject(job, int(process._handle))):
            return
    # A host with a restrictive existing job may not permit nested jobs.
    _LOGGER.warning("ACE Music will use normal process shutdown only: %s", ct.WinError(ct.get_last_error()))


@dataclass
class _ResidentService:
    base_url: str
    process: subprocess.Popen[bytes]
    songs: Path
    resources: ExitStack

    def reusable(self) -> bool:
        if self.process.poll() is not None or not _service_identity(self.base_url):
            return False
        try:
            info = _request_json(f"{self.base_url}/api/info", timeout=2.0)
        except (OSError, ValueError):
            return False
        return (
            info.get("readiness") == "ready" and not info.get("busy")
            and not info.get("running") and not info.get("queued")
        )


_resident: _ResidentService | None = None


def _start_service(progress, cancelled, startup_timeout_seconds) -> _ResidentService:
    # The stack owns only service resources. In particular no per-job callback,
    # request, preview buffer or generation thread survives a successful song.
    with ExitStack() as resources:
        resources.enter_context(_exclusive_runtime_lock(cancelled))
        status = _prepare_unlocked(progress=progress, cancelled=cancelled)
        if not status.get("installed"):
            raise AceMusicFlashRuntimeError("ACE Music runtime preparation is incomplete.")
        paths = _paths()
        _ensure_directory(paths["songs"])
        run_songs = resources.enter_context(
            tempfile.TemporaryDirectory(prefix="run-", dir=str(paths["songs"]))
        )
        port = _allocate_loopback_port()
        base_url = f"http://127.0.0.1:{port}"
        command = [
            str(paths["binary"]), "serve", "--port", str(port),
            "--backend", "pytorch", "--lm-backend", "vllm",
            "--models", str(paths["models"]), "--out", run_songs,
        ]
        _report(progress, "Starting the pinned ACE Music v0.1.0 CUDA service.")
        _LOGGER.info("Starting ACE Music service with argv: %s", subprocess.list2cmdline(command))
        process, output_queue, tail, tail_lock, reader = _start_logged_process(
            command, env=_subprocess_environment(paths, port=port), cwd=paths["root"],
        )
        drainer = threading.Thread(
            target=_drain_process_output, args=(output_queue,),
            name="ace-music-flash-output-drain", daemon=True,
        )

        def join_readers():
            reader.join(timeout=5)
            if drainer.ident is not None:
                drainer.join(timeout=5)

        resources.callback(join_readers)
        try:
            _guard_process_tree(process, resources)
        finally:
            resources.callback(_stop_service, base_url, process)
        _wait_until_ready(
            base_url, process, output_queue, tail, tail_lock,
            command=command, progress=progress, cancelled=cancelled,
            timeout_seconds=startup_timeout_seconds,
        )
        drainer.start()
        return _ResidentService(base_url, process, Path(run_songs), resources.pop_all())


def discard_ace_render_cache(base_url: str, session_id: str) -> None:
    """Drop just this take's private PCM and latents after reading the WAV."""
    service = _resident
    if (service is None or service.base_url != base_url
            or not re.fullmatch(r"[0-9a-fA-F]{32}", session_id)):
        return
    versions = service.songs / "versions"
    take = versions / session_id
    try:
        if any(_is_link_or_reparse(path) for path in (service.songs, versions, take)):
            return
        if take.is_dir():
            shutil.rmtree(take)
    except OSError as exc:
        # A file still open on Windows will be cleaned up at worker exit.
        _LOGGER.warning("Deferring ACE Music take cleanup until unload: %s", exc)


def is_ace_music_flash_loaded() -> bool:
    """Nonblocking status for the system monitor, even during generation."""
    service = _resident
    return service is not None and service.process.poll() is None


def _close_resident() -> None:
    global _resident
    if _resident is not None:
        service, _resident = _resident, None
        print(f"[ACE Music] Releasing CUDA worker (PID {service.process.pid}).", flush=True)
        service.resources.close()


def release_ace_music_flash(*, wait: bool = True) -> None:
    """Never interrupt a render. Interactive requests can decline to wait."""
    if not _THREAD_LOCK.acquire(blocking=wait):
        raise AceMusicFlashRuntimeError("ACE Music is busy. Wait for it to finish or cancel the song first.")
    try:
        _close_resident()
    finally:
        _THREAD_LOCK.release()


atexit.register(release_ace_music_flash)


@contextmanager
def open_ace_music_flash(
    *,
    progress: ProgressCallback | None = None,
    cancelled: CancellationCallback | None = None,
    startup_timeout_seconds: float = _STARTUP_TIMEOUT_SECONDS,
) -> Iterator[str]:
    """Lease the private service for one fresh session, keeping only healthy workers."""
    global _resident
    _assert_supported_platform()
    with _THREAD_LOCK:
        _check_cancelled(cancelled)
        if _resident is not None and not _resident.reusable():
            _close_resident()
        if _resident is None:
            _resident = _start_service(progress, cancelled, startup_timeout_seconds)
        else:
            print(f"[ACE Music] Reusing CUDA worker (PID {_resident.process.pid}).", flush=True)
            _report(progress, "Reusing loaded ACE Music models.")
        try:
            _check_cancelled(cancelled)
            yield _resident.base_url
        except BaseException:
            _close_resident()
            raise
        else:
            # Stop/discard does not wait for the upstream session to drain.
            # Never return that worker to the next job, even on a normal return.
            if cancelled is not None and cancelled():
                _close_resident()
