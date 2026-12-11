"""Persistent, isolated Python worker for MAGI-2 Preview inference."""

from __future__ import annotations

import json
import os
import platform
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

from .magi2_source import WAN_GP_REVISION, default_cache_root, ensure_pinned_source


_APP_DIR = Path(__file__).resolve().parents[2]
_WORKER = Path(__file__).with_name("magi2_worker.py")
_RUNTIME_NAME = "runtime-v1"
_RUNTIME_MARKER = "maestro-magi-runtime-v1"
_UV_VERSION = "0.13.4"
_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
_EVENT_PREFIX = "MAESTRO_MAGI "
_RUNTIME_DEPENDENCIES = (
    "accelerate==1.12.0",
    "diffusers==0.36.0",
    "transformers==4.57.1",
    "tokenizers==0.22.1",
    "safetensors==0.8.0",
    "optimum-quanto==0.2.7",
    "comfy-kitchen==0.2.35",
    "numpy==2.1.2",
    "einops==0.8.2",
    "tqdm==4.67.3",
    "flash-linear-attention==0.4.1",
    "psutil==7.2.2",
    "filelock==3.15.4",
    "pillow==12.0.0",
    "opencv-python==4.13.0.92",
    "soundfile==0.13.1",
    "imageio==2.37.2",
    "imageio-ffmpeg==0.6.0",
    "ffmpeg-python==0.2.0",
    "openai-whisper==20250625",
    "scipy==1.16.3",
)


class Magi2Cancelled(RuntimeError):
    """Raised when a MAGI worker request was cancelled by Maestro."""


def _hidden_creation_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0


def _parse_worker_events(output_chunk: str) -> list[dict[str, Any]]:
    """Extract JSON events even when tqdm carriage-return output precedes the marker."""
    decoder = json.JSONDecoder()
    events: list[dict[str, Any]] = []
    cursor = 0
    while True:
        marker = output_chunk.find(_EVENT_PREFIX, cursor)
        if marker < 0:
            return events
        payload_start = marker + len(_EVENT_PREFIX)
        payload = output_chunk[payload_start:]
        leading_whitespace = len(payload) - len(payload.lstrip())
        try:
            event, end = decoder.raw_decode(payload, leading_whitespace)
        except (TypeError, ValueError):
            cursor = payload_start
            continue
        if isinstance(event, dict):
            events.append(event)
        cursor = payload_start + end


def _stop_process(process: subprocess.Popen[str] | None) -> None:
    if process is None or process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True,
                timeout=5,
                creationflags=_hidden_creation_flags(),
            )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            process.kill()
    else:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()


def _process_environment(cache: Path, source_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    source_paths = [
        str(source_root),
        str(source_root / "models" / "magi_human" / "upstream"),
    ]
    env.update(
        PYTHONPATH=os.pathsep.join(source_paths),
        UV_PYTHON_INSTALL_DIR=str(cache / "python"),
        UV_CACHE_DIR=str(cache / "uv-cache"),
        UV_LINK_MODE="hardlink",
        HF_HOME=str(cache / "hf"),
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DOWNLOAD_TIMEOUT="180",
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        PYTHONUTF8="1",
    )
    return env


def _run_setup(command: list[Any], *, env: dict[str, str], description: str) -> None:
    try:
        result = subprocess.run(
            [os.fspath(part) for part in command],
            cwd=_APP_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            creationflags=_hidden_creation_flags(),
            check=False,
        )
    except OSError as error:
        raise RuntimeError(f"{description} could not start: {error}") from error
    if result.returncode:
        detail = "\n".join(result.stdout.splitlines()[-30:])
        raise RuntimeError(f"{description} failed (exit {result.returncode}).\n{detail}")


def _uv_command(cache: Path, env: dict[str, str]) -> list[Any]:
    uv = shutil.which("uv")
    if uv:
        return [uv]
    if os.name == "nt":
        pinokio_bin = Path(sys.base_prefix).parent
        bundled_uv = pinokio_bin / "miniforge" / "Library" / "bin" / "uv.exe"
        if bundled_uv.is_file():
            return [bundled_uv]
    bootstrap = cache / "bootstrap"
    if not (bootstrap / "uv" / "__main__.py").is_file():
        bootstrap.mkdir(parents=True, exist_ok=True)
        _run_setup(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--no-deps",
                "--no-cache-dir",
                "--target",
                bootstrap,
                f"uv=={_UV_VERSION}",
            ],
            env=env,
            description="MAGI runtime installer bootstrap",
        )
    launcher = (
        "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); "
        "runpy.run_module('uv',run_name='__main__')"
    )
    return [sys.executable, "-c", launcher, bootstrap]


def _prepare_python_runtime(
    cache: Path,
    source_root: Path,
    *,
    process_env: dict[str, str],
) -> Path:
    from filelock import FileLock, Timeout

    runtime_dir = cache / _RUNTIME_NAME
    python = runtime_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    ready = runtime_dir / ".maestro-ready"
    lock = FileLock(str(cache / "runtime.lock"))
    cache.mkdir(parents=True, exist_ok=True)
    while True:
        try:
            lock.acquire(timeout=0.2)
            break
        except Timeout:
            continue
    try:
        if ready.is_file() and python.is_file() and ready.read_text(encoding="utf-8").strip() == _RUNTIME_MARKER:
            return python
        uv = _uv_command(cache, process_env)
        _run_setup(
            [*uv, "venv", "--python", "3.12", "--managed-python", "--allow-existing", runtime_dir],
            env=process_env,
            description="MAGI isolated Python setup",
        )
        pip = [*uv, "pip", "install", "--python", python, "--default-index"]
        _run_setup(
            [*pip, _TORCH_INDEX, "torch==2.10.0", "torchvision==0.25.0", "torchaudio==2.10.0"],
            env=process_env,
            description="MAGI CUDA runtime setup",
        )
        windows_triton = ["triton-windows==3.6.0.post26"] if os.name == "nt" else ["triton==3.6.0"]
        _run_setup(
            [*pip, "https://pypi.org/simple", *_RUNTIME_DEPENDENCIES, *windows_triton],
            env=process_env,
            description="MAGI inference dependencies",
        )
        _run_setup(
            [python, _WORKER, "--check", "--source-root", source_root],
            env=process_env,
            description="MAGI worker import verification",
        )
        ready.write_text(_RUNTIME_MARKER, encoding="utf-8")
        return python
    finally:
        lock.release()


class Magi2Runtime:
    """Own one hidden, persistent MAGI worker and its IPC lifecycle."""

    def __init__(
        self,
        *,
        model_path: str | Path,
        text_encoder_path: str | Path,
        tokenizer_folder: str | Path,
        audio_vae_folder: str | Path,
        video_vae_path: str | Path,
        checkpoint_roots: list[str],
        cache_root: str | Path | None,
        vae_dtype: str,
        check_cancelled: Callable[[], bool] | None = None,
        set_progress_status: Callable[[str], None] | None = None,
    ) -> None:
        self._check_cancelled_callback = check_cancelled
        self._set_progress_status_callback = set_progress_status
        self._check_load_cancelled("runtime setup")
        self.cache_root = Path(cache_root).expanduser().resolve() if cache_root else default_cache_root()
        self.cache_root.mkdir(parents=True, exist_ok=True)
        self._diagnostic_log_path = self.cache_root / "worker.log"
        self._diagnostic_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._set_progress_status("Preparing MAGI-2 Preview runtime")
        try:
            self._source_root = ensure_pinned_source(
                self.cache_root,
                cancelled=self._is_load_cancelled,
                progress=self._source_progress,
            )
        except RuntimeError:
            self._check_load_cancelled("source setup")
            raise
        self._check_load_cancelled("source setup")
        env = _process_environment(self.cache_root, self._source_root)
        self._python = _prepare_python_runtime(self.cache_root, self._source_root, process_env=env)
        self._check_load_cancelled("Python runtime setup")
        self._process: subprocess.Popen[str] | None = None
        self._events: queue.Queue[dict[str, Any] | None] = queue.Queue()
        self._recent: deque[str] = deque(maxlen=20)
        self._log_lock = threading.Lock()
        self._send_lock = threading.Lock()
        self._request_lock = threading.Lock()
        self._state_lock = threading.RLock()
        self._active_request_id: int | None = None
        self._loading_request_id: int | None = None
        self._request_number = 0
        self._released = False
        self._env = env
        self._start_worker()
        load_id = self._next_id()
        self._loading_request_id = load_id
        try:
            self._exchange(
                {
                    "type": "load",
                    "id": load_id,
                    "model_path": str(Path(model_path).expanduser().resolve()),
                    "text_encoder_path": str(Path(text_encoder_path).expanduser().resolve()),
                    "tokenizer_folder": str(Path(tokenizer_folder).expanduser().resolve()),
                    "audio_vae_folder": str(Path(audio_vae_folder).expanduser().resolve()),
                    "video_vae_path": str(Path(video_vae_path).expanduser().resolve()),
                    "checkpoint_roots": [str(Path(path).expanduser().resolve()) for path in checkpoint_roots],
                    "vae_dtype": vae_dtype,
                    "source_revision": WAN_GP_REVISION,
                },
                expect="loaded",
                timeout=3600,
            )
        except BaseException:
            self.release()
            raise
        finally:
            self._loading_request_id = None
            self._check_cancelled_callback = None
            self._set_progress_status_callback = None

    def _is_load_cancelled(self) -> bool:
        callback = self._check_cancelled_callback
        return bool(callback()) if callable(callback) else False

    def _check_load_cancelled(self, phase: str) -> None:
        if self._is_load_cancelled():
            raise Magi2Cancelled(f"MAGI-2 model loading was cancelled during {phase}.")

    def _set_progress_status(self, status: str) -> None:
        callback = self._set_progress_status_callback
        if callable(callback) and status:
            callback(status)

    def _source_progress(self, stage: str, current: int, total: int) -> None:
        if total > 0:
            status = f"{stage}: {current * 100 // total}%"
        else:
            status = stage
        self._set_progress_status(status)

    def _next_id(self) -> int:
        self._request_number += 1
        return self._request_number

    def _start_worker(self) -> None:
        flags = _hidden_creation_flags()
        try:
            self._process = subprocess.Popen(
                [str(self._python), str(_WORKER), "--source-root", str(self._source_root)],
                cwd=str(_APP_DIR),
                env=self._env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=flags,
                start_new_session=os.name != "nt",
            )
        except OSError as error:
            raise RuntimeError(f"MAGI worker could not start: {error}") from error

        def read_worker_events() -> None:
            process = self._process
            if process is None or process.stdout is None:
                self._events.put(None)
                return
            try:
                for line in process.stdout:
                    stripped = line.strip()
                    if stripped:
                        self._append_worker_log(stripped)
                    events = _parse_worker_events(line)
                    if events:
                        for event in events:
                            if event.get("type") == "diagnostic":
                                with self._log_lock:
                                    self._recent.append(
                                        f"{event.get('phase', 'diagnostic')}: "
                                        + json.dumps(event, ensure_ascii=False, separators=(",", ":"))
                                    )
                            self._events.put(event)
                        continue
                    if stripped:
                        with self._log_lock:
                            self._recent.append(stripped)
            finally:
                self._events.put(None)

        threading.Thread(target=read_worker_events, daemon=True, name="maestro_magi_worker_reader").start()

    def _append_worker_log(self, line: str) -> None:
        try:
            with self._diagnostic_log_path.open("a", encoding="utf-8") as handle:
                handle.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} pid={getattr(self._process, 'pid', 'unknown')} {line}\n")
        except OSError:
            pass

    def _worker_failure(self) -> RuntimeError:
        process = self._process
        code = None if process is None else process.poll()
        with self._log_lock:
            tail = "\n".join(self._recent)
        details = f"Worker exit code: {code}."
        if tail:
            details += "\n" + tail
        return RuntimeError("MAGI isolated worker stopped unexpectedly. " + details)

    def _send(self, message: dict[str, Any]) -> None:
        process = self._process
        if process is None or process.poll() is not None or process.stdin is None:
            raise self._worker_failure()
        payload = json.dumps(message, ensure_ascii=False, separators=(",", ":"))
        with self._send_lock:
            try:
                process.stdin.write(payload + "\n")
                process.stdin.flush()
            except (BrokenPipeError, OSError) as error:
                raise self._worker_failure() from error

    def _exchange(
        self,
        message: dict[str, Any],
        *,
        expect: str,
        callback: Callable[..., Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        request_id = message["id"]
        is_model_load = message.get("type") == "load"
        if is_model_load:
            self._check_load_cancelled("worker startup")
        self._send(message)
        started = time.monotonic()
        callback_error: BaseException | None = None
        while True:
            if is_model_load and self._is_load_cancelled():
                self.cancel_active()
                raise Magi2Cancelled("MAGI-2 model loading was cancelled.")
            process = self._process
            if process is None or process.poll() is not None:
                raise self._worker_failure()
            if timeout is not None and time.monotonic() - started > timeout:
                raise TimeoutError(f"MAGI worker did not respond to {message['type']} within {timeout:.0f} seconds.")
            try:
                event = self._events.get(timeout=0.2)
            except queue.Empty:
                continue
            if event is None:
                raise self._worker_failure()
            if event.get("id") != request_id:
                bootstrap_diagnostic = (
                    is_model_load
                    and event.get("type") == "diagnostic"
                    and event.get("id") is None
                )
                if not bootstrap_diagnostic:
                    continue
            event_type = event.get("type")
            if event_type == "diagnostic":
                if is_model_load:
                    phase = str(event.get("phase") or "Loading MAGI-2 Preview")
                    if phase == "offload.profile.progress":
                        current = event.get("current")
                        total = event.get("total")
                        mmgp_phase = str(event.get("mmgp_phase") or "offload")
                        model_name = str(event.get("model") or "").strip()
                        suffix = f" ({model_name})" if model_name else ""
                        if isinstance(current, int) and isinstance(total, int) and total > 0:
                            status = f"Preparing MAGI-2 offload: {mmgp_phase} {current}/{total}{suffix}"
                        else:
                            status = f"Preparing MAGI-2 offload: {mmgp_phase}{suffix}"
                    else:
                        phase_label = phase.replace(".", " ").replace("_", " ")
                        status = f"Loading MAGI-2 Preview: {phase_label}"
                    self._set_progress_status(status)
                continue
            if event_type == "progress" and callback is not None:
                try:
                    fields = event.get("callback") or {}
                    callback(
                        event.get("step", -1),
                        None,
                        force_refresh=fields.get("force_refresh", True),
                        read_state=fields.get("read_state", False),
                        override_num_inference_steps=fields.get("override_num_inference_steps", -1),
                        pass_no=fields.get("pass_no", -1),
                        denoising_extra=fields.get("denoising_extra", ""),
                        progress_unit=fields.get("progress_unit"),
                        total_steps_hint=fields.get("total_steps_hint", -1),
                        progress_title=fields.get("progress_title"),
                    )
                except BaseException as error:
                    callback_error = error
                    self.cancel_active()
                continue
            if event_type == "error":
                detail = str(event.get("message") or "unknown worker error")
                trace = str(event.get("traceback") or "")
                raise RuntimeError(f"MAGI {message['type']} failed: {detail}" + (f"\n{trace}" if trace else ""))
            if event_type == expect:
                if callback_error is not None:
                    raise callback_error
                return event

    def cancel_active(self) -> None:
        with self._state_lock:
            request_id = self._active_request_id or self._loading_request_id
        if request_id is None:
            return
        try:
            self._send({"type": "cancel", "id": request_id})
        except RuntimeError:
            pass

    def generate(self, request: dict[str, Any], *, callback=None):
        if self._released:
            raise RuntimeError("MAGI worker has been released; reload MAGI-2 before generating.")
        with self._request_lock:
            request_id = self._next_id()
            work_root = self.cache_root / "requests"
            work_root.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix="magi2-", dir=work_root) as request_dir:
                request_dir_path = Path(request_dir)
                clean_request = {key: value for key, value in request.items() if key != "image_start"}
                if request.get("image_start") is not None:
                    clean_request["image_path"] = str(_write_image_start(request["image_start"], request_dir_path))
                message = {
                    "type": "generate",
                    "id": request_id,
                    "request": clean_request,
                    "result_dir": str(request_dir_path.resolve()),
                }
                with self._state_lock:
                    self._active_request_id = request_id
                try:
                    event = self._exchange(message, expect="result", callback=callback, timeout=None)
                    if event.get("cancelled"):
                        return None
                    video_path = Path(str(event.get("video_path", ""))).resolve()
                    audio_path = Path(str(event.get("audio_path", ""))).resolve()
                    if not video_path.is_file() or not audio_path.is_file():
                        raise RuntimeError("MAGI worker returned incomplete output files.")
                    import numpy as np
                    import torch

                    video = np.load(video_path, allow_pickle=False)
                    audio = np.load(audio_path, allow_pickle=False)
                    if video.dtype != np.uint8 or video.ndim != 4 or video.shape[1] != 125:
                        raise RuntimeError(f"MAGI returned an invalid video array: {video.shape} {video.dtype}")
                    if audio.dtype.hasobject:
                        raise RuntimeError("MAGI returned an invalid audio array.")
                    return {
                        "x": torch.from_numpy(video.copy()),
                        "audio": audio,
                        "audio_sampling_rate": int(event.get("audio_sampling_rate", 44100)),
                    }
                finally:
                    with self._state_lock:
                        self._active_request_id = None

    def unload_all(self) -> None:
        if self._released:
            return
        with self._state_lock:
            active = self._active_request_id is not None
            loading = self._loading_request_id is not None
            if active:
                self.cancel_active()
            elif loading:
                self.cancel_active()
                return
        request_id = self._next_id()
        try:
            if active:
                # The worker queues this after cancellation and unloads once the
                # active forward pass returns. Waiting here would deadlock a pause.
                self._send({"type": "unload", "id": request_id})
                return
            self._exchange({"type": "unload", "id": request_id}, expect="unloaded", timeout=30)
        except (RuntimeError, TimeoutError):
            return

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        try:
            self.cancel_active()
            request_id = self._next_id()
            self._send({"type": "shutdown", "id": request_id})
            deadline = time.monotonic() + 10
            while self._process is not None and self._process.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
        except RuntimeError:
            pass
        finally:
            _stop_process(self._process)
            self._process = None


class Magi2Proxy:
    """Expose only MAGI's generation and lifecycle contract to Maestro."""

    def __init__(self, runtime: Magi2Runtime) -> None:
        self._runtime = runtime
        self._interrupt = False
        # Shared WGP code calls get_transformer_model() before dispatching
        # generation, then stores/clears a transient `.cache` value on the
        # returned object. Keep that compatibility state local to the proxy;
        # the real MAGI transformer remains inside its isolated worker.
        self.transformer = _ExternalRuntimeTransformerState()

    @property
    def _interrupt(self) -> bool:
        return self.__interrupt

    @_interrupt.setter
    def _interrupt(self, value: Any) -> None:
        self.__interrupt = bool(value)
        if self.__interrupt:
            self._runtime.cancel_active()

    def generate(self, **kwargs):
        from .magi2_handler import normalize_generation_request

        request = normalize_generation_request(kwargs)
        return self._runtime.generate(request, callback=kwargs.get("callback"))

    def unload_all(self) -> None:
        self._runtime.unload_all()

    def release(self) -> None:
        self._runtime.release()


class _ExternalRuntimeTransformerState:
    """Minimal WGP compatibility slot; this is not an inference module."""

    def __init__(self) -> None:
        self.cache = None


def _write_image_start(image: Any, directory: Path) -> Path:
    if hasattr(image, "save") and hasattr(image, "convert"):
        from PIL import Image

        converted = image.convert("RGB")
    else:
        import numpy as np

        if hasattr(image, "detach") and hasattr(image, "to"):
            tensor = image.detach().to("cpu")
            if len(tensor.shape) == 4:
                if int(tensor.shape[0]) != 1:
                    raise ValueError("MAGI-2 accepts one start image per generation.")
                tensor = tensor[0]
            if len(tensor.shape) != 3:
                raise ValueError("MAGI-2 start image must have three image dimensions.")
            tensor = tensor.float()
            if int(tensor.shape[0]) in (1, 3, 4):
                array = tensor.permute(1, 2, 0).numpy()
            else:
                array = tensor.numpy()
        else:
            array = np.asarray(image)
            if array.ndim == 4:
                if array.shape[0] != 1:
                    raise ValueError("MAGI-2 accepts one start image per generation.")
                array = array[0]
            if array.ndim == 3 and array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
                array = np.moveaxis(array, 0, -1)
        if array.ndim != 3 or array.shape[-1] not in (1, 3, 4):
            raise ValueError("MAGI-2 start image must be a one, three, or four channel image.")
        if np.issubdtype(array.dtype, np.floating):
            minimum = float(np.nanmin(array))
            maximum = float(np.nanmax(array))
            if minimum < 0:
                array = (array.clip(-1, 1) + 1) * 127.5
            elif maximum <= 1:
                array = array.clip(0, 1) * 255
        array = np.nan_to_num(array).clip(0, 255).astype(np.uint8)
        if array.shape[-1] == 1:
            array = np.repeat(array, 3, axis=-1)
        from PIL import Image

        converted = Image.fromarray(array[..., :3], mode="RGB")
    path = directory / "start.png"
    converted.save(path, format="PNG")
    return path
