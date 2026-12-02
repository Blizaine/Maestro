"""Run Kandinsky SR in a Maestro-managed Python environment."""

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
from collections import deque
from pathlib import Path

from postprocessing.kandinsky_upscale.spec import BUNDLES


METHODS = {
    "kandinsky_image_2x": ("image", 2),
    "kandinsky_image_4x": ("image", 4),
    "kandinsky_video_2x": ("video", 2),
    "kandinsky_video_2.25x": ("video", 2.25),
    "kandinsky_video_4x": ("video", 4),
}
_APP_DIR = Path(__file__).resolve().parents[1]
_CACHE_DIR = _APP_DIR.parent / "cache" / "kandinsky-sr"
_WORKER = _APP_DIR / "postprocessing" / "kandinsky_upscale" / "worker.py"
_RUNTIME = "runtime-v1"
_UV_VERSION = "0.13.4"
_TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
_IMAGE_SR_CODE = "6c2405796cf7576b0cffff27acd103d667b91ca8"
_DEPENDENCIES = (
    "diffusers==0.43.0",
    "transformers==5.20.0",
    "accelerate==1.12.0",
    "safetensors==0.8.0",
    f"kandinsky-image-sr @ https://github.com/kandinskylab/kandinsky-image-sr/archive/{_IMAGE_SR_CODE}.zip",
)


class KandinskyCancelled(RuntimeError):
    pass


def normalize_options(method, temporal, *, image, options=None):
    kind, _ = METHODS[method]
    if (kind == "image") != image:
        raise ValueError(f"The selected Kandinsky method requires a {kind} source.")
    if temporal:
        raise ValueError("Run Kandinsky SR before applying frame interpolation.")
    options = options or {}
    if kind == "video":
        return {}
    creativity = options.get("kandinsky_creativity", 4)
    if type(creativity) is not int or not 0 <= creativity <= 8:
        raise ValueError("Kandinsky Creativity must be an integer from 0 to 8.")
    return {"kandinsky_creativity": creativity}


def _check_abort(abort):
    if abort and abort():
        raise KandinskyCancelled("Kandinsky upscale cancelled.")


def _process_environment(cache):
    env = os.environ.copy()
    for key in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(key, None)
    env.update(
        UV_PYTHON_INSTALL_DIR=str(cache / "python"),
        UV_CACHE_DIR=str(cache / "uv-cache"),
        UV_LINK_MODE="hardlink",
        HF_HUB_DISABLE_PROGRESS_BARS="1",
        HF_HUB_DOWNLOAD_TIMEOUT="180",
        HF_XET_CACHE=str(cache / "xet"),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        PYTHONUTF8="1",
    )
    return env


def _stop_process(process):
    if process.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                capture_output=True, timeout=5, creationflags=subprocess.CREATE_NO_WINDOW,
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
    process.wait()


def _run(command, *, env, abort=None, progress=None, description, cwd=_APP_DIR):
    _check_abort(abort)
    lines = queue.Queue()
    recent = deque(maxlen=12)
    worker_error = None
    hidden = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    with subprocess.Popen(
        [os.fspath(part) for part in command], cwd=cwd, env=env,
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
        creationflags=hidden, start_new_session=os.name != "nt",
    ) as process:
        def read_output():
            try:
                for line in process.stdout:
                    lines.put(line)
            finally:
                lines.put(None)

        threading.Thread(target=read_output, daemon=True).start()
        try:
            while True:
                _check_abort(abort)
                try:
                    line = lines.get(timeout=0.2)
                except queue.Empty:
                    continue
                if line is None:
                    break
                line = line.strip()
                if line.startswith("MAESTRO_KANDINSKY "):
                    event = json.loads(line.removeprefix("MAESTRO_KANDINSKY "))
                    if "error" in event:
                        worker_error = event["error"]
                    elif progress:
                        progress(event["phase"], event["step"], event["total"])
                elif line:
                    recent.append(line)
            while process.poll() is None:
                _check_abort(abort)
                try:
                    process.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    continue
        finally:
            _stop_process(process)
        if process.returncode:
            detail = worker_error or "\n".join(recent) or f"exit code {process.returncode}"
            raise RuntimeError(f"{description} failed. {detail}")


def _uv_command(cache, env, abort):
    uv = shutil.which("uv")
    if uv:
        return [uv]
    # Pinokio installs uv beside its managed Python, even when it omits
    # Miniforge's executable directory from a running application's PATH.
    if os.name == "nt":
        pinokio_bin = Path(sys.base_prefix).parent
        bundled_uv = pinokio_bin / "miniforge" / "Library" / "bin" / "uv.exe"
        if bundled_uv.is_file():
            return [bundled_uv]
    bootstrap = cache / "bootstrap"
    if not (bootstrap / "uv" / "__main__.py").is_file():
        _run(
            [sys.executable, "-m", "pip", "install", "--no-deps", "--no-cache-dir",
             "--target", bootstrap, f"uv=={_UV_VERSION}"],
            env=env, abort=abort, description="Kandinsky installer setup",
        )
    # Import the isolated uv wheel without adding it to Maestro's environment.
    launcher = "import runpy,sys; sys.path.insert(0,sys.argv.pop(1)); runpy.run_module('uv',run_name='__main__')"
    return [sys.executable, "-c", launcher, bootstrap]


def _prepare_runtime(cache, env, abort, progress):
    from filelock import FileLock, Timeout

    if platform.system() not in {"Windows", "Linux"} or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("Kandinsky SR requires an x86-64 Windows or Linux machine with NVIDIA CUDA.")
    cache.mkdir(parents=True, exist_ok=True)
    runtime = cache / _RUNTIME
    python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    ready = runtime / ".maestro-ready"
    lock = FileLock(str(cache / "runtime.lock"))
    while True:
        _check_abort(abort)
        try:
            lock.acquire(timeout=0.2)
            break
        except Timeout:
            continue
    try:
        if ready.is_file() and python.is_file():
            return python
        if progress:
            progress("Setting up the Kandinsky runtime", 0, 0)
        uv = _uv_command(cache, env, abort)
        _run(
            [*uv, "venv", "--python", "3.12", "--managed-python", "--allow-existing", runtime],
            env=env, abort=abort, description="Kandinsky Python setup",
        )
        pip = [*uv, "pip", "install", "--python", python, "--default-index"]
        _run(
            [*pip, _TORCH_INDEX, "torch==2.10.0", "torchvision==0.25.0"],
            env=env, abort=abort, description="Kandinsky CUDA setup",
        )
        windows_triton = ["triton-windows==3.6.0.post26"] if os.name == "nt" else []
        _run(
            [*pip, "https://pypi.org/simple", *_DEPENDENCIES, *windows_triton],
            env=env, abort=abort, description="Kandinsky inference setup",
        )
        _run(
            [python, _WORKER, "--check"],
            env=env, abort=abort, description="Kandinsky runtime verification",
        )
        ready.write_text(_RUNTIME, encoding="utf-8")
        return python
    finally:
        lock.release()


def _model_folder(kind):
    from shared.utils import files_locator

    bundle = BUNDLES[kind]
    for root in files_locator.get_checkpoints_paths():
        root = Path(root)
        for folder in (root / bundle.name, root / "diffusion_models" / bundle.name):
            if bundle.is_present(folder):
                return folder.resolve()
    return Path(files_locator.get_download_location(bundle.name)).resolve()


def upscale(source, destination, method, *, options=None, abort=None, progress=None):
    """Upscale one file, publishing the result only after the worker finishes."""
    import torch

    kind, scale = METHODS[method]
    options = normalize_options(method, "", image=kind == "image", options=options)
    if not torch.version.cuda or not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("Kandinsky SR requires an NVIDIA GPU with native bfloat16 support (RTX 30 series or newer).")

    source = Path(source).resolve()
    destination = Path(destination).resolve()
    env = _process_environment(_CACHE_DIR)
    python = _prepare_runtime(_CACHE_DIR, env, abort, progress)
    extra = ["--creativity", str(options["kandinsky_creativity"])] if kind == "image" else []
    if kind == "video":
        from shared.utils.video_decode import _resolve_media_binary

        ffmpeg = _resolve_media_binary("ffmpeg")
        ffprobe = _resolve_media_binary("ffprobe")
        if not ffmpeg or not ffprobe:
            raise RuntimeError("Kandinsky Video SR requires FFmpeg and FFprobe.")
        extra = ["--ffmpeg", ffmpeg, "--ffprobe", ffprobe]

    with tempfile.TemporaryDirectory(prefix="kandinsky-", dir=destination.parent) as staging:
        staged = Path(staging) / destination.name
        _run(
            [python, "-u", _WORKER, "--kind", kind, "--scale", str(scale),
             "--model-dir", _model_folder(kind), "--input", source, "--output", staged, *extra],
            env=env, abort=abort, progress=progress, description="Kandinsky upscale",
        )
        _check_abort(abort)
        if not staged.is_file() or not staged.stat().st_size:
            raise RuntimeError("Kandinsky did not return an upscaled file.")
        os.replace(staged, destination)
