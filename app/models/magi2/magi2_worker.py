"""Small JSON-lines worker for the pinned MAGI-2 Preview inference source."""

from __future__ import annotations

import argparse
import faulthandler
import functools
import json
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any


_EVENT_PREFIX = "MAESTRO_MAGI "
_commands: queue.Queue[dict[str, Any] | None] = queue.Queue()
_state_lock = threading.RLock()
_state: dict[str, Any] = {
    "model": None,
    "offload": None,
    "active_id": None,
    "cancel_event": None,
    "loading_id": None,
    "load_cancel_event": None,
    "pending_cancels": set(),
    "eof": False,
}
_PREWARMED_IMPORTS: dict[str, Any] | None = None
_EXPERT_KERNEL_PROFILE: dict[str, Any] | None = None

_EXPERT_COMPACT_BLOCK_CONFIG = (64, 64, 32, 2, 4)
_EXPERT_SOURCE_SHARED_MEMORY_BYTES = 122880


def _emit(event: dict[str, Any]) -> None:
    sys.stdout.write(_EVENT_PREFIX + json.dumps(event, ensure_ascii=False, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _diagnostic(request_id: int | None, phase: str, **details: Any) -> None:
    _emit({"type": "diagnostic", "id": request_id, "phase": phase, **details})


def _select_expert_block_config(
    pinned_config: tuple[int, int, int, int, int],
    shared_memory_per_block_optin: int | None,
) -> tuple[int, int, int, int, int]:
    """Use the pinned compact tiles when a device cannot fit its default 120 KiB expert kernel."""
    pinned = tuple(int(value) for value in pinned_config)
    if (
        shared_memory_per_block_optin is not None
        and int(shared_memory_per_block_optin) < _EXPERT_SOURCE_SHARED_MEMORY_BYTES
        and pinned != _EXPERT_COMPACT_BLOCK_CONFIG
    ):
        return _EXPERT_COMPACT_BLOCK_CONFIG
    return pinned


def _configure_expert_kernel_profile(torch: Any, module: Any, request_id: int | None) -> None:
    """Select a safe pinned expert tile profile for this worker's CUDA device."""
    global _EXPERT_KERNEL_PROFILE
    if _EXPERT_KERNEL_PROFILE is not None:
        return

    pinned_config = module._block_config

    @functools.lru_cache(maxsize=None)
    def bounded_block_config(device):
        properties = torch.cuda.get_device_properties(device)
        optin_shared = getattr(properties, "shared_memory_per_block_optin", None)
        if not optin_shared:
            optin_shared = getattr(properties, "shared_memory_per_block", None)
        optin_shared = int(optin_shared) if optin_shared else None
        pinned = tuple(pinned_config(device))
        selected = _select_expert_block_config(pinned, optin_shared)
        _diagnostic(
            request_id,
            "expert.kernel.profile",
            device=str(device),
            capability=list(torch.cuda.get_device_capability(device)),
            shared_memory_per_block_optin=optin_shared,
            pinned_block_config=list(pinned),
            selected_block_config=list(selected),
        )
        return selected

    module._block_config = bounded_block_config
    device_index = torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    selected = bounded_block_config(device)
    _EXPERT_KERNEL_PROFILE = {
        "device": torch.cuda.get_device_name(device_index),
        "block_config": selected,
    }


def _active_request_id() -> int | None:
    with _state_lock:
        request_id = _state.get("active_id")
    return request_id if isinstance(request_id, int) else None


def _trace_failure(name: str, function):
    """Add a small diagnostic marker when a pinned MAGI call throws inside a transformer stage."""
    def traced(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except BaseException as error:
            resource = {
                key: value
                for key in ("name", "required", "limit")
                if (value := getattr(error, key, None)) is not None
            }
            _diagnostic(
                _active_request_id(),
                "transformer.call.failed",
                call=name,
                error=f"{type(error).__name__}: {error}",
                resource=resource,
                traceback=traceback.format_exc(limit=-16),
            )
            raise

    traced.__name__ = getattr(function, "__name__", "traced")
    return traced


def _instrument_magi_calls(model: Any) -> None:
    """Trace MAGI sublayer boundaries and its fused attention/MLP calls without changing inference settings."""
    transformer = getattr(model, "transformer", None)
    block = getattr(transformer, "block", None)
    layers = getattr(block, "layers", None)
    installed: list[str] = []
    if layers is not None:
        for index, layer in enumerate(layers):
            for stage in ("attention", "mlp"):
                module = getattr(layer, stage, None)
                forward = getattr(module, "forward", None)
                if module is None or not callable(forward):
                    continue
                name = f"transformer.layers[{index}].{stage}"
                module.forward = _trace_failure(name, forward)
                installed.append(name)

    for module_name, function_names in (
        ("shared.kernels.ops", ("mlp", "rms_norm_", "norm_rope_once_")),
        ("shared.attention_kit", ("joint_qkv_attention", "pay_attention", "_attention_with_lse")),
    ):
        try:
            module = __import__(module_name, fromlist=["*"])
        except Exception:
            continue
        for function_name in function_names:
            function = getattr(module, function_name, None)
            if callable(function):
                setattr(module, function_name, _trace_failure(f"{module_name}.{function_name}", function))

    _diagnostic(None, "transformer.diagnostics.installed", sublayers=len(installed))


class MagiLoadCancelled(RuntimeError):
    """The parent requested cancellation while the isolated model was loading."""


def _check_load_cancel(cancel_event: threading.Event, phase: str) -> None:
    if cancel_event.is_set():
        raise MagiLoadCancelled(f"MAGI load cancelled during {phase}.")


def _begin_model_load(request_id: int | None) -> threading.Event:
    """Claim a load ID and consume cancellation received before load startup."""
    cancel_event = threading.Event()
    with _state_lock:
        if request_id in _state["pending_cancels"]:
            _state["pending_cancels"].discard(request_id)
            cancel_event.set()
        _state["loading_id"] = request_id
        _state["load_cancel_event"] = cancel_event
    return cancel_event


def _add_source_paths(source_root: Path) -> None:
    upstream_root = source_root / "models" / "magi_human" / "upstream"
    for path in (upstream_root, source_root):
        resolved = str(path.resolve())
        if resolved not in sys.path:
            sys.path.insert(0, resolved)


def _prewarm_import_chain(
    request_id: int | None,
    *,
    configure_backend: bool,
) -> dict[str, Any]:
    """Import the pinned inference stack before the worker starts reading commands."""
    global _PREWARMED_IMPORTS
    if _PREWARMED_IMPORTS is not None:
        return _PREWARMED_IMPORTS

    prefix = "worker.bootstrap." if request_id is None else ""

    def phase(name: str, **details: Any) -> None:
        _diagnostic(request_id, prefix + name, **details)

    phase("torch.import.start")
    import torch
    import numpy as np

    phase("torch.import.done", torch_version=torch.__version__)
    phase("quant_registry.import.start")
    from mmgp import offload, profile_type, quant_router

    handlers = ("shared.qtypes.nvfp4", "shared.qtypes.int8_convrot")
    for handler in handlers:
        quant_router.register_handler(handler)
    from shared.kernels import int8_backend, kernel_policy
    from shared.kernels import expert_dense_triton
    from shared.attention import attention_shared_state
    from shared.utils import files_locator
    from mmgp.expert_compute import RoutedExperts
    from models.magi2.magi2_model import Magi2Model

    format_names = sorted(
        {str(getattr(fmt, "name", type(fmt).__name__)) for fmt in quant_router.expert_formats()}
    )
    if not any("nvfp4" in name.lower() for name in format_names):
        raise RuntimeError("Pinned MAGI runtime did not register its NVFP4 routed-expert format.")
    if RoutedExperts is None or Magi2Model is None:
        raise RuntimeError("Pinned MAGI expert-streaming imports did not initialize.")

    backend_name = "not-configured"
    if configure_backend and torch.cuda.is_available():
        phase("int8.backend.configure.start", selection="auto")
        int8_backend.configure("auto", verbose_level=1)
        backend_name = str(getattr(int8_backend, "_backend", "unknown"))
        phase("int8.backend.configure.done", backend=backend_name)

    phase(
        "quant_registry.import.done",
        handlers=handlers,
        expert_formats=format_names,
        int8_backend=backend_name,
    )
    _PREWARMED_IMPORTS = {
        "torch": torch,
        "numpy": np,
        "offload": offload,
        "profile_type": profile_type,
        "quant_router": quant_router,
        "int8_backend": int8_backend,
        "expert_dense_triton": expert_dense_triton,
        "kernel_policy": kernel_policy,
        "attention_shared_state": attention_shared_state,
        "files_locator": files_locator,
        "RoutedExperts": RoutedExperts,
        "Magi2Model": Magi2Model,
        "expert_format_names": format_names,
        "int8_backend_name": backend_name,
    }
    return _PREWARMED_IMPORTS


def _missing_asset_paths(paths: dict[str, Path]) -> list[str]:
    """Validate MAGI checkpoints and support directories by their expected kind."""
    missing = [
        str(paths[key])
        for key in ("model_path", "text_encoder_path", "video_vae_path")
        if not paths[key].is_file()
    ]
    missing.extend(
        str(paths[key])
        for key in ("tokenizer_folder", "audio_vae_folder")
        if not paths[key].is_dir()
    )
    return missing


def _read_commands() -> None:
    try:
        for raw in sys.stdin:
            try:
                message = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(message, dict):
                continue
            kind = message.get("type")
            if kind == "cancel":
                request_id = message.get("id")
                with _state_lock:
                    active_id = _state.get("active_id")
                    cancel_event = _state.get("cancel_event")
                    model = _state.get("model")
                    loading_id = _state.get("loading_id")
                    load_cancel_event = _state.get("load_cancel_event")
                    if request_id == active_id and cancel_event is not None:
                        cancel_event.set()
                        if model is not None:
                            model._interrupt = True
                            if getattr(model, "text_encoder", None) is not None:
                                model.text_encoder._interrupt = True
                    elif request_id == loading_id and load_cancel_event is not None:
                        load_cancel_event.set()
                    elif isinstance(request_id, int):
                        _state["pending_cancels"].add(request_id)
                continue
            if kind == "shutdown":
                with _state_lock:
                    load_cancel_event = _state.get("load_cancel_event")
                    if load_cancel_event is not None:
                        load_cancel_event.set()
            _commands.put(message)
    finally:
        with _state_lock:
            _state["eof"] = True
        _commands.put(None)


def _load_model(message: dict[str, Any]) -> None:
    request_id = message.get("id")
    cancel_event = _begin_model_load(request_id)
    faulthandler.dump_traceback_later(90, repeat=True, file=sys.stderr)
    fields = (
        "model_path",
        "text_encoder_path",
        "tokenizer_folder",
        "audio_vae_folder",
        "video_vae_path",
    )
    paths = {key: Path(str(message.get(key, ""))).expanduser().resolve() for key in fields}
    try:
        _diagnostic(request_id, "load.start", source_revision=message.get("source_revision"))
        _check_load_cancel(cancel_event, "asset validation")
        missing = _missing_asset_paths(paths)
        if missing:
            raise FileNotFoundError("Required MAGI assets are missing: " + ", ".join(missing))

        imports = _PREWARMED_IMPORTS
        if imports is None:
            imports = _prewarm_import_chain(request_id, configure_backend=False)
        torch = imports["torch"]
        _diagnostic(request_id, "torch.import.ready", torch_version=torch.__version__)
        _check_load_cancel(cancel_event, "torch import")
        _diagnostic(request_id, "cuda.probe.start")
        if not torch.cuda.is_available():
            raise RuntimeError("MAGI-2 Preview requires an available NVIDIA CUDA device.")
        device_index = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        _diagnostic(
            request_id,
            "cuda.probe.done",
            device=device_name,
            free_vram_gib=round(free_bytes / (1024**3), 2),
            total_vram_gib=round(total_bytes / (1024**3), 2),
        )
        _check_load_cancel(cancel_event, "CUDA probe")
        if imports["int8_backend_name"] == "not-configured":
            _diagnostic(request_id, "int8.backend.configure.start", selection="auto")
            imports["int8_backend"].configure("auto", verbose_level=1)
            imports["int8_backend_name"] = str(
                getattr(imports["int8_backend"], "_backend", "unknown")
            )
            _diagnostic(
                request_id,
                "int8.backend.configure.done",
                backend=imports["int8_backend_name"],
            )
        roots = [str(Path(path).expanduser().resolve()) for path in message.get("checkpoint_roots", [])]
        if not roots:
            raise RuntimeError("MAGI-2 worker received no checkpoint search roots.")
        imports["files_locator"].set_checkpoints_paths(roots)

        dtype_name = str(message.get("vae_dtype", "float32")).replace("torch.", "").lower()
        vae_dtype = {
            "float32": torch.float32,
            "float": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "half": torch.float16,
        }.get(dtype_name)
        if vae_dtype is None:
            raise ValueError(f"Unsupported MAGI VAE dtype: {dtype_name}")

        _diagnostic(request_id, "quant_registry.import.start")
        offload = imports["offload"]
        profile_type = imports["profile_type"]
        format_names = imports["expert_format_names"]
        _diagnostic(
            request_id,
            "quant_registry.import.done",
            handlers=("shared.qtypes.nvfp4", "shared.qtypes.int8_convrot"),
            expert_formats=format_names,
            int8_backend=imports["int8_backend_name"],
        )
        _check_load_cancel(cancel_event, "quantization registry import")

        _diagnostic(request_id, "magi.import.start")
        Magi2Model = imports["Magi2Model"]
        _diagnostic(request_id, "magi.import.done")
        _check_load_cancel(cancel_event, "MAGI source import")
        original_load_model_data = offload.load_model_data

        def traced_load_model_data(model_component, file_path, *args, **kwargs):
            component_name = type(model_component).__name__
            source = file_path[0] if isinstance(file_path, (list, tuple)) and file_path else file_path
            _diagnostic(request_id, "weights.load.start", component=component_name, checkpoint=str(source))
            _check_load_cancel(cancel_event, f"{component_name} checkpoint load")
            previous_callback = kwargs.get("pre_load_callback")

            def pre_load(loaded_component):
                _check_load_cancel(cancel_event, f"{component_name} checkpoint preparation")
                if previous_callback is not None:
                    previous_callback(loaded_component)

            kwargs["pre_load_callback"] = pre_load
            try:
                result = original_load_model_data(model_component, file_path, *args, **kwargs)
            except BaseException as error:
                _diagnostic(
                    request_id,
                    "weights.load.failed",
                    component=component_name,
                    error=f"{type(error).__name__}: {error}",
                )
                raise
            _check_load_cancel(cancel_event, f"{component_name} checkpoint load")
            _diagnostic(request_id, "weights.load.done", component=component_name, checkpoint=str(source))
            return result

        offload.load_model_data = traced_load_model_data
        _diagnostic(request_id, "magi.weights.start")
        model_def = {
            "text_encoder_folder": str(paths["tokenizer_folder"]),
            "video_decoder": "wan",
            "external_runtime": True,
        }
        model = Magi2Model(
            str(paths["model_path"]),
            "magi2",
            "magi2",
            model_def,
            text_encoder_filename=str(paths["text_encoder_path"]),
            VAE_dtype=vae_dtype,
        )
        with _state_lock:
            _state["model"] = model
        _diagnostic(request_id, "magi.weights.done")
        _check_load_cancel(cancel_event, "MAGI weight loading")

        modules = {
            "transformer": model.transformer,
            "text_encoder": model.text_encoder,
            "vae": model.vae.model,
            "audio_vae": model.audio_vae.vae_model,
        }

        class LoadingCallback:
            def check_abort(self):
                _check_load_cancel(cancel_event, "MMGP offload profile")

            def report(self, phase, current, total, model_id):
                self.check_abort()
                _diagnostic(
                    request_id,
                    "offload.profile.progress",
                    mmgp_phase=str(phase),
                    current=int(current),
                    total=int(total),
                    model=str(model_id),
                )

        _diagnostic(request_id, "offload.profile.start", profile="HighRAM_LowVRAM")
        offload_obj = offload.profile(
            modules,
            profile_no=profile_type.HighRAM_LowVRAM,
            quantizeTransformer=False,
            extraModelsToQuantize=[],
            convertWeightsFloatTo=None,
            vram_safety_coefficient=0.8,
            loading_callback=LoadingCallback(),
            verboseLevel=1,
        )
        with _state_lock:
            _state["offload"] = offload_obj
        _diagnostic(request_id, "offload.profile.done", managed_modules=sorted(modules))
        _instrument_magi_calls(model)
        _check_load_cancel(cancel_event, "MMGP offload profile")
        _emit({"type": "loaded", "id": request_id})
    finally:
        faulthandler.cancel_dump_traceback_later()
        with _state_lock:
            _state["loading_id"] = None
            _state["load_cancel_event"] = None


def _result_directory(value: str) -> Path:
    requested = Path(value).expanduser().resolve()
    cache_value = os.environ.get("MAESTRO_MAGI_CACHE", "").strip()
    if cache_value:
        cache_root = Path(cache_value).expanduser().resolve()
    else:
        cache_root = Path(__file__).resolve().parents[2] / "cache" / "magi2"
    allowed_root = (cache_root / "requests").resolve()
    try:
        if os.path.commonpath((str(requested), str(allowed_root))).casefold() != str(allowed_root).casefold():
            raise ValueError("MAGI output directory must be under the managed request cache.")
    except ValueError as error:
        raise ValueError("MAGI output directory must be under the managed request cache.") from error
    if not requested.is_dir():
        raise FileNotFoundError(f"MAGI output directory does not exist: {requested}")
    return requested


def _reference_image_tensor(image: Any, torch: Any, numpy: Any) -> Any:
    """Convert a PIL RGB image to the CHW float tensor expected by pinned MAGI-2."""
    pixels = numpy.asarray(image.convert("RGB"), dtype=numpy.uint8).copy()
    return (
        torch.from_numpy(pixels)
        .permute(2, 0, 1)
        .contiguous()
        .float()
        .div_(127.5)
        .sub_(1)
    )


def _progress_callback(request_id: int):
    keys = (
        "force_refresh",
        "read_state",
        "override_num_inference_steps",
        "pass_no",
        "denoising_extra",
        "progress_unit",
        "total_steps_hint",
        "progress_title",
    )

    def callback(
        step_idx=-1,
        latent=None,
        force_refresh=True,
        read_state=False,
        override_num_inference_steps=-1,
        pass_no=-1,
        denoising_extra="",
        progress_unit=None,
        total_steps_hint=-1,
        progress_title=None,
    ):
        values = locals()
        safe = {}
        for key in keys:
            value = values[key]
            if value is None or isinstance(value, (bool, int, float, str)):
                safe[key] = value
            else:
                safe[key] = str(value)
        try:
            step = int(step_idx)
        except (TypeError, ValueError, OverflowError):
            step = -1
        _emit({"type": "progress", "id": request_id, "step": step, "callback": safe})

    return callback


def _watch_cancellation(request_id: int, model: Any, cancel_event: threading.Event, stop: threading.Event) -> None:
    while not stop.wait(0.01):
        if cancel_event.is_set():
            model._interrupt = True
            encoder = getattr(model, "text_encoder", None)
            if encoder is not None:
                encoder._interrupt = True


def _generate(message: dict[str, Any]) -> None:
    request_id = message.get("id")
    with _state_lock:
        model = _state.get("model")
        if model is None:
            raise RuntimeError("MAGI model is not loaded.")
        cancel_event = threading.Event()
        if request_id in _state["pending_cancels"]:
            cancel_event.set()
            _state["pending_cancels"].discard(request_id)
        _state["active_id"] = request_id
        _state["cancel_event"] = cancel_event

    request = message.get("request")
    if not isinstance(request, dict):
        raise ValueError("MAGI generation request must be an object.")
    allowed = {
        "seed",
        "input_prompt",
        "n_prompt",
        "sampling_steps",
        "frame_num",
        "height",
        "width",
        "guide_scale",
        "audio_cfg_scale",
        "shift",
        "joint_pass",
        "VAE_tile_size",
        "image_path",
    }
    unknown = set(request) - allowed
    if unknown:
        raise ValueError("MAGI request contains unsupported settings: " + ", ".join(sorted(unknown)))
    if int(request.get("frame_num", 125)) != 125:
        raise ValueError("MAGI-2 Preview requires exactly 125 frames.")
    if int(request.get("batch_size", 1)) != 1:
        raise ValueError("MAGI-2 Preview supports a batch size of one.")

    image = None
    image_path = request.get("image_path")
    if image_path:
        from PIL import Image

        with Image.open(image_path) as source_image:
            image = _reference_image_tensor(
                source_image,
                _PREWARMED_IMPORTS["torch"],
                _PREWARMED_IMPORTS["numpy"],
            )
    result_dir = _result_directory(str(message.get("result_dir", "")))
    video_path = result_dir / "video.npy"
    audio_path = result_dir / "audio.npy"
    stop = threading.Event()
    monitor = threading.Thread(
        target=_watch_cancellation,
        args=(request_id, model, cancel_event, stop),
        daemon=True,
        name="magi2_cancel_monitor",
    )
    monitor.start()
    try:
        with _PREWARMED_IMPORTS["attention_shared_state"]():
            attention_mode = _PREWARMED_IMPORTS["offload"].shared_state.get("_attention")
            _diagnostic(request_id, "attention.shared_state.ready", mode=attention_mode)
            result = model.generate(
                seed=int(request.get("seed", -1)),
                input_prompt=str(request.get("input_prompt", "")),
                n_prompt=str(request.get("n_prompt", "")),
                sampling_steps=int(request.get("sampling_steps", 100)),
                image_start=image,
                frame_num=125,
                height=int(request.get("height", 512)),
                width=int(request.get("width", 896)),
                guide_scale=float(request.get("guide_scale", 5.0)),
                audio_cfg_scale=float(request.get("audio_cfg_scale", 7.0)),
                shift=float(request.get("shift", 7.0)),
                callback=_progress_callback(request_id),
                joint_pass=bool(request.get("joint_pass", True)),
                VAE_tile_size=request.get("VAE_tile_size"),
            )
    finally:
        stop.set()
        monitor.join(timeout=0.2)
        with _state_lock:
            _state["active_id"] = None
            _state["cancel_event"] = None

    if result is None:
        _emit({"type": "result", "id": request_id, "cancelled": True})
        return
    if not isinstance(result, dict) or result.get("x") is None or result.get("audio") is None:
        raise RuntimeError("MAGI returned no video/audio result.")

    import numpy as np

    video = result["x"]
    if hasattr(video, "detach"):
        video = video.detach().to("cpu").numpy()
    video = np.asarray(video)
    audio = result["audio"]
    if hasattr(audio, "detach"):
        audio = audio.detach().to("cpu").numpy()
    audio = np.asarray(audio)
    if video.dtype != np.uint8 or video.ndim != 4 or video.shape[1] != 125:
        raise RuntimeError(f"MAGI returned an unexpected video shape or dtype: {video.shape} {video.dtype}")
    if audio.dtype.hasobject:
        raise RuntimeError("MAGI returned an invalid audio array.")
    np.save(video_path, video, allow_pickle=False)
    np.save(audio_path, audio, allow_pickle=False)
    _emit(
        {
            "type": "result",
            "id": request_id,
            "cancelled": False,
            "video_path": str(video_path),
            "audio_path": str(audio_path),
            "audio_sampling_rate": int(result.get("audio_sampling_rate", 44100)),
        }
    )


def _unload_model(*, release: bool = False) -> None:
    with _state_lock:
        model = _state.get("model")
        offload_obj = _state.get("offload")
    if model is None and offload_obj is None:
        if release:
            with _state_lock:
                _state["model"] = None
                _state["offload"] = None
        return
    import torch

    if offload_obj is not None:
        offload_obj.release() if release else offload_obj.unload_all()
    elif model is not None:
        from mmgp import runtime

        components = [
            getattr(model, "transformer", None),
            getattr(model, "text_encoder", None),
            getattr(getattr(model, "vae", None), "model", None),
            getattr(getattr(model, "audio_vae", None), "vae_model", None),
        ]
        for component in components:
            if component is not None:
                runtime.unload(component)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    if release:
        with _state_lock:
            _state["model"] = None
            _state["offload"] = None


def _check_imports(source_root: Path) -> None:
    _add_source_paths(source_root)
    imports = _prewarm_import_chain(None, configure_backend=False)
    with imports["attention_shared_state"]():
        attention_mode = imports["offload"].shared_state.get("_attention")
        from shared.attention import get_supported_attention_modes

        supported_modes = get_supported_attention_modes()
        if attention_mode not in supported_modes:
            raise RuntimeError(
                f"MAGI attention fallback selected unsupported mode: {attention_mode!r}."
            )
        _diagnostic(
            None,
            "worker.check.attention",
            mode=attention_mode,
            supported_modes=supported_modes,
        )


def _bootstrap_environment_summary(environment: dict[str, str] | None = None) -> dict[str, Any]:
    """Return only interpreter, PATH, Conda and CUDA DLL-search metadata."""
    environment = os.environ if environment is None else environment
    path_entries = [entry for entry in environment.get("PATH", "").split(os.pathsep) if entry]
    conda_fields = {
        name: environment.get(name)
        for name in (
            "CONDA_PREFIX",
            "CONDA_DEFAULT_ENV",
            "CONDA_EXE",
            "CONDA_SHLVL",
            "CONDA_DLL_SEARCH_MODIFICATION_ENABLE",
        )
    }
    return {
        "executable": sys.executable,
        "prefix": sys.prefix,
        "path_entries": path_entries,
        "conda": conda_fields,
        "cuda_path": environment.get("CUDA_PATH"),
    }


def _bootstrap_diagnostics(source_root: Path) -> None:
    """Prewarm the native MAGI stack before the stdin reader starts."""
    _diagnostic(
        None,
        "worker.bootstrap.environment",
        **_bootstrap_environment_summary(),
    )
    _add_source_paths(source_root)
    imports = _prewarm_import_chain(None, configure_backend=True)
    if imports["torch"].cuda.is_available():
        _configure_expert_kernel_profile(
            imports["torch"], imports["expert_dense_triton"], None
        )
    _diagnostic(
        None,
        "worker.bootstrap.done",
        torch_version=imports["torch"].__version__,
        expert_formats=imports["expert_format_names"],
        int8_backend=imports["int8_backend_name"],
    )


def _main_loop(source_root: Path, *, check_only: bool) -> int:
    _add_source_paths(source_root)
    if check_only:
        _check_imports(source_root)
        _emit({"type": "checked", "source_revision": source_root.name.removeprefix("WanGP-")})
        return 0

    faulthandler.dump_traceback_later(90, repeat=True, file=sys.stderr)
    bootstrap_error: Exception | None = None
    try:
        _bootstrap_diagnostics(source_root)
    except Exception as error:
        bootstrap_error = error
        _diagnostic(
            None,
            "worker.bootstrap.failed",
            error=f"{type(error).__name__}: {error}",
            traceback=traceback.format_exc(limit=15),
        )
    finally:
        faulthandler.cancel_dump_traceback_later()
    threading.Thread(target=_read_commands, daemon=True, name="magi2_input_reader").start()
    model_loaded = False
    while True:
        message = _commands.get()
        if message is None:
            return 0
        kind = message.get("type")
        request_id = message.get("id")
        try:
            if kind == "load":
                if model_loaded:
                    raise RuntimeError("MAGI worker accepts one model load per process.")
                if bootstrap_error is not None:
                    raise RuntimeError(
                        "Pinned MAGI bootstrap failed before command processing: "
                        f"{type(bootstrap_error).__name__}: {bootstrap_error}"
                    ) from bootstrap_error
                _load_model(message)
                model_loaded = True
            elif kind == "generate":
                if not model_loaded:
                    raise RuntimeError("MAGI model has not finished loading.")
                _generate(message)
            elif kind == "unload":
                _unload_model()
                _emit({"type": "unloaded", "id": request_id})
            elif kind == "shutdown":
                _unload_model(release=True)
                _emit({"type": "shutdown", "id": request_id})
                return 0
            else:
                raise ValueError(f"Unsupported MAGI worker operation: {kind}")
        except Exception as error:
            _emit(
                {
                    "type": "error",
                    "id": request_id,
                    "message": f"{type(error).__name__}: {error}",
                    "traceback": traceback.format_exc(limit=-16),
                }
            )
            if kind == "load":
                try:
                    _unload_model(release=True)
                except Exception as cleanup_error:
                    _diagnostic(request_id, "load.cleanup.failed", error=f"{type(cleanup_error).__name__}: {cleanup_error}")
                return 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    source_root = Path(args.source_root).expanduser().resolve()
    if not (source_root / "models" / "magi2" / "magi2_model.py").is_file():
        raise FileNotFoundError(f"Pinned MAGI source is incomplete: {source_root}")
    return _main_loop(source_root, check_only=args.check)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        _emit({"type": "fatal", "message": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc(limit=15)})
        raise
