from pathlib import Path
import json
import os
import queue
import sys
import threading
import types

import pytest


APP_ROOT = Path(__file__).resolve().parents[1] / "app"
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from models.magi2.magi2_handler import (  # noqa: E402
    AUDIO_VAE_CONFIG,
    AUDIO_VAE_FILENAME,
    AUDIO_VAE_FOLDER,
    FAMILY,
    MAGI_HUMAN_REVISION,
    MAGI_HUMAN_REPOSITORY,
    MODEL_REVISION,
    MODEL_REPOSITORY,
    TEXT_ENCODER_FOLDER,
    WAN_VAE_REVISION,
    WAN_VAE_REPOSITORY,
    WAN_VAE_FILENAME,
    _locate_file,
    _locate_folder,
    _support_asset_roots,
    family_handler,
    normalize_generation_request,
)
from models.magi2.magi2_runtime import Magi2Cancelled, Magi2Proxy, Magi2Runtime, _parse_worker_events  # noqa: E402
import models.magi2.magi2_handler as magi2_handler_module  # noqa: E402
import models.magi2.magi2_worker as magi2_worker_module  # noqa: E402
from models.magi2.magi2_worker import (  # noqa: E402
    _begin_model_load,
    _bootstrap_environment_summary,
    _missing_asset_paths,
    _progress_callback,
    _reference_image_tensor,
    _select_expert_block_config,
)


def test_family_and_model_def_expose_classic_and_studio_contracts():
    family_info = family_handler.query_family_infos()
    assert FAMILY in family_info
    order, label = family_info[FAMILY]
    assert isinstance(order, int)
    assert label == "MAGI"

    definition = family_handler.query_model_def("magi2")
    assert definition["architecture"] == "magi2"
    assert definition["experimental"] is True
    assert definition["minimum_system_ram_gib"] == 96
    assert definition["minimum_vram_gib"] == 8
    assert definition["t2v_class"] is True
    assert definition["i2v_class"] is True
    assert definition["is_t2v"] is True
    assert definition["is_i2v"] is True
    assert definition["fps"] == 12.5
    assert definition["video_length_locked"] == 125
    assert definition["frames_minimum"] == 125
    assert definition["frames_maximum"] == 125
    assert definition["frames_steps"] == 4
    assert definition["resolutions"] == ["896x512", "512x896"]
    assert definition["resolution_preset_order"] == ["540p"]
    assert definition["default_resolution_preset"] == "540p"
    assert definition["resolution_presets"] == {
        "540p": {
            "label": "Preview",
            "values": {"16:9": "896x512", "9:16": "512x896"},
        }
    }
    assert definition["fixed_resolution_presets"] is True

    restored_settings = {}
    family_handler.fix_settings("magi2", None, definition, restored_settings)
    assert restored_settings["force_fps"] == ""
    assert restored_settings["video_length"] == 125


def test_normalized_preview_defaults_match_native_model_defaults():
    request = normalize_generation_request({})

    assert request == {
        "seed": -1,
        "input_prompt": "",
        "n_prompt": "",
        "sampling_steps": 100,
        "frame_num": 125,
        "height": 512,
        "width": 896,
        "guide_scale": 5.0,
        "audio_cfg_scale": 7.0,
        "shift": 7.0,
        "joint_pass": True,
    }


def test_worker_converts_pil_reference_to_pinned_chw_float_tensor():
    import numpy as np
    import torch
    from PIL import Image

    pixels = np.array([[[0, 127, 255], [255, 128, 0]]], dtype=np.uint8)
    tensor = _reference_image_tensor(Image.fromarray(pixels), torch, np)

    assert tuple(tensor.shape) == (3, 1, 2)
    assert tensor.dtype == torch.float32
    assert tensor.device.type == "cpu"
    torch.testing.assert_close(
        tensor[:, 0, :],
        torch.tensor(
            [
                [-1.0, 1.0],
                [127.0 / 127.5 - 1.0, 128.0 / 127.5 - 1.0],
                [1.0, -1.0],
            ],
            dtype=torch.float32,
        ),
    )


def test_worker_validates_checkpoint_files_and_support_directories(tmp_path):
    paths = {
        "model_path": tmp_path / "magi.safetensors",
        "text_encoder_path": tmp_path / "qwen.safetensors",
        "tokenizer_folder": tmp_path / "tokenizer",
        "audio_vae_folder": tmp_path / "audio-vae",
        "video_vae_path": tmp_path / "wan-vae.safetensors",
    }
    for key in ("model_path", "text_encoder_path", "video_vae_path"):
        paths[key].touch()
    for key in ("tokenizer_folder", "audio_vae_folder"):
        paths[key].mkdir()

    assert _missing_asset_paths(paths) == []
    paths["tokenizer_folder"].rmdir()
    assert _missing_asset_paths(paths) == [str(paths["tokenizer_folder"])]


def test_worker_consumes_cancel_received_before_load_start(monkeypatch):
    monkeypatch.setitem(magi2_worker_module._state, "pending_cancels", {17})
    monkeypatch.setitem(magi2_worker_module._state, "loading_id", None)
    monkeypatch.setitem(magi2_worker_module._state, "load_cancel_event", None)

    cancel_event = _begin_model_load(17)

    assert cancel_event.is_set()
    assert magi2_worker_module._state["pending_cancels"] == set()
    assert magi2_worker_module._state["loading_id"] == 17
    assert magi2_worker_module._state["load_cancel_event"] is cancel_event


def test_worker_bootstrap_summary_includes_only_dll_search_environment(tmp_path):
    conda_prefix = tmp_path / "conda"
    cuda_path = tmp_path / "cuda"
    path_entries = [str(conda_prefix / "bin"), str(tmp_path / "magi" / "bin")]
    summary = _bootstrap_environment_summary(
        {
            "PATH": os.pathsep.join(path_entries),
            "CONDA_PREFIX": str(conda_prefix),
            "CONDA_DEFAULT_ENV": "base",
            "CONDA_EXE": str(conda_prefix / "bin" / "conda"),
            "CUDA_PATH": str(cuda_path),
            "HF_TOKEN": "must-not-be-captured",
        }
    )

    assert summary["path_entries"] == path_entries
    assert summary["conda"]["CONDA_PREFIX"] == str(conda_prefix)
    assert summary["cuda_path"] == str(cuda_path)
    assert "HF_TOKEN" not in summary
    assert set(summary) == {"executable", "prefix", "path_entries", "conda", "cuda_path"}


def test_worker_prewarm_runs_before_stdin_reader(monkeypatch, tmp_path):
    events = []
    commands = queue.Queue()
    commands.put(None)

    class ReaderThread:
        def __init__(self, *, target, daemon, name):
            events.append("reader.construct")
            self.target = target

        def start(self):
            events.append("reader.start")

    monkeypatch.setattr(magi2_worker_module, "_commands", commands)
    monkeypatch.setattr(
        magi2_worker_module,
        "_add_source_paths",
        lambda _source_root: events.append("paths"),
    )
    monkeypatch.setattr(
        magi2_worker_module,
        "_bootstrap_diagnostics",
        lambda _source_root: events.append("prewarm"),
    )
    monkeypatch.setattr(magi2_worker_module.threading, "Thread", ReaderThread)
    monkeypatch.setattr(magi2_worker_module.faulthandler, "dump_traceback_later", lambda *a, **k: None)
    monkeypatch.setattr(magi2_worker_module.faulthandler, "cancel_dump_traceback_later", lambda: None)

    assert magi2_worker_module._main_loop(tmp_path, check_only=False) == 0
    assert events.index("prewarm") < events.index("reader.construct")
    assert events.index("prewarm") < events.index("reader.start")


def test_runtime_checks_job_cancel_before_cache_setup(tmp_path):
    cache_root = tmp_path / "must-not-be-created"

    with pytest.raises(Magi2Cancelled, match="cancelled during runtime setup"):
        Magi2Runtime(
            model_path="unused",
            text_encoder_path="unused",
            tokenizer_folder="unused",
            audio_vae_folder="unused",
            video_vae_path="unused",
            checkpoint_roots=[],
            cache_root=cache_root,
            vae_dtype="float32",
            check_cancelled=lambda: True,
        )

    assert not cache_root.exists()


def test_runtime_cancels_load_if_job_check_changes_during_exchange():
    runtime = Magi2Runtime.__new__(Magi2Runtime)
    check_values = iter((False, True))
    runtime._check_cancelled_callback = lambda: next(check_values)
    runtime._state_lock = threading.RLock()
    runtime._active_request_id = None
    runtime._loading_request_id = 42
    sent = []
    runtime._send = sent.append

    with pytest.raises(Magi2Cancelled, match="model loading was cancelled"):
        runtime._exchange({"type": "load", "id": 42}, expect="loaded")

    assert sent == [{"type": "load", "id": 42}, {"type": "cancel", "id": 42}]


def test_runtime_forwards_pinned_progress_title_to_wgp_callback():
    runtime = Magi2Runtime.__new__(Magi2Runtime)
    runtime._events = queue.Queue()
    runtime._process = types.SimpleNamespace(poll=lambda: None)
    runtime._send = lambda _message: None
    runtime._events.put(
        {
            "type": "progress",
            "id": 43,
            "step": -1,
            "callback": {
                "override_num_inference_steps": 18,
                "pass_no": 1,
                "progress_unit": "layers",
                "progress_title": "Encoding prompt",
            },
        }
    )
    runtime._events.put({"type": "result", "id": 43})
    received = []

    result = runtime._exchange(
        {"type": "generate", "id": 43},
        expect="result",
        callback=lambda step, latent, **kwargs: received.append((step, latent, kwargs)),
    )

    assert result == {"type": "result", "id": 43}
    assert received == [
        (
            -1,
            None,
            {
                "force_refresh": True,
                "read_state": False,
                "override_num_inference_steps": 18,
                "pass_no": 1,
                "denoising_extra": "",
                "progress_unit": "layers",
                "total_steps_hint": -1,
                "progress_title": "Encoding prompt",
            },
        )
    ]


def test_runtime_recovers_events_after_tqdm_carriage_return_output():
    embedded_marker = "MAESTRO_MAGI {}"
    first = {
        "type": "progress",
        "id": 2,
        "step": 6,
        "callback": {"pass_no": 1},
        "detail": ("prefix " * 24) + embedded_marker,
    }
    second = {"type": "progress", "id": 2, "step": 7, "callback": {"pass_no": 1}}
    chunk = (
        "\r  6%|██        | 6/100 [00:08<01:51,  1.19s/it]\r"
        "MAESTRO_MAGI " + (" " * 96) + json.dumps(first, separators=(",", ":")) + "\r"
        "  7%|██▏       | 7/100 [00:09<01:46,  1.14s/it]\r"
        "MAESTRO_MAGI " + json.dumps(second, separators=(",", ":"))
    )

    assert _parse_worker_events(chunk) == [first, second]


def test_worker_progress_callback_accepts_pinned_phase_progress_metadata(monkeypatch):
    events = []
    monkeypatch.setattr(magi2_worker_module, "_emit", events.append)

    _progress_callback(44)(
        -1,
        None,
        True,
        override_num_inference_steps=18,
        pass_no=1,
        progress_unit="layers",
        progress_title="Encoding prompt",
    )

    assert events == [
        {
            "type": "progress",
            "id": 44,
            "step": -1,
            "callback": {
                "force_refresh": True,
                "read_state": False,
                "override_num_inference_steps": 18,
                "pass_no": 1,
                "denoising_extra": "",
                "progress_unit": "layers",
                "total_steps_hint": -1,
                "progress_title": "Encoding prompt",
            },
        }
    ]


def test_worker_kernel_trace_reports_exact_failing_call(monkeypatch):
    events = []
    monkeypatch.setattr(magi2_worker_module, "_emit", events.append)
    monkeypatch.setattr(magi2_worker_module, "_active_request_id", lambda: 45)

    class ResourceLimitError(RuntimeError):
        name = "shared memory"
        required = 122880
        limit = 101376

    def failing_kernel():
        raise ResourceLimitError("shared memory limit")

    traced = magi2_worker_module._trace_failure("shared.kernels.ops.mlp", failing_kernel)
    with pytest.raises(RuntimeError, match="shared memory limit"):
        traced()

    assert events[0]["id"] == 45
    assert events[0]["phase"] == "transformer.call.failed"
    assert events[0]["call"] == "shared.kernels.ops.mlp"
    assert "shared memory limit" in events[0]["error"]
    assert events[0]["resource"] == {
        "name": "shared memory",
        "required": 122880,
        "limit": 101376,
    }
    assert "failing_kernel" in events[0]["traceback"]


def test_expert_kernel_uses_compact_pinned_tiles_below_120_kib_limit():
    source_default = (128, 64, 32, 2, 8)
    source_compact = (64, 64, 32, 2, 4)

    assert _select_expert_block_config(source_default, 101376) == source_compact
    assert _select_expert_block_config(source_default, 122880) == source_default
    assert _select_expert_block_config(source_default, None) == source_default
    assert _select_expert_block_config(source_compact, 101376) == source_compact


def test_external_proxy_exposes_only_wgp_cache_compatibility_state():
    proxy = Magi2Proxy(runtime=object())

    assert proxy.transformer.cache is None
    proxy.transformer.cache = {"mode": "test"}
    assert proxy.transformer.cache == {"mode": "test"}
    assert not hasattr(proxy.transformer, "state_dict")


def test_handler_checks_job_cancel_before_asset_lookup():
    with pytest.raises(Magi2Cancelled, match="cancelled before setup"):
        family_handler.load_model(model_filename=None, check_cancelled=lambda: True)


def test_auxiliary_downloads_use_exact_pinned_repositories_and_files():
    downloads = family_handler.query_model_files([], "magi2")
    by_repo = {item["repoId"]: item for item in downloads}

    assert set(by_repo) == {MODEL_REPOSITORY, MAGI_HUMAN_REPOSITORY, WAN_VAE_REPOSITORY}
    assert by_repo[MODEL_REPOSITORY]["revision"] == MODEL_REVISION
    assert by_repo[MODEL_REPOSITORY]["sourceFolderList"] == [TEXT_ENCODER_FOLDER]
    assert "targetFolderList" not in by_repo[MODEL_REPOSITORY]
    assert by_repo[MODEL_REPOSITORY]["fileList"] == [[
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]]
    assert by_repo[MAGI_HUMAN_REPOSITORY]["revision"] == MAGI_HUMAN_REVISION
    assert by_repo[MAGI_HUMAN_REPOSITORY]["sourceFolderList"] == [AUDIO_VAE_FOLDER]
    assert "targetFolderList" not in by_repo[MAGI_HUMAN_REPOSITORY]
    assert by_repo[MAGI_HUMAN_REPOSITORY]["fileList"] == [[AUDIO_VAE_CONFIG, AUDIO_VAE_FILENAME]]
    assert by_repo[WAN_VAE_REPOSITORY]["revision"] == WAN_VAE_REVISION
    assert by_repo[WAN_VAE_REPOSITORY]["sourceFolderList"] == [""]
    assert "targetFolderList" not in by_repo[WAN_VAE_REPOSITORY]
    assert by_repo[WAN_VAE_REPOSITORY]["fileList"] == [[WAN_VAE_FILENAME]]


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"frame_num": 121}, "exactly 125 frames"),
        ({"height": 512, "width": 512}, "supports 896x512 landscape"),
        ({"batch_size": 2}, "batch size of one"),
        ({"sampling_steps": 101}, "sampling steps must be between 1 and 100"),
    ],
)
def test_generation_request_rejects_unsupported_settings(changes, message):
    with pytest.raises(ValueError, match=message):
        normalize_generation_request(changes)


def test_support_assets_resolve_from_secondary_cache_root(tmp_path):
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    model_path = checkpoint_root / "magi2_preview_nvfp4.safetensors"
    model_path.touch()
    text_path = checkpoint_root / "qwen3_5_27b_text_int8_convrot.safetensors"
    text_path.touch()

    assets_root = checkpoint_root / "magi2-assets"
    tokenizer_folder = assets_root / TEXT_ENCODER_FOLDER
    tokenizer_folder.mkdir(parents=True)
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (tokenizer_folder / filename).write_text("{}", encoding="utf-8")

    audio_folder = assets_root / AUDIO_VAE_FOLDER
    audio_folder.mkdir()
    (audio_folder / AUDIO_VAE_CONFIG).write_text("{}", encoding="utf-8")
    (audio_folder / AUDIO_VAE_FILENAME).touch()
    (assets_root / WAN_VAE_FILENAME).touch()

    support_roots = _support_asset_roots([str(checkpoint_root)], model_path, text_path)
    assert assets_root.resolve() in support_roots

    class EmptyLocator:
        @staticmethod
        def locate_folder(name, *, error_if_none=True, required_files=None):
            return None

        @staticmethod
        def locate_file(name, *, error_if_none=True):
            return None

    assert _locate_folder(
        EmptyLocator,
        TEXT_ENCODER_FOLDER,
        required_files=("config.json", "tokenizer.json", "tokenizer_config.json"),
        extra_roots=support_roots,
    ) == tokenizer_folder.resolve()
    assert _locate_folder(EmptyLocator, AUDIO_VAE_FOLDER, extra_roots=support_roots) == audio_folder.resolve()
    assert _locate_file(EmptyLocator, WAN_VAE_FILENAME, extra_roots=support_roots) == (
        assets_root / WAN_VAE_FILENAME
    ).resolve()


def test_load_model_passes_resolved_secondary_assets_to_isolated_runtime(tmp_path, monkeypatch):
    checkpoint_root = tmp_path / "checkpoints"
    checkpoint_root.mkdir()
    model_path = checkpoint_root / "magi2_preview_nvfp4.safetensors"
    model_path.touch()
    text_path = checkpoint_root / "qwen3_5_27b_text_int8_convrot.safetensors"
    text_path.touch()

    assets_root = checkpoint_root / "magi2-assets"
    tokenizer_folder = assets_root / TEXT_ENCODER_FOLDER
    tokenizer_folder.mkdir(parents=True)
    for filename in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (tokenizer_folder / filename).write_text("{}", encoding="utf-8")
    audio_folder = assets_root / AUDIO_VAE_FOLDER
    audio_folder.mkdir()
    (audio_folder / AUDIO_VAE_CONFIG).write_text("{}", encoding="utf-8")
    (audio_folder / AUDIO_VAE_FILENAME).touch()
    video_vae_path = assets_root / WAN_VAE_FILENAME
    video_vae_path.touch()

    import models.magi2.magi2_runtime as runtime_module

    shared_module = types.ModuleType("shared")
    shared_utils_module = types.ModuleType("shared.utils")
    files_locator_module = types.ModuleType("shared.utils.files_locator")
    files_locator_module.get_checkpoints_paths = lambda: [str(checkpoint_root)]
    files_locator_module.locate_folder = lambda *args, **kwargs: None
    files_locator_module.locate_file = lambda *args, **kwargs: None
    shared_utils_module.files_locator = files_locator_module
    monkeypatch.setitem(sys.modules, "shared", shared_module)
    monkeypatch.setitem(sys.modules, "shared.utils", shared_utils_module)
    monkeypatch.setitem(sys.modules, "shared.utils.files_locator", files_locator_module)
    captured = {}

    class FakeRuntime:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    class FakeProxy:
        def __init__(self, runtime):
            self.runtime = runtime

    monkeypatch.setattr(runtime_module, "Magi2Runtime", FakeRuntime)
    monkeypatch.setattr(runtime_module, "Magi2Proxy", FakeProxy)
    model, options = family_handler.load_model(
        model_filename=str(model_path),
        base_model_type="magi2",
        model_def=family_handler.query_model_def("magi2"),
        text_encoder_filename=str(text_path),
        quantizeTransformer=True,
        text_encoder_quantization="int8",
        mixed_precision_transformer=True,
        save_quantized=True,
        check_cancelled=lambda: False,
        set_progress_status=lambda _status: None,
    )

    assert isinstance(model, FakeProxy)
    assert options["external_runtime"] is True
    assert captured["model_path"] == model_path.resolve()
    assert captured["text_encoder_path"] == text_path.resolve()
    assert captured["tokenizer_folder"] == tokenizer_folder.resolve()
    assert captured["audio_vae_folder"] == audio_folder.resolve()
    assert captured["video_vae_path"] == video_vae_path.resolve()
    assert str(assets_root.resolve()) in captured["checkpoint_roots"]
    assert captured["check_cancelled"]() is False
    assert callable(captured["set_progress_status"])
