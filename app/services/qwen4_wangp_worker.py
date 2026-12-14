"""Loopback OpenAI-compatible text worker for WanGP's Qwen4-35B-A3B.

This process intentionally imports WanGP's pinned ``shared`` and ``mmgp``
packages from ``--source-dir`` before any Maestro modules can be resolved.
It loads only the text prompt-enhancer path; no vision model is constructed.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import re
import signal
import sys
import threading
import time
import uuid
from functools import wraps
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path, PureWindowsPath
from typing import Any
from urllib.parse import urlsplit

if __package__:
    from .qwen4_wangp import SOURCE_DIRNAME
else:
    from qwen4_wangp import SOURCE_DIRNAME


LOG = logging.getLogger("qwen4_wangp_worker")
MODEL_NAME = "qwen4-35b-a3b-wangp"
VARIANT = "qwen4_35b_a3b"
DEFAULT_CONTEXT = 65536
MAX_CONTEXT = 262144
MAX_BODY_BYTES = 16 * 1024 * 1024
STREAM_HOLDBACK_CHARS = 16


def _unique_paths(paths: list[str]) -> list[str]:
    output: list[str] = []
    seen: set[str] = set()
    for raw in paths:
        if not raw:
            continue
        resolved = str(Path(raw).expanduser().resolve())
        key = os.path.normcase(resolved)
        if key not in seen:
            output.append(resolved)
            seen.add(key)
    return output


def _prepend_source_dir(source_dir: Path) -> None:
    """Put the pinned checkout ahead of Maestro and environment packages."""
    source = str(source_dir.resolve())
    source_key = os.path.normcase(source)
    sys.path[:] = [source, *(item for item in sys.path if os.path.normcase(os.path.abspath(item or os.curdir)) != source_key)]


def _omit_disabled_triton_pdl(get_launch):
    @wraps(get_launch)
    def bind(kernel, grid):
        launch = get_launch(kernel, grid)

        @wraps(launch)
        def run(*args, **kwargs):
            if kwargs.get("launch_pdl") is False:
                del kwargs["launch_pdl"]
            return launch(*args, **kwargs)

        return run

    return bind


def _configure_legacy_triton_launches() -> None:
    try:
        import triton
        from triton.backends.nvidia.compiler import CUDAOptions
        from triton.runtime.jit import KernelInterface
    except ImportError:
        return

    if "launch_pdl" not in CUDAOptions.__dataclass_fields__:
        # Some basic projections still use Triton in WanGP's eager mode.
        # Preserve their non-PDL launches when the compiler has no PDL option.
        KernelInterface.__getitem__ = _omit_disabled_triton_pdl(KernelInterface.__getitem__)
        LOG.info("Legacy Triton %s launch compatibility enabled for Qwen4.", triton.__version__)


def _basename_only(value: str) -> bool:
    return bool(value) and Path(value).name == value and PureWindowsPath(value).name == value and value not in {".", ".."}


def _load_text_config_context(config_path: Path) -> int | None:
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    text_config = data.get("text_config") if isinstance(data, dict) else None
    config = text_config if isinstance(text_config, dict) else data
    value = config.get("max_position_embeddings") if isinstance(config, dict) else None
    try:
        return int(value) if value else None
    except (TypeError, ValueError):
        return None


def _json_safe_number(value: Any, name: str, default: float, minimum: float, maximum: float) -> float:
    if value is None:
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number")
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number") from exc
    if not math.isfinite(result) or result < minimum or result > maximum:
        raise ValueError(f"{name} must be between {minimum:g} and {maximum:g}")
    return result


def _int_value(value: Any, name: str, default: int | None = None, minimum: int | None = None, maximum: int | None = None) -> int | None:
    if value is None:
        result = default
    elif isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    else:
        try:
            result = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc
    if result is not None and minimum is not None and result < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if result is not None and maximum is not None and result > maximum:
        raise ValueError(f"{name} must be at most {maximum}")
    return result


def _text_content(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        parts: list[str] = []
        for part in value:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and part.get("type") in {"text", "input_text"}:
                parts.append(str(part.get("text", "")))
            else:
                raise ValueError("Only text message content is supported")
        return "".join(parts)
    raise ValueError("Each message content must be text")


def _response_format_instruction(response_format: Any) -> str:
    if response_format in (None, {}):
        return ""
    if not isinstance(response_format, dict):
        raise ValueError("response_format must be an object")
    format_type = str(response_format.get("type", "")).strip().lower()
    if format_type not in {"json_object", "json_schema"}:
        raise ValueError("WanGP supports response_format types json_object and json_schema")

    schema = response_format.get("schema")
    if format_type == "json_schema":
        json_schema = response_format.get("json_schema")
        if isinstance(json_schema, dict):
            schema = json_schema.get("schema", schema)

    instruction = (
        "Return only one valid JSON value. Do not use Markdown fences, explanations, or text before or after the JSON."
    )
    if schema is not None:
        try:
            rendered_schema = json.dumps(schema, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError) as exc:
            raise ValueError("response_format schema must be valid JSON") from exc
        instruction += " Follow this JSON Schema exactly:\n" + rendered_schema
    return instruction


class WorkerState:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.status = "starting"
        self.error = ""
        self.model = None
        self.tokenizer = None
        self.offload_manager = None
        self.chat_formats = None
        self.clean_answer = None
        self.split_generated_text = None
        self.context_tokens = int(args.context)
        self.model_context_tokens: int | None = None
        self.device = "unknown"
        self.cuda_device_index: int | None = None
        self.vram_allocator = "not_initialized"
        self.mmgp_allocator_active = ""
        self.features: dict[str, Any] = {}
        self.selected_parts: dict[str, Any] = {}
        self.started_at = int(time.time())
        self.state_lock = threading.RLock()
        self.inference_lock = threading.RLock()
        self.stop_event = threading.Event()

    def snapshot(self) -> dict[str, Any]:
        with self.state_lock:
            ready = self.status == "ready" and self.model is not None
            return {
                "status": self.status,
                "ready": ready,
                "model_loaded": self.model is not None,
                "model": MODEL_NAME,
                "device": self.device,
                "context_tokens": self.context_tokens,
                "draft": self.args.draft,
                "fast_cpu_experts": bool(self.args.fast_cpu_experts),
                "features": dict(self.features),
                "mmgp_profile": self.features.get("mmgp_profile"),
                "mmgp_cpu_compute": self.features.get("mmgp_cpu_compute"),
                "sampling_capabilities": {
                    "presence_penalty": "positive values supported",
                    "frequency_penalty": "ignored by WanGP's sampler",
                },
                "error": self.error or None,
            }

    def select_cuda_device(self) -> None:
        # CUDA's current device is thread-local. HTTP requests are serialized,
        # but ThreadingHTTPServer may run each request on a different thread.
        if self.cuda_device_index is not None:
            import torch

            torch.cuda.set_device(self.cuda_device_index)

    def load(self) -> None:
        try:
            source_dir = Path(self.args.source_dir).expanduser().resolve()
            assets_dir = Path(self.args.assets_dir).expanduser().resolve()
            if not source_dir.is_dir():
                raise FileNotFoundError(f"WanGP source directory does not exist: {source_dir}")
            if not assets_dir.is_dir():
                raise FileNotFoundError(f"Qwen4 assets directory does not exist: {assets_dir}")
            if not _basename_only(self.args.experts_file):
                raise ValueError("--experts-file must be a basename, not a path")

            expert_path = assets_dir / self.args.experts_file
            for required in (assets_dir / "config.json", assets_dir / "tokenizer.json", assets_dir / "tokenizer_config.json", expert_path):
                if not required.is_file():
                    raise FileNotFoundError(f"Missing Qwen4 text asset: {required.name}")

            source_commit = source_dir.name
            if source_commit != SOURCE_DIRNAME and not (source_dir / ".git").exists():
                LOG.warning("Source directory name does not identify the pinned WanGP commit; using the supplied checkout as-is")

            model_context = _load_text_config_context(assets_dir / "config.json")
            requested_context = int(self.args.context)
            effective_context = min(requested_context, model_context or MAX_CONTEXT, MAX_CONTEXT)
            with self.state_lock:
                self.context_tokens = effective_context
                self.model_context_tokens = model_context
                self.status = "loading"

            LOG.info("Loading pinned WanGP text-only Qwen4-35B-A3B worker")
            LOG.info("Source: %s | assets: %s | experts: %s", source_dir, assets_dir, self.args.experts_file)
            _prepend_source_dir(source_dir)

            # WanGP applies virtual VRAM limits before installing its selected
            # allocator. Mirror that order so --max-vram and its environment
            # fallback affect MMGP's capacity probes and dynamic preload.
            from shared.cuda_memory import apply_startup_settings

            startup_argv = [sys.argv[0]]
            if self.args.max_vram is not None:
                startup_argv.extend(("--max-vram", str(self.args.max_vram)))
            if self.args.vram_allocator is not None:
                startup_argv.extend(("--vram-allocator", self.args.vram_allocator))
            apply_startup_settings(startup_argv, "wgp_config.json")

            from shared import cuda_memory
            from mmgp import allocator as mmgp_allocator

            self.vram_allocator = str(getattr(cuda_memory, "VRAM_ALLOCATOR", "default"))
            self.mmgp_allocator_active = str(getattr(mmgp_allocator, "active", "") or "")
            LOG.info(
                "WanGP CUDA memory startup: allocator=%s, MMGP allocator active=%s, virtual VRAM cap=%s GiB",
                self.vram_allocator,
                self.mmgp_allocator_active or "none",
                self.args.max_vram,
            )

            import torch
            from mmgp import offload
            from shared.deepy.config import (
                DEEPY_CONTEXT_TOKENS_KEY,
                DEEPY_FAST_CPU_EXPERTS_KEY,
                resolve_deepy_kv_cache_quantization,
                set_deepy_runtime_config,
                normalize_deepy_context_tokens,
            )
            from shared.prompt_enhancer import assets as enhancer_assets
            from shared.prompt_enhancer.qwen35_text import (
                _clean_answer_text,
                _split_generated_text,
                load_qwen35_text_prompt_enhancer,
            )
            from shared.prompt_enhancer.qwen35_vl import get_qwen35_variant_spec
            from shared.utils import files_locator as fl

            if self.args.gpu_index is not None:
                if not torch.cuda.is_available():
                    raise RuntimeError("--gpu-index was supplied but CUDA is not available")
                torch.cuda.set_device(int(self.args.gpu_index))

            # The loader resolves both flat Qwen assets and names rooted at
            # Qwen4_35B_A3B (notably DFlash2's own checkpoint). Keep Maestro's
            # original roots last so unrelated shared assets cannot shadow it.
            original_roots = list(getattr(fl, "_checkpoints_paths", []))
            fl.set_checkpoints_paths(_unique_paths([str(assets_dir), str(assets_dir.parent), *original_roots]))

            normalized_context = normalize_deepy_context_tokens(effective_context)
            set_deepy_runtime_config(
                {
                    DEEPY_CONTEXT_TOKENS_KEY: normalized_context,
                    DEEPY_FAST_CPU_EXPERTS_KEY: bool(self.args.fast_cpu_experts),
                },
                "",
            )
            kv_cache_layout, kv_cache_note = resolve_deepy_kv_cache_quantization("auto")
            kv_cache_int8 = bool(kv_cache_layout)
            LOG.info(
                "WanGP automatic KV cache: %s%s",
                kv_cache_layout or "bf16",
                f" ({kv_cache_note})" if kv_cache_note else "",
            )

            if torch.cuda.is_available():
                device_index = int(torch.cuda.current_device())
                self.cuda_device_index = device_index
                props = torch.cuda.get_device_properties(device_index)
                self.device = f"cuda:{device_index}"
                total_vram = int(props.total_memory)
                LOG.info("CUDA device: %s | VRAM: %.1f GiB", props.name, total_vram / (1024**3))
            else:
                self.device = "cpu"
                total_vram = 0

            spec = get_qwen35_variant_spec(VARIANT)
            self.selected_parts = enhancer_assets.split_formats(spec)
            LOG.info(
                "WanGP split placement: dense=%s, head=%s, MTP head=%s",
                self.selected_parts.get("dense"),
                "+".join(self.selected_parts.get("head", ())),
                self.selected_parts.get("mtp_head"),
            )
            LOG.info(
                "Draft mode: %s | fast CPU experts: %s | effective context: %s tokens",
                self.args.draft,
                bool(self.args.fast_cpu_experts),
                effective_context,
            )

            speculative_decoding: bool | str
            if self.args.draft == "off":
                speculative_decoding = False
            else:
                speculative_decoding = self.args.draft

            model = load_qwen35_text_prompt_enhancer(
                model_path=str(expert_path),
                assets_dir=str(assets_dir),
                backend="gguf",
                variant=VARIANT,
                speculative_decoding=speculative_decoding,
                kv_cache_int8=kv_cache_int8,
                kv_cache_layout=kv_cache_layout,
            )
            model.eval()
            with self.state_lock:
                # Keep a handle so shutdown can release the model if MMGP
                # profile creation below fails during startup.
                self.model = model
                self.tokenizer = model._prompt_enhancer_tokenizer
                self.clean_answer = _clean_answer_text
                self.split_generated_text = _split_generated_text

            # WanGP's Qwen4 MTP is measured at two drafts. Its native DFlash2
            # drafter supports a longer block, but three is the measured
            # all-purpose choice; Auto's longer seven-token chain is reserved
            # for predictable text and is deliberately not enabled here.
            if self.args.draft == "mtp":
                model._prompt_enhancer_speculative_tokens = 2
                model._prompt_enhancer_speculative_sampling_tokens = 2
            elif self.args.draft == "dflash2":
                model._block_draft_max_tokens = 3
                model._prompt_enhancer_speculative_tokens = 3
                model._prompt_enhancer_speculative_sampling_tokens = 3
                model._prompt_enhancer_speculative_long_tokens = 0

            # WanGP's ensure_prompt_enhancer_loaded() places the returned
            # text-only model in an MMGP profile before its first inference.
            # The text loader supplies the MMGP hooks and runtime estimates,
            # but does not create that profile itself.
            model._mm_pinned_pool = True
            mmgp_engine = bool(getattr(model, "_lm_engine_mmgp", False))
            llm_budget = int(spec.get("llm_budget", 18000))
            profile_kwargs: dict[str, Any] = {
                "preloadExperts": False,
                "perc_reserved_mem_max": 0,
                "extraModelsToQuantize": None,
                "budgets": {
                    "transformer": 100,
                    "text_encoder": 100,
                    "text_encoder_2": 100,
                    "*": 3000,
                    "llm_model": llm_budget,
                },
                "minimumBudget": 0,
                "pinnedMemory": False,
                "residencyClass": 1,
            }
            cpu_compute = "auto"
            if mmgp_engine:
                profile_kwargs.update(
                    cudaGraphs=["llm_model"] if bool(getattr(model, "_lm_engine_mmgp_graphs", False)) else False,
                    autoPreload=True,
                    smartPinning=0,
                    cpuCompute=["llm_model"] if cpu_compute != "off" else False,
                    cpuComputeForce=cpu_compute == "on",
                )
            self.offload_manager = offload.profile(
                {"llm_model": model},
                profile_no=0,
                **profile_kwargs,
            )

            features = getattr(model, "_prompt_enhancer_llm_features", None)
            if features is not None:
                feature = lambda name, default=False: bool(
                    features.get(name, default) if isinstance(features, dict) else getattr(features, name, default)
                )
                self.features = {
                    "cuda": feature("cuda", torch.cuda.is_available()),
                    "triton": feature("triton"),
                    "flash_attention": feature("flash"),
                    "cuda_graphs": feature("graphs"),
                    "mmgp": bool(getattr(model, "_lm_engine_mmgp", False)),
                    "mmgp_graphs": bool(getattr(model, "_lm_engine_mmgp_graphs", False)),
                    "mmgp_profile": 0,
                    "mmgp_llm_budget_mb": llm_budget,
                    "mmgp_cpu_compute": cpu_compute if mmgp_engine else "off",
                    "mmgp_dynamic_preload": bool(mmgp_engine),
                    "vram_allocator": self.vram_allocator,
                    "mmgp_allocator_active": self.mmgp_allocator_active,
                    "kv_cache_layout": kv_cache_layout or "bf16",
                }
            self.features.update(
                {
                    "selected_dense": self.selected_parts.get("dense"),
                    "selected_head": list(self.selected_parts.get("head", ())),
                    "fast_cpu_experts": bool(self.args.fast_cpu_experts),
                    "total_vram_bytes": total_vram,
                    "mm_runtime_vram_bytes": int(getattr(model, "_mm_runtime_vram", 0) or 0),
                    "mm_cpu_compute_reserve_bytes": int(getattr(model, "_mm_cpu_compute_reserve", 0) or 0),
                    "expert_margin_bytes": int(getattr(model, "_mm_expert_margin", 0) or 0),
                }
            )
            LOG.info(
                "MMGP profile applied: profile=0, budget=%s MB, dynamic preload=%s, CPU compute=%s, graphs=%s, runtime reserve=%.2f GiB, CPU-compute reserve=%.2f GiB, expert margin=%.2f GiB",
                self.features.get("mmgp_llm_budget_mb", 0),
                self.features.get("mmgp_dynamic_preload", False),
                self.features.get("mmgp_cpu_compute", "off"),
                self.features.get("mmgp_graphs", False),
                self.features.get("mm_runtime_vram_bytes", 0) / (1024**3),
                self.features.get("mm_cpu_compute_reserve_bytes", 0) / (1024**3),
                self.features.get("expert_margin_bytes", 0) / (1024**3),
            )

            with self.state_lock:
                self.tokenizer = model._prompt_enhancer_tokenizer
                self.status = "ready"
                self.error = ""
            LOG.info("Worker ready on 127.0.0.1:%s", self.args.port)
        except BaseException as exc:
            with self.state_lock:
                self.status = "error"
                self.error = f"{type(exc).__name__}: {exc}"
            LOG.exception("Qwen4 WanGP worker failed to load")

    def release(self) -> None:
        with self.state_lock:
            self.status = "stopping"
        with self.inference_lock:
            with self.state_lock:
                model = self.model
                offload_manager = self.offload_manager
                self.model = None
                self.tokenizer = None
                self.offload_manager = None
                self.status = "stopped"
            if model is None and offload_manager is None:
                return
            LOG.info("Releasing Qwen4 model and MMGP runtime")
            try:
                self.select_cuda_device()
            except Exception:
                LOG.exception("Failed to select the Qwen4 CUDA device during release")
            if model is not None:
                try:
                    from shared.prompt_enhancer.qwen35_text import _unload_prompt_enhancer_text_runtime

                    _unload_prompt_enhancer_text_runtime(model)
                except Exception:
                    LOG.exception("Failed to close WanGP's text runtime cleanly; process exit will release remaining allocations")
            if offload_manager is not None:
                try:
                    offload_manager.release()
                except Exception:
                    LOG.exception("Failed to release WanGP's MMGP profile cleanly; process exit will release remaining allocations")
            if model is not None:
                del model
            try:
                import gc

                gc.collect()
                import torch

                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                    torch.cuda.empty_cache()
                    torch.cuda.ipc_collect()
            except Exception:
                LOG.debug("CUDA cache cleanup was unavailable", exc_info=True)
            LOG.info("Qwen4 model released")


class QwenHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, address: tuple[str, int], handler, worker: WorkerState):
        self.worker = worker
        super().__init__(address, handler)


class RequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    @property
    def worker(self) -> WorkerState:
        return self.server.worker  # type: ignore[attr-defined]

    def log_message(self, fmt: str, *args: Any) -> None:
        LOG.info("%s - %s", self.client_address[0], fmt % args)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _send_error(self, status: int, message: str, code: str = "invalid_request_error") -> None:
        self._send_json(status, {"error": {"message": message, "type": code, "code": status}})

    def _read_json(self) -> dict[str, Any]:
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except (TypeError, ValueError) as exc:
            raise ValueError("Content-Length must be an integer") from exc
        if length < 0:
            raise ValueError("Content-Length cannot be negative")
        if length > MAX_BODY_BYTES:
            raise OverflowError(f"Request body exceeds {MAX_BODY_BYTES} bytes")
        try:
            value = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Request body must be valid UTF-8 JSON") from exc
        if not isinstance(value, dict):
            raise ValueError("Request JSON body must be an object")
        return value

    def _ready(self) -> bool:
        with self.worker.state_lock:
            if self.worker.status == "ready" and self.worker.model is not None:
                return True
            status = self.worker.status
            detail = self.worker.error
        message = detail or f"Qwen4 worker is {status}"
        self._send_error(503, message, "server_error")
        return False

    def do_GET(self) -> None:
        route = urlsplit(self.path).path
        if route != "/health":
            self._send_error(404, "Endpoint not found")
            return
        status = self.worker.snapshot()
        code = 200 if status["ready"] else 503
        self._send_json(code, status)

    def do_POST(self) -> None:
        route = urlsplit(self.path).path
        if route not in {"/tokenize", "/v1/chat/completions"}:
            self._send_error(404, "Endpoint not found")
            return
        try:
            body = self._read_json()
        except OverflowError as exc:
            self._send_error(413, str(exc))
            return
        except ValueError as exc:
            self._send_error(400, str(exc))
            return
        if not self._ready():
            return
        if route == "/tokenize":
            self._tokenize(body)
        else:
            self._chat_completion(body)

    def _tokenize(self, body: dict[str, Any]) -> None:
        content = body.get("content")
        if not isinstance(content, str):
            self._send_error(400, "content must be a string")
            return
        if len(content) > MAX_BODY_BYTES:
            self._send_error(413, "content is too long")
            return
        try:
            with self.worker.inference_lock:
                tokenizer = self.worker.tokenizer
                if tokenizer is None:
                    self._send_error(503, "Tokenizer is not ready", "server_error")
                    return
                self.worker.select_cuda_device()
                ids = tokenizer.encode(content, add_special_tokens=bool(body.get("add_special", False)))
                if hasattr(ids, "tolist"):
                    ids = ids.tolist()
                ids = [int(token) for token in ids]
            self._send_json(200, {"tokens": ids})
        except Exception as exc:
            LOG.exception("Tokenization failed")
            self._send_error(500, f"Tokenization failed: {exc}", "server_error")

    def _normalize_messages(self, messages: Any, json_instruction: str) -> list[dict[str, str]]:
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a non-empty array")
        normalized: list[dict[str, str]] = []
        found_user = False
        for item in messages:
            if not isinstance(item, dict):
                raise ValueError("Each message must be an object")
            role = str(item.get("role", "")).strip().lower()
            if role not in {"system", "user"}:
                raise ValueError("Only system and user text messages are supported")
            content = _text_content(item.get("content"))
            if role == "user":
                found_user = True
            normalized.append({"role": role, "content": content})
        if not found_user:
            raise ValueError("At least one user message is required")
        if json_instruction:
            system_message = next((message for message in normalized if message["role"] == "system"), None)
            if system_message is None:
                normalized.insert(0, {"role": "system", "content": json_instruction})
            else:
                system_message["content"] = (system_message["content"].rstrip() + "\n\n" + json_instruction).strip()
        return normalized

    def _chat_completion(self, body: dict[str, Any]) -> None:
        try:
            json_instruction = _response_format_instruction(body.get("response_format"))
            messages = self._normalize_messages(body.get("messages"), json_instruction)
            temperature = _json_safe_number(body.get("temperature"), "temperature", 0.7, 0.0, 2.0)
            top_p = _json_safe_number(body.get("top_p"), "top_p", 0.95, 0.0, 1.0)
            top_k = _int_value(body.get("top_k"), "top_k", None, 0, 100000)
            max_tokens = _int_value(body.get("max_tokens", body.get("max_completion_tokens")), "max_tokens", 1024, 1, MAX_CONTEXT)
            seed = _int_value(body.get("seed"), "seed", None, 0, 2**32 - 1)
            min_p = _json_safe_number(body.get("min_p"), "min_p", 0.05, 0.0, 1.0)
            repeat_penalty = _json_safe_number(body.get("repeat_penalty"), "repeat_penalty", 1.05, 0.0, 4.0)
            presence_penalty = _json_safe_number(body.get("presence_penalty"), "presence_penalty", 0.0, -2.0, 2.0)
            frequency_penalty = _json_safe_number(body.get("frequency_penalty"), "frequency_penalty", 0.0, -2.0, 2.0)
            stop_values = body.get("stop") or []
            if isinstance(stop_values, str):
                stop_values = [stop_values]
            if not isinstance(stop_values, list) or any(not isinstance(item, str) for item in stop_values):
                raise ValueError("stop must be a string or an array of strings")
            stop_values = [item for item in stop_values if item]
            if len(stop_values) > 16 or any(len(item) > 256 for item in stop_values):
                raise ValueError("stop accepts at most 16 strings of up to 256 characters each")
            template_kwargs = body.get("chat_template_kwargs") or {}
            if not isinstance(template_kwargs, dict):
                raise ValueError("chat_template_kwargs must be an object")
            thinking_value = body.get("enable_thinking", template_kwargs.get("enable_thinking", False))
            if not isinstance(thinking_value, bool):
                raise ValueError("enable_thinking must be a boolean")
            stream = bool(body.get("stream", False))
        except ValueError as exc:
            self._send_error(400, str(exc))
            return

        if frequency_penalty:
            LOG.warning("Ignoring unsupported frequency_penalty=%s; WanGP has no frequency-based sampler", frequency_penalty)
        if presence_penalty < 0:
            LOG.warning("Ignoring negative presence_penalty=%s; WanGP's presence processor supports positive values only", presence_penalty)

        with self.worker.inference_lock:
            sse_started = False
            state: dict[str, Any] = {"disconnect": False}
            try:
                self.worker.select_cuda_device()
            except Exception as exc:
                self._send_error(500, f"Failed to select Qwen4 CUDA device: {exc}", "server_error")
                return
            with self.worker.state_lock:
                model = self.worker.model
                tokenizer = self.worker.tokenizer
                if self.worker.status != "ready" or model is None or tokenizer is None:
                    self._send_error(503, "Qwen4 worker is not ready", "server_error")
                    return

            try:
                from shared.prompt_enhancer import chat_formats
                from shared.prompt_enhancer.qwen35_text import set_qwen35_prompt_enhancer_thinking

                chat_format = chat_formats.of(tokenizer)
                prompt = chat_format.render_prompt(tokenizer, messages, thinking_value)
                prompt_ids = tokenizer.encode(prompt)
                if hasattr(prompt_ids, "tolist"):
                    prompt_ids = prompt_ids.tolist()
                prompt_tokens = len(prompt_ids)
                context_limit = int(self.worker.context_tokens)
                if prompt_tokens >= context_limit:
                    self._send_error(400, f"Prompt uses {prompt_tokens} tokens; context limit is {context_limit}")
                    return
                max_tokens = min(int(max_tokens), context_limit - prompt_tokens)
                if max_tokens < 1:
                    self._send_error(400, f"No generation tokens remain in the {context_limit}-token context")
                    return

                set_qwen35_prompt_enhancer_thinking(model, thinking_value)
                model._prompt_enhancer_default_min_p = min_p
                model._prompt_enhancer_repetition_penalty = repeat_penalty
                model._prompt_enhancer_presence_penalty = max(0.0, presence_penalty)
                model._prompt_enhancer_penalty_mode = "presence" if presence_penalty > 0 else "repetition"
                model_id = str(body.get("model") or MODEL_NAME)
                request_id = "chatcmpl-" + uuid.uuid4().hex
                created = int(time.time())
                cancel_event = threading.Event()
                state = {
                    "raw_text": "",
                    "answer": "",
                    "reasoning": "",
                    "sent_answer": "",
                    "sent_reasoning": "",
                    "completion_tokens": 0,
                    "stop_reason": "unknown",
                    "stop_sequence": "",
                    "disconnect": False,
                    "stream_error": None,
                }

                if stream:
                    self._start_sse()
                    sse_started = True
                    self._write_sse_chunk(
                        request_id,
                        created,
                        model_id,
                        {"role": "assistant"},
                        None,
                    )

                def send_delta(field: str, text: str, final: bool = False) -> None:
                    state_key = "reasoning" if field == "reasoning_content" else "answer"
                    sent_key = "sent_reasoning" if field == "reasoning_content" else "sent_answer"
                    previous = state[sent_key]
                    stable_length = len(text) if final else max(0, len(text) - STREAM_HOLDBACK_CHARS)
                    stable_text = text[:stable_length]
                    if stable_text.startswith(previous):
                        delta = stable_text[len(previous):]
                    elif previous.startswith(stable_text):
                        delta = ""
                    else:
                        # Cumulative tokenizer decodes can revise a short tail;
                        # keep the already-sent prefix and stream only new text.
                        delta = stable_text[len(previous):] if len(stable_text) > len(previous) else ""
                    if not delta:
                        return
                    state[sent_key] = stable_text
                    if stream:
                        try:
                            self._write_sse_chunk(request_id, created, model_id, {field: delta}, None)
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            state["disconnect"] = True
                            cancel_event.set()

                def progress_callback(*args: Any, **kwargs: Any) -> None:
                    raw_text = str(kwargs.get("raw_text", "") or "")
                    state["raw_text"] = raw_text
                    state["completion_tokens"] = int(kwargs.get("token_count", state["completion_tokens"]) or 0)
                    if kwargs.get("stop_reason"):
                        state["stop_reason"] = str(kwargs["stop_reason"])
                    is_final = bool(kwargs.get("is_final", False))

                    reasoning_text = ""
                    answer_text = raw_text
                    if thinking_value:
                        close_match = re.search(r"</think\s*>", raw_text, flags=re.IGNORECASE)
                        if close_match is None:
                            reasoning_text = re.sub(r"^\s*<think>\s*", "", raw_text, flags=re.IGNORECASE)
                            answer_text = ""
                        else:
                            reasoning_text = re.sub(r"^\s*<think>\s*", "", raw_text[:close_match.start()], flags=re.IGNORECASE)
                            answer_text = raw_text[close_match.end():]

                    clean_reasoning = self.worker.clean_answer(reasoning_text) if reasoning_text else ""
                    clean_answer = self.worker.clean_answer(answer_text) if answer_text else ""

                    stop_at = None
                    for stop_value in stop_values:
                        candidate = clean_answer.find(stop_value)
                        if candidate >= 0 and (stop_at is None or candidate < stop_at[0]):
                            stop_at = (candidate, stop_value)
                    if stop_at is not None:
                        clean_answer = clean_answer[:stop_at[0]]
                        state["stop_sequence"] = stop_at[1]
                        state["stop_reason"] = "stop_sequence"
                        cancel_event.set()

                    state["reasoning"] = clean_reasoning
                    state["answer"] = clean_answer
                    if stream:
                        send_delta("reasoning_content", clean_reasoning, final=is_final)
                        send_delta("content", clean_answer, final=is_final or state["stop_sequence"] != "")

                generation_error: BaseException | None = None
                returned_text = ""
                try:
                    generated = model.generate_messages(
                        [messages],
                        max_new_tokens=max_tokens,
                        do_sample=temperature > 0.0,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        seed=seed,
                        thinking_enabled=thinking_value,
                        stop_requested=lambda: cancel_event.is_set(),
                        stream_callback=progress_callback,
                    )
                    if isinstance(generated, list):
                        returned_text = str(generated[0] or "") if generated else ""
                    else:
                        returned_text = str(generated or "")
                except InterruptedError as exc:
                    if state["stop_sequence"]:
                        returned_text = state["answer"]
                    elif state["disconnect"]:
                        return
                    else:
                        generation_error = exc
                except BaseException as exc:
                    generation_error = exc

                if generation_error is not None:
                    raise generation_error

                if state["raw_text"] and thinking_value:
                    try:
                        if re.search(r"</think\s*>", state["raw_text"], flags=re.IGNORECASE):
                            state["reasoning"], _ = self.worker.split_generated_text(state["raw_text"])
                        else:
                            # The prompt template opens the thinking block, so
                            # a truncated thought has no generated <think> tag.
                            state["reasoning"] = self.worker.clean_answer(state["raw_text"])
                    except Exception:
                        pass
                used_partial_answer = not returned_text and bool(state["answer"])
                if state["stop_sequence"] or not returned_text:
                    returned_text = state["answer"]
                state["answer"] = returned_text
                if stream:
                    send_delta("reasoning_content", state["reasoning"], final=True)
                    send_delta("content", returned_text, final=True)

                completion_tokens = int(state["completion_tokens"] or 0)
                if completion_tokens <= 0 and returned_text:
                    completion_tokens = len(tokenizer.encode(returned_text, add_special_tokens=False))
                finish_reason = "length" if (
                    state["stop_reason"] in {"max_tokens", "context_limit", "thought_budget_exhausted"}
                    or used_partial_answer
                ) else "stop"
                usage = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                }

                if stream:
                    self._write_sse_chunk(request_id, created, model_id, {}, finish_reason)
                    self._write_sse_data({"id": request_id, "object": "chat.completion.chunk", "created": created, "model": model_id, "choices": [], "usage": usage})
                    self._write_sse_done()
                else:
                    message: dict[str, Any] = {"role": "assistant", "content": returned_text}
                    if state["reasoning"]:
                        message["reasoning_content"] = state["reasoning"]
                    self._send_json(
                        200,
                        {
                            "id": request_id,
                            "object": "chat.completion",
                            "created": created,
                            "model": model_id,
                            "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
                            "usage": usage,
                        },
                    )
            except Exception as exc:
                LOG.exception("Qwen4 chat completion failed")
                if stream and sse_started:
                    if not state.get("disconnect"):
                        try:
                            self._write_sse_data({"error": {"message": str(exc), "type": "server_error"}})
                            self._write_sse_done()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass
                else:
                    status_code = 400 if isinstance(exc, ValueError) else 500
                    error_type = "invalid_request_error" if status_code == 400 else "server_error"
                    self._send_error(status_code, f"Qwen4 generation failed: {exc}", error_type)

    def _start_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def _write_sse_data(self, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self.wfile.write(f"data: {encoded}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _write_sse_chunk(self, request_id: str, created: int, model_id: str, delta: dict[str, Any], finish_reason: str | None) -> None:
        self._write_sse_data(
            {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_id,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
        )

    def _write_sse_done(self) -> None:
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    max_vram_env = os.environ.get("MAESTRO_QWEN4_MAX_VRAM_GB")
    vram_allocator_env = os.environ.get("MAESTRO_QWEN4_VRAM_ALLOCATOR")
    parser = argparse.ArgumentParser(description="Serve WanGP Qwen4-35B-A3B as a loopback OpenAI-compatible text model")
    parser.add_argument("--source-dir", required=True, help="Pinned WanGP checkout root")
    parser.add_argument("--assets-dir", required=True, help="Qwen4_35B_A3B tokenizer/config/checkpoint directory")
    parser.add_argument("--experts-file", required=True, help="Experts GGUF basename from the selected Qwen4 quantization")
    parser.add_argument("--port", type=int, required=True, help="Loopback HTTP port")
    parser.add_argument("--context", type=int, default=DEFAULT_CONTEXT, help=f"Maximum context tokens (default: {DEFAULT_CONTEXT})")
    parser.add_argument("--draft", choices=("off", "mtp", "dflash2"), default="off", help="Speculative decoder (DFlash2 requires supported Triton/FlashAttention kernels)")
    parser.add_argument("--fast-cpu-experts", action="store_true", help="Use WanGP's faster CPU expert path for experts outside VRAM")
    parser.add_argument("--gpu-index", type=int, default=None, help="Optional CUDA device index within the visible GPU set")
    parser.add_argument("--legacy-triton", action="store_true", help="Use compatible launch arguments with Maestro's CUDA 12.8 worker runtime")
    parser.add_argument("--max-vram", type=float, default=max_vram_env, help="Emulate this many GiB of VRAM before MMGP allocator startup (default: MAESTRO_QWEN4_MAX_VRAM_GB)")
    parser.add_argument("--vram-allocator", choices=("default", "vmm", "vmm_spill"), default=vram_allocator_env, help="WanGP VRAM allocator; defaults to WanGP's vmm_spill policy")
    args = parser.parse_args(argv)
    if not (1 <= args.port <= 65535):
        parser.error("--port must be between 1 and 65535")
    if not (1 <= args.context <= MAX_CONTEXT):
        parser.error(f"--context must be between 1 and {MAX_CONTEXT}")
    if args.gpu_index is not None and args.gpu_index < 0:
        parser.error("--gpu-index cannot be negative")
    if args.max_vram is not None and args.max_vram <= 0:
        parser.error("--max-vram must be greater than 0 GiB")
    return args


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="[Qwen4 WanGP] %(asctime)s %(levelname)s %(message)s")
    args = _parse_args(argv)
    if args.legacy_triton:
        # Import the compiler serially before WanGP starts its kernel probe
        # thread. This does not initialize CUDA or select a GPU allocator.
        _configure_legacy_triton_launches()
    worker = WorkerState(args)
    server = QwenHTTPServer(("127.0.0.1", args.port), RequestHandler, worker)
    loader = threading.Thread(target=worker.load, name="qwen4-model-loader", daemon=True)
    loader.start()

    def request_shutdown(signum, _frame) -> None:
        LOG.info("Received shutdown signal %s", signum)
        worker.stop_event.set()
        threading.Thread(target=server.shutdown, name="qwen4-http-shutdown", daemon=True).start()

    for signum in (getattr(signal, "SIGINT", None), getattr(signal, "SIGTERM", None)):
        if signum is not None:
            try:
                signal.signal(signum, request_shutdown)
            except (ValueError, OSError):
                pass

    LOG.info("HTTP listener bound to 127.0.0.1:%s; status endpoint: /health", args.port)
    try:
        server.serve_forever(poll_interval=0.25)
    except KeyboardInterrupt:
        LOG.info("Interrupted; shutting down")
    finally:
        worker.stop_event.set()
        server.server_close()
        loader.join()
        worker.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
